"""All-view camera and structure estimation. No appearance leaves this module."""
import math
import struct
import time
from types import SimpleNamespace as NS
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import resection
from flashsfm import pipeline, backend as B
from flashsfm.lib import call

FAST = dict(K=4096, KM=3840, KW=4096, min_inl=15, nbr=18, minv=3, always=10, small=(), fast=True,
            vote_k=384, extra=3, it0=4, scales=(20.,2.5), fixr=1, gp_q=72, interim=315, itf=0, again=0, loose=0., peak=.0035, hyps=2)
FINE = dict(K=8192, KM=7168, KW=8192, min_inl=15, nbr=32, extra=9, small=(), again=1, grow=3,
            peak=.0035, gp_q=150, tolf=1.e-4, itf=7, tol1=.001)

def images(rgb,names,scale=1.,native_resize=False):
    n,_,h,w=rgb.shape
    if native_resize and scale<1.:
        nw,nh=round(w*scale),round(h*scale)
        out=torch.empty(n,nh,nw,dtype=torch.uint8,device='cuda')
        call('fs_rgb_small',rgb,n,w,h,out,nw,nh)
        return NS(names=names,H=nh,W=nw,gray=lambda a,b:out[a:b],size=np.array([[nw,nh]]*n,np.int32))
    gray=torch.empty(n,h,w,dtype=torch.uint8,device='cuda')
    call('luminance',rgb,gray,n,w*h)
    if scale!=1. and native_resize:
        nw,nh=round(w*scale),round(h*scale)
        out=torch.empty(n,nh,nw,dtype=torch.uint8,device='cuda')
        call('fs_resample',gray,n,w,h,out,nw,nh)
        w,h,gray=nw,nh,out
    elif scale>1.:
        gray=torch.cat([torch.nn.functional.interpolate(chunk[:,None].float(),size=(round(h*scale),round(w*scale)),mode='bilinear',
                                             align_corners=False)[:,0].round().byte() for chunk in gray.split(16)])
        h,w=gray.shape[1:]
    return NS(names=names,H=h,W=w,gray=lambda a,b:gray[a:b],size=np.array([[w,h]]*n,np.int32))

def patch_registration(sol,im,tr,X,R,c,intr,steps=6,sensor=None):
    # Inverse compositional alignment to a high-confidence central observation
    # per landmark, as in the supplied photometric.py. Refit in pixel units.
    p=tr.tid()
    i=tr.img.long()
    xyz=X[p]-c[i]
    d=torch.nn.functional.normalize(xyz,dim=1)
    mean=torch.nn.functional.normalize(torch.zeros_like(X).index_add_(0,p,d),dim=1)
    proj=(R[i]@xyz[:,:,None]).squeeze(-1)
    focal=torch.stack([intr[0,0],intr[0,0]*(1+intr[0,1])])
    residual=(proj[:,:2]/proj[:,2:]*focal+sol.pp[i]-tr.xy).norm(dim=1)
    cost=(1.-(d*mean[p]).sum(1))*5.+residual
    best=cost.new_full((tr.nt,),1.e9).scatter_reduce_(0,p,cost,'amin')
    obs=torch.arange(tr.no,device='cuda',dtype=torch.int32)
    anchors=obs.new_full((tr.nt,),tr.no).scatter_reduce_(0,p,torch.where(cost==best[p],obs,tr.no),'amin').clamp_max_(tr.no-1)
    sigma=sol.kp.reshape(-1,4)[tr.node,2].contiguous()
    # SIFT and bundle adjustment stay in the compact detector frame.
    # Estimate subpixel shifts on native luminance before mapping them
    # back. Carry the horizontal and vertical scales separately so that
    # rounding the detector dimensions introduces no principal shift.
    xy=tr.xy
    if sensor is not None:
        zoom=xy.new_tensor((sensor.W/im.W,sensor.H/im.H))
        xy=xy*zoom
        sigma=sigma*(sensor.W/im.W)
        im=sensor
    pose=torch.cat([R,c[:,None]],dim=1).contiguous()
    move=torch.zeros_like(tr.xy)
    confidence=torch.zeros_like(cost)
    call('fs_patch',tr.no,anchors,p.int(),tr.img,xy,sigma,X,pose,im.gray(0,len(R)),im.W,im.H,steps,move,confidence)
    # A central template can be poorly exposed or self-occluded.
    # Choose a second observation in each track. Reward a change
    # of viewing direction while keeping the reprojection penalty.
    first=anchors[p]
    separation=(1.-(d[first.long()]*d).sum(1)).clamp_(0.,.35)
    cost2=(cost-6.*separation).masked_fill_(first==obs,1.e7)
    best2=cost2.new_full((tr.nt,),1.e9).scatter_reduce_(0,p,cost2,'amin')
    other=anchors.new_full((tr.nt,),tr.no).scatter_reduce_(
        0,p,torch.where(cost2==best2[p],obs,tr.no),'amin').clamp_max_(tr.no-1)
    move2=torch.zeros_like(move)
    confidence2=torch.zeros_like(confidence)
    call('fs_patch',tr.no,other,p.int(),tr.img,xy,sigma,X,pose,im.gray(0,len(R)),im.W,im.H,4,move2,confidence2)
    # The warp from a reference onto itself has no measured score.
    # Keep both endpoints balanced there and weight other views by
    # their agreement with each of the two reference patches.
    blend=confidence2.clamp_min(.06)/(confidence2+confidence).clamp_min(.12)
    blend.masked_fill_((first==obs)|(other[p]==obs),.5)
    delta=torch.lerp(move*confidence.sqrt()[:,None],move2*confidence2.sqrt()[:,None],
                     blend.clamp_(.12,.88)[:,None])
    confidence=torch.maximum(confidence,confidence2*.94)
    if sensor is not None:delta=delta/zoom
    tr.xy=tr.xy+.93*delta
    # Reduce the effect of large-scale extrema and give the best aligned
    # patches more weight, including their stationary anchor.
    trust=confidence.new_zeros(tr.nt).scatter_reduce_(0,p,confidence,'amax')
    confidence[anchors.long()]=trust
    tr.confidence=(1.+1.55*confidence)*(sigma/3.4).clamp_min_(1.).pow_(-.3)

def shorten(tr,n,limit):
    # Dense tracks contribute quadratically to the Schur complement.
    # Sample evenly across the shuffled image ordering. Keep all
    # observations from images that have relatively few correspondences.
    tid=tr.tid()
    img=tr.img.long()
    phase=torch.arange(tr.no,device=tid.device)-tr.ptr[tid]
    size=tr.len[tid]
    use=((phase*limit+tid*971)%size<limit)
    use|=torch.bincount(img,minlength=n)[img]<320
    length=tr.len.new_zeros(tr.nt).index_add_(0,tid,use.int())
    index=use.nonzero().flatten()
    return B.Tracks(tr.img[index],tr.xy[index],length,tr.node[index])

def refine(sol,im,fast,*,iterations=None,short=10,sensor=None):
    R,c,ci,pp,X=sol.R,sol.c,sol.ci,sol.pp,sol.X
    tr=sol.tracks
    intr=sol.intr.clone()
    intr[:,1]=sol.fxy[:,1]/sol.fxy[:,0]-1
    call('fs_ba_mode',1)
    # Include two-view matches when looking for 2D-3D correspondences.
    pair=B.subset(sol.alltr,sol.alltr.len==2)
    if pair.nt:
        Y=B.triangulate(pair,R,c,intr,ci,pp,1.5)
        k,ln,angle,e=B.stats(pair,R,c,intr,ci,pp,Y,1.35)
        pair,Y=pair.filter(k,angle<math.cos(math.radians(1.2)),2,Y)
        X=torch.cat([X,Y])
        tr=B.Tracks(torch.cat([tr.img,pair.img]),torch.cat([tr.xy,pair.xy]),
                    torch.cat([tr.len,pair.len]),torch.cat([tr.node,pair.node]))
    tr=resection.adjust(sol,im,R,c,intr,X,tr,fast)
    if iterations==0:
        call('fs_ba_mode',0)
        return R,c,sol.fxy[0],X,tr
    if fast and tr.no>570*len(R):
        tr=shorten(tr,len(R),short)
    # Precision pass at full resolution, all cameras free.
    patch_registration(sol,im,tr,X,R,c,intr,5 if fast else 7,sensor)
    R,c,intr,X=B.bundle_adjust(tr,R,c,intr,ci,pp,X,iterations or (4 if fast else 9),.53,False,
                               tol=.0007 if fast else .00002,lam=3.e-6)
    k,ln,angle,e=B.stats(tr,R,c,intr,ci,pp,X,1.62)
    tr,X=tr.filter(k,angle<math.cos(math.radians(1.12)),2,X)
    call('fs_ba_mode',0)
    f=intr[0,0]*torch.stack([intr.new_ones(()),1+intr[0,1]])
    return R,c,f,X,tr

def warmup():
    # Synthetic parallax on independent random planes. Exercise library
    # dispatch (including cuSOLVER) before the IPC buffer is opened.
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(721)
        n=148
        tex=torch.randint(0,256,(3,3,160,1024),device='cuda',dtype=torch.uint8)
        data=torch.stack([torch.cat([tex[k,:,:,i*(1+k):512+i*(1+k)] for k in range(3)],1)
                          for i in range(n)])
        im=images(data,list(range(n)))
        try:
            sol=pipeline.run(im,**(FAST|dict(K=1024,KM=1024,nbr=10,min_inl=12,peak=.002)))
            refine(sol,im,True)
        except (RuntimeError,ValueError,IndexError,ZeroDivisionError) as err:
            print('Synthetic parallax warmup',err,flush=True)
        m=torch.eye(1740,device='cuda')
        torch.cholesky_solve(m[:,:1].contiguous(),torch.linalg.cholesky_ex(m)[0])
        z=m[:,:256].contiguous()
        m.addmm_(z,z.T,alpha=-1.)
        # Warm the tall and short matrix paths used by the Schur update.
        z=torch.zeros((1316,12288),device='cuda')
        torch.mm(z,z.T)
        torch.eye(3,device='cuda').cpu().numpy()
        Rotation.from_matrix(np.eye(3)).as_quat()
        # Leave a reusable workspace for 16 frames up to 2 megapixels.
        # No images or features survive warmup in the estimator.
        from flashsfm.frontend import sift_ctx
        sift_ctx(16, 1792, 1152, 8192)
        torch.cuda.synchronize()

@torch.no_grad()
def warm_short():
    """Dispatch large-system BA and sparse serialization on synthetic RGB."""
    import tempfile
    from pathlib import Path
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(821)
        n=291
        tex=torch.randint(0,256,(3,3,176,1824),device='cuda',dtype=torch.uint8)
        data=torch.stack([torch.cat([tex[k,:,:,i*(1+k):752+i*(1+k)] for k in range(3)],1)
                          for i in range(n)])
        names=[f'{j:016d}.jpg' for j in range(n)]
        im=images(data,names,1.,True)
        images(data,names,.75,True)
        try:
            sol=pipeline.run(im,**(FAST|dict(K=2048,KM=1920,nbr=11,min_inl=10,peak=.003,local_ratios=True,
                        hyps=1,ratio_rounds=1,ra_l1=2,ra_gm=3,it0=2,ba_rounds=2,interim=110,
                        vote_k=256,lud_rounds=0,focal_samples=(24,40),focal_steps=17,scaled_rounds=3)))
            with tempfile.TemporaryDirectory() as tmp:
                write(Path(tmp),names,752,528,sol.R,sol.c,sol.fxy[0],sol.X,sol.tracks,2)
        except (RuntimeError,ValueError,IndexError,ZeroDivisionError) as err:
            print('Synthetic BA warmup',err,flush=True)
        finally:
            call('fs_ba_mode',0)
            torch.cuda.synchronize()

def write(path,names,w,h,R,c,f,X,tr,fast):
    path.mkdir(exist_ok=True,parents=True)
    center=c.mean(0)
    scale=5./(c-center).norm(dim=1).max()
    C=((c-center)*scale).cpu().numpy()
    cloud=((X-center)*scale).contiguous().cpu().numpy()
    rot=Rotation.from_matrix(R.cpu().numpy().astype(np.float64))
    quat=rot.as_quat()
    T=rot.apply(-C)
    fx,fy=f.tolist()
    (path/'cameras.bin').write_bytes(struct.pack('<QiiQQdddd',1,1,1,w,h,fx,fy,w/2,h/2))
    pt=tr.tid()
    # Bound the size of the sparse observation handoff. All observations
    # participate in reconstruction, retain a spread for training color.
    maxlen=1 if fast==3 else 2 if fast==2 else 4 if fast else 12
    step=(torch.arange(tr.no,device='cuda')-tr.ptr[pt])
    length=tr.len[pt]
    if fast==3:
        # Vary the starting view across landmarks. A fixed first
        # observation would over-represent early cameras in long tracks.
        step=step+pt.long()*7919
    use=((step*maxlen)%length)<maxlen
    use|=torch.bincount(tr.img.long(),minlength=len(names))[tr.img.long()]<96
    order=torch.nonzero(use)[:,0]
    cam=tr.img[order].long()
    starts=torch.bincount(cam,minlength=len(names)).cumsum(0).tolist()
    ix=order[cam.int().argsort()]
    obs=torch.cat([tr.xy[ix],(pt[ix]+1).float()[:,None]],1).cpu().numpy()
    records=np.empty((len(obs),3),np.float64)
    records[:,:2]=obs[:,:2]
    records.view(np.int64)[:,2]=obs[:,2]
    with open(path/'images.bin','wb') as out:
        out.write(struct.pack('<Q',len(names)))
        lo=0
        for i,(name,hi) in enumerate(zip(names,starts)):
            x,y,z,wq=quat[i]
            out.write(struct.pack('<i7di',i+1,wq,x,y,z,*T[i],1))
            out.write(name.encode()+b'\0')
            out.write(struct.pack('<Q',hi-lo))
            if hi>lo: out.write(memoryview(records[lo:hi]).cast('B'))
            lo=hi
    cloud.tofile(path/'xyz.f32')
    return len(cloud),len(obs),round(fx,3),round(fy,3),min(np.diff([0,*starts]))

@torch.no_grad()
def estimate(ctx):
    fast=ctx.limit_s<=2
    n,_,h,w=ctx.rgb.shape
    refine_args={}
    wide=False
    if fast:
        from short import settings
        scale,overrides,refine_args=settings(n,w,h,ctx.limit_s)
        if ctx.limit_s<.5:
            # Retain two adjustment stages even at low latency. Choose a
            # less expensive graph when upload leaves little room for SfM.
            left=ctx.remaining()
            wide=left>.185
            if wide:
                scale,overrides,refine_args=settings(n,w,h,1.)
                overrides.update(sync=False,ratio_rounds=1)
                refine_args['iterations']=0
            else:
                overrides.update(ratio_per=40,scaled_rounds=3,cg_rounds=3,
                                 focal_samples=(24,40),focal_steps=17)
                if left>=.144:
                    # A larger patch image for more match support, but
                    # still a sparse graph to bound the solve time.
                    scale=min(1.,min(1024,944*(228/n)**.39)/max(w,h))
                    overrides.update(K=2176,KM=2048,KW=2176,nbr=10,extra=2,
                                     peak=.003,match_ratio=.826,gp_q=35,
                                     focal_steps=16,interim=91,ratio_per=34)
                else:
                    scale=min(1.,min(1024,752*(228/n)**.39)/max(w,h))
                    # One translation update, two free coarse steps and
                    # one re-triangulated step with wider track support.
                    overrides.update(K=2048,KM=1920,KW=2048,nbr=10,extra=2,
                                     peak=.003,match_ratio=.826,gp_q=35,
                                     initial_steps=1,ba_rounds=1,
                                     focal_steps=16,interim=128,ratio_per=34)
        params=FAST|overrides|dict(local_ratios=True)
    else:
        # A moderately dense match graph plus the two-anchor patch pass
        # leaves more of the long clock for radiance and shape fitting.
        scale=max(1.,round(1500/max(w,h)*4)/4)
        coverage=min(1.53,max(1.,(212./n)**.91))
        km=128*round(29*coverage)
        params=FAST|dict(K=km+768,KM=km,KW=km+768,nbr=round(18*coverage**.72),
                         extra=round(4.35*coverage),vote_k=512)
        fast=True
    im=images(ctx.rgb,ctx.names,scale,True)
    sol=pipeline.run(im,**params)
    if ctx.limit_s<.5:
        if sol.log['nreg']==n:
            R,c,f,X,tr=sol.R,sol.c,sol.fxy[0],sol.X,sol.tracks
        else:
            # Try 2D to 3D resection on this graph before paying for a
            # second detector pass. Require support on every camera.
            R,c,f,X,tr=refine(sol,im,2,iterations=0)
            if not wide and int(torch.bincount(tr.img.long(),minlength=n).min())<6:
                scale,overrides,refine_args=settings(n,w,h,1.)
                im=images(ctx.rgb,ctx.names,scale,True)
                sol=pipeline.run(im,**(FAST|overrides))
                R,c,f,X,tr=refine(sol,im,True,**refine_args)
    else:
        if ctx.limit_s==1. and scale<.95 and ctx.remaining()>.666:
            refine_args['sensor']=images(ctx.rgb,ctx.names)
        R,c,f,X,tr=refine(sol,im,fast,**refine_args)
    if scale!=1:
        scale=f.new_tensor([im.W/w,im.H/h])
        f=f/scale
        tr.xy=tr.xy/scale
    path=ctx.scratch/'ready/sparse/0'
    # Bound the sparse handoff on tight clocks. Keep the observations
    # of weak images regardless, and color only points that remain
    # supported by at least one training observation after splitting.
    sparse=fast
    if ctx.limit_s<.5:sparse=3 if ctx.remaining()<.066 else 2
    write(path,ctx.names,w,h,R,c,f,X,tr,sparse)

    return path
