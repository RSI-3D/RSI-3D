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
    gray=torch.empty(n,h,w,dtype=torch.uint8,device='cuda')
    call('luminance',rgb,gray,n,w*h)
    if scale>1. and native_resize:
        nw,nh=round(w*scale),round(h*scale)
        out=torch.empty(n,nh,nw,dtype=torch.uint8,device='cuda')
        call('fs_resample',gray,n,w,h,out,nw,nh)
        w,h,gray=nw,nh,out
    elif scale>1.:
        gray=torch.cat([torch.nn.functional.interpolate(chunk[:,None].float(),size=(round(h*scale),round(w*scale)),mode='bilinear',
                                             align_corners=False)[:,0].round().byte() for chunk in gray.split(16)])
        h,w=gray.shape[1:]
    return NS(names=names,H=h,W=w,gray=lambda a,b:gray[a:b],size=np.array([[w,h]]*n,np.int32))

def patch_registration(sol,im,tr,X,R,c,intr,steps=6):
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
    pose=torch.cat([R,c[:,None]],dim=1).contiguous()
    move=torch.zeros_like(tr.xy)
    confidence=torch.zeros_like(cost)
    call('fs_patch',tr.no,anchors,p.int(),tr.img,tr.xy,sigma,X,pose,im.gray(0,len(R)),im.W,im.H,steps,move,confidence)
    tr.xy=tr.xy+move*confidence.sqrt()[:,None]
    # Reduce the effect of large-scale extrema and give the best aligned
    # patches more weight, including their stationary anchor.
    trust=confidence.new_zeros(tr.nt).scatter_reduce_(0,p,confidence,'amax')
    confidence[anchors.long()]=trust
    tr.confidence=(1.+2.75*confidence)*(sigma/3.4).clamp_min_(1.).pow_(-.7)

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

def refine(sol,im,fast):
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
        pair,Y=pair.filter(k,angle<math.cos(math.radians(1.75)),2,Y)
        X=torch.cat([X,Y])
        tr=B.Tracks(torch.cat([tr.img,pair.img]),torch.cat([tr.xy,pair.xy]),
                    torch.cat([tr.len,pair.len]),torch.cat([tr.node,pair.node]))
    tr=resection.adjust(sol,im,R,c,intr,X,tr,fast)
    if fast and tr.no>570*len(R):
        tr=shorten(tr,len(R),10)
    # Precision pass at full resolution, all cameras free.
    patch_registration(sol,im,tr,X,R,c,intr,5 if fast else 7)
    R,c,intr,X=B.bundle_adjust(tr,R,c,intr,ci,pp,X,4 if fast else 9,.42,False,
                               tol=.0007 if fast else .00002,lam=3.e-6)
    k,ln,angle,e=B.stats(tr,R,c,intr,ci,pp,X,1.62)
    tr,X=tr.filter(k,angle<math.cos(math.radians(1.35)),2,X)
    call('fs_ba_mode',0)
    f=intr[0,0]*torch.stack([intr.new_ones(()),1+intr[0,1]])
    return R,c,f,X,tr

def warmup():
    # Synthetic parallax on independent random planes. Exercise library
    # dispatch (including cuSOLVER) before the IPC buffer is opened.
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(721)
        n=56
        tex=torch.randint(0,256,(3,3,160,704),device='cuda',dtype=torch.uint8)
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
    maxlen=4 if fast else 12
    step=(torch.arange(tr.no,device='cuda')-tr.ptr[pt])
    length=tr.len[pt]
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
    fast=ctx.limit_s==1
    n,_,h,w=ctx.rgb.shape
    scale=max(1.,round((1500 if fast else 1580)/w*4)/4)
    im=images(ctx.rgb,ctx.names,scale,True)
    params=FINE
    if fast:
        coverage=min(1.53,max(1.,(212./n)**.91))
        km=128*round(29*coverage)
        params=FAST|dict(K=km+768,KM=km,KW=km+768,nbr=round(18*coverage**.72),
                         extra=round(4.35*coverage),vote_k=512)
    sol=pipeline.run(im,**params)
    mid=time.perf_counter()-ctx.start
    R,c,f,X,tr=refine(sol,im,fast)
    if scale!=1:
        scale=f.new_tensor([im.W/w,im.H/h])
        f=f/scale
        tr.xy=tr.xy/scale
    path=ctx.scratch/'ready/sparse/0'
    stats=write(path,ctx.names,w,h,R,c,f,X,tr,fast)
    print('SfM',n,sol.log['nreg'],stats,{k:round(v*1000,1) for k,v in sol.T.items()},
          'base',round(mid,4),'total',round(time.perf_counter()-ctx.start,4),flush=True)
    return path
