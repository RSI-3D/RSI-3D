"""Recover low-support views by 2D to 3D matching against the mapped views.
Adapted from the anchor-PnP strategy in the supplied reconstruct.py.
"""
import numpy as np
import pycolmap as pc
import torch
from flashsfm import frontend as F, backend as B

def camera_model(w,h,f):
    cam=pc.Camera.create_from_model_name(1,'PINHOLE',float(f[0]),w,h)
    cam.focal_length_y=float(f[1])
    return cam

def adjust(sol,im,R,c,intr,X,tr,fast):
    n=len(R)
    pts=tr.tid()
    num=torch.bincount(tr.img.long(),minlength=n)
    long=torch.bincount(tr.img[tr.len[pts]>=3].long(),minlength=n)
    low=(long<torch.maximum(long.median()*.065,long.new_tensor(28))) | (num<48)
    if fast==2:
        low=(long<18)|(num<24)
    need=low.nonzero()[:,0]
    if not len(need):return tr
    # Test the least connected views first. Independently triangulated points
    # provide hypotheses even for cameras with no initial three-view tracks.
    need=need[(long[need]+.075*num[need]).argsort()[:12]]
    w,h=im.W,im.H
    K=sol.kp.shape[1]
    f=intr[0].cpu().numpy().astype(float)
    f[1]=f[0]*(1+f[1])
    camera=camera_model(w,h,f)
    opts=pc.AbsolutePoseEstimationOptions()
    threshold=max(3.,w*.0021)
    opts.ransac.max_error=threshold
    opts.ransac.max_num_trials=2600 if fast else 8400
    opts.ransac.min_num_trials=64
    if fast==2:
        opts.ransac.max_num_trials=1050
        opts.ransac.min_num_trials=32
    opts.ransac.random_seed=0
    # Associations between descriptors and the points in the bundle
    tmap=tr.img.new_full((n*K,),-1)
    tmap[tr.node]=pts.int()
    limit=min(n-1,36 if fast else 60)
    votes=sol.vote[need].float()
    votes.scatter_(1,need[:,None],-1.)
    top=votes.topk(limit,dim=1)[1]
    pairs=torch.stack([need[:,None].expand_as(top),top],dim=2).reshape(-1,2).int()
    match,nm=F.match(sol.descriptors,sol.count,pairs,K,ratio=.84)
    # Tight ratio matches guide robust estimation. Score the support of
    # each neighboring photo by its number of distinctive matches.
    tight,nn=F.match(sol.descriptors,sol.count,pairs,K,ratio=.72)
    a,b=match.unbind(2)
    p=tmap[pairs[:,1,None]*K+b]
    ok=(torch.arange(p.size(1),device='cuda')<nm[:,None]) & (p>=0)
    j,k=ok.nonzero(as_tuple=True)
    quality=nn.float().clamp_max_(64)
    good=match.new_zeros((len(pairs),K))
    r,t=(torch.arange(tight.shape[1],device='cuda')<nn[:,None]).nonzero(as_tuple=True)
    good[r,tight[r,t,0].long()]=1
    score=quality[j].int()+good[j,a[j,k].long()]*96
    assoc=torch.stack([pairs[j,0],a[j,k],p[j,k],score],dim=1)
    oldmask=torch.isin(tr.img,need.int())
    u,v=tr.img[oldmask],pts[oldmask]
    occ=torch.zeros(len(X),dtype=torch.int32,device='cuda')
    occ.index_add_(0,v,torch.ones_like(u))
    independent=(tr.len-occ)>=2
    assoc=assoc[independent[assoc[:,2].long()]]
    # Host resection only receives the short list of possible correspondences.
    pid=assoc[:,2].long()
    D=X[pid]
    xy=sol.kp[assoc[:,0].long(),assoc[:,1].long(),:2]
    data=torch.cat([assoc[:,:3].float(),D,xy,assoc[:,3:].float()],1).cpu().numpy()
    prev=torch.cat([R,c[:,None]],dim=1)[need].cpu().numpy()
    old=torch.stack([u,v.int()],dim=1).cpu().numpy()
    additions=[]
    for ix,i in enumerate(need.tolist()):
        rows=data[data[:,0]==i]
        if len(rows)<6:continue
        rows=rows[np.argsort(-rows[:,8],kind='stable')]
        _,unique,counts=np.unique(rows[:,1:3],axis=0,return_index=True,return_counts=True)
        rows=rows[unique[np.argsort(-rows[unique,8]-65*counts,kind='stable')]]
        rows=rows[np.sort(np.unique(rows[:,1],return_index=True)[1])]
        rows=rows[np.sort(np.unique(rows[:,2],return_index=True)[1])]
        if len(rows)<6:continue
        xy=rows[:,6:8].astype(float)
        xyz=rows[:,3:6].astype(float)
        def error(rot,center):
            pt=(xyz-center)@rot.T
            return np.linalg.norm(pt[:,:2]*f/np.maximum(pt[:,2:],1.e-6)+[.5*w,.5*h]-xy,axis=1)
        err=error(prev[ix,:3],prev[ix,3])
        before=int((err<threshold).sum())
        best=before
        for count in (min(94,len(xy)),min(300,len(xy)),len(xy)):
            if best>=16 or (best>before and best>=10):break
            res=pc.estimate_and_refine_absolute_pose(xy[:count],xyz[:count],camera,opts)
            if res is not None:
                pose=res['cam_from_world']
                Q=pose.rotation.matrix()
                center=-Q.T@pose.translation
                cost=error(Q,center)
                hits=(cost<threshold).sum()
                if hits>=max(7,1.15*before,before+3,best+1) and np.linalg.norm(center)<80:
                    R[i].copy_(torch.as_tensor(Q,dtype=R.dtype))
                    c[i].copy_(torch.as_tensor(center,dtype=c.dtype))
                    err=cost
                    best=hits
            if count==len(xy):break
        add=rows[(err<.8*threshold)&~np.isin(rows[:,2],old[old[:,0]==i,1])]
        if len(add):
            additions.append(add[:,:3].astype(np.int64))
    if not additions:return tr
    img,k,p=torch.as_tensor(np.concatenate(additions),device='cuda').T
    # Sparse blocks of the Schur complement are accumulated in the
    # lower triangle. Visit each landmark in ascending camera order.
    idx=(torch.cat([pts,p])*n+torch.cat([tr.img,img.int()])).argsort()
    nodes=torch.cat([tr.node,img*K+k])[idx]
    coords=torch.cat([tr.xy,sol.kp[img,k,:2]])[idx]
    cams=torch.cat([tr.img,img.int()])[idx]
    lengths=tr.len+torch.bincount(p,minlength=tr.nt).int()
    return B.Tracks(cams,coords,lengths,nodes)
