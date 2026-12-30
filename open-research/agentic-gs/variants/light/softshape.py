"""Move a fitted covariance part of the way to a representable one."""
import torch
from torch.nn import functional as F
import geometry
import footprint
from rd_codec import opacity

def match_axes(quat,ids,rounded,a,b):
    # Return a representation in the current optimizer coordinates.
    # Rotations on a repeated eigenspace have no effect. Keep the
    # original twist around the unique axis when two lengths coincide.
    original=geometry.rotation(quat)
    reverted=ids.argsort(1)
    target=geometry.rotation(rounded).gather(1,reverted[:,:,None].expand(-1,-1,3))
    align=(original*target).sum(2,keepdim=True)
    target=torch.where(align<0.,-target,target)
    # Fix a handedness change after permuting the columns. When there
    # are several choices of sign, keep the closest rotation.
    negative=(torch.linalg.cross(target[:,0],target[:,1],dim=1)*target[:,2]).sum(1)<0.
    flip=(torch.arange(3,device=ids.device)[None,:]==align.squeeze(2).abs().argmin(1,keepdim=True))
    target=torch.where((negative[:,None]&flip)[:,:,None],-target,target)
    equal=(a==0)|(b==0)
    primary=torch.where(a==0,ids[:,2],ids[:,0])[:,None,None].expand(-1,-1,3)
    before=original.gather(1,primary)
    after=target.gather(1,primary)
    # Both signs represent the same principal axis.
    after=torch.where((before*after).sum(2,keepdim=True)<0.,-after,after)
    turn=torch.linalg.cross(before,after,dim=2)
    cross=torch.linalg.cross(turn,original,dim=2)
    scale=1.+(before*after).sum(2,keepdim=True)
    minimal=original+cross+torch.linalg.cross(turn,cross,dim=2)/scale
    target=torch.where(equal[:,None,None],minimal,target)
    target=torch.where(((a==0)&(b==0))[:,None,None],original,target)
    q=geometry.quaternion(target)
    return torch.where((quat*q).sum(1,keepdim=True)<0.,-q,q)

def project(frame,m,fraction):
    opt=frame.opt
    p,s,q=m.params[:3]
    footprint.quantize(frame,m)
    logs,quats=geometry.decode_shapes(frame.xyz,frame.center,frame.unit,frame.scales,
                                    frame.rot,frame.logs,frame.bits,opt.cap)
    rate=opt.snap*fraction
    ids=s[:,:3].argsort(1,descending=True)
    if opt.snap_quat:
        qa=match_axes(q,ids,quats,*frame.scales[1:])
        x=F.normalize(q,dim=1)
        x=F.normalize(torch.lerp(x,qa,rate*opt.snap_quat),dim=1)
        q.copy_(x*q.norm(dim=1,keepdim=True))
    if opt.snap_scale:
        target=logs.gather(1,ids.argsort(1))
        diff=target-s[:,:3]
        s[:,:3].add_(diff.clamp(-.27,.27),alpha=rate*opt.snap_scale)
    if opt.snap_alpha:
        old=p[:,3].sigmoid()
        value=opacity(frame.a,frame.alpha).sigmoid()
        old.lerp_(value,rate*opt.snap_alpha)
        p[:,3].copy_(old.clamp_(.00005,.99995).logit())
