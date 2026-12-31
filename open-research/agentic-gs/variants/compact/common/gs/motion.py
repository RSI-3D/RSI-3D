"""Camera-motion parameters, regularized through training-only prediction."""
import os
import torch,struct,zlib
import numpy as np
import torch.nn.functional as F

# Fractions of true motion remaining after prediction are assumed to have
# no consistent relation to camera pose. Regularize separately by mode.
blend=.69
strength=1.034
local_strength=.88
sample_limit=128
def estimate(c):
    ctx=c.ctx
    motion=c.fit.registration
    n=len(motion)
    # Pack the ray origins and axes in one batch instead of launching
    # individual device kernels for every training view.
    poses=torch.stack([v.matrix for v in ctx.views])
    eyes=torch.stack([v.center for v in ctx.views])
    x=torch.cat([eyes*(1.1/c.radius),poses[:,:3,2]*.271,poses[:,:3,0]*.165],1)
    d=(x[:,None]-x[None,:]).square().sum(-1)
    d.fill_diagonal_(1.e8)
    vals,indices=d.topk(min(n-1,12),largest=False)
    g=vals.pow(.70)
    q=x[indices]
    h=g[:,:,None]+g[:,None,:]-(q[:,:,None,:]-q[:,None,:,:]).square().sum(-1).pow(.70)
    h.diagonal(dim1=-2,dim2=-1).add_(1.e-7+g[:,:1]*.269)
    k=torch.linalg.solve_ex(h,torch.ones_like(g[...,None]))[0].squeeze(-1)
    weights=k/k.sum(1,keepdim=True).clamp_min(1.e-10)
    def correct(p):
        m=p.mean(0)
        delta=p-m
        pred=(weights[...,None]*delta[indices]).sum(1)
        g=pred.T@pred
        b=pred.T@delta
        reg=g.diagonal().mean()*.64+.00001
        g.diagonal().add_(reg)
        b.diagonal().add_(.66*reg)
        coef=torch.linalg.solve_ex(g,b)[0]
        adjusted=delta@coef
        predicted=(pred*delta).mean()
        variance=pred.square().mean()
        relative=((predicted+.0002)/(variance+.0002)).clamp(.1,1.75)
        return m+.78*(blend*adjusted+(1-blend)*delta)+.22*relative*delta
    main=correct(motion[:,:32])
    main[:,20:31]*=1.068
    main[:,31]=0
    local=correct(motion[:,32:])
    return torch.cat([main*strength,local*local_strength],1).nan_to_num().clamp_(-3.5,3.5)

header=struct.Struct('<BI')
def packet(c,level):
    # Transmit the primary global modes preferentially. At larger
    # rates add the residual grid in decreasing order of spatial scale.
    key=min(sample_limit,128 if level>=3900000 else 56 if level>=1300000 else 32)
    if not hasattr(c,'warp_bytes'):c.warp_bytes={}
    if key not in c.warp_bytes:
        gain=getattr(c,'predict_motion',0.)
        if gain and len(c.fit.registration)>12:
            # Rank the transferability of modes using training observations
            # from neighboring cameras, leaving each observation out in turn.
            x=estimate(c)*(.95*gain)
        else:
            x=c.fit.registration*.95
        if key==56:
            small=F.avg_pool2d(x[:,32:].reshape(-1,6,8,2).permute(0,3,1,2),2)
            x=torch.cat([x[:,:32],small.flatten(1)],1)
        x=x[:,:key]
        v=(torch.asinh(x*8.)*30.).round().clamp(-127,127).to(torch.int8)
        values=v.T.contiguous().cpu().numpy()
        if key==56 and os.environ.get('PRODUCT_MODE')=='progressive':
            # Preserve finer steps for the camera-wide modes than for
            # the local grid, whose displacement is averaged across
            # neighboring cells. Decode both in the original units.
            for block,step in ((values[:32],4),(values[32:],13)):
                block[:]=np.clip(np.rint(block.astype(np.float32)/step)*step,-127,127)
        # 31 fitted optical modes, followed by 0, 24 or 96 local
        # coefficients. Drop the fourth SIMD lane in the last global
        # group from the serialized form, including at the lower rates.
        coded=np.concatenate([values[:31],values[32:]],axis=0)
        blob=zlib.compress(coded.tobytes(),5)
        c.warp_bytes[key]=header.pack(len(coded),len(blob))+blob
    return c.warp_bytes[key]

def unpack(data,n,device):
    k,length=header.unpack_from(data)
    size=length+header.size
    if not 0<k<=128 or size>len(data):
        raise ValueError("Invalid motion packet")
    stream=zlib.decompressobj()
    u=stream.decompress(data[header.size:size],k*n+1)
    if not stream.eof or len(u)!=k*n:
        raise ValueError("Invalid motion record")
    t=torch.from_numpy(np.frombuffer(u,np.int8).copy().reshape(k,n)).to(device).T
    if k in (31,55,127):
        # Reconstitute the layout of the float4 vector register groups.
        t=torch.cat([t[:,:31],t.new_zeros(n,1),t[:,31:]],dim=1)
        k+=1
    t=torch.sinh(t.float()/30.)/8.
    out=torch.zeros(n+1,128,device=device)
    out[:n,:k]=t
    if k==56:
        y=F.interpolate(t[:,32:].reshape(n,2,3,4),(6,8),mode='bilinear',align_corners=False)
        out[:n,32:]=y.permute(0,2,3,1).reshape(n,96)
    return out,size
