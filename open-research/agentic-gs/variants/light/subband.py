"""Multiscale transform of a compressed view-dependent color correction.

The separable 9/7 lifting transform keeps each coefficient local. One
dead zone allocates nonzeros across all scales, channels and cameras.
The scale weights include the preference for low spatial frequencies.
"""
import torch
import numpy as np
import struct,zlib

a,b,c,d,k=-1.586134342059924,-.052980118572961,.882911075530934,.443506852043971,1.149604398860242

def left(x):
    return x+torch.cat([x[...,:1],x[...,:-1]],dim=-1)

def right(x):
    return x+torch.cat([x[...,1:],x[...,-1:]],dim=-1)

def split(x):
    u,v=x[...,::2],x[...,1::2]
    v=v+a*right(u)
    u=u+b*left(v)
    v=v+c*right(u)
    u=u+d*left(v)
    return u*k,v/k

def join(u,v):
    u,v=u/k,v*k
    u=u-d*left(v)
    v=v-c*right(u)
    u=u-b*left(v)
    v=v-a*right(u)
    return torch.stack([u,v],dim=-1).flatten(-2,-1)

def transform(rgb,depth):
    r,g,b=rgb.unbind(1)
    z=torch.stack([.30*r+.55*g+.15*b,r-g,b-g],1)
    bands=[]
    for level in range(depth):
        lo,hi=split(z)
        l,y=split(lo.transpose(-1,-2))
        x,xy=split(hi.transpose(-1,-2))
        bands.append(torch.stack([x,y,xy],2).transpose(-1,-2))
        z=l.transpose(-1,-2)
    return [z[:,:,None]]+bands[::-1]

def inverse(pyr):
    t=pyr[0].squeeze(2)
    for f in pyr[1:]:
        x,y,xy=f.transpose(-1,-2).unbind(2)
        lo=join(t.transpose(-1,-2),y).transpose(-1,-2)
        hi=join(x,xy).transpose(-1,-2)
        t=join(lo,hi)
    l,r,b=t.unbind(1)
    g=l-.30*r-.15*b
    return torch.stack([g+r,g,g+b],dim=1)

def weights(t,layer,depth,chroma,falloff):
    color=t.new_tensor([1.,chroma,chroma])
    return color[None,:,None,None,None]*2.**((depth-layer)*falloff)

def scale_bands(pyr,chroma,falloff):
    # Mosaic the subbands with luma and chroma grouped separately.
    return torch.cat([(x*weights(x,j,len(pyr)-1,chroma,falloff)).transpose(0,1).reshape(-1)
                      for j,x in enumerate(pyr)])

def restore(x,shape,depth,chroma,falloff):
    n,h,w=shape
    bands=[]
    pos=0
    for j in range(depth+1):
        delta=depth-max(0,j-1)
        a,b=(h>>delta),(w>>delta)
        planes=3 if j else 1
        size=n*3*planes*a*b
        y=x[pos:pos+size].reshape(3,n,planes,a,b).transpose(0,1)
        bands.append(y/weights(y,j,depth,chroma,falloff))
        pos+=size
    assert pos==len(x)
    return inverse(bands)

def quantize(values,threshold):
    amp=(values.abs()/threshold).clamp_min(0)
    level=(amp.sqrt()*4.-3.).round().clamp(1.,127.)
    return torch.where(amp>=1,level*values.sign(),0.).to(torch.int8)

def expand(code,threshold):
    x=code.float()
    return x.sign()*(x.abs()+3.15).square()*(threshold/16.)

header=struct.Struct('<HHBfff')

def runpack(code):
    indices=torch.nonzero(code).flatten()
    values=code.index_select(0,indices).cpu().numpy().tobytes()
    x=indices.cpu().numpy().astype(np.uint32)
    if len(x)>1:x[1:]-=x[:-1]
    # Deflate a byte plane at a time to separate long runs of zeros
    # in the high bytes of the index differences.
    planes=x.view(np.uint8).reshape(-1,4).T.copy()
    return zlib.compress(values+planes.tobytes(),4)

def runread(packet,size,device):
    raw=zlib.decompress(packet)
    count=len(raw)//5
    gap=np.frombuffer(raw,np.uint8,count*4,offset=count).reshape(4,-1).T.copy()
    ids=torch.from_numpy(gap.view(np.uint32).ravel().cumsum().astype(np.int64)).to(device)
    vals=torch.from_numpy(np.frombuffer(raw,np.int8,count).copy()).to(device)
    out=torch.zeros(size,dtype=torch.int8,device=device)
    out.index_copy_(0,ids,vals)
    return out

def quantize_new(x,t,exponent,precision):
    u=x.abs()/t
    y=(1.+(u.pow(exponent)-1.)*(precision/exponent)).round().clamp_(1.,127.)
    return torch.where(u>=1.,y*x.sign(),0.).to(torch.int8)

def expand_new(code,t,exponent,precision,delta):
    x=code.float()
    u=(1.+(x.abs()-(1.-delta))*(exponent/precision)).clamp_min_(0.)
    return x.sign()*u.pow(1./exponent)*t

# Bit seven distinguishes the context-coded wavelet payload.
import arithwave
sparse=struct.Struct('<HHBffffff')

def compress(rgb,budget,depth=4,chroma=.42,falloff=.30,passes=3,exponent=.5,precision=2.,delta=.15):
    n,_,h,w=rgb.shape
    assert (h|w)%(1<<depth)==0
    values=scale_bands(transform(rgb,depth),chroma,falloff)
    limit=max(512,budget-sparse.size)
    count=min(int(limit*1.18),int(values.numel()*.90))
    # Spend the packet budget jointly across all bases and colors. The
    # actual arithmetic length calibrates the next threshold estimate.
    for _ in range(passes):
        tail=values.abs().topk(max(1,count),sorted=False).values
        threshold=max(.0003,float(tail.min()))
        code=quantize_new(values,threshold,exponent,precision)
        packet=arithwave.encode(code.cpu().numpy(),n,h,w,depth)
        if abs(len(packet)-limit)<.04*limit:break
        count=max(1,min(int(count*(limit/len(packet))**1.05),int(values.numel()*.92)))
    return sparse.pack(h,w,depth|128,chroma,falloff,threshold,exponent,precision,delta)+packet

def decompress(packet,n,device):
    h,w,depth,chroma,falloff,threshold=header.unpack_from(packet)
    if not depth&128:
        code=runread(memoryview(packet)[header.size:],3*n*h*w,device)
        values=expand(code,threshold)
    else:
        h,w,depth,chroma,falloff,threshold,exponent,precision,delta=sparse.unpack_from(packet)
        depth&=127
        t=arithwave.decode(memoryview(packet)[sparse.size:],n,h,w,depth)
        code=torch.from_numpy(t).to(device)
        values=expand_new(code,threshold,exponent,precision,delta)
    return restore(values,(n,h,w),depth,chroma,falloff)
