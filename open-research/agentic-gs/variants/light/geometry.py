"""Coordinates, canonical eigenvectors and aspect-dependent rotation precision."""
import math
import torch
import torch.nn.functional as F

def expand3(v):
    x=(v | (v<<32)) & 0x1f00000000ffff
    x=(x | (x<<16)) & 0x1f0000ff0000ff
    x=(x | (x<<8)) & 0x100f00f00f00f00f
    x=(x | (x<<4)) & 0x10c30c30c30c30c3
    return (x | (x<<2)) & 0x1249249249249249

def recover3(x):
    x=x & 0x1249249249249249
    x=(x ^ (x>>2)) & 0x10c30c30c30c30c3
    x=(x ^ (x>>4)) & 0x100f00f00f00f00f
    x=(x ^ (x>>8)) & 0x1f0000ff0000ff
    x=(x ^ (x>>16)) & 0x1f00000000ffff
    return (x ^ (x>>32)) & 0x1fffff

def quantize_xyz(x,center,unit,step):
    pos=((x-center)/unit).asinh()
    ijk=(pos/step).round().clamp(-262144,262143).long()+262144
    q=expand3(ijk)
    morton=q[:,0]|(q[:,1]<<1)|(q[:,2]<<2)
    return morton

def codes_xyz(morton):
    # The leading one of 1 + the Morton difference is implicit.
    d=torch.diff(morton,prepend=morton.new_zeros(1))+1
    e=d.double().log2().long()
    # Exact for powers of two and their neighbors, even past 2^53.
    e=e-((1<<e)>d).long()
    e=e+((2<<e)<=d).long()
    return e,d-(1<<e)

def dequantize_xyz(morton,center,unit,step):
    ijk=torch.stack([recover3(morton>>i) for i in range(3)],dim=1)
    return ((ijk-262144).float()*step).sinh()*unit+center

def rotation(q):
    # Three unit vectors, in descending order of the eigenvalues after
    # the caller applies the matching axis permutation.
    r,x,y,z=F.normalize(q,dim=1).unbind(1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y+r*z),2*(x*z-r*y),
                          2*(x*y-r*z),1-2*(x*x+z*z),2*(y*z+r*x),
                          2*(x*z+r*y),2*(y*z-r*x),1-2*(x*x+y*y)],dim=1).view(-1,3,3)

def quaternion(axes):
    a,d,g,b,e,h,c,f,i=axes.flatten(1).unbind(1)
    diag=torch.stack([1+a+e+i,1+a-e-i,1-a+e-i,1-a-e+i],dim=1)
    ix=diag.argmax(1,keepdim=True)
    rows=torch.stack([diag[:,0],h-f,c-g,d-b,
                      h-f,diag[:,1],b+d,c+g,
                      c-g,b+d,diag[:,2],f+h,
                      d-b,c+g,f+h,diag[:,3]],dim=1).view(-1,4,4)
    return F.normalize(rows.gather(1,ix[:,:,None].expand(-1,1,4)).squeeze(1),dim=1)

# For each aspect ratio, reserve extra direction bits for thin ellipsoids.
# The dominant direction can be either the plane normal or the major axis.
def widths(a,b,extra=0,base=None):
    overall=a+b
    small=torch.minimum(a,b)
    u=torch.where(overall>0,(8+extra+(overall+1)//3).clamp(5,19),0)
    w=torch.where(small>0,(2+(extra+1)//2+(small+2)//2).clamp(1,9),0)
    if base is not None:
        # Keep these integer operations in lockstep with quantwidth.h
        # in the training and arithmetic kernels.
        step=(extra>>5)&63
        size=(extra>>11)&31
        bias=(extra&31)-16
        roll=((extra>>16)&31)-16
        offset=((extra>>21)&31)-16
        x,y=a*step,b*step
        head=(128*size-(base-32)*step).clamp_min(0)
        aspect=2*torch.minimum(x,head)+torch.minimum(y,(head-x).clamp_min(32))
        i=(1056+128*bias+16*offset+aspect+64)>>7
        r=torch.where(a>=b,((y*23+16)>>5).clamp_max(480),x)
        j=(461+64*(bias+1)+16*roll+r+64)>>7
        u=torch.where((overall>0)&(extra>=32),i.clamp(5,19),u)
        w=torch.where((small>0)&(extra>=32),j.clamp(1,9),w)
    return u,w

def _grids(u):
    lut=torch.tensor([max(1,math.isqrt((1<<b)//3)) for b in range(20)],device=u.device)
    return lut[u]

def decode_axis(idx,grids):
    b=idx%grids
    idx=idx//grids
    a=idx%grids
    face=idx//grids
    r=2./grids.float()
    x=(a.float()+.5)*r-1
    y=(b.float()+.5)*r-1
    direction=F.normalize(torch.stack([torch.ones_like(x),x,y],dim=1),dim=1)
    tangent=F.normalize(torch.stack([-x,torch.ones_like(x),torch.zeros_like(x)],dim=1),dim=1)
    ix=(torch.arange(3,device=x.device)[None,:]-face[:,None])%3
    u=direction.gather(1,ix)
    v=tangent.gather(1,ix)
    return u,v,torch.linalg.cross(u,v,dim=1)

def encode_angles(axes,a,b,extra=0):
    prolate=(a>=b)[:,None]
    u=torch.where(prolate,axes[:,0],axes[:,2])
    v=torch.where(prolate,axes[:,2],axes[:,0])
    n,r=widths(a,b,extra)
    grids=_grids(n)
    face=u.abs().argmax(1)
    ux=u.gather(1,face[:,None]).squeeze(1)
    uy=u.gather(1,((face+1)%3)[:,None]).squeeze(1)
    uz=u.gather(1,((face+2)%3)[:,None]).squeeze(1)
    def coord(t):
        return torch.minimum(grids-1,((t/ux+1)*(grids*.5)).long().clamp_min(0))
    i=((face*grids+coord(uy))*grids+coord(uz))*(n>0)
    u0,v0,w0=decode_axis(i,grids)
    alpha=torch.atan2((v*w0).sum(1),(v*v0).sum(1))
    j=(alpha*((1<<r).float()/math.pi)).round().long()% (1<<r)
    return i+(j<<n),n+r

def decode_angles(data,a,b,extra=0,base=None):
    precision=data>>28
    data=data&((1<<28)-1)
    extra=extra+32*(extra<=-16)-2*precision
    n,r=widths(a,b,extra,base)
    u,v,w=decode_axis(data&((1<<n)-1),_grids(n))
    alpha=(data>>n).float()[:,None]*(math.pi/(1<<r).float()[:,None])
    other=v*alpha.cos()+w*alpha.sin()
    major=torch.where((a>=b)[:,None],u,other)
    minor=torch.where((a>=b)[:,None],other,u)
    mid=torch.linalg.cross(minor,major,dim=1)
    return quaternion(torch.stack([major,mid,minor],dim=1))

def reference_scale(xyz,center,unit):
    return .5*((xyz-center).square().sum(1)+unit.square()).log()

def encode_shapes(xyz,center,unit,logs,rot,logstep,extra=0,cap=256):
    l,ids=logs.sort(dim=1,descending=True)
    axes=rotation(rot).gather(1,ids[:,:,None].expand(-1,3,3))
    q=((reference_scale(xyz,center,unit)[:,None]-l)/logstep).round().long().clamp(-32,223)
    base=q[:,0]+32
    a,b=q[:,1]-q[:,0],q[:,2]-q[:,1]
    a=a.clamp_max(cap)
    b=torch.where(a==cap,0,b.clamp_max(cap))
    data,bits=encode_angles(axes,a,b,extra)
    return torch.stack([base,a,b]),data,bits

def decode_shapes(xyz,center,unit,q,data,logstep,extra=0,cap=256):
    base,a,b=q.long().unbind(0)
    rot=decode_angles(data,a,b,extra,base)
    # The last aspect symbol collapses ratios below the thickness floor.
    a=a+(a==cap).long()*(cap*2//3)
    b=b+(b==cap).long()*(cap*2//3)
    l=reference_scale(xyz,center,unit)[:,None]-torch.stack([base-32,base-32+a,base-32+a+b],dim=1)*logstep
    return l,rot
