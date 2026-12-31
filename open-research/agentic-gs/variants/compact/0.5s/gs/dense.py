"""Plane-coded ellipsoids with scalar or dictionary directional color."""
import struct
from types import SimpleNamespace as NS
import numpy as np
import torch

# Magic, count, number of cameras and display flag, camera center, radius, vignetting.
HEADER=struct.Struct('<4sIH5f')
FILL=.896
VQ=b'DGV2'
SCALAR=b'DGS1'
COMPACT=b'DGS2'


def unpack(payload,meta):
    import rsi_renderer
    import direct
    tag,n,views,x,y,z,r,lens=HEADER.unpack_from(payload)
    nv=views&32767
    has_display=views>>15
    compact=tag==COMPACT
    width=26 if compact else 29 if tag==SCALAR else 17
    if tag not in (VQ,SCALAR,COMPACT) or not 1<=nv<=1024 or min(n,r)<=0:
        raise ValueError('Invalid dense model')
    offset=HEADER.size
    calibration=np.frombuffer(payload,np.int8,nv*16,offset).reshape(nv,16)
    offset+=nv*16
    if tag==VQ:
        k=payload[offset]
        offset+=1
        book=np.frombuffer(payload,np.uint8,k*21,offset).reshape(k,21)
        atoms=torch.sinh((torch.from_numpy(book.copy()).cuda().float()-128.)/40.)/32.
        atoms=torch.cat([atoms.new_zeros((1,21)),atoms],dim=0)
        offset+=k*21
    rows=np.frombuffer(payload,np.uint8,n*width,offset).reshape(width,n)
    offset+=width*n
    if tag==VQ and rows[16].max()>k:raise ValueError('Invalid directional index')
    a=torch.from_numpy(rows.copy()).cuda().int()
    u=a.float()
    center=u.new_tensor([x,y,z])
    xyz=torch.sinh(((u[:6:2]+u[1:6:2]*256.)-32768.)/7168.).T.contiguous()*(r*.72)+center
    logs=(u[6:9].T.contiguous()*.05-12.)
    scale=logs.exp()*r
    k=(a[11]>>6).long()
    sub=torch.stack(((u[9]-128.)/127.,((a[10]&127)-64.)/63.,
                     (((a[11]&63)*2+(a[10]>>7))-64.)/63.),1)*(.5**.5)
    top=(1.-sub.square().sum(1,keepdim=True)).clamp_min_(0).sqrt()
    q=torch.cat([top,sub],1).gather(1,(torch.arange(4,device=a.device)-k[:,None])&3)
    Y=(u[13]-128.)*.00625
    U,V=(u[14:16]-128.)*.00375
    dc=torch.stack([Y+U-V,Y+V,Y-U-V],1)*(1./.2820947918)
    if tag==VQ:
        sh=atoms[a[16].long()]
    else:
        co=[]
        pos=0
        for i in range(21):
            if compact:
                nbits=5 if i<3 else 4 if i<8 else 3 if i<15 else 4
                gain=5.7 if i<3 else 3.25 if i<8 else 1.70 if i<15 else 3.35
            else:
                nbits=5 if i<8 else 4 if i<15 else 6
                gain=5.7 if i<8 else 3. if i<15 else 11.5
            angular_scale=46. if i>=15 else 32. if compact and i>=8 else 24.
            j,shift=divmod(pos,8)
            term=a[16+j]>>shift
            if nbits+shift>8:term=term|(a[17+j]<<(8-shift))
            v=(term&((1<<nbits)-1))-(1<<(nbits-1))
            co.append(torch.sinh(v.float()/gain)/angular_scale)
            pos+=nbits
        sh=torch.stack(co,1)
    cr,cb=sh[:,15:18],sh[:,18:]
    rgb=sh[:,:15,None].expand(-1,-1,3).clone()
    rgb[:,:3]-=(.30*cr+.15*cb)[:,:,None]
    rgb[:,:3,0]+=cr
    rgb[:,:3,2]+=cb
    model=NS(get_xyz=xyz,get_rotation=q,_rotation=q*(1.+lens),get_scaling=scale,
             get_opacity=u[12]/255.,get_features_dc=dc,get_features_rest=rgb)
    obj=rsi_renderer.Renderer(model,torch.cuda.current_stream().cuda_stream)
    obj.tune.leak=FILL
    obj.tune.variance=.246
    obj.tune.boost=.047
    obj.tune.chroma=.215
    obj.tune.soft=.079
    bits=NS(cx=x,cy=y,cz=z,unit=r*.72)
    direct.calibrate(obj,calibration,bits,8+4*has_display,payload,offset,meta)
    return obj


def prepare(payload,meta):
    import direct
    obj=unpack(payload,meta)
    bg=torch.zeros(3,device='cuda')
    direct.initialize_draw(obj,bg)
    def draw(camera):
        return obj(camera,bg,.5)
    draw.renderer=obj
    return draw
