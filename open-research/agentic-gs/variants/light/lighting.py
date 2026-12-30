"""Compact per-ray radiometric correction in the fitted camera bases."""
from types import SimpleNamespace
import struct,math,weakref
import ctypes as ct
import torch
from torch.nn import functional as F
import numpy as np
import subband

class Options:
    width=160
    atlas=384
    depth=4
    chroma=.42
    falloff=.28
    passes=3
    exponent=.5
    precision=2.
    delta=.15
    limit=.21
    gain=.91
    motion=.09
    coherence=.57
    confidence=420.
    level=.088
    occlude=148.
    power=1.10
    direction=18.

def camera(v):
    _,h,w=v.image.shape
    return SimpleNamespace(image_height=h,image_width=w,FoVx=2*math.atan(v.tanx),FoVy=2*math.atan(v.tany),
                           world_view_transform=v.matrix,full_proj_transform=v.projection,camera_center=v.center)

def pose_data(views):
    # Fine bits of the same rotation used by the exposure model and
    # normalized focal lengths. The projection bases use no camera IDs.
    axes=torch.stack([v.matrix[:3,[0,2]].T.reshape(-1) for v in views])*127.
    residual=((axes-axes.round())*254).round().clamp_(-127,127).to(torch.int8)
    foc=axes.new_tensor([[.5/v.tanx,.5/v.tany] for v in views])
    focal=(foc*4096.).round().clamp_(1,32767).to(torch.int16)
    return torch.cat([residual,focal.view(torch.int8)],dim=1).cpu().numpy().tobytes()

def unpack_poses(packet,base,h,w):
    n=base.size(0)
    a=np.frombuffer(packet,np.int8,count=n*10).copy().reshape(n,10)
    z=torch.from_numpy(a).to(base.device)
    fine=z[:,:6].float()/(127.*254.)
    focal=z[:,6:].contiguous().view(torch.int16).float()/4096.
    poses=base.clone()
    ax=F.normalize(base[:,:3]+fine[:,:3],dim=1)
    forward=F.normalize(base[:,8:11]+fine[:,3:],dim=1)
    up=F.normalize(torch.linalg.cross(forward,ax),dim=1)
    poses[:,:3]=torch.linalg.cross(up,forward)
    poses[:,4:7]=up
    poses[:,8:11]=forward
    poses[:,3]=w*focal[:,0]
    poses[:,7]=h*focal[:,1]
    poses[:,11]=w*.5
    poses[:,15]=h*.5
    return poses.contiguous()

def measure(draw,views,opt):
    width=opt.width
    rows,cols=views[0].image.shape[-2:]
    unit=1<<opt.depth
    height=unit*max(1,round(rows/cols*width/unit))
    grid=views[0].image.new_empty((len(views),3,height,width),dtype=torch.float32)
    for i,v in enumerate(views):
        y=draw(camera(v))
        residual=v.image.float()-y
        residual.clamp_(-opt.limit,opt.limit)
        grid[i]=F.adaptive_avg_pool2d(residual,(height,width))
    return grid

def resample(x,width):
    if x.size(3)==width:return x
    h=max(16,16*round(x.size(2)/x.size(3)*width/16))
    return F.interpolate(x,(h,width),mode='area')

def config(field,opt):
    field.power=opt.power
    field.amount=opt.gain
    field.directional=opt.direction
    field.level=opt.level
    field.exposure=.90
    field.tscale=40.
    field.tbias=.5-40.*.598
    field.second=.5-40.*.794
    field.coherence=opt.coherence
    field.gate=opt.confidence
    field.mix=.42
    field.scale=9.
    field.occlude=opt.occlude
    field.slack=.028
    field.extrude=26.
    field.chroma=opt.confidence*.8
    field.local=.0
    field.transport=opt.motion
    # A nonsigned estimate in the near pose neighborhood of each tile,
    # with extra uncertainty for candidates outside the camera frustum.
    field.krig=.91
    field.ray_mix=.056
    field.turn_mix=.022
    field.light_power=.66
    field.light_noise=.061
    field.photo_power=2.29
    field.concentration=-.123

def texture(renderer,grid):
    from rsi_renderer import ptr
    fn=renderer.lib.createField
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_uint64)]
    renderer.lib.closeField.argtypes=[ct.c_uint64]
    renderer.lib.closeField.restype=None
    value=ct.c_uint64()
    err=fn(ptr(grid),grid.size(3)*16,grid.size(1)*grid.size(0),ct.byref(value))
    if err:raise RuntimeError(f'Lighting texture allocation failed ({err})')
    weakref.finalize(renderer,renderer.lib.closeField,value)
    return value.value

def initialize(renderer,poses,h,w,opt):
    from rsi_renderer import ptr
    n=len(renderer.bases)
    assert n<=1024 and w%16==0 and h%2==0
    renderer.bases=unpack_poses(poses,renderer.bases,h,w)
    field=renderer.field
    field.bases=ptr(renderer.bases)
    field.rows=h
    field.cols=w
    config(field,opt)
    renderer.atlas=renderer.alloc((n+15)//16,h,16,w,4,dtype=torch.int8)
    renderer.depth=renderer.alloc((n+15)//16,h//2,16,w//2,4,dtype=torch.int8)
    renderer.atlas.zero_()
    renderer.depth.zero_()
    field.texture=texture(renderer,renderer.atlas)
    field.geometry=texture(renderer,renderer.depth)
    renderer.confidence()

def upload(renderer,grid):
    # Only reconstructed coefficients populate RGB. The fourth channel
    # was filled with the decoded Gaussian model's own luminance key.
    h,w=renderer.field.rows,renderer.field.cols
    for i in range(0,len(grid),16):
        block=F.interpolate(grid[i:i+16],(h,w),mode='bilinear',align_corners=False)
        block=(block*512.).round().clamp_(-127,127).to(torch.int8)
        renderer.atlas[i//16,:,:len(block),:,:3]=block.permute(2,0,3,1)

HEADER=struct.Struct('<HH8f')

def encode(grid,poses,opt,goal):
    x=resample(grid,opt.width)
    w=opt.atlas
    h=2*round(getattr(opt,'aspect',x.size(2)/x.size(3))*w/2)
    header=HEADER.pack(h,w,opt.gain,opt.motion,opt.coherence,opt.confidence,opt.level,opt.occlude,opt.power,opt.direction)
    budget=goal-len(poses)-len(header)
    return header+poses+subband.compress(x,budget,opt.depth,opt.chroma,opt.falloff,opt.passes,opt.exponent,opt.precision,opt.delta)

def decode(data,n,device):
    opt=Options()
    h,w,opt.gain,opt.motion,opt.coherence,opt.confidence,opt.level,opt.occlude,opt.power,opt.direction=HEADER.unpack_from(data)
    poses=data[HEADER.size:HEADER.size+10*n]
    grid=subband.decompress(data[HEADER.size+10*n:],n,device)
    return grid,poses,h,w,opt

def attach(renderer,data):
    grid,poses,h,w,opt=decode(data,len(renderer.bases),renderer.device)
    initialize(renderer,poses,h,w,opt)
    upload(renderer,grid)


def assess(draw,views,steps=44):
    """Probe the predictive value of neighboring camera coefficients.

    Each training query is omitted from the correction interpolation,
    including the camera exposure interpolant on both renders. The
    underlying Gaussian model is unchanged. Aggregate relative changes
    so no single high-energy camera dominates.
    """
    renderer=draw.renderer
    field=renderer.field
    active=field.texture
    records=[]
    for i,v in enumerate(views[:steps]):
        field.omit=i+1
        cam=camera(v)
        field.texture=0
        base=draw(cam)
        field.texture=active
        enhanced=draw(cam)
        diff=(v.image[:,2::5,2::5].float()-base[:,2::5,2::5]).clamp(-.42,.42)
        shift=(enhanced[:,2::5,2::5]-base[:,2::5,2::5])
        records.append(torch.stack([diff.square().mean(),(shift*diff).mean(),shift.square().mean()]))
    field.omit=0
    r=torch.stack(records)
    v=r/(r[:,:1]+.000054)
    xx,xy,yy=v.mean(0)
    ratio=(xy+.003)/(yy+.003)
    weight=ratio.clamp(.1,1.8)
    gain=(2.*xy-weight*yy)*weight
    result=torch.stack([ratio,gain,r[:,0].mean().sqrt()]).tolist()
    return result
