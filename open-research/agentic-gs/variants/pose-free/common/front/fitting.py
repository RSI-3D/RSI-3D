"""Training-only RGB sampling and level generation for the supplied GS backends."""
import ctypes as ct
import random
import struct
import time
from types import SimpleNamespace as NS
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from simple_knn._C import distCUDA2
import train, rsi_model, radiometry, coding
from native import Renderer, Camera, addr
from flashsfm.lib import call
from rsi_package import encode

def pixels(rgb):
    n,_,h,w=rgb.shape
    def alloc(height,width):
        return torch.empty((n,3,height,width),dtype=torch.float16,device='cuda')
    levels=[alloc(h,w),alloc(h//2,w//2)]
    levels += [alloc((h+1-j)//2,(w+1-i)//2) for j in range(2) for i in range(2)]
    call('make_images',rgb,n,w,h,*levels)
    return levels

def load_sparse(ctx):
    # Decode just the filtered camera and landmark records returned by the host.
    n,_,h,w=ctx.rgb.shape
    lookup={s:i for i,s in enumerate(ctx.names)}
    root=ctx.sparse
    cal=(root/'cameras.bin').read_bytes()
    fx,fy=struct.unpack_from('<2d',cal,32)
    b=(root/'images.bin').read_bytes()
    seen=set()
    q=np.empty((n,4))
    t=np.empty((n,3))
    track=np.dtype([('xy','<f8',2),('id','<i8')])
    obs=[]
    view=[]
    offset=8
    for _ in range(n):
        qq=struct.unpack_from('<7d',b,offset+4)
        offset+=64
        end=b.index(b'\0',offset)
        name=b[offset:end].decode()
        j=lookup[name]
        seen.add(name)
        q[j]=(*qq[1:4],qq[0])
        t[j]=qq[4:]
        count=struct.unpack_from('<Q',b,end+1)[0]
        offset=end+9
        obs.append(np.frombuffer(b,track,count,offset))
        view.append(np.full(count,j,np.int32))
        offset+=24*count
    assert len(seen)==n
    xyz=np.fromfile(root/'xyz.f32',dtype='<f4').reshape(-1,3)
    xyz=torch.from_numpy(xyz).cuda()
    tracks=np.concatenate(obs)
    ids=torch.from_numpy(tracks['id'].astype('i4')-1).cuda()
    xy=torch.from_numpy(tracks['xy'].astype('f4')).cuda()
    index=torch.from_numpy(np.concatenate(view)).cuda()
    values=torch.zeros((len(xyz),4),device='cuda')
    call('average_rgb',ctx.rgb,w,h,len(ids),ids,xy,index,values)
    valid=torch.nonzero(values[:,3]>0)[:,0]
    vals=values[valid]
    color=vals[:,:3]/(255.*vals[:,3:])
    return xyz[valid],color,Rotation.from_quat(q).as_matrix(),t,fx,fy

def initialize(levels,xyz,color,rot,trans,fx,fy):
    n,_,h,w=levels[0].shape
    matrices=np.zeros((n,4,4),np.float32)
    matrices[:,:3,:3]=rot
    matrices[:,:3,3]=trans
    matrices[:,3,3]=1.
    centers=(-rot.transpose(0,2,1)@trans[:,:,None])[:,:,0].copy()
    radius=1.1*float(np.linalg.norm(centers-centers.mean(0),axis=1).max())
    tx,ty=w/(2.*fx),h/(2.*fy)
    proj=np.diag(np.float32([1/tx,1/ty,100/99.99,0]))
    proj[2,3],proj[3,2]=-1/99.99,1
    def gpu(x):
        return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)).cuda()
    vm=gpu(matrices.transpose(0,2,1)).unbind()
    vp=gpu((proj@matrices).transpose(0,2,1)).unbind()
    loc=gpu(centers).unbind()
    order=list(range(n))
    random.shuffle(order)
    layers=[x.unbind() for x in levels]
    views=[NS(image=layers[0][i],matrix=vm[i],projection=vp[i],center=loc[i],tanx=tx,tany=ty)
           for i in order]
    offsets=torch.zeros(n,4,device='cuda')
    engine=Renderer.__new__(Renderer)
    from native import Workspace
    engine.work=Workspace()
    engine.memory={}
    engine.n_storage=0
    engine.background=ct.c_float(0.)
    cameras=[[] for _ in layers]
    for j,i in enumerate(order):
        pose=(ct.c_float*17)(*rot[i].flat,*trans[i],*centers[i],fx,fy)
        c=Camera(pose,w,h,addr(layers[0][i]),0.,0.,.3,offsets.data_ptr()+16*j)
        c.target=layers[0][i]
        cameras[0].append(c)
        for k in range(1,6):
            v=Camera.from_buffer_copy(c)
            v.target=layers[k][i]
            v.image=addr(v.target)
            v.height,v.width=v.target.shape[-2:]
            if k==1:
                v.pose[15]=fx*v.width/w
                v.pose[16]=fy*v.height/h
            else:
                v.pose[15]=.5*fx
                v.pose[16]=.5*fy
                v.dx=.25*(w-1)-.5*(((k-2)%2)+v.width-1)
                v.dy=.25*(h-1)-.5*(((k-2)//2)+v.height-1)
                v.filter=.075
            cameras[k].append(v)
    engine.cameras=cameras[0]
    m=len(xyz)
    pos=torch.empty((m,4),device='cuda')
    pos[:,:3]=xyz
    pos[:,3]=-2.2
    sizes=torch.zeros_like(pos)
    sizes[:,:3]=.5*distCUDA2(xyz).clamp_min_(1.e-7).log_()[:,None]
    quat=torch.zeros_like(pos)
    quat[:,0]=1.
    dc=torch.zeros_like(pos)
    dc[:,:3]=(color-.5)*(1./.28209479177387814)
    engine.params=[pos,sizes,quat,dc,torch.zeros((6,m,8),device='cuda',dtype=torch.half)]
    engine.state=[[torch.zeros_like(p,dtype=torch.int16) for p in engine.params] for _ in range(2)]
    engine.allocate()
    engine.set_data()
    engine.align(train.spatial_order(pos,radius).int())
    return NS(engine=engine,pc=NS(spatial_lr_scale=radius),reduced=cameras[1],phases=cameras[2:],
              views=views,offsets=offsets)

@torch.no_grad()
def warmup(ctx):
    radiometry.library()
    if ctx.limit_s==10:
        import projected
    # Exercise the kernel paths on a small, synthetic input before the gate.
    # Do not carry learned parameters, pixels, views or RNG state into fit.
    state=random.getstate()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(3278)
        n=24
        rgb=torch.randint(0,256,(n,3,224,320),device='cuda',dtype=torch.uint8)
        xyz=torch.rand(4000,3,device='cuda')*2-1
        xyz[:,2]+=3
        rot=np.stack([np.eye(3)]*n)
        trans=np.zeros((n,3))
        trans[:,0]=np.linspace(-.55,.55,n)
        v=initialize(pixels(rgb),xyz,torch.rand_like(xyz),rot,trans,260.,260.)
        v.start=time.perf_counter()
        v.limit_s=.3 if ctx.limit_s==1 else .72
        v.deadline=v.start+v.limit_s
        v.seed=0
        encode(rsi_model.fit(v))
        torch.cuda.synchronize()
    random.setstate(state)

def fit(ctx):
    t=time.perf_counter()
    levels=pixels(ctx.rgb)
    v=initialize(levels,*load_sparse(ctx))
    torch.cuda.synchronize()
    v.seed=ctx.seed
    v.start=time.perf_counter()
    v.limit_s=ctx.deadline-v.start
    v.deadline=ctx.deadline
    print('fit input',len(v.views),'cloud',v.engine.n,'received',round(t-ctx.start,4),
          'loaded',round(v.start-ctx.start,4),flush=True)
    model=rsi_model.fit(v)
    torch.cuda.synchronize()
    print('package ready',round(time.perf_counter()-ctx.start,4),flush=True)
    return model
