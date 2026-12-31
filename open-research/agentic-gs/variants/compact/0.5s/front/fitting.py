"""Training-only RGB sampling and level generation for the supplied GS backends."""
import ctypes as ct
import os
from allocation import duration
import random
import struct
import time
from types import SimpleNamespace as NS
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import train, rsi_model, radiometry, coding
from native import Renderer, Camera, addr, lib
from flashsfm.lib import call
from rsi_package import encode

compact=True
def pixels(rgb,compact=True):
    import os
    n,_,h,w=rgb.shape
    def alloc(height,width):
        return torch.empty((n,3,height,width),dtype=torch.float16,device='cuda')
    if compact:
        levels=[rgb,alloc(h//2,w//2)]
        levels.extend(torch.empty((n,3,(h+1-j)//2,(w+1-i)//2),device=rgb.device,dtype=rgb.dtype)
                      for j in range(2) for i in range(2))
        call('make_bytes',rgb,n,w,h,*levels[1:])
        return levels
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
    xyz,color=sample_rgb(ctx.rgb,xyz,np.concatenate(obs),np.concatenate(view))
    return xyz,color,Rotation.from_quat(q).as_matrix(),t,fx,fy


def sample_rgb(rgb,xyz,tracks,view):
    n,_,h,w=rgb.shape
    xyz=torch.from_numpy(xyz).cuda()
    ids=torch.from_numpy(tracks['id'].astype('i4')-1).cuda()
    xy=torch.from_numpy(tracks['xy'].astype('f4')).cuda()
    index=torch.from_numpy(view).cuda()
    values=torch.zeros((len(xyz),4),device='cuda')
    call('average_rgb',rgb,w,h,len(ids),ids,xy,index,values)
    valid=torch.nonzero(values[:,3]>0)[:,0]
    vals=values[valid]
    color=vals[:,:3]/(255.*vals[:,3:])
    return xyz[valid],color

def camera_slots(levels,order,offsets,rot,trans,centers,fx,fy):
    """Build all native camera descriptors with one assignment per field."""
    n,_,h,w=levels[0].shape
    # Use the native Camera field offsets, including ABI pointer alignment.
    names,types=zip(*Camera._fields_)
    native=np.dtype(dict(names=names,formats=[('f4',17),'i4','i4','i4','u8','f4','f4','f4','u8'],
                         offsets=[getattr(Camera,k).offset for k in names],itemsize=ct.sizeof(Camera)))
    poses=np.column_stack((rot.reshape(n,9),trans,centers))[order]
    shifts=offsets.data_ptr()+np.arange(n,dtype=np.uint64)*16
    indices=np.asarray(order,dtype=np.uint64)
    cameras=[]
    for k,photos in enumerate(levels):
        assert photos.is_contiguous()
        height,width=photos.shape[2:]
        data=(Camera*n)()
        desc=np.frombuffer(data,native)
        pose=desc['pose']
        pose[:,:15]=poses
        pose[:,15]=fx if k==0 else fx*width/w if k==1 else .5*fx
        pose[:,16]=fy if k==0 else fy*height/h if k==1 else .5*fy
        desc['width']=width
        desc['height']=height
        desc['rgb8']=int(photos.dtype==torch.uint8)
        desc['image']=photos.data_ptr()+indices*photos.stride(0)*photos.element_size()
        desc['offset']=shifts
        desc['filter']=.3 if k<2 else .075
        if k>=2:
            desc['dx']=.25*(w-1)-.5*(((k-2)%2)+width-1)
            desc['dy']=.25*(h-1)-.5*(((k-2)//2)+height-1)
        entries=list(data)
        if k<2:
            slices=photos.unbind()
            for j,i in enumerate(order):entries[j].target=slices[i]
        cameras.append(entries)
    return cameras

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
    offsets=torch.zeros(n,4,device='cuda')
    cameras=camera_slots(levels,order,offsets,rot,trans,centers,fx,fy)
    views=[NS(image=cameras[0][j].target,matrix=vm[i],projection=vp[i],center=loc[i],tanx=tx,tany=ty)
           for j,i in enumerate(order)]
    engine=Renderer.__new__(Renderer)
    from native import Workspace
    engine.work=Workspace()
    engine.memory={}
    engine.n_storage=0
    engine.cameras=cameras[0]
    engine.background=ct.c_float(0.)
    # Keep all six contiguous levels alive. Phase descriptors use raw pointers.
    engine.levels=levels
    m=len(xyz)
    pos=torch.empty((m,4),device='cuda')
    pos[:,:3]=xyz
    pos[:,3]=-2.2
    if m<4:raise ValueError("Need at least four landmarks with training support")
    order_xyz=train.spatial_order(pos,radius).int()
    sizes=torch.empty_like(pos)
    boxes=torch.empty(((m+63)//64,6),device=pos.device)
    if lib.estimateSpacing(m,addr(pos),addr(order_xyz),addr(sizes),addr(boxes)):
        raise RuntimeError("Camera landmark spacing failed")
    quat=torch.zeros_like(pos)
    quat[:,0]=1.
    dc=torch.zeros_like(pos)
    dc[:,:3]=(color-.5)*(1./.28209479177387814)
    engine.params=[pos,sizes,quat,dc,torch.zeros((6,m,8),device='cuda',dtype=torch.half)]
    engine.state=[[torch.zeros_like(p,dtype=torch.int16) for p in engine.params] for _ in range(2)]
    engine.allocate()
    engine.set_data()
    engine.align(order_xyz)
    return NS(engine=engine,pc=NS(spatial_lr_scale=radius),reduced=cameras[1] if len(cameras)>1 else [],phases=cameras[2:],
              views=views,offsets=offsets,source=levels[0],order=order)

@torch.no_grad()
def warmup(ctx):
    import os
    radiometry.library()
    # Exercise the kernel paths on a small, synthetic input before the gate.
    # Do not carry learned parameters, pixels, views or RNG state into fit.
    state=random.getstate()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(3278)
        import compress, layers, direct, progressive, tone, motion
        n,h,w=48,320,480
        tex=torch.randint(0,256,(3,h,w+n),device='cuda',dtype=torch.uint8)
        rgb=torch.stack([tex[:,:,i:i+w] for i in range(n)])
        rng=np.random.default_rng(9154)
        m=18000
        points=rng.uniform(-1,1,(m,3)).astype(np.float32)
        points[:,2]+=3.
        obs=np.empty(m*2,dtype=[('xy','<f8',2),('id','<i8')])
        obs['xy']=rng.uniform([5,5],[w-5,h-5],size=(2*m,2))
        obs['id']=np.tile(np.arange(1,m+1),2)
        idx=rng.integers(0,n,len(obs),dtype=np.int32)
        xyz,color=sample_rgb(rgb,points,obs,idx)
        rot=np.stack([np.eye(3)]*n)
        trans=np.zeros((n,3))
        trans[:,0]=np.linspace(-.55,.55,n)
        levels=pixels(rgb,compact=ctx.limit_s<=1.)
        v=initialize(levels,xyz,color,rot,trans,413.,413.)
        if ctx.limit_s>=.5:
            motion.estimate(NS(ctx=v,radius=v.pc.spatial_lr_scale,
                               fit=NS(registration=torch.zeros((n,128),device='cuda'))))
        # Dispatch both the dictionary and all stream coding operations
        # before opening the input gate. All training state is local here.
        v.clock=ctx.limit_s
        v.limit_s=.50
        v.seed=0
        v.start=time.perf_counter()
        v.deadline=v.start+v.limit_s
        if .5<=ctx.limit_s<=1.:
            # Use the same rate controller and angular packet path as
            # the real fit. The input and all estimates are synthetic.
            if ctx.limit_s==.5:
                import quickfile,sprint
                encode(quickfile.encode(v,int(os.environ['RD_TARGET_BYTES']),1))
                from dense_fit import choose as Brief
            else:
                from compact_fit import Brief
            v.limit_s=.64
            ctrl=Brief(v,int(os.environ['RD_TARGET_BYTES']))
            ctrl.cutoff=.47
            v.start=time.perf_counter()
            v.deadline=v.start+v.limit_s
        else:
            ctrl=compress.Control(v,500000)
            ctrl.cutoff=.36
        # No file is requested from the random sampler. Its reservoir
        # can be too small to fill a scene budget under high load.
        ctrl.synthetic=True
        m,strength=train.training(v,control=ctrl)
        model=ctrl.export(m,strength)
        encode(model)
        # Give the caching allocator room for the RGB8 lattices and
        # per-tile scratch on the first input. These blocks hold no data.
        if ctx.limit_s==.5:
            scratch=[torch.empty((m,1024,1024),device='cuda',dtype=torch.uint8)
                     for m in (1280,896,576,384)]
            del scratch
        torch.cuda.synchronize()
    random.setstate(state)

def fit(ctx):
    levels=pixels(ctx.rgb,compact=ctx.limit_s<=1.)
    v=initialize(levels,*load_sparse(ctx))
    torch.cuda.synchronize()
    v.clock=ctx.limit_s
    v.seed=ctx.seed
    v.start=time.perf_counter()
    v.limit_s=ctx.deadline-v.start
    v.deadline=ctx.deadline
    if ctx.limit_s==.5:
        level=int(os.environ["RD_TARGET_BYTES"])
        n,_,h,w=ctx.rgb.shape
        v.fit_seconds=duration(v.start-ctx.start,n,w,h,level)
        # The solver uses a local estimate of remaining time to choose
        # building blocks. Its finish allowance is separate from the
        # optimizer duration. The host clock is unchanged throughout.
        reserve={500000:.096,1000000:.115,2000000:.091,4000000:.074,8000000:.068}[level]
        v.limit_s=v.fit_seconds+reserve
        v.deadline=v.start+v.limit_s
    model=rsi_model.fit(v)
    torch.cuda.synchronize()
    return model
