"""Construct the render buffers in Morton order directly from quantized codes."""
import ctypes as C
import struct
from types import SimpleNamespace
import numpy as np
import torch
import entropy
import rsi_renderer as ren

class Parameters(C.Structure):
    _fields_=[(k,C.c_float) for k in ('cx','cy','cz','unit','step','delta','lens','ys','cs','levels','peak')]
    _fields_+=[('extra',C.c_int),('cap',C.c_int)]

def upload(a,device):
    return torch.from_numpy(np.ascontiguousarray(a)).to(device)

def setup(n,params,k,planes,raw,book,fill,updates=None):
    obj=ren.Renderer.__new__(ren.Renderer)
    obj.lib=ren.library()
    obj.tune=ren.Tune.from_buffer_copy(ren.tune)
    obj.tune.linear*=params.lens
    obj.tune.quartic*=params.lens
    obj.tune.leak=fill
    obj.tune.chroma=.31
    obj.tune.variance=.238
    obj.tune.shared=1.
    obj.device=torch.device('cuda')
    obj.stream=torch.cuda.current_stream().cuda_stream
    obj.n=n
    obj.positions=obj.alloc(n,4)
    obj.cov=obj.alloc(n,8)
    obj.projected=obj.alloc(n,8)
    obj.large=obj.alloc(2*n,4,dtype=torch.int32)
    obj.sh=obj.alloc((n+31)//32*32,48,dtype=torch.int8)
    obj.tile_capacity=0
    obj.field=ren.Field()
    table=obj.alloc(k+(256 if updates is not None else 0),48,dtype=torch.int8)
    pp=C.c_void_p
    signature=[pp,C.c_int,C.c_int]+[pp]*8
    if updates is None:
        fn=obj.lib.expandCoded
        extra=()
    else:
        fn=obj.lib.expandRefined
        signature.extend([C.c_int,pp,pp])
        codes,atoms=updates
        extra=(len(codes),codes.data_ptr(),atoms.data_ptr())
    fn.argtypes=signature
    err=fn(obj.stream,n,k,C.byref(params),*(a.data_ptr() for a in
                    (raw,planes,book,table,obj.positions,obj.cov,obj.sh)),*extra)
    if err:raise RuntimeError(('expandCoded',err))
    return obj

def decode(data,intrinsics=None):
    import rd_codec as rd
    n,k,extra,nv,cap,fill,*args=rd.HEADER.unpack_from(data)
    if not (0<k<=min(n,65536) and n<10000000):raise ValueError('invalid stream')
    flag=nv>>28
    nv&=(1<<28)-1
    if not 0<nv<=1024:raise ValueError('invalid calibration count')
    off=rd.HEADER.size
    peak=1.
    if flag&1:
        peak=struct.unpack_from('<f',data,off)[0]
        off+=4
    p=Parameters(*args,peak,extra,cap)
    a=np.frombuffer(data,np.int8,offset=off,count=nv*16).reshape(nv,16)
    off+=16*nv
    book=np.frombuffer(data,np.uint8,offset=off,count=k*21).copy()
    off+=k*21
    fields,keys,size=rd.parse_body(memoryview(data)[off:],n,extra)
    off+=size
    entropy.restore_keys(fields,keys,k)
    dev='cuda'
    obj=setup(n,p,k,upload(fields,dev),upload(keys,dev),upload(book,dev),fill)
    return calibrate(obj,a,p,flag,data,off,intrinsics)

def calibrate(obj,a,p,flag,data,off,intrinsics=None):
    """Attach the common camera packet to an already expanded model."""
    dev=obj.device
    nv=len(a)
    radius=p.unit/.72
    # Recover camera centers and exposure on the same device as
    # the decoded coordinates. The angular field refines these axes.
    q=upload(a.copy(),dev)
    origin=q.new_tensor([p.cx,p.cy,p.cz],dtype=torch.float32)
    if q.dtype==torch.int16:
        eye=q[:,:3].float()*(radius/28672)+origin
        right=q[:,3:6].float()/32767.
        forward=q[:,6:9].float()/32767.
        adj=torch.zeros((nv,4),device=dev)
    else:
        eye=q[:,:6].contiguous().view(torch.int16).float()*(radius/28672)+origin
        right=q[:,6:9].float()/127.
        forward=q[:,9:12].float()/127.
        from rd_codec import decode_adjustments
        adj=decode_adjustments(q[:,12:16],flag&2)
    up=torch.linalg.cross(forward,right)
    pad=torch.zeros(nv,1,device=dev)
    bases=torch.cat([right,pad,up,pad,forward,pad,eye,pad],dim=1)
    buffers=dict(calibration=(bases,adj))
    if flag&8:
        import motion
        buffers['alignment'],length=motion.unpack(memoryview(data)[off:],nv,dev)
        off+=length
    if flag&4:
        import tone
        buffers['display']=tone.unpack(memoryview(data)[-tone.size:])
        data=memoryview(data)[:-tone.size]
    obj.load_calibration(SimpleNamespace(buffers=buffers,metadata={'camera_radius':radius}))
    if off<len(data):
        import relight
        relight.attach(obj,data[off:],bases.cpu().numpy(),intrinsics=intrinsics)
    return obj

def initialize_draw(obj,bg):
    # Set up tile storage and initialize the draw kernels during client
    # preparation. The probe is a small pinhole centered on the camera
    # bases that came in the file. It never sees the requested pose.
    eye=obj.bases[:,12:15].mean(0)
    view=torch.eye(4,device=obj.device)
    view[3,:3]=-eye
    proj=view.clone()
    proj[:,3]=view[:,2]
    probe=SimpleNamespace(image_width=256,image_height=256,FoVx=1.57079632679,FoVy=1.57079632679,
                          world_view_transform=view,full_proj_transform=proj,camera_center=eye)
    if not torch.isfinite(obj(probe,bg,.5)).all():
        raise RuntimeError("invalid projection")

def prepare(data,intrinsics=None):
    obj=decode(data,intrinsics)
    bg=torch.zeros(3,device=obj.device)
    initialize_draw(obj,bg)
    def draw(camera):
        return obj(camera,bg,.5)
    draw.renderer=obj
    return draw
