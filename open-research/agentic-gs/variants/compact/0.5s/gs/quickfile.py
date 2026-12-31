"""Low-latency packet for static Gaussian color. Ten bytes per sphere or seventeen per ellipsoid."""
import struct
from types import SimpleNamespace
import torch
import numpy as np

TAG=b'QG10'
HEADER=struct.Struct('<4sIII4fHH')
WIDTH=17
DC=.28209479177387814


def field_size(nv,w,h,available):
    # Each cell carries one independent, filtered RGB observation. Allocate
    # square pixels as closely as possible within the remaining byte budget.
    cells=available//(3*nv)
    if cells<4:raise ValueError('No room for a reprojection field')
    gw=max(2,round((cells*w/h)**.5))
    best=None
    for width in range(max(2,gw-3),gw+4):
        height=cells//width
        if height<2:continue
        score=width*height-.09*abs(width-width**0.5*(height*w/h)**0.5)*height
        if best is None or score>best[0]:best=score,width,height
    if best is None:raise ValueError('Invalid color grid')
    return best[1:]


def capacity(ctx,level):
    # The final grid expands to absorb all bytes not needed by training.
    from independent import SIZE
    return int((level*.78-SIZE-HEADER.size-18*len(ctx.views))//WIDTH)


def encode(ctx,limit,it):
    from independent import wrap_device,SIZE
    from rsi_package import package
    m=ctx.engine
    nv=len(ctx.views)
    radius=ctx.pc.spatial_lr_scale
    frame=SimpleNamespace(center=torch.stack([v.center for v in ctx.views]).mean(0),radius=radius)
    # The DC optimizer uses no exposure parameters. Spend the camera
    # budget on precise directions for training-grid interpolation.
    basis=torch.stack([v.matrix for v in ctx.views])[:,:3,::2].transpose(1,2).reshape(-1,6)
    axes=(basis*32767).round().clamp_(-32767,32767).short()
    eye=torch.stack([v.center for v in ctx.views])
    loc=((eye-frame.center)*(28672/radius)).round().clamp_(-32767,32767).short()
    table=torch.cat([loc,axes],dim=1).cpu().numpy().tobytes()
    pos,scale,quat,dc=m.params[:4]
    n=min(capacity(ctx,limit),len(pos))
    from flashsfm.lib import call
    _,_,h,w=ctx.source.shape
    gw,gh=field_size(nv,w,h,limit-SIZE-HEADER.size-len(table)-n*WIDTH)
    grid=torch.empty(nv,gh,gw,3,dtype=torch.uint8,device='cuda')
    call('coarse_rgb',ctx.source,nv,w,h,gw,gh,grid)
    def byte(x):
        return x.round().clamp_(0,255).byte()
    data=torch.cat([pos[:,:3].clamp(-60000,60000).half().contiguous().view(torch.uint8),
                    byte((scale[:,:3]+10.)*20.),byte(torch.nn.functional.normalize(quat,dim=1)*127.+128.),
                    byte(dc[:,:3]*(255.*DC)+127.5),byte(pos[:,3:4].sigmoid()*255.)],dim=1)
    if n<m.n:
        # Stratified thinning preserves coverage across the cloud.
        idx=(torch.arange(n,device='cuda')*(m.n/n)).long().clamp_max_(m.n-1)
        data=data[idx]
    camera=m.cameras[0]
    head=HEADER.pack(TAG,n,nv,it,*frame.center.tolist(),radius,gw,gh)
    background=grid.index_select(0,torch.tensor(ctx.order,device=grid.device))
    stream=wrap_device(head+table,background,data,m.cameras[0])
    assert limit*7<=8*len(stream)<=8*limit
    return package({'b'+str(limit):stream},counts=n,metadata=dict(
        count_rule="One Gaussian per 17 byte row after the calibrated camera table.",
        parts=dict(headers=HEADER.size+SIZE,camera=len(table),background=background.numel(),gaussians=n*WIDTH),it=it,n=n))


def landmarks(rgb,xyz,color,rot,trans,fx,fy,limit):
    """One scalar size per sphere. Color and depth both use the training tracks."""
    from flashsfm.lib import call
    from independent import SIZE,wrap_device
    from native import lib,addr
    from rsi_package import package
    from train import spatial_order
    nv,_,h,w=rgb.shape
    n=min(len(xyz),int(limit*.60/10))
    if n<4:raise ValueError('Too few supported landmarks')
    if n<len(xyz):
        take=(torch.arange(n,device=xyz.device)*(len(xyz)/n)).long().clamp_max_(len(xyz)-1)
        xyz,color=xyz[take],color[take]
    # A single compact camera table, already in the host training order.
    eye=-(rot.transpose(0,2,1)@trans[:,:,None])[:,:,0]
    center=eye.mean(0)
    radius=1.1*float(np.linalg.norm(eye-center,axis=1).max())
    cells=limit-SIZE-HEADER.size-n*10-nv*18
    gw,gh=field_size(nv,w,h,cells)
    grid=torch.empty(nv,gh,gw,3,dtype=torch.uint8,device='cuda')
    call('coarse_rgb',rgb,nv,w,h,gw,gh,grid)
    pos=torch.nn.functional.pad(xyz,(0,1))
    order=spatial_order(pos,radius).int()
    sizes=torch.empty_like(pos)
    boxes=torch.empty(((n+63)//64,6),device=xyz.device)
    if lib.estimateSpacing(n,addr(pos),addr(order),addr(sizes),addr(boxes)):
        raise RuntimeError("Landmark size estimation failed")
    # The decoder expands a ten-byte row to a spherical color splat.
    scale=sizes[:,:1].clamp_max_(np.log(.038*radius))
    points=torch.cat((xyz.clamp(-60000,60000).half().contiguous().view(torch.uint8),
                      ((scale+10.)*20.).round_().clamp_(0,255).byte(),
                      (color*255.).round_().clamp_(0,255).byte()),1)
    poses=np.empty((nv,9),np.int16)
    poses[:,:3]=np.rint((eye-center)*(28672/radius)).clip(-32767,32767)
    poses[:,3:]=np.rint(rot[:,::2,:].reshape(nv,6)*32767.).clip(-32767,32767)
    head=HEADER.pack(b'QG09',n,nv,0,*center,radius,gw,gh)
    camera=SimpleNamespace(width=w,height=h,pose=[0]*15+[fx,fy])
    stream=wrap_device(head+poses.tobytes(),grid,points,camera)
    assert limit*7<=8*len(stream)<=8*limit
    return package({'b'+str(limit):stream},counts=n,metadata=dict(
        count_rule="One spherical Gaussian per 10 byte record.",
        parts=dict(headers=SIZE+len(head),camera=poses.nbytes,background=grid.numel(),gaussians=10*n),
        it=0,n=n))


def prepare(payload,meta):
    import direct
    import rsi_renderer
    tag,n,nv,it,x,y,z,radius,gw,gh=HEADER.unpack_from(payload)
    fx,fy=meta.fx/meta.width,meta.fy/meta.height
    precise=tag in (b'QG09',TAG)
    columns=18 if precise else 16 if it else 12
    coarse=HEADER.size+columns*nv
    off=coarse+3*gw*gh*nv
    sparse=tag in (b'QG09',b'QG07',b'QG05')
    width=10 if sparse else WIDTH
    if tag not in (TAG,b'QG09',b'QG08',b'QG07',b'QG05',b'QG06') or not 1<=nv<=1024 or min(gw,gh)<2 or n<1 or off+width*n!=len(payload) or not radius>0.:
        raise ValueError("Invalid quick stream")
    cams=np.frombuffer(payload,np.int8,nv*columns,HEADER.size).reshape(nv,columns)
    if precise:cams=cams.view('<i2')
    elif not it:cams=np.pad(cams,((0,0),(0,4)))
    raw=torch.from_numpy(np.frombuffer(payload,np.uint8,n*width,off).reshape(n,width).copy()).cuda()
    xyz=raw[:,:6].contiguous().view(torch.float16).float()
    if sparse:
        scales=(raw[:,6:7].float()*.05-10.16).exp().expand(-1,3).contiguous()
        quat=torch.zeros(n,4,device='cuda')
        quat[:,0]=1.
        dc=(raw[:,7:10].float()/255.-.5)/DC
        a=torch.full((n,),.261,device='cuda')
    else:
        scales=(raw[:,6:9].float()*.05-10.).exp()
        quat=torch.nn.functional.normalize(raw[:,9:13].float()-128.,dim=1)
        dc=(raw[:,13:16].float()/255.-.5)/DC
        a=(raw[:,16].float()/255.).clamp_min_(.001)
    cloud=SimpleNamespace(get_xyz=xyz,get_rotation=quat,_rotation=quat,get_scaling=scales,
                          get_opacity=a,get_features_dc=dc,
                          get_features_rest=torch.zeros(n,15,3,device='cuda'))
    obj=rsi_renderer.Renderer(cloud,torch.cuda.current_stream().cuda_stream)
    bits=SimpleNamespace(cx=x,cy=y,cz=z,unit=radius*.72)
    direct.calibrate(obj,cams,bits,0,b'',0)
    table=np.frombuffer(payload,np.uint8,nv*gw*gh*3,coarse).reshape(nv,gh,gw,3)
    # Build a pitch-aligned GPU texture from the tightly stored RGB cells.
    # The clip rectangle in the sampler is the exact size of each grid.
    import ctypes as ct
    import weakref
    pitch=(gw+31)&~31
    obj.background=torch.zeros((nv,gh,pitch,4),device='cuda',dtype=torch.uint8)
    obj.background[:,:,:gw,:3].copy_(torch.from_numpy(table.copy()).cuda())
    # Derive a geometry channel from the coded Gaussians. Only RGB
    # is stored. The depth image is a deterministic render cache.
    import math
    distance=(xyz-xyz.new_tensor([x,y,z])).norm(dim=1).median().item()
    obj.field.far_depth=1.13*max(radius,distance)
    depth_colors=obj.lib.depthColors
    p,i,f=ct.c_void_p,ct.c_int,ct.c_float
    depth_colors.argtypes=[p,p,p,i,i,i,i,i,f,f,f,i,p,p,p]
    keys=torch.empty((nv,gh,gw),device='cuda',dtype=torch.int32)
    zgrid=torch.empty_like(keys,dtype=torch.uint8)
    inv=1.1/radius
    fallback=min(255,max(1,128+round(22*math.log2(obj.field.far_depth*inv))))
    err=depth_colors(obj.stream,obj.bases.data_ptr(),obj.positions.data_ptr(),n,nv,gw,gh,pitch,
                     fx,fy,inv,fallback,obj.background.data_ptr(),keys.data_ptr(),zgrid.data_ptr())
    if err:raise RuntimeError(('Grid depth',err))
    obj.background[:,:,:gw,3].copy_(zgrid)
    tex=ct.c_uint64()
    create=obj.lib.createColors
    create.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_uint64)]
    obj.lib.closeField.argtypes=[ct.c_uint64]
    obj.lib.closeField.restype=None
    err=create(obj.background.data_ptr(),pitch,gh*nv,ct.byref(tex))
    if err:raise RuntimeError(('Grid texture',err))
    weakref.finalize(obj,obj.lib.closeField,tex)
    obj.field.background=tex.value
    obj.field.back_w,obj.field.back_h=gw,gh
    obj.field.back_x,obj.field.back_y=fx,fy
    obj.field.tscale=1.22
    obj.field.tbias=-.22
    obj.field.second=-.22
    obj.field.amount=.19+.72*(1.-math.exp(-.83*it/max(82,nv)))
    obj.field.exposure*=min(1.,it/max(90,nv))
    obj.field.orient=.38
    obj.tune.leak=0.
    bg=torch.zeros(3,device='cuda')
    direct.initialize_draw(obj,bg)
    def draw(c):
        return obj(c,bg,.5)
    draw.renderer=obj
    return draw
