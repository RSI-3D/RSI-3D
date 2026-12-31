"""Rate-constrained rounding of geometry under estimated projected distortion."""
import ctypes as C
import torch
import geometry as geo

def quantify(params,info,alpha,extra,cap,mode,price,stabilizer,library=None):
    if library is None:
        from native import lib
        library=lib
    fn=library.roundShapes
    p,i,f=C.c_void_p,C.c_int,C.c_float
    fn.argtypes=[p,i,p,p,p,i,i,i,i,f,f]
    n=len(params)
    codes=torch.empty((5,n),device=params.device,dtype=torch.int)
    stream=torch.cuda.current_stream().cuda_stream if params.is_cuda else None
    err=fn(stream,n,params.data_ptr(),info.data_ptr() if info is not None else None,codes.data_ptr(),
           int(alpha),int(extra),int(cap),int(mode),price,stabilizer)
    if err:raise RuntimeError(('Quantizing projected ellipses',err))
    return codes.long()

def descriptors(xyz,center,unit,s,rot,logstep,opacity,info=None,price=None):
    l,ids=s.sort(dim=1,descending=True)
    axes=geo.rotation(rot).gather(1,ids[:,:,None].expand(-1,3,3))
    logsize=geo.reference_scale(xyz,center,unit)
    q=((logsize[:,None]-l)/logstep+32).clamp(-16.,265.)
    size=logsize-7.14-l[:,0]
    if info is not None and info.size(0)>136:
        size=torch.where(info[0]>1.e-6,-info[136]/info[0].clamp_min(1.e-6)-l[:,0],size)
    blur=.275*(2*size).exp()
    per_point=torch.ones_like(opacity) if price is None else price
    return torch.cat([q,torch.ones_like(opacity[:,None])*logstep,axes.flatten(1),
                      opacity[:,None],blur[:,None],per_point[:,None]],dim=1).contiguous()

def quantize(frame,m):
    p,s,q=m.params[:3]
    opt=frame.opt
    assert not opt.adaptive
    info=getattr(m,'info',None)
    priority=None
    if opt.protect and getattr(m,'effects',None) is not None:
        energy=m.effects[:,2].clamp_min(1.e-6)
        priority=(energy/energy.median()).pow(-opt.protect).clamp_(.1,6.)
    params=descriptors(frame.xyz,frame.center,frame.unit,s[:,:3],q,frame.logs,p[:,3].sigmoid(),info,priority)
    out=quantify(params,info,frame.alpha,frame.rotprec,opt.cap,opt.joint+(opt.group<<8),opt.rotation_price,opt.stabilizer)
    frame.scales=out[:3]
    frame.a=out[3].byte()
    frame.rot=out[4]
