"""Refine discrete geometry in the image space of the training views."""
import ctypes as C
import torch
import geometry as geo
import rd_codec

def observe(c,opt,index):
    from native import Schedule
    import train as T
    m=c.fit
    n=len(c.ctx.views)
    out=torch.zeros((65,m.n),device=c.center.device)
    scratch=torch.empty((m.n,21),device=c.center.device)
    err=torch.empty_like(m.memory['colors'])
    s=Schedule(0.,0.,0.,0.,0.,0.,.25,c.plan.support,3,0,1/c.radius,1,0,1,.274,0.,.985,.64,.59,0.,2,0)
    s.compensation=T.alpha_filter
    s.curve=T.curve
    s.peak=c.peak
    s.fill=opt.fill
    s.cull_alpha=c.plan.cull
    s.tstop=.002
    s.astop=T.min_alpha
    s.unpremultiply=1
    s.chroma_sh=.45
    s.smooth=.004
    s.sscontrast=.030
    s.sslevel=.027
    s.linear,s.quartic,s.pedestal=c.strength*T.linear,c.strength*T.quartic,T.pedestal
    s.bins=c.bins.data_ptr()
    s.residual=err.data_ptr()
    s.response=out.data_ptr()
    s.moments=scratch.data_ptr()
    s.bound=opt.robust_bound
    s.irregular=opt.contrast_weight
    for j in range(round(n*opt.measurements)):
        i=j%n
        phase=(i+c.visit[i]+index+j//n)%4
        camera=c.ctx.phases[phase][i]
        s.iteration=-(j+1)
        if m.registration is not None:
            s.warp=m.registration.data_ptr()+i*512
        s.failed=0 if i in c.failures else c.status.data_ptr()+4*i
        m.step(camera,s,l2=1.,threshold=.17)
        if j%55==54:torch.cuda.synchronize()
    return out

def refine(m,frame,metric,opt,library=None):
    if library is None:
        from native import lib as library
    fn=library.selectChanges
    p,i,f=C.c_void_p,C.c_int,C.c_float
    fn.argtypes=[p,i,p,p,p,p,i,i,i,i,f,f,f,f]
    n=m.n
    pos,scale,rot=m.params[:3]
    codes=torch.cat([frame.scales,frame.a[None],frame.rot[None]]).int().contiguous()
    stride=frame.step*torch.sqrt((frame.xyz-frame.center).square()+frame.unit.square())
    axes=torch.cat((geo.rotation(rot).flatten(1),stride),1).contiguous()
    out=torch.empty((6,n),device=codes.device,dtype=torch.int)
    stream=torch.cuda.current_stream().cuda_stream if pos.is_cuda else None
    err=fn(stream,n,metric.data_ptr(),axes.data_ptr(),codes.data_ptr(),out.data_ptr(),
           int(frame.alpha),int(frame.rotprec),int(opt.cap),int(opt.neighbors),
           float(opt.scale),opt.update_strength,opt.damping,opt.angle_price)
    if err:raise RuntimeError(('Searching discrete positions and shapes',err))
    if opt.neighbors&2:
        # Displacement is at most one cell along a single spatial axis.
        key=frame.morton&((1<<57)-1)
        ijk=torch.stack([geo.recover3(key>>i) for i in range(3)],1)
        mcode=out[5].long()[:,None]
        axis=torch.arange(1,4,device=ijk.device)
        ijk=(ijk+mcode.sign()*(mcode.abs()==axis)).clamp_(0,524287)
        x,y,z=geo.expand3(ijk).unbind(1)
        key=x|(y<<1)|(z<<2)
        frame.morton=key|((frame.tag+2)<<57)
        frame.xyz=geo.dequantize_xyz(key,frame.center,frame.unit,frame.step)
        pos[:,:3].copy_(frame.xyz)
    frame.scales=out[:3].long()
    frame.a=out[3].byte()
    frame.rot=out[4].long()
    logs,q=geo.decode_shapes(frame.xyz,frame.center,frame.unit,frame.scales,frame.rot,frame.logs,frame.bits,opt.cap)
    scale[:,:3].copy_(logs)
    rot.copy_(q)
    pos[:,3].copy_(rd_codec.opacity(frame.a,frame.alpha))
    return codes,out

def update(c,frame,opt,index):
    metric=observe(c,opt,index)
    refine(c.fit,frame,metric,opt)
