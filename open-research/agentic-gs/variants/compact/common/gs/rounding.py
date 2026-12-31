"""Fast CUDA path for the parameter projections used during fitting."""
import ctypes as C
import os
import math
import torch
from native import lib,addr
from direct import Parameters

p=C.c_void_p
i=C.c_int
f=C.c_float
lib.projectedMoments.argtypes=[i,p,p,p,f]
lib.snapXYZ.argtypes=[i,p,p,p,p,f]
lib.adaptXYZ.argtypes=[i,p,p,p,p,p,p,f]
lib.snapShape.argtypes=[i,p,p,p,p,p,i,f,f]
lib.snapCohortShape.argtypes=lib.snapShape.argtypes+[f,i,i]
lib.snapSH.argtypes=[i,p,i,i]+[p]*8+[f]

def check(err):
    if err:raise RuntimeError(('parameter projection',err))

def snap(frame,m):
    n,k=m.n,frame.k
    step=float(frame.xyzstep)
    if os.environ.get("PRODUCT_MODE")=="progressive" and frame.opt.visible:
        frame.source_sh=m.params[4].clone()
        frame.source_xyz=m.params[0].clone()
        if frame.rotprec>=32:
            # Bits 26–30 of the precision word store a half-octave cutoff
            # common to all cohorts. Scale indices determine local spacing.
            threshold=max(1,min(31,round(-2*math.log2(step*2.7))))
            frame.rotprec|=threshold<<26
    elif getattr(frame.opt,'spacing',0.) and frame.opt.visible and frame.rotprec>=32:
        # Signal local XYZ precision through the scale codes the client
        # already has. Apply the final per-primitive grid after shape fitting.
        frame.source_xyz=m.params[0].clone()
        threshold=max(1,min(31,round(-2*math.log2(step*frame.opt.spacing))))
        frame.rotprec|=threshold<<26
    params=frame.params=Parameters(*frame.center.tolist(),float(frame.unit),step,float(frame.logstep),
               frame.strength,frame.y_step,frame.c_step,frame.alpha,frame.opt.peak,frame.rotprec,frame.opt.cap)
    def alloc(shape,dtype=torch.float32):
        return torch.empty(shape,dtype=dtype,device='cuda')
    frame.morton=alloc(n,torch.long)
    info=getattr(m,'info',None)
    if info is not None and getattr(frame.opt,'oblique',0.):
        frame.position_metric=alloc((22,n))
        check(lib.projectedMoments(n,m.ptrs,addr(info),addr(frame.position_metric),frame.opt.oblique))
        info=frame.position_metric
    check(lib.snapXYZ(n,m.ptrs,C.byref(params),addr(frame.morton),addr(info) if info is not None else None,
                      getattr(frame.opt,'prior',.085)))
    frame.labels=alloc(n,torch.int)
    frame.book=alloc((k,21),torch.uint8)
    if frame.opt.visible:
        return angular(frame,m,alloc)
    x=alloc((n,32),torch.half)
    weight=alloc(n)
    code=alloc((k,32),torch.half)
    bias=alloc(k)
    totals=alloc((k,32))
    info=getattr(m,'info',None)
    check(lib.snapSH(n,m.ptrs,k,frame.opt.ksteps,addr(frame.labels),addr(frame.book),addr(x),addr(weight),addr(code),addr(bias),
                     addr(totals),addr(info) if info is not None else None,frame.opt.compensate))

def shape(frame,m):
    opt=frame.opt
    out=torch.empty((5,m.n),device='cuda',dtype=torch.int32)
    pool=torch.empty((m.n,16),device='cuda')
    info=getattr(m,'info',None)
    limits=getattr(opt,'cover',())
    fit=lib.snapCohortShape if limits else lib.snapShape
    check(fit(m.n,m.ptrs,C.byref(frame.params),addr(out),addr(pool),addr(info) if info is not None else None,
                        opt.joint+(opt.group<<8),opt.rotation_price,opt.stabilizer,*limits))
    frame.codes=out
    frame.scales=out[:3]
    frame.a=out[3].byte()
    frame.rot=out[4]
    frame.bits=torch.full_like(frame.rot,frame.rotprec)
    if hasattr(frame,'source_xyz'):
        frame.detail_pool=pool
        if frame.rotprec>=1<<26:
            # Training used an estimate before rounding the shapes. Match
            # each centre to the exact spacing inferred by the decoder.
            info=getattr(frame,'position_metric',info)
            check(lib.adaptXYZ(m.n,addr(m.params[0]),addr(frame.source_xyz),addr(out),
                               C.byref(frame.params),addr(frame.morton),
                               addr(info) if info is not None else None,getattr(opt,'prior',.085)))

lib.ordered.argtypes=[i,i,p,p,p,p,i,p,p]
lib.sortedColor.argtypes=[i,p,p,p,f,f]
def ordered(frame,keys,ids):
    n=keys.numel()
    fields=torch.empty(9,n,dtype=torch.uint8,device='cuda')
    raw=torch.empty(2,n,dtype=torch.long,device='cuda')
    check(lib.ordered(frame.n,n,addr(keys),addr(ids),addr(frame.codes),addr(frame.labels),frame.rotprec,
                      addr(fields),addr(raw)))
    return fields.cpu().numpy(),raw.cpu().numpy()

def color_tensor(dc,ids,ys,cs):
    assert dc.stride()==(4,1)
    cols=torch.empty(3,len(ids),device=dc.device,dtype=torch.uint8)
    check(lib.sortedColor(len(ids),addr(ids),addr(dc),addr(cols),ys,cs))
    return cols

def color(dc,ids,ys,cs):
    return color_tensor(dc,ids,ys,cs).cpu().numpy()

lib.selectBudget.argtypes=[i,p,p,p,i,p,p,p,f,f,f,f]
lib.changePeak.argtypes=[i,p,f]
def select(m,take,effect,last,mix,memory,bias,align=0.):
    order=torch.empty(take,dtype=torch.int,device='cuda')
    weights=torch.empty(take,device='cuda')
    scratch=torch.empty((4,m.n),dtype=torch.int,device='cuda')
    check(lib.selectBudget(m.n,m.ptrs,addr(effect) if effect is not None else None,addr(last) if last is not None else None,
                           take,addr(order),addr(weights),addr(scratch),mix,memory,bias,align))
    return order,weights

def change_peak(m,factor):
    check(lib.changePeak(m.n,m.ptrs,factor))

lib.snapVisible.argtypes=[i,p,i,i]+[p]*7+[f]*5
lib.snapBalanced.argtypes=lib.snapVisible.argtypes
lib.snapProgressive.argtypes=lib.snapVisible.argtypes+[f,i,i]
def angular(frame,m,alloc):
    n,k,opt=m.n,frame.k,frame.opt
    assert m.info.shape==(137,n)
    scale=1./max(1.e-5,float(m.info[0].mean()))
    x=alloc((n,144),torch.half)
    book=alloc((k,144),torch.half)
    totals=alloc((k,144))
    freq=alloc(1)
    # The high-rate residual dictionary and single-rate control retain
    # their original sampling policy.
    shared=os.environ.get('PRODUCT_MODE')=='progressive' and opt.price>0.
    fit=lib.snapProgressive if shared else lib.snapBalanced if getattr(opt,"balanced",False) else lib.snapVisible
    limits=getattr(opt,'cover',(0.,0,0)) if shared else ()
    check(fit(n,m.ptrs,k,opt.ksteps,addr(frame.labels),addr(frame.book),addr(x),
          addr(book),addr(totals),addr(freq),addr(m.info),scale,opt.ridge,opt.shrink,opt.price,opt.compensate,*limits))
