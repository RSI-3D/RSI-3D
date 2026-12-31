"""Directional and geometric enhancement symbols for earlier cohorts."""
from types import SimpleNamespace
import copy
import ctypes as C
import torch

ATOMS=256
BYTES=6
GAIN=.50


def prepare(frame,m,pool):
    import rounding
    from native import lib,addr
    # A second dictionary represents the part of the directional variation
    # lost to the shared low-rate book. Keep the geometry and base model
    # unchanged while computing these residuals.
    opt=copy.copy(frame.opt)
    opt.compensate=0.
    opt.price=0.
    opt.ksteps=4
    opt.ridge=.028
    def alloc(shape,dtype=torch.float32):
        return torch.empty(shape,dtype=dtype,device=m.params[0].device)
    h=(frame.source_sh-m.params[4]).mul_(GAIN)
    scratch_dc=m.params[3].clone()
    scratch=SimpleNamespace(n=m.n,info=m.info,ptrs=type(m.ptrs)(*m.ptrs))
    scratch.ptrs[3]=scratch_dc.data_ptr()
    scratch.ptrs[4]=h.data_ptr()
    entry=SimpleNamespace(k=ATOMS,opt=opt,book=alloc((ATOMS,21),torch.uint8),labels=alloc(m.n,torch.int32))
    rounding.angular(entry,scratch,alloc)
    error=alloc((m.n,4))
    p=C.c_void_p
    lib.refinementMeasure.argtypes=[C.c_int]+[p]*9
    rounding.check(lib.refinementMeasure(m.n,m.ptrs,C.byref(frame.params),addr(frame.source_xyz),
        addr(pool),addr(frame.codes),addr(m.info),addr(entry.labels),addr(entry.book),addr(error)))
    frame.correction=SimpleNamespace(book=entry.book,error=error)
    del frame.source_xyz,frame.source_sh


def encode(frame,dc,ids,color,ys,cs):
    import rounding
    from native import lib,addr
    p=C.c_void_p
    lib.refinementEncode.argtypes=[C.c_int,p,p,p,p,C.c_float,C.c_float,p]
    result=torch.empty(len(ids),BYTES,device=ids.device,dtype=torch.uint8)
    rounding.check(lib.refinementEncode(len(ids),addr(dc),addr(frame.correction.error),addr(ids),addr(color),
                                        ys,cs,addr(result)))
    return result.cpu().numpy().tobytes()
