"""Lossless binary context coding of sparse multiscale coefficients."""
import numpy as np
import ctypes as C
from functools import lru_cache
import prob
@lru_cache(maxsize=1)
def library():
    lib=prob.native()
    i,p=C.c_int,C.c_void_p
    lib.wave.argtypes=[i,p,i,p,i,i,i,i]
    return lib

def _run(mode,data,x,n,h,w,depth):
    assert x.size==3*n*h*w and x.dtype==np.int8 and x.flags.c_contiguous
    length=library().wave(mode,data.ctypes.data,data.size,x.ctypes.data,n,h,w,depth)
    if length<1:raise ValueError('Bad wavelet stream '+str(length))
    return length

def encode(x,n,h,w,depth):
    b=np.empty(max(65536,3*x.size+100),dtype=np.uint8)
    size=_run(1,b,x,n,h,w,depth)
    return b[:size].tobytes()

def decode(packet,n,h,w,depth):
    x=np.zeros(n*3*h*w,np.int8)
    size=_run(0,np.frombuffer(packet,np.uint8),x,n,h,w,depth)
    if size!=len(packet):raise ValueError('Wavelet stream size mismatch')
    return x
