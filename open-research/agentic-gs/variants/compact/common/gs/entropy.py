"""Native stream coding helpers. The codec supplies dimensions and field widths."""
from pathlib import Path
import ctypes as C
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=1)
def native():
    lib=C.CDLL(str(Path(__file__).resolve().with_name('libentropy.so')))
    i,p=C.c_int,C.c_void_p
    lib.ans_compress.argtypes=[p,i,i,p,i,p]
    lib.ans_local.argtypes=lib.ans_compress.argtypes
    lib.ans_decompress.argtypes=[p,i,i,i,p]
    lib.raw_pack.argtypes=[p,p,i,p,i]
    lib.raw_unpack.argtypes=[p,i,p,i,p]
    return lib

def encode(x,local=False):
    x=np.ascontiguousarray(x,np.uint8)
    c,n=x.shape
    assert n>0
    out=np.empty((c*(n*2+1024),),np.uint8)
    sizes=np.empty(c,np.int32)
    fn=native().ans_local if local else native().ans_compress
    m=fn(x.ctypes.data,c,n,out.ctypes.data,out.size,sizes.ctypes.data)
    if m<0:raise ValueError('rANS overflow')
    return out[:m].tobytes(),sizes

def decode(x,c,n):
    x=np.frombuffer(x,np.uint8)
    a=np.empty((c,n),np.uint8)
    m=native().ans_decompress(x.ctypes.data,x.size,c,n,a.ctypes.data)
    if m<0:raise ValueError('Invalid rANS frame')
    return a,m

def pack(values,widths):
    v=np.ascontiguousarray(values,np.int64)
    w=np.ascontiguousarray(widths,np.uint8)
    assert v.size==w.size
    out=np.empty((int(w.sum())+7)//8,np.uint8)
    m=native().raw_pack(v.ctypes.data,w.ctypes.data,w.size,out.ctypes.data,out.size)
    if m!=out.size:raise ValueError('Raw bit overflow')
    return out.tobytes()

def unpack(x,widths):
    x=np.frombuffer(x,np.uint8)
    w=np.ascontiguousarray(widths,np.uint8)
    out=np.empty(w.shape,np.int64)
    m=native().raw_unpack(x.ctypes.data,x.size,w.ctypes.data,w.size,out.ctypes.data)
    if m!=x.size:raise ValueError(('Invalid raw frame',m,x.size))
    return out

def read_geometry(buf,a,ex):
    x=np.frombuffer(buf,np.uint8)
    out=np.empty((2,a.shape[1]),np.int64)
    fn=native().read_geometry
    fn.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_int,C.c_void_p]
    m=fn(x.ctypes.data,x.size,a.ctypes.data,a.shape[1],ex,out.ctypes.data)
    if m<0:raise ValueError("bad geometry")
    return out,m

def restore_keys(fields,raw,k):
    fn=native().restore_keys
    fn.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p]
    if fn(fields.ctypes.data,fields.shape[1],k,raw.ctypes.data):
        raise ValueError("Invalid Gaussian fields")

def reorder(planes,book):
    hi,lo=planes[5:7]
    dest=np.empty_like(book)
    fn=native().order_book
    p=C.c_void_p
    fn.argtypes=[p,p,C.c_int,p,C.c_int,p]
    used=fn(hi.ctypes.data,lo.ctypes.data,len(hi),book.ctypes.data,len(book),dest.ctypes.data)
    if used<1:raise ValueError('Invalid dictionary')
    return dest[:used].tobytes()
