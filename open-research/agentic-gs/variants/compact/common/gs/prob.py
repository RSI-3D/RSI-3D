"""Lossless context coding of all per-splat fields."""
from pathlib import Path
import ctypes as C
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=1)
def native():
    lib=C.CDLL(str(Path(__file__).resolve().with_name('libprob.so')))
    i,p=C.c_int,C.c_void_p
    lib.arithmetic.argtypes=[i,p,i,p,p,i,i,p,C.c_uint64]
    return lib

def process(mode,b,x,r,prec,base):
    n=x.shape[1]
    assert x.shape==(10,n) and r.shape==(2,n)
    off=np.empty(8,np.int32)
    m=native().arithmetic(mode,b.ctypes.data,b.size,x.ctypes.data,r.ctypes.data,n,prec,off.ctypes.data,base)
    if m<0:raise ValueError(('invalid context stream',m))
    return m,off

def encode_block(x,r,prec,base):
    x=np.ascontiguousarray(x,np.uint8)
    r=np.ascontiguousarray(r,np.int64)
    b=np.empty((32*x.shape[1]+8192,),np.uint8)
    size,off=process(1,b,x,r,prec,base)
    return b[:size].tobytes(),np.diff(off,prepend=0)

def decode_block(data,n,prec,base):
    x=np.zeros((10,n),np.uint8)
    r=np.zeros((2,n),np.int64)
    b=np.frombuffer(data,np.uint8)
    m,_=process(0,b,x,r,prec,base)
    return x,r,m


import struct
from concurrent.futures import ThreadPoolExecutor

# Independent partitions are always cut at the same indices. A partition
# carries the preceding Morton key so that it can be decoded in isolation.
block_size=196608
def slices(n):
    count=(n+block_size-1)//block_size
    return [slice(i*n//count,(i+1)*n//count) for i in range(count)]

def encode(x,r,prec):
    n=x.shape[1]
    if n<=block_size:return encode_block(x,r,prec,0)
    parts=slices(n)
    pos=np.cumsum((np.int64(1)<<x[0].astype(np.int64))+r[0]-1)
    bases=[int(pos[s.start-1]) if s.start else 0 for s in parts]
    def worker(pair):
        s,base=pair
        return encode_block(x[:,s],r[:,s],prec,base)
    with ThreadPoolExecutor(max_workers=4) as pool:
        blobs,counts=zip(*pool.map(worker,zip(parts,bases)))
    header=b''.join(struct.pack('<QI',a,len(b)) for a,b in zip(bases,blobs))
    total=np.sum(counts,axis=0)
    total[0]+=len(header)
    return header+b''.join(blobs),total

def decode(data,n,prec):
    if n<=block_size:return decode_block(data,n,prec,0)
    parts=slices(n)
    args=[]
    pos=len(parts)*12
    for i,s in enumerate(parts):
        base,length=struct.unpack_from('<QI',data,i*12)
        args.append((memoryview(data)[pos:pos+length],s.stop-s.start,prec,base))
        pos+=length
    with ThreadPoolExecutor(max_workers=4) as pool:
        x,r,size=zip(*pool.map(lambda a:decode_block(*a),args))
    if sum(size)+len(parts)*12!=pos:raise ValueError('Model size mismatch')
    return np.concatenate(x,axis=1),np.concatenate(r,axis=1),pos

def table(data,book,mode):
    fn=native().directionTable
    p,i=C.c_void_p,C.c_int
    fn.argtypes=[i,p,i,p,i]
    assert book.flags.c_contiguous and book.dtype==np.uint8
    n=fn(mode,data.ctypes.data,data.size,book.ctypes.data,len(book))
    if n<1:raise ValueError('Invalid dictionary bytes')
    return n

def pack_book(book,step):
    x=np.ascontiguousarray(((book.astype(np.int16)-128)//step+128).astype(np.uint8))
    raw=np.empty((x.size*4+1024,),np.uint8)
    length=table(raw,x,1)
    return bytes([step])+raw[:length].tobytes()

def read_book(data,k):
    step=data[0]
    book=np.zeros((k,21),np.uint8)
    length=table(np.frombuffer(data,np.uint8,offset=1),book,0)
    return ((book.astype(np.int16)-128)*step+128).astype(np.uint8),length+1
