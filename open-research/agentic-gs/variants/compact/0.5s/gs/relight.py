"""Wavelet packet for the view-dependent residual estimated during training."""
import struct
import ctypes as C
from functools import lru_cache
import threading
from concurrent.futures import Future
import weakref
import math
import torch
import numpy as np
import entropy
import rsi_renderer as ren

# One row per camera. The grid transform operates on luma, red minus
# green and blue minus green. The header carries the transform scales.
PROGRESS=C.CFUNCTYPE(None,C.c_int)
HEADER=struct.Struct('<5H5f')
class Spec(C.Structure):
    _fields_=[(k,C.c_int) for k in ('n','h','w','levels')]+[(k,C.c_float) for k in ('chroma','falloff')]

@lru_cache(maxsize=1)
def native():
    l=ren.library()
    p,i=C.c_void_p,C.c_int
    l.waveAnalyze.argtypes=[p,p,p,p,p,i,i,p]
    l.waveSynthesize.argtypes=[p,p,p,p,i,p]
    l.uploadAtlas.argtypes=[p,p,i,i,p,p]
    l.estimateCoverage.argtypes=[p,i,p,p,i,p,i,i,i,C.c_float,C.c_float,p,p]
    return l

@lru_cache(maxsize=1)
def coder():
    l=entropy.native()
    p,i=C.c_void_p,C.c_int
    l.packLight.argtypes=[p,i,i,p,i]
    l.packBright.argtypes=[p,i,i,p,i]
    l.readBright.argtypes=[p,i,i,i,p]
    l.readLight.argtypes=[p,i,i,i,p]
    l.packSeries.argtypes=[p,i,i,i,p,p,p]
    l.packSeriesProgress.argtypes=[p,i,i,i,p,p,p,PROGRESS]
    return l

def check(status):
    if status:raise RuntimeError(('field CUDA',status))

def analyze(grid,spec,target,device=False):
    # Each pair consists of a flattened coefficient index and a float.
    # A histogram gives a conservative cut before the exact entropy pass.
    stream=torch.cuda.current_stream().cuda_stream
    scratch=torch.empty_like(grid)
    cap=target*2+1024
    hist=torch.empty(1026+(grid.numel()+1023)//1024,dtype=torch.int32,device='cuda')
    entries=torch.empty((cap,2),dtype=torch.int32,device='cuda')
    check(native().waveAnalyze(stream,C.byref(spec),grid.data_ptr(),scratch.data_ptr(),hist.data_ptr(),
                               target,cap,entries.data_ptr()))
    k=int(hist[1025])
    if not 0<=k<=cap:raise ValueError('bad coefficient count')
    if device:return entries[:k]
    return entries[:k].cpu().numpy()

def compress_bright(entries,volume,budget,device=False):
    """Code selected coefficients on-device, then transfer the exact prefix."""
    from flashsfm.lib import call
    n=len(entries)
    if n<1 or budget<6:raise ValueError("No selected lighting terms")
    dst=torch.empty(budget,dtype=torch.uint8,device=entries.device)
    work=torch.empty(2+(n+255)//256,dtype=torch.int32,device=entries.device)
    call("compress_light",entries,n,volume,dst,budget,work)
    size,err=work[:2].tolist()
    if err or not 6<=size<=budget:raise ValueError("Invalid high-rate lighting")
    return dst[:size] if device else dst[:size].cpu().numpy().tobytes()

def compress(entries,volume,budget):
    dst=np.empty(budget,np.uint8)
    size=coder().packLight(entries.ctypes.data,len(entries),volume,dst.ctypes.data,budget)
    if size<0:raise ValueError("wavelet packet too large")
    return dst[:size].tobytes()

def compress_series(entries,volume,budgets):
    budgets=np.asarray(budgets,dtype=np.int32)
    sizes=np.zeros_like(budgets)
    dst=np.empty(int(budgets.sum()),np.uint8)
    status=coder().packSeries(entries.ctypes.data,len(entries),volume,len(budgets),budgets.ctypes.data,
                              dst.ctypes.data,sizes.ctypes.data)
    if status:raise ValueError("wavelet partition failed")
    result=[]
    offset=0
    for length in sizes:
        result.append(dst[offset:offset+length].tobytes())
        offset+=length
    return result


class Pending:
    """Publish one packet at a time so point coding can overlap later cuts."""
    def __init__(self,entries,volume,budgets,header):
        self.results=[Future() for _ in budgets]
        self.worker=threading.Thread(target=self._run,args=(entries,volume,budgets,header))
        self.worker.start()

    def __getitem__(self,index):
        result=self.results[index].result()
        if index==len(self.results)-1:self.worker.join()
        return result

    def _run(self,entries,volume,budgets,header):
        try:
            budgets=np.asarray(budgets,dtype=np.int32)
            n=len(budgets)
            sizes=np.zeros_like(budgets)
            dst=np.empty(int(budgets.sum()),np.uint8)
            pos=0
            def publish(i):
                nonlocal pos,header
                length=int(sizes[i])
                packet=b''
                if length:
                    packet=header+dst[pos:pos+length].tobytes()
                    header=b''
                    pos+=length
                self.results[i].set_result(packet)
            @PROGRESS
            def ready(i):
                if i<n-1:publish(i)
            status=coder().packSeriesProgress(entries.ctypes.data,len(entries),volume,n,
                        budgets.ctypes.data,dst.ctypes.data,sizes.ctypes.data,ready)
            if status:raise ValueError("wavelet partition failed")
            for i,slot in enumerate(self.results):
                if not slot.done():publish(i)
        except Exception as exc:
            for slot in self.results:
                if not slot.done():slot.set_exception(exc)


def decompress(blob,spec):
    raw=np.frombuffer(blob,np.uint8)
    count=struct.unpack_from('<I',blob)[0]
    compact=bool(count & (1<<31))
    count&=(1<<31)-1
    volume=spec.n*3*spec.h*spec.w
    if not 0<count<=min(volume,5000000):raise ValueError('bad lighting packet')
    values=np.empty((count,2),np.int32)
    reader=coder().readBright if compact else coder().readLight
    size=reader(raw.ctypes.data,len(raw),volume,count,values.ctypes.data)
    if size!=count:raise ValueError('lighting decode failed')
    return values

def synthesize(entries,spec):
    grid=torch.empty((spec.n,3,spec.h,spec.w),device='cuda')
    buf=torch.empty_like(grid)
    src=torch.from_numpy(entries).to(device='cuda')
    stream=torch.cuda.current_stream().cuda_stream
    check(native().waveSynthesize(stream,C.byref(spec),grid.data_ptr(),buf.data_ptr(),len(entries),src.data_ptr()))
    return grid

def pose_data(views,shared):
    # Refine the right and forward axes from the basic exposure packet.
    axes=torch.stack([v.matrix for v in views])[:,:3,::2].transpose(1,2).reshape(-1,6)*127.
    fraction=((axes-axes.round())*254).round().clamp_(-127,127).to(torch.int8)
    if not shared:
        focal=axes.new_tensor([[.5/v.tanx,.5/v.tany] for v in views])
        focal=(focal*4096.).round().clamp_(1,32767).to(torch.int16)
        return torch.cat([fraction,focal.view(torch.int8)],dim=1).cpu().numpy().tobytes()
    # The solver estimates a common pinhole for these captures.
    v=views[0]
    if any(a.tanx!=v.tanx or a.tany!=v.tany for a in views):
        raise ValueError("Expected one shared intrinsic matrix")
    return fraction.cpu().numpy().tobytes()

def pose_decode(data,bases,h,w,intrinsics):
    if intrinsics is not None:
        v=intrinsics
        focal=np.array([[v.fx/v.width,v.fy/v.height]],dtype=np.float32)
        a=np.frombuffer(data,np.int8,count=len(bases)*6).reshape(-1,6)
    else:
        a=np.frombuffer(data,np.int8,count=len(bases)*10).reshape(-1,10)
        focal=a[:,6:].copy().view('<i2').astype(np.float32)/4096.
    delta=a[:,:6].astype(np.float32)/(127.*254.)
    b=bases.copy()
    def unit(v):
        return v/np.maximum(1.e-8,np.linalg.norm(v,axis=1,keepdims=True))
    right=unit(bases[:,:3]+delta[:,:3])
    forward=unit(bases[:,8:11]+delta[:,3:])
    up=unit(np.cross(forward,right))
    b[:,:3]=np.cross(up,forward)
    b[:,4:7]=up
    b[:,8:11]=forward
    b[:,3]=w*focal[:,0]
    b[:,7]=h*focal[:,1]
    b[:,11]=w*.5
    b[:,15]=h*.5
    return torch.from_numpy(b).to(device='cuda')

def profile(calibration,companded=False):
    """Infer exposure support using only the fitted training camera records."""
    n=len(calibration)//16
    if n<6:return 225.
    q=torch.from_numpy(np.frombuffer(calibration,np.int8).copy()).cuda().view(n,16)
    eye=q[:,:6].contiguous().view(torch.int16).float()*(1.1/28672)
    right=q[:,6:9].float()/127.
    front=q[:,9:12].float()/127.
    from rd_codec import decode_adjustments
    offsets=decode_adjustments(q[:,12:],companded)
    # The same camera metric as the render kernel, excluding the image
    # being predicted when measuring leave-one-out error.
    step=eye[:,None,:]-eye
    z=front[:,None,:]-front
    x=right[:,None,:]-right
    axial=(step*front[:,None,:]).sum(-1)
    dist=(step.square()+.255**2*(z.square()+.1*x.square())+.255*step*z).sum(-1)-.45*axial.square()
    dist.clamp_min_(0.).add_(1.e-7).fill_diagonal_(float('inf'))
    d,indices=dist.topk(5,dim=1,largest=False)
    power=eye.new_tensor([.08,.25,.45,.65,.9,1.25,1.65,2.29,3.3])
    weight=(d[:,:1]/d)[None].pow(power[:,None,None])
    weight/=weight.sum(-1,keepdim=True)
    pred=(offsets[indices][None]*weight[...,None]).sum(2)
    # The fourth offset multiplies a zero-centred tone and therefore
    # contributes less to image error than a constant colour shift.
    w=eye.new_tensor([.27,.51,.22,.051])
    xx=(pred.square()*w).sum((1,2)).clamp_min_(1.e-6)
    xy=(pred*offsets*w).sum((1,2))
    gain=(xy/xx).clamp_(0.,1.5)
    index=(gain*(2*xy-gain*xx)).argmax()
    support=.75*power+.25*.65
    strength=.3+.7*(1.45*gain+.18).clamp(.28,1.36)
    # In place of the scalar confidence parameter, negative
    # values carry two fixed-point controls at the original 4-byte cost.
    encoded=(strength*1024).round()*4096+(support*1024).round()
    return -int(encoded.gather(0,index.view(1))[0])


class Field:
    start=.695
    mix=.57
    amount=.955
    power=1.96
    gate=225.
    bandwidth=1.
    atlas=384
    chroma=.42
    falloff=.239
    def __init__(self,views,reserved):
        self.views=views
        n=len(views)
        self.count=[0]*n
        h,w=views[0].image.shape[-2:]
        self.aspect=h/w
        bw=160 if reserved<36000 else 224 if reserved<190000 else 288
        levels=4 if bw<224 else 5
        unit=1<<levels
        bw=unit*max(2,round(self.bandwidth*bw/unit))
        bh=unit*max(1,round(bw*self.aspect/unit))
        self.spec=Spec(n,bh,bw,levels,self.chroma,self.falloff)
        self.grid=None

    def collect(self,s,f,i):
        if f<self.start:return
        p=self.spec
        if self.grid is None:
            self.grid=torch.zeros((p.n,3,p.h,p.w),device='cuda')
        s.backup=self.grid.data_ptr()+12*i*p.h*p.w
        s.rows,s.cols,s.channels=p.h,p.w,-3
        s.basis=round(1000*self.mix) if self.count[i] else 1000
        if not self.count[i] and hasattr(self,'fade'):
            s.basis=round(1000*(1.-(1.-f)*self.fade))
        self.count[i]+=1

    def header(self,shared=False):
        p=self.spec
        w=self.atlas
        h=2*round(.5*self.aspect*w)
        return HEADER.pack(p.w,p.h,p.levels|(0x8000 if shared else 0),w,h,p.chroma,p.falloff,self.amount,self.power,self.gate)+pose_data(self.views,shared)

    def encode(self,budget):
        if self.grid is None:return b''
        header=self.header(shared=True)
        allowed=budget-len(header)
        if allowed<512:return b''
        if (allowed>375000 or getattr(self,'gpu_only',False)) and getattr(self,'fast',False):
            # Higher bit rates carry finer specular structure in the same
            # multi-view correction. No additional images reach the viewer.
            target=min(self.grid.numel()//2,round(.46*allowed))
            records=analyze(self.grid,self.spec,target,True)
            return header+compress_bright(records,self.grid.numel(),allowed)
        target=min(self.grid.numel()//5,round(.96*allowed))
        records=analyze(self.grid.clone(),self.spec,target)
        encoded=compress(records,self.grid.numel(),allowed)
        if not encoded:return b''
        return header+encoded

def parse_light(data,n,additional):
    bw,bh,levels,w,h,chroma,falloff,gain,power,gate=HEADER.unpack_from(data)
    pose_bytes=6*n if levels&0x8000 else 10*n
    levels &= 0x7fff
    if not (16<=bw<=512 and 16<=bh<=512 and 0<levels<=6 and (bw|bh)%(1<<levels)==0 and
            16<=w<=768 and w%16==0 and 2<=h<=768 and h%2==0):raise ValueError("invalid field shape")
    spec=Spec(n,bh,bw,levels,chroma,falloff)
    packet=memoryview(data)[HEADER.size+pose_bytes:]
    entries=decompress(packet,spec)
    if additional:
        entries=np.concatenate([entries]+[decompress(x,spec) for x in additional])
    return spec,w,h,gain,power,gate,entries


def attach(renderer,data,bases,additional=(),decoded=None,intrinsics=None):
    n=len(bases)
    if decoded is None:decoded=parse_light(data,n,additional)
    spec,w,h,gain,power,gate,entries=decoded
    grid=synthesize(entries,spec)
    shared=bool(struct.unpack_from('<H',data,4)[0]&0x8000)
    if shared and intrinsics is None:
        raise ValueError("Lighting field requires the AGS1 camera")
    renderer.bases=pose_decode(memoryview(data)[HEADER.size:],bases,h,w,intrinsics if shared else None)
    field=renderer.field
    field.bases=renderer.bases.data_ptr()
    field.rows=h
    field.cols=w
    import lighting
    opt=lighting.Options()
    opt.power=power
    opt.confidence=gate if gate>=0 else 225.
    opt.gain=gain
    opt.motion=0.
    opt.coherence=.21
    opt.level=.055
    opt.occlude=100.
    opt.direction=16.
    lighting.config(field,opt)
    renderer.atlas=renderer.alloc((n+15)//16,h,16,w,4,dtype=torch.int8)
    field.texture=lighting.texture(renderer,renderer.atlas)
    check(native().uploadAtlas(renderer.stream,C.byref(spec),w,h,grid.data_ptr(),renderer.atlas.data_ptr()))
    if gate>=0:
        # Nonnegative field controls express confidence as an inverse
        # variance. At the nominal precision use the original noise.
        field.light_noise*=225./max(1.,gate)
    if gate<0:
        if not -16777215<=gate<=-1:raise ValueError("invalid exposure controls")
        energy,power=divmod(int(-gate),4096)
        field.exposure=energy/1024.
        field.photo_power=power/1024.
        field.light_noise=.22
        field.light_power=.57
        field.occlude=-8.
        field.slack=.2
        scratch=torch.empty((n,h//2,w//2),device=renderer.device,dtype=torch.int32)
        check(native().estimateCoverage(renderer.stream,renderer.n,renderer.positions.data_ptr(),renderer.cov.data_ptr(),
                            n,renderer.bases.data_ptr(),2,w,h,math.log2(.34),field.iradius,
                            scratch.data_ptr(),renderer.atlas.data_ptr()))
