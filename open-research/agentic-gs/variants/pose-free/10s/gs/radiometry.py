"""Last solve of the angular appearance coefficients, at fixed geometry."""
import ctypes as ct
import time
import torch

from rsi_renderer import library, Field, Tune, tune, support




def solve(ctx, engine, strength, slopes, deadline):
    from train import log
    t = time.perf_counter()
    if deadline is not None and t>=deadline:
        # The angular grid starts at the no-correction code.
        return
    stream = torch.cuda.current_stream().cuda_stream
    lib = library()
    p,i = ct.c_void_p,ct.c_int
    lib.packNativeCUDA.argtypes = [p,i]+[p]*8
    lib.fitCUDA.argtypes = [p,i,i,i,Tune]+[p]*4+[i,i,p,ct.c_float]
    lib.fitCUDA.restype = None
    n = engine.n
    def alloc(*shape, dtype=torch.float32):
        return torch.empty(shape,device='cuda',dtype=dtype)
    pos,cov = alloc(n,4),alloc(n,8)
    sh = alloc((n+31)//32*32,48,dtype=torch.int8)
    params = [v.data_ptr() for v in engine.params]
    buf = (pos.data_ptr(),cov.data_ptr(),sh.data_ptr())
    err = lib.packNativeCUDA(stream,n,*params,*buf)
    if err:
        raise RuntimeError(f'packNative failed ({err})')
    nt = max(((v.image.size(2)+15)//16)*((v.image.size(1)+15)//16) for v in ctx.views)
    size = max(v.image.shape[1]*v.image.shape[2] for v in ctx.views)
    projected,large = alloc(n,8),alloc(n*2,4,dtype=torch.int32)
    counts = alloc(3*nt+8+(n+31)//32,dtype=torch.int32)
    bins = alloc(nt+384,16384,dtype=torch.int64)
    out = alloc(size,4)
    work = (projected.data_ptr(),large.data_ptr(),counts.data_ptr(),bins.data_ptr(),out.data_ptr(),None)
    field = Field()
    field.n = -2  # Select the training variant of the forward kernel.
    field.iradius = 1./engine.radius
    field.tscale,field.tbias = 8.,-1.5
    opt = Tune.from_buffer_copy(tune)
    opt.linear *= strength
    opt.quartic *= strength
    opt.shared = 1.
    opt.variance = .26
    grid = engine.grid
    views,rows,cols,channels = grid.shape
    # Refit as many bases as the reserved period allows. Late bases
    # keep the no-correction code when the dense solve ends early.
    count = 0
    for j,v in enumerate(ctx.views):
        h,w=v.image.shape[1:]
        field.calibration=engine.source.data_ptr()+512*j
        err = lib.draw(stream,n,w,h,v.tanx,v.tany,support,opt,
                       v.matrix.data_ptr(),v.projection.data_ptr(),v.center.data_ptr(),None,
                       *buf,*work,field)
        if err:
            raise RuntimeError(f'Angular solve failed ({err})')
        lib.fitCUDA(stream,w,h,cols,opt,out.data_ptr(),v.image.data_ptr(),
                    engine.offsets.data_ptr()+16*j,grid.data_ptr()+channels*j*rows*cols,slopes,channels,
                    engine.registration[j].data_ptr(),engine.sample_shift)
        count += 1
        if count%4==0 and deadline is not None:
            torch.cuda.synchronize()
            if time.perf_counter()>=deadline:
                break
    if deadline is not None:
        torch.cuda.synchronize()
    log(f"angular {count}/{views} cost={time.perf_counter()-t:.5f} end={time.perf_counter()-ctx.start:.5f}")
