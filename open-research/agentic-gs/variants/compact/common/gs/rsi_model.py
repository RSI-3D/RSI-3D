"""Fixed Gaussian geometry and camera-conditioned appearance.

Use fit for measured delivery and prepare for drawing. The two paired
helpers exist solely for unscored single-fit comparisons.
"""
from rsi_package import package

# Both legacy and compact omit the residual field. For field packages
# use precision 248 for expanded, 98 for native or 57 for quantized.
layout = "field"
precision = 57
compress_grid = True
# 0: opponent-color detail, 1: horizontal and vertical gradients.
# 2: adaptive pair of zero-mean 2x2 functions.
# 3: three Walsh terms share a fitted range bit.
slopes = 3


def optimize(ctx, reference, field=False, complete_pair=False):
    from train import training, fit_until
    from native import finish_model
    if field:
        from radiometry import solve, library
        library()
    engine, strength = training(ctx, field, slopes)
    # Quaternion length carries camera calibration, as in the original PLY.
    finish_model(engine, strength, int(reference), True)
    if field:
        solve(ctx, engine, strength, slopes, None if complete_pair else ctx.start+fit_until)
    return engine


def expanded(engine):
    import torch
    pos, scale, quat, dc, sh = engine.params
    rgb = engine.radiance[:engine.n].flatten(1)
    rows = torch.cat((pos[:, :3], torch.zeros_like(pos[:, :3]), dc[:, :3],
                      rgb, pos[:, 3:], scale[:, :3], quat), dim=1)
    return package({"splats": rows}, counts="splats")


def quantized(engine):
    import torch
    from native import addr, lib
    xyz = torch.empty((3, engine.n), device="cuda")
    attr = torch.empty((12, engine.n), device="cuda", dtype=torch.float16)
    codes = torch.empty((21, engine.n), device="cuda", dtype=torch.int8)
    lib.encodeSmallCUDA.restype = None
    lib.encodeSmallCUDA(engine.ptrs, engine.n, addr(xyz), addr(attr), addr(codes))
    return package({"xyz": xyz, "attributes": attr, "codes": codes}, counts={"xyz": 1})


def compact(engine):
    import torch
    from native import addr, lib
    g = torch.empty((14, engine.n), device="cuda", dtype=torch.float32)
    h = torch.empty((21, engine.n), device="cuda", dtype=torch.float16)
    lib.encodeSceneCUDA.restype = None
    lib.encodeSceneCUDA(engine.ptrs, engine.n, addr(g), addr(h))
    return package({"geometry": g, "sh": h}, counts={"geometry": 1})


def attach(result, engine, grid, mode):
    result["buffers"].update(grid=grid, bases=engine.bases, offsets=engine.offsets)
    result["metadata"].update(radius=float(engine.radius), slopes=int(mode),
                              revisits=engine.revisits, detail=engine.detail,
                              spectrum=engine.spectrum)
    return result


def fit(ctx):
    import compress
    return compress.fit(ctx)


def original_fit(ctx):
    if layout == "legacy":
        return expanded(optimize(ctx, True))
    if layout == "compact":
        return compact(optimize(ctx, False))
    if compress_grid:
        from coding import encode
    engine = optimize(ctx, precision == 248, True)
    pack = {57: quantized, 98: compact, 248: expanded}[precision]
    result = attach(pack(engine), engine, engine.grid, slopes)
    if compress_grid:
        return encode(result)
    return result


def fit_pair(ctx):
    """Expand and repack the exact same Gaussian and camera fields."""
    # The unscored packaging check covers every coefficient of the
    # complete field even if the local profiler has a cold startup.
    engine = optimize(ctx, True, True, complete_pair=True)
    from coding import encode
    return (attach(expanded(engine), engine, engine.grid, slopes),
            encode(attach(compact(engine), engine, engine.grid, slopes)))


def allocation_pair(ctx, control=2, treatment=3):
    """Unscored matched comparison. Freeze once and encode both bases
    over the complete, identical set of observations, with no cutoff.
    Disable entropy coding for this test to enforce equal byte counts.
    Both defaults use the same six-bit mean and the same color detail.
    """
    from train import training
    from native import finish_model
    from radiometry import solve
    reference = precision == 248
    engine, strength = training(ctx, True, slopes)
    finish_model(engine, strength, int(reference), True)
    pack = {57: quantized, 98: compact, 248: expanded}[precision]
    results = []
    for mode in (control, treatment):
        engine.grid.fill_(-128)
        solve(ctx, engine, strength, mode, None)
        results.append(attach(pack(engine), engine, engine.grid.clone(), mode))
    return tuple(results)


def canonical(pkg):
    result = decoded_rows(pkg)
    if "bases" in pkg.buffers:
        from coding import decode
        result["buffers"].update(grid=decode(pkg),bases=pkg.buffers["bases"],offsets=pkg.buffers["offsets"])
        result["metadata"].update({k:v for k,v in pkg.metadata.items() if k!="grid_shape"})
    return result


def decoded_rows(pkg):
    import torch
    import ctypes as ct
    from rsi_renderer import library
    if "splats" in pkg.buffers:
        return package({"splats": pkg.buffers["splats"]}, counts="splats")
    if "xyz" in pkg.buffers:
        attr = pkg.buffers["attributes"].float()
        g = torch.cat((pkg.buffers["xyz"], attr[:11]), dim=0)
        h = (pkg.buffers["codes"].float() * (attr[11] * (1/127))).half()
    else:
        g, h = pkg.buffers["geometry"], pkg.buffers["sh"]
    n = g.size(1)
    rest = torch.empty((45, n), device="cuda", dtype=torch.float32)
    decode = library().decodeSHCUDA
    decode.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    decode.restype = None
    decode(torch.cuda.current_stream().cuda_stream, n, h.data_ptr(), rest.data_ptr())
    rows = torch.cat((g[:3], torch.zeros_like(g[:3]), g[11:14], rest,
                      g[3:11]), dim=0).T.contiguous()
    return package({"splats": rows}, counts="splats")


def prepare(pkg):
    import torch
    from rsi_package import legacy_model
    import rsi_renderer
    model = legacy_model(decoded_rows(pkg)["buffers"]["splats"])
    return rsi_renderer.prepare(model, None, torch.zeros(3, device="cuda"), 0.5, pkg)


def prepare_files(root, info):
    import independent
    return independent.prepare((root/'data.bin').read_bytes())[1]

def warmup_render():
    import direct, layers, entropy
    direct.ren.library()
    entropy.native()
    # Dispatch CUDA on a small synthetic packet, before opening any file.
    # The CUDA modules and tensor operations are common to all clients.
    import rd_codec, relight, motion, tone, lod
    import numpy as np
    import zlib
    import torch
    with torch.inference_mode():
        n=128
        bits=direct.Parameters(0.,0.,3.,1.,.0004,.18,1.,.012,.011,24.,1.,-1,27)
        a=torch.zeros(10,n,dtype=torch.uint8,device='cuda')
        a[1].fill_(55)
        a[4].fill_(12)
        a[5:8].fill_(128)
        keys=torch.zeros(2,n,dtype=torch.int64,device='cuda')
        keys[0].fill_(7<<54)
        book=torch.full((1,21),128,dtype=torch.uint8,device='cuda')
        obj=direct.setup(n,bits,1,a,keys,book,0.)
        # Exercise the same motion, direction and display operations as
        # a normal client. All buffers are synthetic and local to this call.
        nv=16
        cameras=np.zeros((nv,16),np.int8)
        cameras[:,:6].view('<i2')[:,0]=(np.arange(nv)-8)*1024
        cameras[:,6]=127
        cameras[:,11]=127
        zero=zlib.compress(bytes(nv*56))
        meta=motion.header.pack(56,len(zero))+zero+bytes(tone.size)
        lens=direct.Parameters()
        lens.unit=.72
        direct.calibrate(obj,cameras,lens,12,meta,0)
        lod.adjust(obj,1.47)
        width,height=64,48
        spec=relight.Spec(nv,height,width,4,.42,.28)
        pose=np.zeros((nv,10),np.int8)
        pose[:,6:].view('<i2')[:]=3072
        header=bytes(relight.HEADER.size)+pose.tobytes()
        gain=-(768*4096+1024)
        field=(spec,width,height,.95,1.96,gain,np.zeros((1,2),np.int32))
        relight.attach(obj,header,obj.bases.cpu().numpy(),decoded=field)
        direct.initialize_draw(obj,torch.zeros(3,device='cuda'))
