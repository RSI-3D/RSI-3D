"""Quantized Gaussian core with three Walsh detail terms and entropy-coded residuals."""

from rsi_package import package

SLOPES = 3


def fit(ctx):
    from coding import encode
    from train import training, fit_until
    from native import finish_model
    from radiometry import solve, library

    library()
    engine, strength = training(ctx, True, SLOPES)
    finish_model(engine, strength, 0, True)
    solve(ctx, engine, strength, SLOPES, ctx.start + fit_until)
    return encode(attach(quantized(engine), engine, engine.grid, SLOPES))


def quantized(engine):
    import torch
    from native import addr, lib

    xyz = torch.empty((3, engine.n), device="cuda")
    attr = torch.empty((12, engine.n), device="cuda", dtype=torch.float16)
    codes = torch.empty((21, engine.n), device="cuda", dtype=torch.int8)
    lib.encodeSmallCUDA.restype = None
    lib.encodeSmallCUDA(engine.ptrs, engine.n, addr(xyz), addr(attr), addr(codes))
    return package({"xyz": xyz, "attributes": attr, "codes": codes}, counts={"xyz": 1})


def attach(result, engine, grid, mode):
    result["buffers"].update(grid=grid, bases=engine.bases, offsets=engine.offsets)
    result["metadata"].update(
        radius=float(engine.radius),
        slopes=int(mode),
        revisits=engine.revisits,
        detail=engine.detail,
        spectrum=engine.spectrum,
    )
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
        h = (pkg.buffers["codes"].float() * (attr[11] * (1 / 127))).half()
    else:
        g, h = pkg.buffers["geometry"], pkg.buffers["sh"]
    n = g.size(1)
    rest = torch.empty((45, n), device="cuda", dtype=torch.float32)
    decode = library().decodeSHCUDA
    decode.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    decode.restype = None
    decode(torch.cuda.current_stream().cuda_stream, n, h.data_ptr(), rest.data_ptr())
    rows = torch.cat((g[:3], torch.zeros_like(g[:3]), g[11:14], rest, g[3:11]), dim=0).T.contiguous()
    return package({"splats": rows}, counts="splats")


def prepare(pkg):
    import torch
    from rsi_package import legacy_model
    import rsi_renderer

    model = legacy_model(decoded_rows(pkg)["buffers"]["splats"])
    return rsi_renderer.prepare(model, None, torch.zeros(3, device="cuda"), 0.5, pkg)
