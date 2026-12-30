"""43-byte Gaussian core with fitted projective appearance coefficients."""

import ctypes as ct
from pathlib import Path
import torch
from rsi_package import package


def fit(ctx):
    from native import finish_model, lib, addr
    from train import training

    engine, strength = training(ctx)
    finish_model(engine, strength, 0, False, False)
    out = getattr(engine, "delivery", None)
    if out is None or out.shape[1] != engine.n:
        out = torch.empty((43, engine.n), dtype=torch.uint8, device="cuda")
    lib.encodeScene.restype = None
    lib.encodeScene(engine.ptrs, engine.n, addr(out), 2)
    compact = package({"code": out}, counts={"code": 1}, metadata={"variant": 22})
    engine.field.export(compact)
    return compact


def unpack(pkg):
    if "rows" in pkg.buffers:
        return pkg.buffers["rows"]
    code = pkg.buffers["code"]
    out = torch.empty((pkg.count, 62), device="cuda")
    lib = ct.CDLL(str(Path(__file__).with_name("fit.so")))
    lib.decodeScene.restype = None
    lib.decodeScene(
        ct.c_void_p(torch.cuda.current_stream().cuda_stream),
        ct.c_void_p(code.data_ptr()),
        pkg.count,
        ct.c_void_p(out.data_ptr()),
        2 if pkg.metadata["variant"] != 1 else 0,
    )
    return out


def prepare(pkg):
    import rsi_renderer
    from rsi_package import legacy_model

    model = legacy_model(unpack(pkg))
    return rsi_renderer.prepare(model, None, torch.zeros(3, device="cuda"), 0.5, pkg)
