# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Loader for compiled ftgs_fast_ops CUDA extension."""

import importlib.util
import os
from pathlib import Path

_MOD = None


def _load_so(so_path: Path):
    spec = importlib.util.spec_from_file_location("ftgs_fast_ops", str(so_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_fast_ops():
    global _MOD
    if _MOD is not None:
        return _MOD

    here = Path(__file__).resolve().parent
    so_path = here / "ftgs_fast_ops.so"
    if so_path.exists():
        _MOD = _load_so(so_path)
        return _MOD

    # Local dev fallback: build into TORCH_EXTENSIONS_DIR without polluting /work/src.
    build_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/cache/extensions")) / "ftgs_fast_ops_v2"
    cached_so = build_dir / "ftgs_fast_ops.so"
    sources = [
        here / "ops_loss.cu",
        here / "ops_lpips.cu",
        here / "ops_optim.cu",
        here / "raster_fwd.cu",
        here / "raster_bwd.cu",
        here / "bindings.cpp",
        here / "raster_common.cuh",
    ]
    newest_src = max(p.stat().st_mtime for p in sources)
    if not cached_so.exists() or cached_so.stat().st_mtime < newest_src:
        from ftgspp.train import build as _build
        _build.build(out_so_override=cached_so)
    _MOD = _load_so(cached_so)
    return _MOD
