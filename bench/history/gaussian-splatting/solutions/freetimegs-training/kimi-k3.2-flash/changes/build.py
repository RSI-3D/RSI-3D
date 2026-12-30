# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Offline builder for fused regularization kernels and optimized FastGS rasterizer."""
import importlib.util
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from torch.utils.cpp_extension import load


def find_glm_dir():
    for entry in sys.path:
        if not entry:
            continue
        cand = Path(entry) / "third_party" / "glm"
        if (cand / "glm" / "glm.hpp").is_file():
            return str(cand)
    try:
        spec = importlib.util.find_spec("diff_gaussian_rasterization_fastgs")
        if spec and spec.origin:
            base = Path(spec.origin).resolve().parent.parent
            cand = base / "third_party" / "glm"
            if (cand / "glm" / "glm.hpp").is_file():
                return str(cand)
    except Exception:
        pass
    return None


def main():
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    os.environ["MAX_JOBS"] = os.environ.get("FTGS_BUILD_MAX_JOBS", "8")
    here = Path(__file__).resolve().parent

    fast_cu = here / "ftgs_fast.cu"
    if not fast_cu.is_file():
        fast_cu = Path("/source/ftgs_fast.cu")
    fast_out = Path(os.environ.get("FTGS_BUILD_OUT", "/source/ftgs_build"))
    fast_out.mkdir(parents=True, exist_ok=True)

    rs = here / "raster_src"
    if not rs.is_dir():
        rs = Path("/source/raster_src")
    raster_out = Path(os.environ.get("FTGS_RASTER_BUILD_OUT", "/source/ftgs_raster_build"))
    raster_out.mkdir(parents=True, exist_ok=True)

    raster_sources = [
        str(rs / "cuda_rasterizer/rasterizer_impl.cu"),
        str(rs / "cuda_rasterizer/forward.cu"),
        str(rs / "cuda_rasterizer/backward.cu"),
        str(rs / "cuda_rasterizer/adam.cu"),
        str(rs / "rasterize_points.cu"),
        str(rs / "ext.cpp"),
    ]
    inc = [str(rs)]
    glm_local = here / "glm_inc"
    if not glm_local.is_dir():
        glm_local = Path("/source/glm_inc")
    if glm_local.is_dir():
        inc.append(str(glm_local))
    else:
        glm = find_glm_dir()
        if glm:
            inc.append(glm)

    def build_fast():
        return load(
            name="ftgs_fast",
            sources=[str(fast_cu)],
            build_directory=str(fast_out),
            extra_cuda_cflags=["-O3"],
            extra_cflags=["-O3"],
            with_cuda=True,
            is_python_module=False,
            verbose=False,
        )

    def build_raster():
        return load(
            name="ftgs_raster",
            sources=raster_sources,
            build_directory=str(raster_out),
            extra_include_paths=inc,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            is_python_module=True,
            verbose=False,
        )

    with ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(build_fast)
        f2 = ex.submit(build_raster)
        f1.result()
        f2.result()
    print("Built ftgs_fast and ftgs_raster", flush=True)


if __name__ == "__main__":
    main()
