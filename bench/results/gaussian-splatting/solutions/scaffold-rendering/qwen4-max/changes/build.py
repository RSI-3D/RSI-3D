import os
import shutil
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

source = Path(__file__).resolve().parent
root = source / "submodules" / "diff-gaussian-rasterization"
build = Path("/cache/scaffold-raster-build")
build.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MAX_JOBS", "4")
module = load(
    name="_C",
    sources=[
        str(root / "cuda_rasterizer" / "rasterizer_impl.cu"),
        str(root / "cuda_rasterizer" / "forward.cu"),
        str(root / "cuda_rasterizer" / "backward.cu"),
        str(root / "rasterize_points.cu"),
        str(root / "ext.cpp"),
    ],
    extra_include_paths=[str(root / "third_party" / "glm")],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    build_directory=str(build),
    verbose=False,
)
target = root / "diff_gaussian_rasterization" / "_C.so"
shutil.copy2(module.__file__, target)
print(target)
