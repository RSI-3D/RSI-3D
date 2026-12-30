import os
from pathlib import Path
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
BUILD_DIR = Path(os.environ.get("FASTGS_BUILD_DIR", str(ROOT / "_fastgs_build")))
BUILD_DIR.mkdir(parents=True, exist_ok=True)
SUB = ROOT / "submodules" / "diff-gaussian-rasterization_fastgs"
os.environ.setdefault("MAX_JOBS", "4")

load(
    name="fastgs_infer",
    sources=[
        str(ROOT / "fastgs_infer" / "binding.cpp"),
        str(ROOT / "fastgs_infer" / "render.cu"),
        str(ROOT / "fastgs_infer" / "cub_wrap.cu"),
    ],
    extra_include_paths=[
        str(ROOT / "fastgs_infer"),
        str(SUB),
        str(SUB / "third_party" / "glm"),
    ],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
    build_directory=str(BUILD_DIR),
    verbose=True,
)
