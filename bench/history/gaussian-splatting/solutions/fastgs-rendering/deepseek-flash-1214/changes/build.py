"""Build the inference-only FastGS CUDA extension in place."""

import os
from pathlib import Path
import shutil

from torch.utils.cpp_extension import load


ROOT = Path(__file__).resolve().parent
BUILD_DIR = Path(
    os.environ.get("TORCH_EXTENSIONS_DIR", "/cache/extensions")
) / "fastgs_infer_build"
BUILD_DIR.mkdir(parents=True, exist_ok=True)

module = load(
    name="_fastgs_infer",
    sources=[
        str(ROOT / "fastgs_infer" / "infer_binding.cpp"),
        str(ROOT / "fastgs_infer" / "infer_ops.cu"),
    ],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    build_directory=str(BUILD_DIR),
    verbose=False,
)

target = ROOT / Path(module.__file__).name
shutil.copy2(module.__file__, target)
print(f"Built {target}")
