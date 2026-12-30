"""Build the inference kernels once for the playback GPU."""
import os
from pathlib import Path
import subprocess
import sysconfig

import pybind11


root = Path(__file__).resolve().parent
cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
output = root / "gaussian_renderer" / ("_splat" + sysconfig.get_config_var("EXT_SUFFIX"))
subprocess.run([
    str(cuda / "bin/nvcc"), "-std=c++17", "-O3", "--use_fast_math", "-shared",
    "-gencode", "arch=compute_89,code=sm_89", "-gencode", "arch=compute_89,code=compute_89",
    "-Xcompiler=-fPIC,-fvisibility=hidden", "-I" + pybind11.get_include(),
    "-I" + sysconfig.get_path("include"),
    "-I" + str(root / "submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer"),
    str(root / "gaussian_renderer/inference.cu"), "-o", str(output),
], check=True)
