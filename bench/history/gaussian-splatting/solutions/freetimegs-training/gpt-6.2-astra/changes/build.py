# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Compile lightweight training kernels into the submitted source tree."""

import os
import subprocess
from pathlib import Path


def build(output):
    source = Path(__file__).resolve().with_name("fit_kernels.cu")
    nvcc = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"
    subprocess.run([
        str(nvcc), "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
        "-gencode", "arch=compute_89,code=[sm_89,compute_89]",
        str(source), "-o", str(output),
    ], check=True)


if __name__ == "__main__":
    build(Path(__file__).resolve().with_name("fit_kernels.so"))
