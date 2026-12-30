# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Build the lightweight relocation kernel for the assigned Ada GPU."""

import os
from pathlib import Path
import subprocess

from build_ffi import build_native


def main():
    root = Path(__file__).resolve().parent
    nvcc = Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc" if "CUDA_HOME" in os.environ else "nvcc"
    subprocess.run(
        [
            str(nvcc), "-O3", "--use_fast_math", "-std=c++17", "-arch=sm_89",
            "-Xcompiler=-fPIC", "--shared", str(root / "relocation_cuda.cu"),
            "-o", str(root / "relocation_cuda.so"),
        ],
        check=True,
    )
    build_native(root)


if __name__ == "__main__":
    main()
