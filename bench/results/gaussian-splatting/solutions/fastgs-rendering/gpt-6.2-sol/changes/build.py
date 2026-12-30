"""Build the standalone FastGS inference CUDA library."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "gaussian_renderer" / "_fastgs_cuda.so")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Use the CUDA toolkit supplied by the offline builder.
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        nvcc = str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc")
    rasterizer = root / "submodules" / "diff-gaussian-rasterization_fastgs"
    subprocess.run(
        [
            nvcc,
            "-O3",
            "-std=c++17",
            "-arch=sm_89",
            "-lineinfo",
            "--shared",
            "--cudart=static",
            "-Xcompiler=-fPIC",
            "-I" + str(rasterizer / "cuda_rasterizer"),
            str(root / "gaussian_renderer" / "inference.cu"),
            "-o",
            str(args.output),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
