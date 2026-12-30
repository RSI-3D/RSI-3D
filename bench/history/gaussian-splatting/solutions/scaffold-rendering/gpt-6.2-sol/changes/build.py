import os
from pathlib import Path
import subprocess


def build(root, output):
    rasterizer = root / "submodules" / "diff-gaussian-rasterization"
    nvcc = Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc" if "CUDA_HOME" in os.environ else "nvcc"
    subprocess.run([
        str(nvcc), "-O3", "-std=c++17", "-arch=sm_89", "-lineinfo",
        "-shared", "-Xcompiler=-fPIC", "--cudart=static",
        "-I", str(rasterizer / "cuda_rasterizer"),
        str(root / "gaussian_renderer" / "fast_raster.cu"), "-o", str(output),
    ], check=True)


if __name__ == "__main__":
    source = Path(__file__).resolve().parent
    build(source, source / "gaussian_renderer" / "libscaffold_cuda.so")
