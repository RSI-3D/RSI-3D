"""Compile the inference-only CUDA rasterizer without linking to libtorch."""
from pathlib import Path
import subprocess

if __name__ == '__main__':
    root = Path(__file__).resolve().parent / "gaussian_renderer"
    subprocess.check_call([
        "nvcc", "-O3", "--use_fast_math", "-std=c++17", "-arch=sm_89",
        "-Xcompiler=-fPIC", "--shared", str(root / "inference.cu"),
        "-o", str(root / "inference.so"),
    ])
