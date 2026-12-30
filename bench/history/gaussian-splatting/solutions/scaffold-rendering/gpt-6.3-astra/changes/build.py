"""Build the inference rasterizer ahead of time, with no runtime codegen."""
from pathlib import Path
import subprocess

if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "gaussian_renderer"
    subprocess.run([
        "nvcc", "-std=c++17", "-O3", "--use_fast_math", "-Xcompiler=-fPIC",
        "-arch=sm_89", "--shared", "-cudart=shared",
        str(root / "inference.cu"), "-o", str(root / "inference.so"),
    ], check=True)
