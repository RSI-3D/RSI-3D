from pathlib import Path
import shutil
import subprocess


def build():
    root = Path(__file__).resolve().parent
    source = root / "gaussian_renderer"
    raster = root / "submodules" / "diff-gaussian-rasterization"
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    subprocess.run([
        nvcc, "-std=c++17", "--use_fast_math", "-O3", "-arch=sm_89", "-shared",
        "-Xcompiler=-fPIC", "-I" + str(raster / "third_party" / "glm"),
        "-I" + str(raster / "cuda_rasterizer"),
        str(source / "inference.cu"), "-o", str(source / "scaffold_inference.so"),
    ], check=True)


if __name__ == "__main__":
    build()
