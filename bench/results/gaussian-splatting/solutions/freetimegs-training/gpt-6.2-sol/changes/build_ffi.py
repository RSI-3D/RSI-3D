# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Build the training FastGS kernels without the PyTorch C++ headers."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import subprocess

from build_raster import patched_raster


def build_native(root):
    package = importlib.util.find_spec("diff_gaussian_rasterization_fastgs")
    if package is None or package.origin is None:
        return
    vendor = Path(package.origin).resolve().parents[1]
    source = vendor / "cuda_rasterizer"
    if not (source / "backward.cu").is_file():
        return
    target = patched_raster(root, vendor)
    nvcc = Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc" if "CUDA_HOME" in os.environ else "nvcc"
    inputs = [
        root / "forward_entry.cu", root / "backward_entry.cu", target / "forward.cu",
        target / "rasterizer_impl.cu", target / "backward.cu",
    ]
    flags = [
        str(nvcc), "-O3", "-std=c++17", "-arch=sm_89", "-Xcompiler=-fPIC",
        "--expt-relaxed-constexpr", "-I", str(source), "-I", str(vendor / "third_party" / "glm"),
    ]

    def compile_file(input_file):
        output = target / input_file.with_suffix(".o").name
        subprocess.run([*flags, "-c", str(input_file), "-o", str(output)], check=True)
        return str(output)

    with ThreadPoolExecutor(max_workers=4) as pool:
        objects = list(pool.map(compile_file, inputs))
    subprocess.run([
        str(nvcc), "-arch=sm_89", "--shared", "-Xlinker=-Bsymbolic-functions",
        *objects, "-o", str(root / "ftgs_raster.so"),
    ], check=True)


if __name__ == "__main__":
    build_native(Path(__file__).resolve().parent)
