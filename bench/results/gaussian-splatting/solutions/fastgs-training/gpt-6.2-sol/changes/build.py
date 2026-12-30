import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent


def build_kernels(output):
    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    rasterizer = ROOT / "submodules" / "diff-gaussian-rasterization_fastgs"
    cuda_sources = rasterizer / "cuda_rasterizer"
    compiler = [
        str(cuda_home / "bin/nvcc"), "-O3", "-std=c++17", "-arch=sm_89",
        "-Xcompiler=-fPIC", "-I" + str(cuda_sources),
    ]
    sources = [
        ROOT / "utils" / "optimizer.cu", ROOT / "utils" / "photometric.cu", ROOT / "utils" / "training_rasterizer.cu",
        *(cuda_sources / name for name in ("rasterizer_impl.cu", "forward.cu", "backward.cu")),
    ]
    with tempfile.TemporaryDirectory(prefix="fastgs-build-") as temporary:
        objects = [Path(temporary) / f"{source.stem}.o" for source in sources]

        def compile_source(pair):
            source, obj = pair
            subprocess.run([*compiler, "-c", str(source), "-o", str(obj)], check=True)

        workers = min(4, len(os.sched_getaffinity(0)), len(sources))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(compile_source, zip(sources, objects)))
        subprocess.run([
            compiler[0], "--shared", *(str(obj) for obj in objects), "-o", str(output),
        ], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "fastgs_kernels.so")
    build_kernels(parser.parse_args().output)
