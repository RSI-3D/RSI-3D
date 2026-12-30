"""Ultra-fast offline parallel builder for libfastgs_cuda.so (pure C ABI, zero torch headers!)."""

import os
import subprocess
import tempfile
import shutil
import time
from concurrent.futures import ThreadPoolExecutor


def detect_arch():
    # Fast nvidia-smi query (avoids 1.0s `import torch` during build!)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0].strip()
        maj, min_ = out.split(".")
        return f"sm_{maj}{min_}"
    except Exception:
        return "sm_89"


def find_cuda():
    for d in [os.environ.get("CUDA_HOME"), "/usr/local/cuda", "/usr/local/cuda-12.6", "/usr/local/cuda-12.1"]:
        if d and os.path.isfile(os.path.join(d, "bin", "nvcc")):
            return d
    nv = shutil.which("nvcc")
    if nv:
        return os.path.dirname(os.path.dirname(os.path.realpath(nv)))
    return "/usr/local/cuda"


def main():
    t0 = time.perf_counter()
    root = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(root, "fastgs_cuda_src")
    out_so = os.path.join(root, "libfastgs_cuda.so")

    arch = detect_arch()
    cuda_home = find_cuda()
    nvcc = os.path.join(cuda_home, "bin", "nvcc")
    cuda_inc = os.path.join(cuda_home, "include")
    cuda_lib = os.path.join(cuda_home, "lib64")
    cxx = os.environ.get("CXX", "g++")

    cu_files = [
        "preprocess.cu",
        "render_fwd.cu",
        "render_bwd.cu",
        "fused_ops.cu",
        "rasterizer_host.cu",
        "cub_sort.cu",
    ]
    cpp_files = ["c_api.cpp"]

    tmpdir = tempfile.mkdtemp(prefix="fastgs_build_")
    try:
        cmds = []
        objs = []
        for fn in cu_files:
            src = os.path.join(src_dir, fn)
            obj = os.path.join(tmpdir, fn + ".o")
            objs.append(obj)
            cmds.append([
                nvcc, "-c", src, "-o", obj,
                "-O3", "--use_fast_math", "-std=c++17",
                f"-arch={arch}",
                "-Xcompiler", "-fPIC,-O3",
                "-I", src_dir,
            ])
        for fn in cpp_files:
            src = os.path.join(src_dir, fn)
            obj = os.path.join(tmpdir, fn + ".o")
            objs.append(obj)
            cmds.append([
                cxx, "-c", src, "-o", obj,
                "-O3", "-std=c++17", "-fPIC",
                "-I", cuda_inc,
                "-I", src_dir,
            ])

        def run_one(cmd):
            ts = time.perf_counter()
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"Compile failed: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            print(f"  {os.path.basename(cmd[2])}: {time.perf_counter() - ts:.2f}s")

        with ThreadPoolExecutor(max_workers=len(cmds)) as ex:
            list(ex.map(run_one, cmds))

        link_cmd = [cxx, "-shared", "-o", out_so, *objs, f"-L{cuda_lib}", "-lcudart"]
        res = subprocess.run(link_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Link failed:\n{res.stderr}")
        print(f"Built {out_so} ({arch}) in {time.perf_counter() - t0:.2f}s")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
