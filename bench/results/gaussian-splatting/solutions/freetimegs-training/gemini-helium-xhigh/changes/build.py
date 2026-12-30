# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Fast parallel offline build script for FreeTimeGS CUDA extensions."""

import concurrent.futures
import os
import shutil
import subprocess
import time
from pathlib import Path


def build(out_so_override=None):
    t0 = time.time()
    src_dir = Path(__file__).resolve().parent
    out_so = Path(out_so_override) if out_so_override is not None else (src_dir / "ftgs_fast_ops.so")

    build_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/cache/extensions")) / "ftgs_fast_ops_v2"
    build_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from torch.utils.cpp_extension import include_paths, library_paths

    arch_env = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
    if not arch_env and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        arch_env = f"{major}.{minor}"
    archs = []
    for tok in arch_env.replace(";", " ").split():
        clean = tok.split("+")[0].replace(".", "")
        if clean.isdigit():
            archs.append(f"sm_{clean}")
    if not archs:
        archs = ["sm_89"]

    gencode = []
    for a in archs:
        gencode += ["-gencode", f"arch=compute_{a[3:]},code={a}"]

    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    nvcc = shutil.which("nvcc") or f"{cuda_home}/bin/nvcc"
    cxx = shutil.which("g++") or "g++"

    cu_files = [
        "ops_loss.cu",
        "ops_lpips.cu",
        "ops_optim.cu",
        "raster_fwd.cu",
        "raster_bwd.cu",
    ]
    cpp_file = "bindings.cpp"

    incs = [f"-I{src_dir}"]
    cuda_inc = f"{cuda_home}/include"
    if os.path.isdir(cuda_inc):
        incs.append(f"-I{cuda_inc}")

    torch_incs = [f"-I{p}" for p in include_paths(device_type="cuda")]
    cxx11_abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    py_inc = __import__("sysconfig").get_path("include")

    def compile_cu(name):
        src = src_dir / name
        obj = build_dir / (src.stem + ".o")
        cmd = [
            nvcc, "-c", str(src), "-o", str(obj),
            "-O3", "-std=c++17", "--expt-relaxed-constexpr",
            "--compiler-options", "-fPIC",
            *gencode, *incs,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc failed for {name}:\n{res.stderr}\n{res.stdout}")
        return obj

    def compile_cpp(name):
        src = src_dir / name
        obj = build_dir / (src.stem + ".o")
        cmd = [
            cxx, "-c", str(src), "-o", str(obj),
            "-O3", "-std=c++17", "-fPIC",
            f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}",
            '-DTORCH_EXTENSION_NAME=ftgs_fast_ops',
            f"-I{py_inc}", *incs, *torch_incs,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"g++ failed for {name}:\n{res.stderr}\n{res.stdout}")
        return obj

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cu_files) + 1) as ex:
        futs = [ex.submit(compile_cu, f) for f in cu_files]
        futs.append(ex.submit(compile_cpp, cpp_file))
        objs = [f.result() for f in futs]

    lib_dirs = library_paths(device_type="cuda")
    lib_flags = []
    for p in lib_dirs:
        lib_flags += [f"-L{p}", f"-Wl,-rpath,{p}"]
    cuda_lib = f"{cuda_home}/lib64"
    if os.path.isdir(cuda_lib):
        lib_flags += [f"-L{cuda_lib}", f"-Wl,-rpath,{cuda_lib}"]

    tmp_so = build_dir / "ftgs_fast_ops.so"
    link_cmd = [
        cxx, "-shared", *[str(o) for o in objs], "-o", str(tmp_so),
        *lib_flags,
        "-ltorch_python", "-ltorch", "-ltorch_cuda", "-lc10", "-lc10_cuda", "-lcudart",
    ]
    res = subprocess.run(link_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"link failed:\n{res.stderr}\n{res.stdout}")

    if out_so.resolve() != tmp_so.resolve():
        shutil.copy2(tmp_so, out_so)
    print(f"Built {out_so} ({out_so.stat().st_size} bytes) in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    build()
