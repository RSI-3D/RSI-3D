import concurrent.futures
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
import torch
from torch.utils.cpp_extension import include_paths, library_paths


def build(out_dir=None):
    root = Path(__file__).resolve().parent
    gr = root / "gaussian_renderer"
    src_cu = gr / "_fast_kernels.cu"
    src_cpp = gr / "_fast_bind.cpp"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    if out_dir is None:
        out_path = gr / f"_fast_scaffold{ext_suffix}"
    else:
        out_path = Path(out_dir) / f"_fast_scaffold{ext_suffix}"
        out_path.parent.mkdir(parents=True, exist_ok=True)

    py_inc = sysconfig.get_path("include")
    incs = include_paths(cuda=True) + [py_inc, str(gr)]
    libs = library_paths(cuda=True)
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)

    with tempfile.TemporaryDirectory() as tmp:
        obj_cu = str(Path(tmp) / "kernels.o")
        obj_cpp = str(Path(tmp) / "bind.o")

        nvcc_cmd = [
            "nvcc",
            "-O3",
            "-std=c++17",
            "-gencode=arch=compute_89,code=sm_89",
            "--expt-relaxed-constexpr",
            "-Xcompiler", "-fPIC,-O3",
            "-I", str(gr),
            "-c", str(src_cu),
            "-o", obj_cu,
        ]
        cpp_cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-Wno-deprecated-declarations",
            "-DTORCH_EXTENSION_NAME=_fast_scaffold",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
            "-c", str(src_cpp),
            "-o", obj_cpp,
        ]
        for inc in incs:
            cpp_cmd.extend(["-I", inc])

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(subprocess.check_call, nvcc_cmd)
            f2 = ex.submit(subprocess.check_call, cpp_cmd)
            f1.result()
            f2.result()

        link_cmd = [
            "g++",
            "-shared",
            obj_cu,
            obj_cpp,
            "-o", str(out_path),
        ]
        for lib in libs:
            link_cmd.extend(["-L", lib, f"-Wl,-rpath,{lib}"])
        link_cmd.extend([
            "-lc10",
            "-lc10_cuda",
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-ltorch_python",
            "-lcudart",
        ])
        subprocess.check_call(link_cmd)
    print(f"Built {out_path} ({out_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else None
    build(out_dir)
