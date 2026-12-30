"""Build the fast CUDA inference rasterizer extension into /source/gaussian_renderer/."""

import concurrent.futures
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import torch
import torch.utils.cpp_extension as ce


def _run(cmd):
    subprocess.run(cmd, check=True)


def build(out_dir=None):
    root = Path(__file__).resolve().parent
    src_cu = root / "gaussian_renderer" / "fast_render_kernels.cu"
    src_cpp = root / "gaussian_renderer" / "fast_render_ext.cpp"
    if out_dir is None:
        out_dir = root / "gaussian_renderer"
    else:
        out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_so = out_dir / f"_fast_render{ext_suffix}"

    cuda_home = os.environ.get("CUDA_HOME", ce.CUDA_HOME or "/usr/local/cuda")
    nvcc = str(Path(cuda_home) / "bin" / "nvcc")

    include_dirs = list(ce.include_paths(cuda=True))
    py_inc = sysconfig.get_path("include")
    if py_inc and py_inc not in include_dirs:
        include_dirs.append(py_inc)

    lib_dirs = list(ce.library_paths(cuda=True))
    torch_lib = str(Path(torch.__file__).resolve().parent / "lib")
    cxx11_abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", False))

    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "8.9").replace(";", " ").split()
    gencode_flags = []
    for arch in arch_list:
        a = arch.strip().replace("+PTX", "").replace(".", "")
        if a.isdigit():
            gencode_flags.extend(["-gencode", f"arch=compute_{a},code=sm_{a}"])
    if not gencode_flags:
        gencode_flags = ["-gencode", "arch=compute_89,code=sm_89"]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        obj_cu = tmp_path / "fast_render_kernels.o"
        obj_cpp = tmp_path / "fast_render_ext.o"

        nvcc_cmd = [
            nvcc,
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-c",
            "-Xcompiler", "-fPIC,-O3",
            "--expt-relaxed-constexpr",
            *gencode_flags,
            f"-I{Path(cuda_home) / 'include'}",
            str(src_cu),
            "-o", str(obj_cu),
        ]

        cxx_cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-c",
            f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}",
            "-DTORCH_EXTENSION_NAME=_fast_render",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
            *[f"-I{inc}" for inc in include_dirs],
            str(src_cpp),
            "-o", str(obj_cpp),
        ]

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_run, nvcc_cmd)
            f2 = pool.submit(_run, cxx_cmd)
            f1.result()
            f2.result()

        link_cmd = [
            "g++",
            "-shared",
            str(obj_cpp),
            str(obj_cu),
            "-o", str(out_so),
            *[f"-L{lib}" for lib in lib_dirs],
            f"-Wl,-rpath,{torch_lib}",
            "-lc10",
            "-lc10_cuda",
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-ltorch_python",
            "-lcudart",
        ]
        _run(link_cmd)

    print(f"Built {out_so}", flush=True)
    return out_so


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else None
    build(out)
