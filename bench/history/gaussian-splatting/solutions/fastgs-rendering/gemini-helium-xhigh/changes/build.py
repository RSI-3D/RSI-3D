import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def build_extension():
    root = Path(__file__).resolve().parent
    src_cu = root / "gaussian_renderer" / "fastgs_opt.cu"
    src_cpp = root / "gaussian_renderer" / "fastgs_opt_bind.cpp"
    out_so = Path(
        os.environ.get("FASTGS_OPT_OUT", str(root / "gaussian_renderer" / "_fastgs_opt.so"))
    )
    out_so.parent.mkdir(parents=True, exist_ok=True)

    # Use temporary build directory in /cache if writable, else system temp
    cache_root = Path("/cache")
    if cache_root.is_dir() and os.access(cache_root, os.W_OK):
        build_dir = cache_root / "fastgs_opt_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        build_dir = Path(tempfile.mkdtemp(prefix="fastgs_opt_build_"))
        cleanup = True

    try:
        import torch
        from torch.utils.cpp_extension import include_paths, library_paths

        py_inc = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import sysconfig; print(sysconfig.get_path('include'))",
            ],
            text=True,
        ).strip()

        glm_inc = str(root / "submodules" / "diff-gaussian-rasterization_fastgs" / "third_party" / "glm")
        inc_dirs = list(include_paths(cuda=True)) + [py_inc, str(root / "gaussian_renderer"), glm_inc]
        lib_dirs = list(library_paths(cuda=True))

        # Parse TORCH_CUDA_ARCH_LIST (e.g. "8.9" or "8.6;8.9")
        arch_env = os.environ.get("TORCH_CUDA_ARCH_LIST", "8.9").replace(",", ";")
        gencodes = []
        for token in arch_env.split(";"):
            token = token.strip().replace("+PTX", "")
            if not token:
                continue
            major_minor = token.replace(".", "")
            gencodes.append(f"-gencode=arch=compute_{major_minor},code=sm_{major_minor}")
        if not gencodes:
            gencodes = ["-gencode=arch=compute_89,code=sm_89"]

        inc_flags = [f"-I{d}" for d in inc_dirs]
        lib_flags = [f"-L{d}" for d in lib_dirs]
        rpath_flags = [f"-Wl,-rpath,{d}" for d in lib_dirs]

        obj_cu = build_dir / "fastgs_opt.o"
        obj_cpp = build_dir / "fastgs_opt_bind.o"

        cxx_abi = "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI))
        common_defs = [
            "-DTORCH_EXTENSION_NAME=_fastgs_opt",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
            "-DPYBIND11_COMPILER_TYPE=\"_gcc\"",
            "-DPYBIND11_STDLIB=\"_libstdcpp\"",
            "-DPYBIND11_BUILD_ABI=\"_cxxabi1011\"",
            cxx_abi,
        ]

        nvcc = os.environ.get("NVCC", "nvcc")
        if not shutil.which(nvcc):
            cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
            nvcc = str(Path(cuda_home) / "bin" / "nvcc")

        cmd_cu = [
            nvcc,
            "-O3",
            "--std=c++17",
            "--expt-relaxed-constexpr",
            "-Xcompiler", "-fPIC",
            "-Xcompiler", "-O3",
            *gencodes,
            *common_defs,
            *inc_flags,
            "-c", str(src_cu),
            "-o", str(obj_cu),
        ]

        cxx = os.environ.get("CXX", "g++")
        cmd_cpp = [
            cxx,
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-fvisibility=hidden",
            *common_defs,
            *inc_flags,
            "-c", str(src_cpp),
            "-o", str(obj_cpp),
        ]

        # Compile CUDA and C++ in parallel
        p_cu = subprocess.Popen(cmd_cu)
        p_cpp = subprocess.Popen(cmd_cpp)
        rc_cu = p_cu.wait()
        rc_cpp = p_cpp.wait()
        if rc_cu != 0 or rc_cpp != 0:
            raise RuntimeError(f"Compilation failed: nvcc={rc_cu}, g++={rc_cpp}")

        cmd_link = [
            cxx,
            "-shared",
            str(obj_cu),
            str(obj_cpp),
            *lib_flags,
            *rpath_flags,
            "-lc10",
            "-lc10_cuda",
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-ltorch_python",
            "-lcudart",
            "-o", str(out_so),
        ]
        subprocess.check_call(cmd_link)
        print(f"Built {out_so}")
    finally:
        if cleanup:
            shutil.rmtree(build_dir, ignore_errors=True)


if __name__ == "__main__":
    build_extension()
