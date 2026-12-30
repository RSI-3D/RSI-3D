"""Zero-torch-import parallel offline CUDA extension builder for FastGS (_fastgs_cuda.so)."""

import ctypes
import os
import re
import shutil
import subprocess
import sysconfig
import tempfile


def _find_cuda_home():
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key, "").strip()
        if val and os.path.isdir(val):
            return val
    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin:
        return os.path.dirname(os.path.dirname(os.path.realpath(nvcc_bin)))
    return "/usr/local/cuda"


def _detect_arch_flags(cuda_home):
    arch_env = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    archs = []
    if arch_env:
        for tok in re.split(r"[;\s,]+", arch_env):
            tok = tok.strip().replace("+PTX", "")
            if not tok:
                continue
            parts = tok.split(".")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                archs.append(f"{parts[0]}{parts[1]}")
    if not archs:
        for cand in (os.path.join(cuda_home, "lib64", "libcudart.so"), "libcudart.so"):
            try:
                cudart = ctypes.CDLL(cand)
                maj = ctypes.c_int(0)
                minr = ctypes.c_int(0)
                if (
                    cudart.cudaDeviceGetAttribute(ctypes.byref(maj), 75, 0) == 0
                    and cudart.cudaDeviceGetAttribute(ctypes.byref(minr), 76, 0) == 0
                    and maj.value > 0
                ):
                    archs.append(f"{maj.value}{minr.value}")
                    break
            except Exception:
                pass
    if not archs:
        archs.append("89")
    seen = []
    for a in archs:
        if a not in seen:
            seen.append(a)
    return [f"-gencode=arch=compute_{a},code=sm_{a}" for a in seen]


def build(output_dir=None):
    src_root = os.path.dirname(os.path.abspath(__file__))
    if output_dir is None:
        output_dir = src_root
    cuda_dir = os.path.join(src_root, "fastgs_cuda")
    glm_inc = os.path.join(
        src_root, "submodules", "diff-gaussian-rasterization_fastgs", "third_party", "glm"
    )

    cuda_home = _find_cuda_home()
    nvcc = os.path.join(cuda_home, "bin", "nvcc")
    cxx = os.environ.get("CXX", "g++")
    cuda_inc = os.path.join(cuda_home, "include")
    cuda_lib = os.path.join(cuda_home, "lib64")
    py_inc = sysconfig.get_paths().get("include")

    arch_flags = _detect_arch_flags(cuda_home)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = os.path.join(output_dir, "_fastgs_cuda" + ext_suffix)

    cu_sources = [
        "cub_sort.cu",
        "cub_scan.cu",
        "raster_fwd.cu",
        "raster_bwd.cu",
        "loss.cu",
        "adam_fused.cu",
    ]
    tmp_dir = tempfile.mkdtemp(prefix="fastgs_build_")
    try:
        procs = []
        obj_files = []

        for cu in cu_sources:
            cu_path = os.path.join(cuda_dir, cu)
            obj_path = os.path.join(tmp_dir, cu + ".o")
            obj_files.append(obj_path)
            is_cub = cu.startswith("cub_")
            opt_flags = ["-O1", "-Xptxas", "-O3", "--threads", "4"] if is_cub else ["-O3", "-Xcompiler", "-O3"]
            cmd = [
                nvcc,
                *opt_flags,
                "-std=c++17",
                "--expt-relaxed-constexpr",
                "-Xcompiler", "-fPIC",
                f"-I{cuda_dir}",
                f"-I{glm_inc}",
                f"-I{cuda_inc}",
                *arch_flags,
                "-c", cu_path,
                "-o", obj_path,
            ]
            procs.append((cu, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

        cpp_path = os.path.join(cuda_dir, "ext.cpp")
        cpp_obj = os.path.join(tmp_dir, "ext.cpp.o")
        obj_files.append(cpp_obj)
        cpp_cmd = [
            cxx,
            "-O3",
            "-std=c++17",
            "-fPIC",
            f"-I{cuda_dir}",
            f"-I{cuda_inc}",
            f"-I{py_inc}",
            "-c", cpp_path,
            "-o", cpp_obj,
        ]
        procs.append(("ext.cpp", subprocess.Popen(cpp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

        for name, p in procs:
            out, err = p.communicate()
            if p.returncode != 0:
                raise RuntimeError(f"Failed compiling {name}:\n{out}\n{err}")

        link_cmd = [
            cxx,
            "-shared",
            "-O3",
            *obj_files,
            f"-L{cuda_lib}",
            f"-Wl,-rpath,{cuda_lib}",
            "-lcudart",
            "-o", so_path,
        ]
        res = subprocess.run(link_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed linking {so_path}:\n{res.stdout}\n{res.stderr}")
        return so_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    out = build()
    print(f"Built {out}")
