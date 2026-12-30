import os
from pathlib import Path
import subprocess
import sysconfig


def main():
    root = Path(__file__).resolve().parent
    gr_dir = root / "gaussian_renderer"
    cu_src = gr_dir / "fast_kernels.cu"
    c_src = gr_dir / "fast_py.c"
    if not cu_src.exists() or not c_src.exists():
        return

    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda-12.6")
    nvcc = str(Path(cuda_home) / "bin" / "nvcc")
    cuda_lib = str(Path(cuda_home) / "lib64")
    inc = sysconfig.get_paths()["include"]
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

    tmp_obj = Path(os.environ.get("TMPDIR", "/tmp")) / "fast_kernels.o"
    out_so = gr_dir / f"_fast_scaffold{ext_suffix}"

    subprocess.check_call([
        nvcc,
        "-O3",
        "-std=c++17",
        "-Xcompiler", "-fPIC",
        "--expt-relaxed-constexpr",
        "-gencode=arch=compute_89,code=sm_89",
        "-c", str(cu_src),
        "-o", str(tmp_obj),
    ])
    subprocess.check_call([
        "gcc",
        "-O3",
        "-shared",
        "-fPIC",
        f"-I{inc}",
        str(c_src),
        str(tmp_obj),
        f"-L{cuda_lib}",
        "-lcudart",
        "-lstdc++",
        "-o", str(out_so),
    ])
    try:
        tmp_obj.unlink()
    except OSError:
        pass


if __name__ == "__main__":
    main()
