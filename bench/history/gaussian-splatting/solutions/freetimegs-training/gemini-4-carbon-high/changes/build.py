# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Offline extension builder invoked once per seed in /source."""

import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sysconfig


def compile_extension(out_dir: Path | None = None) -> Path:
    root = Path(__file__).resolve().parent
    cu_src = root / "csrc" / "ftgs_ext.cu"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

    if out_dir is None:
        target = root / f"_ftgs_ext{ext_suffix}"
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(cu_src.read_bytes()).hexdigest()[:16]
        target = out_dir / f"_ftgs_ext_{digest}{ext_suffix}"
        if target.is_file():
            return target

    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    nvcc = str(cuda_home / "bin" / "nvcc")
    py_include = sysconfig.get_path("include")
    cuda_include = str(cuda_home / "include")
    cuda_lib = str(cuda_home / "lib64")

    arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "8.9").split()[0].replace(".", "")
    tmp_target = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")

    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        f"-arch=sm_{arch}",
        "--compiler-options",
        "-fPIC,-Wall,-O3",
        "-shared",
        str(cu_src),
        f"-I{py_include}",
        f"-I{cuda_include}",
        f"-L{cuda_lib}",
        "-lcudart",
        "-lpthread",
        "-ldl",
        "-o",
        str(tmp_target),
    ]
    subprocess.run(cmd, check=True)
    tmp_target.replace(target)
    return target


def load_extension():
    root = Path(__file__).resolve().parent
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    prebuilt = root / f"_ftgs_ext{ext_suffix}"
    if prebuilt.is_file():
        so_path = prebuilt
    else:
        cache_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/ftgs_ext_cache"))
        so_path = compile_extension(out_dir=cache_dir)

    spec = importlib.util.spec_from_file_location("_ftgs_ext", str(so_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load extension from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    built = compile_extension(out_dir=None)
    print(f"Built {built}")
