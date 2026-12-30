# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Offline build script invoked once per seed in /source by the official runner."""
import os
import subprocess
from pathlib import Path


def _detect_sm_arch() -> str:
    env_arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if env_arch:
        first = env_arch.split()[0].split(";")[0].replace("+PTX", "").strip()
        if "." in first:
            major, minor = first.split(".")[:2]
            return f"sm_{major}{minor}"
    try:
        import torch
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return "sm_89"


def build():
    src_dir = Path(__file__).resolve().parent
    arch = _detect_sm_arch()
    targets = [
        (src_dir / "_ftgs_kernels.cu", src_dir / "_ftgs_kernels_ext.so"),
        (src_dir / "_ftgs_rasterizer.cu", src_dir / "_ftgs_rasterizer_ext.so"),
    ]
    procs = []
    for cu_file, out_so in targets:
        tmp_so = out_so.with_suffix(".tmp.so")
        p = subprocess.Popen(
            [
                "nvcc",
                "-O3",
                f"-arch={arch}",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                str(cu_file),
                "-o",
                str(tmp_so),
            ]
        )
        procs.append((p, tmp_so, out_so))
    for p, tmp_so, out_so in procs:
        rc = p.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, p.args)
        os.replace(tmp_so, out_so)
        print(f"Built {out_so} ({arch})")


if __name__ == "__main__":
    build()
