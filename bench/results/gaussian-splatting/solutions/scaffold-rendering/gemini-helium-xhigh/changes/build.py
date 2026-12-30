import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_nvcc():
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        cand = Path(cuda_home) / "bin" / "nvcc"
        if cand.is_file():
            return str(cand)
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in ("/usr/local/cuda-12.6/bin/nvcc", "/usr/local/cuda/bin/nvcc"):
        if Path(cand).is_file():
            return cand
    raise RuntimeError("nvcc not found")


def arch_flags():
    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if arch_list:
        flags = []
        for token in arch_list.replace(";", " ").split():
            t = token.split("+")[0].replace(".", "")
            if t.isdigit():
                flags.extend([f"-gencode=arch=compute_{t},code=sm_{t}"])
        if flags:
            return flags
    try:
        import torch
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            sm = f"{major}{minor}"
            return [f"-gencode=arch=compute_{sm},code=sm_{sm}"]
    except Exception:
        pass
    return ["-gencode=arch=compute_89,code=sm_89"]


def main():
    root = Path(__file__).resolve().parent
    src = root / "submodules" / "scaffold_fast" / "scaffold_fast.cu"
    out = root / "gaussian_renderer" / "_scaffold_fast.so"
    nvcc = find_nvcc()
    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        "-Xcompiler",
        "-fPIC",
        "-shared",
        *arch_flags(),
        str(src),
        "-lcublasLt",
        "-o",
        str(out),
    ]
    print("Building:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"Built {out} ({out.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
