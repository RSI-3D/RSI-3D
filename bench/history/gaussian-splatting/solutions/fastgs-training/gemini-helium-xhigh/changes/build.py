import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path


def _detect_cuda_arches():
    arch_env = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if arch_env:
        parts = arch_env.replace(",", " ").replace(";", " ").split()
        arches = []
        for p in parts:
            p = p.replace("+PTX", "").replace(".", "")
            if p and p not in arches:
                arches.append(p)
        if arches:
            return arches
    import torch
    maj, min_ = torch.cuda.get_device_capability()
    return [f"{maj}{min_}"]


def main():
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent
    src_dir = root / "fastgs_opt"
    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else src_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = out_dir / "_obj" if len(sys.argv) > 1 else Path("/cache/fastgs_opt_obj")
    obj_dir.mkdir(parents=True, exist_ok=True)

    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    nvcc = os.path.join(cuda_home, "bin", "nvcc")
    if not os.path.exists(nvcc):
        nvcc = "nvcc"

    arches = _detect_cuda_arches()
    gencode = []
    for a in arches:
        gencode += ["-gencode", f"arch=compute_{a},code=sm_{a}"]

    cu_files = [
        src_dir / "rasterizer_fwd.cu",
        src_dir / "rasterizer_bwd.cu",
        src_dir / "bwd_prep.cu",
        src_dir / "cub_scan.cu",
        src_dir / "cub_sort_u32.cu",
        src_dir / "cub_sort_u64.cu",
        src_dir / "loss_ssim.cu",
    ]
    objs = []
    jobs = []
    for cu in cu_files:
        obj = obj_dir / (cu.stem + ".o")
        objs.append(obj)
        cmd = [
            nvcc, "-c", str(cu), "-o", str(obj),
            "-O3", "-std=c++17", "--compiler-options", "-fPIC",
            "-I" + str(src_dir),
            *gencode,
        ]
        jobs.append((cu.name, cmd))

    def run_job(item):
        name, cmd = item
        ts = time.perf_counter()
        subprocess.run(cmd, check=True)
        print(f"compiled {name} in {time.perf_counter() - ts:.2f}s", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        list(ex.map(run_job, jobs))

    so_path = out_dir / "libfastgs_opt.so"
    link_cmd = [
        nvcc, "-shared", *[str(o) for o in objs], "-o", str(so_path),
        *gencode, "-Xlinker", "--no-as-needed",
    ]
    subprocess.run(link_cmd, check=True)
    print(f"Built {so_path} in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
