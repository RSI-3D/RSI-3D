"""Fail early on incompatible hardware, system isolation or missing scene assets."""

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from assets import require_assets
from hardware import require_device
from runtime import ASSETS, CUDA, HOME, RUNTIME, TORCH, direct, environment, sandbox
from suite import SPEC, python_root, split


def doctor(tasks, index, host_only=False):
    if (
        platform.system() != "Linux"
        or platform.machine() != "x86_64"
        or sys.version_info < (3, 10)
    ):
        raise ValueError("Use x86-64 Linux and Python 3.10 or newer")
    for name in ("tar", "zstd", "bwrap", "gcc", "g++", "nvidia-smi"):
        if not shutil.which(name):
            raise FileNotFoundError(f"Missing host tool {name}")
    for lib in ("libcuda.so.1", "libnvidia-ml.so.1", "libGL.so.1"):
        ctypes.CDLL(lib)
    device = require_device(index)
    gpu = device["uuid"]
    if not (CUDA / "bin/nvcc").is_file():
        raise FileNotFoundError(
            f"Set RSI_CUDA to the CUDA toolkit root. Checked {CUDA}"
        )
    print(
        f"GPU {index}  {device['name']}  {device['memory_MiB']} MiB  {CUDA}", flush=True
    )
    env = environment(gpu, 0)
    subprocess.run(
        sandbox(index, [], [], env, "/tmp") + ["/usr/bin/true"], check=True, timeout=15
    )
    kinds = {SPEC[t][2] for t in tasks}
    if "feedforward" in kinds:
        from host_resources import HostMeter

        if not Path("/sys/fs/cgroup/cgroup.controllers").is_file():
            raise ValueError("Need cgroup v2")
        meter = HostMeter("tttlrm", gpu)
        subprocess.run(meter.wrap(["/usr/bin/true"]), check=True, timeout=15)
    if "perf-gs-quality" in tasks:
        from cpu_plan import physical_cores

        ctypes.CDLL("libvulkan.so.1")
        if not Path("/etc/vulkan/icd.d/nvidia_icd.json").exists():
            raise ValueError("The NVIDIA Vulkan ICD is missing")
        if len(physical_cores(os.sched_getaffinity(0))) < 4:
            raise ValueError("PERF-GS needs four available physical cores")
        if shutil.disk_usage("/dev/shm").free < 8 * 1024**3:
            raise ValueError("PERF-GS needs at least 8 GiB free in /dev/shm")
    if host_only:
        from python_setup import check_build, required_profiles

        print("GPU and host isolation checks passed")
        check_build(required_profiles(tasks))
        print("Runtime prerequisites passed")
        return
    require_assets(tasks)
    for task in tasks:
        for scene in split(task, "dev"):
            dev = HOME / "dev"
            family = SPEC[task][2]
            if family == "static":
                p = dev / "static" / scene
                files = [
                    p / "sparse/0/images.bin",
                    p / "sparse/0/points3D.bin",
                    p / "images",
                ]
                if task == "fastgs-rendering":
                    files.append(dev / "fastgs" / scene / "model.ply")
                if task == "scaffold-rendering":
                    files.append(
                        dev
                        / "scaffold"
                        / scene
                        / "point_cloud/iteration_30000/point_cloud.ply"
                    )
            elif family == "dynamic":
                files = [
                    dev / scene / name
                    for name in (
                        "config.toml",
                        "memmap/_tensordict/rgb.memmap",
                        *(
                            ("init.pt",)
                            if task == "freetimegs-training"
                            else ("gaussians.pt", "color_correctors.pt")
                        ),
                    )
                ]
            else:
                files = [
                    dev / "posed" / scene / "opencv_cameras.json",
                    HOME / "shared/ttt-model/dl3dv_full.pt",
                ]
            for p in files:
                if not p.exists():
                    raise FileNotFoundError(p)
        print(f"Inputs   {task}", flush=True)
    for rt in dict.fromkeys([TORCH, *(python_root(t) for t in tasks)]):
        ro = [rt]
        paths = []
        code = 'import torch,numpy,torchvision; assert torch.cuda.device_count()==1; torch.zeros(1,device="cuda"); print(torch.__version__,torch.cuda.get_device_name())'
        if rt == ASSETS:
            paths.append(HOME / "runtime/ff-support")
            ro.extend(paths)
            code += "; import triton,gsplat,gsplat_cuda,lpips,omegaconf,cv2; from torch.utils._triton import has_triton; assert has_triton()"
        if rt == TORCH:
            paths += [TORCH / "native", TORCH / "perf", TORCH / "extra/venv_packages"]
            code += "; import lpips,plyfile,fused_ssim,websockets"
            if "perf-gs-quality" in tasks:
                code += "; import slangpy,cv2"
        if rt == RUNTIME:
            from training import dynamic_paths

            paths = dynamic_paths()
            ro.append(paths[0])
            code += "; import gsplat,gsplat_cuda,fused_ssim,tensordict,torchmetrics,ftgspp; gsplat.csrc=gsplat_cuda; from gsplat.cuda._backend import _C; assert _C is gsplat_cuda"
        env.update(PYTHONPATH=os.pathsep.join(map(str, paths)))
        print(f"Runtime  {rt.name}", flush=True)
        subprocess.run(
            sandbox(index, direct(ro), [], env, "/tmp")
            + [rt / "bin/python", "-B", "-c", code],
            check=True,
            timeout=600,
        )
    print("Preflight passed")
