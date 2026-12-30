"""Run setup once, then time step() on the current CUDA stream. Join any auxiliary streams in step()."""

import argparse
import json
import runpy
import sys
from pathlib import Path

from gpu_lock import GpuBusyError, local_profile_lock


def measure(a):
    import torch

    sys.path.insert(0, str(a.script.resolve().parent))
    step = runpy.run_path(str(a.script))["step"]
    for _ in range(a.warmup):
        step()
    torch.cuda.synchronize()
    a0 = torch.cuda.Event(enable_timing=True)
    a1 = torch.cuda.Event(enable_timing=True)
    a0.record()
    for _ in range(a.steps):
        step()
    a1.record()
    a1.synchronize()
    print(
        json.dumps(
            dict(
                diagnostic=True,
                steps=a.steps,
                ms_per_step=a0.elapsed_time(a1) / a.steps,
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("script", type=Path)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5)
    a = p.parse_args()
    if a.steps < 1 or a.warmup < 0:
        p.error("Use positive steps and nonnegative warmup")
    try:
        with local_profile_lock():
            measure(a)
    except GpuBusyError as exc:
        p.exit(1, f"{exc}\n")
