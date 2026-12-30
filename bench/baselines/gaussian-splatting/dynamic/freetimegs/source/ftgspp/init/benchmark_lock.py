# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Serialize standalone benchmark prep with measured training on this single GPU."""

import fcntl
import os
from pathlib import Path


def acquire(config):
    directory = os.environ.get("FTGSPP_BENCHMARK_DIR")
    if not directory:
        directory = Path(__file__).resolve().parents[3]
    root = Path(directory)
    if Path(config).resolve().parent != root / "configs":
        return None
    handle = (root / "gpu_timing.lock").open("a")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle
