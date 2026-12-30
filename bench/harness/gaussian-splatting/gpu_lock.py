"""Coordinate local Dev probes and official runners on the same physical GPU."""

import contextlib
import fcntl
from pathlib import Path


class GpuBusyError(BlockingIOError):
    """Another process holds the physical GPU lock."""


def gpu_lock_path(uuid):
    return Path("/tmp") / f"rsi-bench-3d-{uuid}.lock"


@contextlib.contextmanager
def exclusive_gpu_lock(path, mode, busy_message):
    with path.open(mode) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GpuBusyError(busy_message) from None
        yield lock


def local_profile_lock():
    # develop mounts the lock file beside this module, read-only inside /tools.
    path = Path(__file__).with_name("gpu.lock")
    if path.parent != Path("/tools") and not path.is_file():
        return contextlib.nullcontext()
    return exclusive_gpu_lock(
        path,
        "rb",
        "Assigned GPU is already in use. Wait for the active replay or local profile to finish.",
    )
