"""Thread-local placement for the two timing-sensitive workloads on this host."""

import os
from contextlib import contextmanager
from pathlib import Path

from gpu_lock import GpuBusyError, exclusive_gpu_lock

# Exclude all SMT siblings for a reserved core.
RESERVED = {int(n) for n in os.getenv("RSI_RESERVED_CPUS", "").split(",") if n}
PREFERRED = {}


def physical_cores(allowed, topology=Path("/sys/devices/system/cpu")):
    unique = {}
    for cpu in sorted(allowed):
        d = topology / f"cpu{cpu}/topology"
        key = (
            (d / "physical_package_id").read_text().strip(),
            (d / "core_id").read_text().strip(),
        )
        siblings = (d / "thread_siblings_list").read_text().strip()
        group = set()
        for part in siblings.split(","):
            lo, hi = int(part.split("-")[0]), int(part.split("-")[-1])
            group.update(range(lo, hi + 1))
        if group.isdisjoint(RESERVED):
            unique.setdefault(key, cpu)
    return list(unique.values())


@contextmanager
def timed_cores(gpu):
    from contextlib import ExitStack

    prior = os.sched_getaffinity(0)
    cpus = physical_cores(prior)
    groups = [cpus[i : i + 4] for i in range(0, len(cpus) - 3, 4)]
    for j in range(len(groups)):
        slot = groups[(PREFERRED.get(gpu, 0) + j) % len(groups)]
        with ExitStack() as locks:
            try:
                for c in slot:
                    locks.enter_context(
                        exclusive_gpu_lock(
                            Path(f"/tmp/rsi-3d-v32-core-{c}.lock"), "a", "CPU in use"
                        )
                    )
            except GpuBusyError:
                continue
            os.sched_setaffinity(0, slot)
            try:
                yield slot
            finally:
                os.sched_setaffinity(0, prior)
            return
    raise GpuBusyError("No four-core evaluation slot outside the reserved cores")
