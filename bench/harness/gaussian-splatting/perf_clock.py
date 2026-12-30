"""Judge-owned PERF-GS staging and clock. Candidate logs are never clock inputs."""

import contextlib
import ctypes as C
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from runtime import save

POLICY = "perf-process-wall-ram-v2"


class TimingFault(RuntimeError):
    """The judge detected an unhealthy machine independently of the score."""


@contextlib.contextmanager
def resident_inputs(training, src, prepared):
    """Materialize the common decoded arrays and filtered tracks on RAM-backed storage."""
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="rsi-perf-") as tmp:
        folder = Path(tmp)
        targets = folder / "targets"
        targets.mkdir()
        sources = [
            src / "train.npy",
            *(prepared / k for k in ("scene.pkl", "rgba.npy", "ready")),
        ]
        required = sum(p.stat().st_size for p in sources)
        if shutil.disk_usage(folder).free < required + (256 << 20):
            raise TimingFault("Insufficient tmpfs for fixed training inputs")
        try:
            for file in sources:
                shutil.copyfile(file, targets / file.name)
            shutil.copytree(training / "sparse", folder / "sparse")
        except OSError as exc:
            raise TimingFault(f"Could not stage fixed training data: {exc}") from exc
        yield targets, folder / "sparse"


def pressure():
    data = {}
    for key in ("io", "cpu", "memory"):
        p = Path("/proc/pressure") / key
        if p.is_file():
            data[key] = int(p.read_text().splitlines()[0].split("total=")[1])
    return data


@contextlib.contextmanager
def frequencies(uuid):
    clocks = []
    lib = C.CDLL("libnvidia-ml.so.1")
    h = C.c_void_p()
    stop = threading.Event()

    def sample():
        while not stop.wait(0.5):
            mhz = C.c_uint()
            if not lib.nvmlDeviceGetClockInfo(h, 1, C.byref(mhz)):
                clocks.append(mhz.value)

    if lib.nvmlInit_v2():
        raise TimingFault("NVML unreachable")
    try:
        if lib.nvmlDeviceGetHandleByUUID(uuid.encode(), C.byref(h)):
            raise TimingFault("GPU missing during measurement")
        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        try:
            yield clocks
        finally:
            stop.set()
            thread.join()
    finally:
        lib.nvmlShutdown()


def sample_tree(pid, maxima):
    # Some bwrap builds do not propagate wait4 counters through the PID namespace.
    # Sample each live process, accounting for children which have already been waited on.
    queue = [str(pid)]
    visited = set()
    totals = [0, 0, 0, 0]
    while queue:
        current = queue.pop()
        if current in visited:
            continue
        visited.add(current)
        p = Path("/proc") / current
        try:
            queue.extend((p / "task" / current / "children").read_text().split())
            stat = (p / "stat").read_text().rsplit(")", 1)[1].split()
            totals[0] += int(stat[9]) + int(stat[10])
            totals[1] += int(stat[7]) + int(stat[8])
            totals[2] += sum(int(v) for v in stat[11:15])
            totals[3] += int(
                dict(line.split(": ") for line in (p / "io").read_text().splitlines())[
                    "read_bytes"
                ]
            )
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    for i, v in enumerate(totals):
        maxima[i] = max(maxima[i], v)


def measure(args, log, uuid, timeout=3600):
    """wait4 attributes faults, I/O and CPU to this child, even during concurrent fits."""
    before = pressure()
    with log.open("w") as out, frequencies(uuid) as clocks:
        start = time.monotonic()
        with subprocess.Popen(
            list(map(str, args)), stdout=out, stderr=subprocess.STDOUT
        ) as proc:
            maxima = [0, 0, 0, 0]
            next_sample = 0
            try:
                while True:
                    if time.monotonic() >= next_sample:
                        sample_tree(proc.pid, maxima)
                        next_sample = time.monotonic() + 0.20
                    pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                    if pid:
                        break
                    if time.monotonic() - start > timeout:
                        raise subprocess.TimeoutExpired(args, timeout)
                    time.sleep(0.002)
                proc.returncode = os.waitstatus_to_exitcode(status)
                wall = time.monotonic() - start
            except BaseException:
                proc.kill()
                raise
            if proc.returncode:
                raise RuntimeError(f"{log.name} exited {proc.returncode}")
    return dict(
        seconds=wall,
        major_faults=max(usage.ru_majflt, maxima[0]),
        minor_faults=max(usage.ru_minflt, maxima[1]),
        read_bytes=max(usage.ru_inblock * 512, maxima[3]),
        cpu_seconds=max(
            usage.ru_utime + usage.ru_stime, maxima[2] / os.sysconf("SC_CLK_TCK")
        ),
        cpu_ids=sorted(os.sched_getaffinity(0)),
        gpu_sm_MHz=clocks,
        pressure_seconds={
            k: (v - before[k]) * 1e-6 for k, v in pressure().items() if k in before
        },
    )


def suspect(stats, reference):
    """Host signal only. Time alone never entitles a candidate to a retry."""
    faults = stats["major_faults"]
    io = stats["pressure_seconds"].get("io", 0)
    return faults >= 128 or (
        reference is not None
        and stats["seconds"] > 1.05 * reference
        and (faults >= 32 or io > 0.1 * stats["seconds"])
    )


def checked_fit(folder, scene, launch, reference, stage_s, credit_file=None):
    """Fixed policy: retain the first valid run. Recheck with the unmodified trainer."""
    report = dict(policy=POLICY, stage_seconds=stage_s, attempts=[], credit_seconds=0.0)
    path = folder / f"host-{scene}.json"
    for attempt in range(2):
        dest = folder / (scene if not attempt else scene + "-retry")
        stats = launch(dest, False)
        report["attempts"].append(stats)
        save(path, report)
        if suspect(stats, reference):
            t0 = time.monotonic()
            credit = credit_file or folder / f"clock-credit-{scene}.json"
            save(credit, dict(earned=stage_s + report["credit_seconds"], started=t0))
            control = launch(folder / f"control-{scene}-{attempt}", True)
            stats["control"] = control
            report["credit_seconds"] += time.monotonic() - t0
            # Independent host evidence: a slow original, or a large fault burst
            # accompanied by a second unhealthy control. No score-dependent rescue.
            bad = (
                reference is not None and control["seconds"] > reference / 0.95
            ) or control["major_faults"] >= 128
            stats["invalidated"] = bad
            if bad:
                report["credit_seconds"] += stats["seconds"]
                save(credit, dict(earned=stage_s + report["credit_seconds"]))
                save(path, report)
                if attempt:
                    raise TimingFault(f"PERF-GS control failed twice for {scene}")
                continue
            save(credit, dict(earned=stage_s + report["credit_seconds"]))
        report.update(seconds=stats["seconds"], selected=dest.name)
        save(path, report)
        return dest, report


def credited_seconds(folder, now=None):
    """Files are created only by the host, outside all writable candidate mounts."""
    from runtime import read

    total = 0.0
    at = time.monotonic() if now is None else now
    for file in folder.glob("clock-credit-*.json"):
        entry = read(file)
        total += entry["earned"]
        if entry.get("started") is not None:
            total += max(0, at - entry["started"])
    return total
