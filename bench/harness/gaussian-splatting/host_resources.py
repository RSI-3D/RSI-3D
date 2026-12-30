"""Linux cgroup-v2 enforcement and host-side measurements for reconstruction workers."""

import ctypes as C
import threading
import time
import uuid as ids
from pathlib import Path

BUDGETS = {"tttlrm": 8}
LOCK_BYTES = 512 * 2**20
SETUP_LIMIT = 180
POLICY = "host-cgroup-v1"


class HostMeter:
    def __init__(self, method, gpu):
        self.method = method
        self.gpu = gpu
        self.limit = BUDGETS[method] * 2**30
        self.unit = "rsi3d-v1-" + ids.uuid4().hex + ".scope"
        self.stop = threading.Event()
        self.startup = threading.Event()
        self.thread = None
        self.data = dict(
            host_policy=POLICY,
            host_limit_GiB=BUDGETS[method],
            host_peak_GiB=0.0,
            host_rss_GiB=0.0,
            host_locked_GiB=0.0,
            host_vmpin_GiB=0.0,
            cpu_seconds=0.0,
            pcie_tx_est_MiB=0.0,
            pcie_rx_est_MiB=0.0,
        )
        self.error = None
        self.scope = None

    def wrap(self, args):
        return [
            "/usr/bin/systemd-run",
            "--user",
            "--scope",
            "--quiet",
            "--unit=" + self.unit,
            "-p",
            f"MemoryMax={self.limit}",
            "-p",
            "MemorySwapMax=0",
            "--",
            "/usr/bin/prlimit",
            f"--memlock={LOCK_BYTES}:{LOCK_BYTES}",
            "--",
            *args,
        ]

    def bind(self, pid):
        if self.thread is not None:
            raise RuntimeError("Host monitor already bound")
        self.thread = threading.Thread(target=self._watch, args=(pid,), daemon=True)
        self.thread.start()

    def _watch(self, pid):
        try:
            # systemd-run --scope uses exec. Verify membership independently of candidate output.
            path = Path(f"/proc/{pid}/cgroup")
            while not self.stop.is_set():
                cgroup = path.read_text().strip().removeprefix("0::")
                if Path(cgroup).name == self.unit:
                    base = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
                    if (
                        int((base / "memory.max").read_text()) != self.limit
                        or (base / "memory.swap.max").read_text().strip() != "0"
                    ):
                        raise RuntimeError(
                            "Worker memory scope did not apply its limits"
                        )
                    self.scope = base
                    break
                self.stop.wait(0.01)
            if not self.scope:
                return
            lib = C.CDLL("libnvidia-ml.so.1")
            # Hold our own NVML reference even when no GPU peak sampler is running.
            rc = lib.nvmlInit_v2()
            if rc:
                raise RuntimeError(f"NVML initialization failed with code {rc}")
            try:
                h = C.c_void_p()
                rc = lib.nvmlDeviceGetHandleByUUID(self.gpu.encode(), C.byref(h))
                if rc:
                    raise RuntimeError(f"NVML device lookup failed with code {rc}")
                self._monitor(lib, h)
            finally:
                lib.nvmlShutdown()
        except BaseException as exc:
            self.error = exc
        finally:
            # Wake waiters on a startup failure or an early process exit too.
            self.startup.set()

    def _monitor(self, lib, handle):
        before = time.monotonic()
        while not self.stop.is_set():
            try:
                self._sample()
            except (FileNotFoundError, ProcessLookupError):
                if not self.scope.exists():
                    break
            else:
                # A new scope may have no memory charges until the first exec.
                if self.data["host_peak_GiB"] > 0:
                    self.startup.set()
            now = time.monotonic()
            for code, key in enumerate(("pcie_tx_est_MiB", "pcie_rx_est_MiB")):
                v = C.c_uint()
                if lib.nvmlDeviceGetPcieThroughput(handle, code, C.byref(v)):
                    self.data[key] = None
                elif self.data[key] is not None:
                    self.data[key] += (now - before) * v.value / 1024
            before = now
            self.stop.wait(0.04)

    def _sample(self):
        base = self.scope
        d = self.data
        d["host_peak_GiB"] = max(
            d["host_peak_GiB"], int((base / "memory.peak").read_text()) / 2**30
        )
        usage = dict(x.split() for x in (base / "cpu.stat").read_text().splitlines())
        d["cpu_seconds"] = max(d["cpu_seconds"], int(usage["usage_usec"]) * 1.0e-6)
        sizes = {"VmRSS": 0, "VmLck": 0, "VmPin": 0}
        for pid in (base / "cgroup.procs").read_text().split():
            try:
                for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                    k, _, v = line.partition(":")
                    if k in sizes:
                        sizes[k] += int(v.split()[0])
            except (FileNotFoundError, ProcessLookupError):
                pass
        for k, f in (
            ("VmRSS", "host_rss_GiB"),
            ("VmLck", "host_locked_GiB"),
            ("VmPin", "host_vmpin_GiB"),
        ):
            d[f] = max(d[f], sizes[k] / 2**20)

    def verify(self, timeout=SETUP_LIMIT):
        if self.thread is not None and not self.startup.wait(max(0, timeout)):
            raise TimeoutError(
                "Timed out waiting for the first verified host resource sample"
            )
        if self.error:
            raise RuntimeError(f"Host monitoring failed: {self.error}") from self.error
        if not self.scope or self.data["host_peak_GiB"] <= 0:
            raise RuntimeError("Unverified worker resource scope")
        if (
            max(self.data["host_locked_GiB"], self.data["host_vmpin_GiB"])
            > LOCK_BYTES / 2**30
        ):
            raise ValueError("Host locked/pinned budget exceeded")

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()

    def finish(self):
        self.close()
        self.verify()
        return self.data
