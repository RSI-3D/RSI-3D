"""Host-side execution. Candidate environments use explicit read-only mounts."""

import contextlib
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from gpu_lock import exclusive_gpu_lock, gpu_lock_path
from track_paths import BASELINES, H as H

HOME = (
    Path(os.environ.get("RSI_HOME", Path.home() / ".local/share/rsi-3d/v1"))
    .expanduser()
    .resolve()
)
INPUTS = Path(os.environ.get("RSI_INPUTS", HOME / "inputs")).expanduser().resolve()
STATIC = BASELINES
DYNAMIC = STATIC / "dynamic"
FF = STATIC
TORCH = HOME / "runtime/static"
RUNTIME = HOME / "runtime/dynamic"
ASSETS = HOME / "runtime/feedforward"
FFPY = ASSETS / "bin/python"
WEIGHTS = HOME / "shared/perceptual"
CUDA = Path(os.environ.get("RSI_CUDA", "/usr/local/cuda-12.6")).resolve()


def depth_checkpoint():
    exported = HOME / "shared/ttt-model/depth_anything_vits.pth"
    return exported if exported.is_file() else ASSETS / "depth_anything_vits.pth"


def dataset():
    return HOME / ("test" if os.environ.get("RSI_SPLIT") == "test" else "dev")


def prepared():
    if os.environ.get("RSI_SPLIT") != "test":
        return HOME / "prepared/dev"
    return HOME / "prepared/test" / test_key()


def test_key():
    root = HOME / "test"
    h = hashlib.sha256((root / "split.json").read_bytes())
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in Test data {path}")
        if path.is_file():
            stat = path.stat()
            h.update(
                str(
                    (path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns)
                ).encode()
            )
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    with tempfile.NamedTemporaryFile(mode="w", dir=p.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def assigned_gpu(index):
    from hardware import require_device

    uuid = require_device(index)["uuid"]
    with exclusive_gpu_lock(
        gpu_lock_path(uuid),
        "a",
        f"GPU {index} is already in use by another evaluation or local profile. Wait for it to finish and retry.",
    ):
        busy = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
            text=True,
        )
        if uuid in busy.splitlines():
            raise BlockingIOError(
                f"GPU {index} is already in use. End any local GPU processes and retry when the card is free."
            )
        yield uuid


def sandbox(index, ro, rw, env, cwd, *, readonly_overlays=()):
    cmd = [
        "bwrap",
        "--die-with-parent",
        "--unshare-all",
        "--new-session",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/dev/shm",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/sys",
        "/sys",
    ]
    for n in ["bin", "sbin", "lib", "lib64"]:
        cmd.extend(["--symlink", "usr/" + n, "/" + n])
    for n in [
        "ld.so.cache",
        "nsswitch.conf",
        "hosts",
        "passwd",
        "group",
        "os-release",
        "ssl",
        "alternatives",
        "vulkan",
        "glvnd",
        "OpenCL",
        "fonts",
        "localtime",
    ]:
        p = Path("/etc") / n
        if p.exists():
            cmd.extend(["--ro-bind", str(p.resolve()), str(p)])
    if index is not None:
        for n in [f"nvidia{index}", "nvidiactl", "nvidia-uvm", "nvidia-uvm-tools"]:
            p = Path("/dev") / n
            if p.exists():
                cmd.extend(["--dev-bind", str(p), str(p)])
    for mode, bindings in [
        ("--ro-bind", ro),
        ("--bind", rw),
        ("--ro-bind", readonly_overlays),
    ]:
        for src, dst in bindings:
            if not Path(src).exists():
                raise FileNotFoundError(src)
            cmd.extend([mode, str(Path(src).resolve()), str(dst)])
    if CUDA.is_dir() and not CUDA.is_relative_to("/usr"):
        cmd.extend(["--ro-bind", str(CUDA), str(CUDA)])
    for k, v in env.items():
        cmd.extend(["--setenv", k, str(v)])
    return cmd + ["--chdir", str(cwd), "--"]


def environment(uuid, seed):
    return dict(
        PATH=f"{TORCH}/bin:{CUDA}/bin:/usr/bin:/bin",
        PYTHONNOUSERSITE="1",
        TORCH_HOME=str(WEIGHTS),
        HOME="/tmp",
        TMPDIR="/tmp",
        LANG="C.UTF-8",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=uuid,
        CUDA_HOME=str(CUDA),
        TORCH_CUDA_ARCH_LIST="8.9",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        AUDIT_SEED=str(seed),
        PYTHONHASHSEED=str(seed),
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TORCH_EXTENSIONS_DIR="/cache/extensions",
        TRITON_CACHE_DIR="/cache/triton",
        TORCHINDUCTOR_CACHE_DIR="/cache/inductor",
        XDG_CACHE_HOME="/cache",
    )


def execute(args, log, env=None, cwd=None, timeout=3600):
    start = time.monotonic()
    with log.open("w") as f:
        proc = subprocess.run(
            list(map(str, args)),
            cwd=cwd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    if proc.returncode:
        raise RuntimeError(
            f"{log.name} exited {proc.returncode}\n"
            + log.read_text(errors="replace")[-1500:]
        )
    return time.monotonic() - start


def direct(paths):
    return [(p, p) for p in paths]


def deliver_file(source, delivery, name):
    # Trusted preparation and delivery directories live on the same filesystem.
    os.link(source, delivery / name)


def measure_reconstruction(args, log, uuid, delivery, release, method, timeout=3600):
    """Time input release through the trusted snapshot for each reconstruction protocol."""
    import shutil
    import socket

    from gaussian_wire import CLOCK, receive_snapshot
    from gpu_meter import sample_memory
    from host_resources import SETUP_LIMIT, HostMeter

    meter = HostMeter(method, uuid)

    def accept(listener, until):
        listener.settimeout(0.1)
        while time.perf_counter() < until:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"Worker exited before delivering its result. See {log}"
                )
            try:
                return listener.accept()[0]
            except socket.timeout:
                pass
        raise TimeoutError(f"Worker rendezvous timeout. See {log}")

    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as gate,
        socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sink,
        log.open("wb") as out,
        contextlib.ExitStack() as cleanup,
    ):
        fd = os.open(delivery, os.O_RDONLY | os.O_DIRECTORY)
        try:
            gate.bind(f"/proc/self/fd/{fd}/begin.sock")
            gate.listen(1)
            sink.bind(f"/proc/self/fd/{fd}/gaussians.sock")
            sink.listen(1)
        finally:
            os.close(fd)
        started = time.perf_counter()
        deadline = started + timeout
        data = {}
        with (
            sample_memory(uuid) as peak,
            subprocess.Popen(
                meter.wrap(list(map(str, args))),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
            ) as proc,
        ):
            meter.bind(proc.pid)
            try:
                setup_deadline = started + min(timeout, SETUP_LIMIT)
                with accept(gate, setup_deadline) as ready:
                    meter.verify(timeout=setup_deadline - time.perf_counter())
                    start = time.perf_counter()
                    if start > setup_deadline:
                        raise TimeoutError(
                            f"Host monitor setup exceeded the deadline. See {log}"
                        )
                    release()
                    ready.sendall(b"G")
                with accept(sink, deadline) as link:
                    link.settimeout(10)
                    (buffer, count) = receive_snapshot(link, method)
                    finish = time.perf_counter()
                    cleanup.enter_context(buffer)
                    data.update(timing_protocol=CLOCK, gaussians=count)
                    link.sendall(b"K")
                rc = proc.wait(timeout=max(0.01, deadline - time.perf_counter()))
                end = time.perf_counter()
                if rc:
                    raise RuntimeError(f"Worker failed with code {rc}. See {log}")
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                meter.close()
                raise
            data.update(meter.finish())
        with (delivery.parent / "gaussians.bin").open("xb") as file:
            shutil.copyfileobj(buffer, file, 4 << 20)
        data.update(
            seconds=finish - start,
            setup_seconds=start - started,
            end_to_end_seconds=end - start,
            process_seconds=end - started,
            nvml_GiB=peak[0] / 2**30,
        )
        return data
