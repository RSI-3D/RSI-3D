"""Use two CUDA contexts so training ends only after a private GPU copy exists."""

from contextlib import contextmanager, ExitStack
import ctypes as C
import mmap
import json
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

from cuda_ipc import DeviceMemory, PTR, SIZE
import rsi_package


@contextmanager
def primary_device():
    mem = DeviceMemory()
    mem.lib.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, PTR, SIZE]
    mem.call("cuInit", 0)
    dev, ctx = C.c_int(), C.c_void_p()
    mem.call("cuDeviceGet", C.byref(dev), 0)
    mem.call("cuCtxCreate_v2", C.byref(ctx), 0, dev)
    try:
        yield mem
    finally:
        mem.call("cuCtxDestroy_v2", ctx)


def receive(link, mem, dest):
    with ExitStack() as stack:
        if link.recv(2) != b"R":
            raise RuntimeError("Worker stopped before training. Check the preparation error above.")
        start = time.perf_counter()
        link.sendall(struct.pack("<d", start))
        desc = link.recv(rsi_package.PACKET + 1)
        if not desc:
            raise RuntimeError("Worker stopped during fitting")
        info = rsi_package.parse(desc)
        shared, handle = stack.enter_context(mem.export(info.size))
        private = PTR()
        mem.call("cuMemAlloc_v2", C.byref(private), SIZE(info.size))
        stack.callback(mem.call, "cuMemFree_v2", private)
        mem.call("cuMemsetD8_v2", shared, 255, SIZE(info.size))
        mem.call("cuCtxSynchronize")
        link.sendall(handle)
        if link.recv(2) != b"F":
            raise RuntimeError("Incomplete GPU transfer")
        reported = time.perf_counter()
        mem.copy(private, shared, info.size, None)
        mem.call("cuCtxSynchronize")
        stop = time.perf_counter()
        link.sendall(b"K")
        dest.mkdir()
        with (dest / "data.bin").open("xb+") as file:
            file.truncate(info.size)
            with mmap.mmap(file.fileno(), info.size) as mm:
                mem.call("cuMemcpyDtoH_v2", C.addressof(C.c_char.from_buffer(mm)), private, info.size)
        (dest / "manifest.json").write_bytes(desc)
        return dict(seconds=stop - start, private_copy_s=stop - reported, gaussians=info.count)


def fit(profile, scene, work, seed, target, all_views):
    dest = work / ("state" if profile == "light" else "model")
    worker = Path(__file__).with_name("worker.py")
    with primary_device() as mem, ExitStack() as stack:
        host, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        stack.enter_context(host)
        stack.enter_context(child)
        cmd = [
            sys.executable,
            "-B",
            worker,
            profile,
            str(child.fileno()),
            scene,
            work,
            str(seed),
            json.dumps(target),
            str(int(all_views)),
        ]
        with subprocess.Popen(cmd, pass_fds=(child.fileno(),)) as proc:
            child.close()
            try:
                row = receive(host, mem, dest)
                if proc.wait() != 0:
                    raise RuntimeError("Training process failed")
            finally:
                if proc.poll() is None:
                    proc.kill()
    return row
