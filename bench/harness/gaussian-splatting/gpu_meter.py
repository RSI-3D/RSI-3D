"""NVML process allocations on the selected GPU, sampled during reconstruction."""

import contextlib
import ctypes as C
import os
import threading


class Process(C.Structure):
    _fields_ = [
        ("pid", C.c_uint),
        ("bytes", C.c_ulonglong),
        ("instance", C.c_uint),
        ("compute", C.c_uint),
    ]


@contextlib.contextmanager
def sample_memory(uuid=None):
    lib = C.CDLL("libnvidia-ml.so.1")
    handle = C.c_void_p()

    def check(rc):
        if rc:
            raise RuntimeError(f"NVML error {rc}")

    check(lib.nvmlInit_v2())
    try:
        check(
            lib.nvmlDeviceGetHandleByUUID(
                (uuid or os.environ["CUDA_VISIBLE_DEVICES"]).encode(), C.byref(handle)
            )
        )
        # The sandbox exposes a single exclusive GPU. Host PIDs differ inside the namespace.
        peak = [0]
        errors = []

        def sample():
            arr = (Process * 64)()
            count = C.c_uint(len(arr))
            check(
                lib.nvmlDeviceGetComputeRunningProcesses_v2(handle, C.byref(count), arr)
            )
            peak[0] = max(peak[0], sum(p.bytes for p in arr[: count.value]))

        stop = threading.Event()

        def loop():
            try:
                while not stop.wait(0.01):
                    sample()
            except BaseException as exc:
                errors.append(exc)

        sample()
        worker = threading.Thread(target=loop)
        worker.start()
        try:
            yield peak
        finally:
            stop.set()
            worker.join()
            sample()
        if errors:
            raise errors[0]
    finally:
        lib.nvmlShutdown()


def receive_inputs():
    """Wait until the host has begun measuring and published this scene."""
    import socket

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect("/delivery/begin.sock")
        if sock.recv(1) != b"G":
            raise RuntimeError("Input delivery failed")
