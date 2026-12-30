"""Fixed tensor layout. Hand the custodian an immutable memory snapshot over a local socket."""

import array
import fcntl
import math
import mmap
import os
import socket
import stat
import struct
from pathlib import Path

CLOCK = "host-to-sealed-gaussians-f32-v1"
# Linux ABI. The pinned Conda interpreters omit the memfd and fcntl constants.
SEALS = 0x0F  # SEAL, SHRINK, GROW, WRITE
ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)


def create_buffer():
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.memfd_create(b"gaussian-snapshot", 3)  # CLOEXEC | ALLOW_SEALING
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


def layout(method, n):
    if method != "tttlrm" or type(n) is not int or n <= 0:
        raise ValueError("Invalid Gaussian dimensions")
    return dict(
        xyz=(1, n, 3),
        feature=(1, n, 16, 3),
        scale=(1, n, 3),
        rotation=(1, n, 4),
        opacity=(1, n, 1),
    )


def nbytes(method, n):
    return 4 * sum(math.prod(s) for s in layout(method, n).values())


def send_snapshot(method, gs):
    import torch

    count = gs["xyz"].shape[1]
    size = nbytes(method, count)
    fd = create_buffer()
    try:
        os.ftruncate(fd, size)
        with mmap.mmap(fd, size) as target:
            offset = 0
            for name, shape in layout(method, count).items():
                x = gs[name]
                if (
                    tuple(x.shape) != shape
                    or not x.is_cuda
                    or not x.is_floating_point()
                ):
                    raise ValueError(
                        f"{name} must be a CUDA floating tensor of shape {shape}"
                    )
                view = torch.frombuffer(
                    target, dtype=torch.float32, count=x.numel(), offset=offset
                )
                view.view(shape).copy_(x.detach())
                offset += x.numel() * 4
                del view
            torch.cuda.synchronize()
        fcntl.fcntl(fd, ADD_SEALS, SEALS)
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as link:
            link.connect("/delivery/gaussians.sock")
            link.sendmsg(
                [struct.pack("<Q", count)],
                [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))],
            )
            if link.recv(1) != b"K":
                raise RuntimeError("Snapshot rejected")
    finally:
        os.close(fd)


def receive_snapshot(link, method):
    ints = array.array("i")
    message, ancillary, flags, _ = link.recvmsg(
        8, socket.CMSG_SPACE(ints.itemsize), socket.MSG_CMSG_CLOEXEC
    )
    for level, kind, buf in ancillary:
        if (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
            ints.frombytes(buf)
    try:
        if (
            len(ints) != 1
            or len(message) != 8
            or flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC)
        ):
            raise ValueError("Expected one complete sealed snapshot")
        fd = ints[0]
        (count,) = struct.unpack("<Q", message)
        size = nbytes(method, count)
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_size != size
            or size > 24 * 2**30
            or fcntl.fcntl(fd, GET_SEALS) & SEALS != SEALS
        ):
            raise ValueError("Unsealed or inconsistent Gaussian memory snapshot")
        # SCM_RIGHTS shares the sender's offset. Reopen the sealed inode at zero
        # so later seeks by the worker cannot affect the custodian's read.
        return open(f"/proc/self/fd/{fd}", "rb"), count
    finally:
        for fd in ints:
            os.close(fd)


def read_snapshot(folder, method):
    import torch

    file = Path(folder) / "gaussians.bin"
    size = file.stat().st_size
    n, remainder = divmod(size, nbytes(method, 1))
    if remainder or n <= 0:
        raise ValueError("Incomplete Gaussian payload")
    storage = torch.from_file(
        str(file), shared=False, size=size // 4, dtype=torch.float32
    )
    fields = {}
    offset = 0
    for k, shape in layout(method, n).items():
        num = math.prod(shape)
        x = storage.narrow(0, offset, num).view(shape).cuda()
        if not torch.isfinite(x).all().item():
            raise ValueError(f"Nonfinite Gaussian field {k}")
        fields[k] = x
        offset += num
    return fields
