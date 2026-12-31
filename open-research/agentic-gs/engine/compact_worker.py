"""Single-use subprocesses for camera estimation, fitting and first-frame decoding."""

import os
from pathlib import Path
import random
import socket
import sys
from types import SimpleNamespace
import time

import numpy as np
import torch
from compact_wire import get, send, expect
import rsi_package


def solve(sock, seed, limit, role):
    from cuda_ipc import DeviceMemory
    from compact_wire import take, recv

    sys.path.insert(0, str(BUILD / "front"))
    import solve as candidate

    ctx = SimpleNamespace(
        scratch=SCRATCH / "job", seed=seed, limit_s=limit, poses_only=False, stage=role
    )
    ctx.scratch.mkdir()
    if hasattr(candidate, "warmup"):
        candidate.warmup(ctx)
    mem = DeviceMemory()
    torch.cuda.synchronize()
    sock.sendall(b"R")
    gate = get(sock)
    ctx.start = gate["start_ns"] / 1e9
    ctx.deadline = ctx.start + limit
    ctx.remaining = lambda: ctx.deadline - time.perf_counter()
    ctx.names = tuple(gate["names"])
    with mem.open(bytes.fromhex(gate["handle"])) as ptr:
        # Alias the single dedicated RGB8 allocation. No reread, decode or extra upload.
        shared = SimpleNamespace(
            __cuda_array_interface__={
                "shape": tuple(gate["shape"]),
                "typestr": "|u1",
                "data": (ptr, False),
                "version": 3,
            }
        )
        ctx.rgb = torch.as_tensor(shared, device="cuda")
        if ctx.rgb.data_ptr() != ptr or ctx.rgb.dtype != torch.uint8:
            raise ValueError("Expected the host CUDA allocation")
        if role == "pose":
            sparse = Path(candidate.estimate(ctx))
            for name in ("cameras.bin", "images.bin"):
                send(sock, (sparse / name).read_bytes())
            path = sparse / "xyz.f32"
            send(sock, b"X" + (path.read_bytes() if path.exists() else b""))
        else:
            ctx.sparse = ctx.scratch / "ready/sparse/0"
            ctx.sparse.mkdir(parents=True)
            for name, size in (
                ("cameras.bin", 1 << 20),
                ("images.bin", 256 << 20),
                ("xyz.f32", 256 << 20),
            ):
                payload = recv(sock, size)
                if name == "xyz.f32":
                    if payload[:1] != b"X":
                        raise ValueError("Missing geometry")
                    payload = payload[1:]
                (ctx.sparse / name).write_bytes(payload)
            obj = candidate.fit(ctx)
            desc, tensors = rsi_package.encode(obj)
            torch.cuda.synchronize()
            send(sock, desc)
            with mem.open(bytes(take(sock, 64))) as dst:
                offset = 0
                for x in tensors:
                    if x.nbytes:
                        mem.copy(
                            dst + offset, x.data_ptr(), x.nbytes, torch.cuda.current_stream().cuda_stream
                        )
                        offset += x.nbytes
                torch.cuda.synchronize()
            sock.sendall(b"F")
        torch.cuda.synchronize()
        del ctx.rgb
    expect(sock, b"K")


@torch.inference_mode()
def render(sock):
    from compact_wire import recv
    from frame_wire import MATRICES
    import rsi_model
    if hasattr(rsi_model,"warmup_render"):
        rsi_model.warmup_render()
    torch.cuda.synchronize()
    sock.sendall(b'R')
    blob = bytes(recv(sock, 10_000_000))

    path = SCRATCH / "client"
    path.mkdir()
    (path / "data.bin").write_bytes(blob)
    desc, _ = rsi_package.encode(rsi_package.package({"stream": blob}, counts="stream"), device="cpu")
    (path / "manifest.json").write_bytes(desc)
    draw = rsi_model.prepare_files(path, rsi_package.inspect_package(path))
    pose = get(sock)
    for k in MATRICES:
        pose[k] = torch.tensor(pose[k], device="cuda", dtype=torch.float32)
    c = SimpleNamespace(**pose)
    pixels = draw(c).float().clamp(0, 1).mul_(255).add_(0.5).to(torch.uint8)
    sock.sendall(pixels.contiguous().cpu().numpy().data)
    expect(sock,b"K")

if __name__ == "__main__":
    role, seed, limit, directory, temp = sys.argv[1:]
    BUILD = Path(directory)
    SCRATCH = Path(temp)
    os.environ["LOCAL_SFM_BUILD"] = str(BUILD / "gs")
    sys.path.insert(0, str(BUILD / "gs"))
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.set_device(0)
    torch.zeros(1, device="cuda").add_(1)
    # The socket is a private full-duplex stdin, never an inherited host directory.
    with socket.socket(fileno=os.dup(0)) as link:
        if role in ("pose", "fit"):
            solve(link, seed, float(limit), role)
        elif role == "render":
            render(link)
        else:
            raise ValueError("Unknown worker")
