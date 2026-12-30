"""Judge-owned device clock and private GPU snapshot for every scored sweep."""

import hashlib
import json
import math
import os
import random
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from cuda_ipc import DeviceMemory
from frame_wire import GPU_PROTOCOL, MATRICES, POSE_FLOATS, pack_metadata
from gpu_meter import sample_memory
from runtime import H, read, save


def packets(path):
    cams = torch.load(path, map_location="cpu", weights_only=True)
    rows = [
        {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in cam.items()}
        for cam in cams
    ]
    if not rows or len({r["image_name"] for r in rows}) != len(rows):
        raise ValueError("Invalid camera manifest")
    return rows


def warm_camera():
    view = torch.eye(4)
    view[3, 2] = 8.0
    projection = torch.zeros(4, 4)
    projection[0, 0] = projection[1, 1] = 1 / math.tan(0.5)
    projection[2, 2] = 100 / (100 - 0.01)
    projection[2, 3] = 1
    projection[3, 2] = -0.01 * 100 / (100 - 0.01)
    return dict(
        image_width=256,
        image_height=256,
        FoVx=1.0,
        FoVy=1.0,
        znear=0.01,
        zfar=100.0,
        uid=0,
        colmap_id=0,
        image_name="warm",
        world_view_transform=view.tolist(),
        full_proj_transform=(view @ projection).tolist(),
        projection_matrix=projection.tolist(),
        camera_center=[0.0, 0.0, -8.0],
    )


def run_sweeps(rows, quantize, make_command, folder, uuid, seed, gpu):
    from hardware import render_cpu_set

    commands = []
    for rep in range(3):
        rd = folder / f"sweep-{rep}"
        (rd / "cache").mkdir(parents=True)
        channel = rd / "channel"
        channel.mkdir()
        commands.append(list(map(str, make_command(channel, rd))))
    spec = folder / "meter-input.json"
    save(
        spec,
        dict(rows=rows, quantize=quantize, commands=commands, uuid=uuid, seed=seed),
    )
    allowed = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, render_cpu_set(gpu, allowed))
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=uuid,
            PYTHONPATH=os.pathsep.join([str(Path(__file__).parent), str(H)]),
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="2",
            PYTHONDONTWRITEBYTECODE="1",
        )
        with (folder / "meter.log").open("wb") as log:
            proc = subprocess.run(
                [sys.executable, __file__, spec],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=1200,
            )
        if proc.returncode:
            raise RuntimeError(
                f"GPU frame meter failed; see {folder / 'meter.log'}: "
                + (folder / "meter.log").read_text(errors="replace")[-1500:]
            )
    finally:
        os.sched_setaffinity(0, allowed)
    return read(folder / "timing.json")


def accept_renderer(server, proc, start, rd):
    server.settimeout(0.2)
    while time.perf_counter() - start < 180:
        if proc.poll() is not None:
            raise RuntimeError(f"Renderer startup failed: {rd / 'draw.log'}")
        try:
            link, _ = server.accept()
            return link
        except socket.timeout:
            pass
    raise TimeoutError("Renderer startup exceeded 180 seconds")


def capture(order, quantize, command, rd, uuid):
    dims = [(r["image_width"], r["image_height"]) for r in order]
    itemsize = 1 if quantize else 4
    sizes = [3 * w * h * itemsize for w, h in dims]
    packed = torch.cat(
        [
            torch.as_tensor(r[k], dtype=torch.float32).reshape(-1)
            for r in order
            for k in MATRICES
        ]
    ).cuda()
    if packed.numel() != len(order) * POSE_FLOATS:
        raise ValueError("Wrong pose layout")
    metadata = pack_metadata(order)
    private = torch.empty(sum(sizes), dtype=torch.uint8, device="cuda")
    mem = DeviceMemory()
    stream = torch.cuda.current_stream()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Initialize the lazy event handles before the scored interval.
    begin.record(stream)
    end.record(stream)
    with (
        mem.export(packed.numel() * 4) as (poses, pose_handle),
        mem.export(sum(sizes)) as (frames, frame_handle),
        socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as server,
    ):
        init = json.dumps(
            dict(
                dimensions=dims,
                poses=pose_handle.hex(),
                frames=frame_handle.hex(),
                warm=warm_camera(),
            )
        ).encode()
        torch.cuda.synchronize()
        directory = os.open(rd / "channel", os.O_RDONLY | os.O_DIRECTORY)
        try:
            server.bind(f"/proc/self/fd/{directory}/frames")
        finally:
            os.close(directory)
        server.listen(1)
        with (rd / "draw.log").open("wb") as log, sample_memory(uuid) as peak:
            overhead = peak[0]
            start = time.perf_counter()
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            try:
                with accept_renderer(server, proc, start, rd) as link:
                    link.settimeout(max(0.01, 180 - (time.perf_counter() - start)))
                    link.sendall(init)
                    if link.recv(2) != b"R":
                        raise RuntimeError(
                            f"Renderer initialization failed: {rd / 'draw.log'}"
                        )
                    setup = time.perf_counter() - start
                    setup_gib = max(0, peak[0] - overhead) / 2**30
                    link.settimeout(60)
                    begin.record(stream)
                    mem.copy(
                        poses, packed.data_ptr(), packed.numel() * 4, stream.cuda_stream
                    )
                    stream.synchronize()
                    link.sendall(metadata)
                    if link.recv(2) != b"F":
                        raise ValueError(f"Missing rendered sweep: {rd / 'draw.log'}")
                    # Capture into unshared memory before the trusted end event. A finish
                    # message alone cannot stop the clock or substitute later pixels.
                    mem.copy(private.data_ptr(), frames, sum(sizes), stream.cuda_stream)
                    end.record(stream)
                    end.synchronize()
                    elapsed = begin.elapsed_time(end)
                    link.sendall(b"K")
                if proc.wait(timeout=30):
                    raise RuntimeError(f"Renderer failed: {rd / 'draw.log'}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid CUDA event interval")
    # One D2H per sweep, after both CUDA timestamps and after the worker has exited.
    cpu = private.cpu()
    dtype = torch.uint8 if quantize else torch.float32
    result = {}
    for row, chunk in zip(order, cpu.split(sizes)):
        shape = (3, row["image_height"], row["image_width"])
        result[row["image_name"]] = chunk.view(dtype).reshape(shape)
    return elapsed, setup, setup_gib, result


def meter(spec):
    conf = read(spec)
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda")
    rows = conf["rows"]
    rng = random.Random(conf["seed"])
    saved = {}
    hashes = {}
    durations = []
    setup_s = []
    setup_mem = []
    for i, cmd in enumerate(conf["commands"]):
        order = list(rows)
        rng.shuffle(order)
        elapsed, s, gib, frames = capture(
            order, conf["quantize"], cmd, spec.parent / f"sweep-{i}", conf["uuid"]
        )
        seen = {
            k: hashlib.sha256(v.numpy().data).hexdigest() for k, v in frames.items()
        }
        if i == 0:
            hashes = seen
            saved = frames
        elif seen != hashes:
            raise ValueError("Timed pixels differ across fresh renderer processes")
        durations.append(elapsed)
        setup_s.append(s)
        setup_mem.append(gib)
    torch.save(saved, spec.parent / "rgb.pt")
    save(spec.parent / "frame-hashes.json", hashes)
    save(
        spec.parent / "frame-times.json",
        dict(
            gpu=conf["uuid"],
            protocol=GPU_PROTOCOL,
            cpus=sorted(os.sched_getaffinity(0)),
            views=len(rows),
            sweep_ms=durations,
        ),
    )
    save(
        spec.parent / "timing.json",
        dict(
            delivery_protocol=GPU_PROTOCOL,
            ms_per_frame=statistics.median(durations) / len(rows),
            setup_seconds=max(setup_s),
            setup_GiB=max(setup_mem),
        ),
    )


if __name__ == "__main__":
    meter(Path(sys.argv[1]))
