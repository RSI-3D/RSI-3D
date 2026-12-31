"""Reconstruct a single independent Compact scene from decoded, unposed photographs."""

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

import rsi_package
from compact_geometry import decode, world_to_camera
from compact_wire import expect, message, recv, send, take
from cuda_ipc import DeviceMemory, PTR, SIZE
from dataset import size
from frame_wire import MATRICES

ENGINE = Path(__file__).resolve().parent
ROOT = ENGINE.parent
CLOCK = time.perf_counter


def photo_split(scene, seed, all_views=False, key=None):
    """Split on the original names, then shuffle independently of the pose worker."""
    paths = sorted(p for p in (scene / "images").iterdir()
                   if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(paths) < 3 or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Supply at least three photographs with unique stems in SCENE/images")
    held = set() if all_views else {p.name for p in paths[::8]}
    key = key or scene.name
    random.Random(f"standard:{key}:{seed}").shuffle(paths)
    aliases = {}
    for i, path in enumerate(paths):
        alias = hashlib.sha256(f"all-{seed}-{key}-{i}".encode()).hexdigest()[:16] + ".jpg"
        aliases[alias] = path.name
    names = sorted(aliases)
    train = [n for n in names if aliases[n] not in held]
    queries = sorted([n for n in names if aliases[n] in held], key=aliases.get)
    return aliases, names, train, queries


def photos(scene, aliases, names):
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image

    def load(name):
        with Image.open(scene / "images" / aliases[name]) as im:
            rgb = im.convert("RGB")
            target = size(*rgb.size)
            if rgb.size != target:
                rgb = rgb.resize(target, Image.Resampling.BICUBIC)
            return np.asarray(rgb).transpose(2, 0, 1)

    with ThreadPoolExecutor(4) as pool:
        frames = pool.map(load, names)
        first = next(frames)
        cpu = np.empty((len(names), *first.shape), dtype=np.uint8)
        cpu[0] = first
        for i, frame in enumerate(frames, 1):
            if frame.shape != first.shape:
                raise ValueError("All input photographs must have the same working dimensions")
            cpu[i] = frame
    return cpu


def digest(names, batch):
    h = hashlib.sha256()
    for name, frame in zip(names, batch, strict=True):
        h.update(name.encode())
        h.update(frame)
    return h.hexdigest()


def compact_camera(row):
    import torch

    result = {k: torch.tensor(row[k], device="cuda", dtype=torch.float32) for k in MATRICES}
    for k in ("image_width", "image_height", "FoVx", "FoVy", "znear", "zfar"):
        result[k] = row[k]
    return SimpleNamespace(**result)


def query(name, prediction, shape):
    """Use the predicted pose and principal point directly, without test-time adjustment."""
    import torch

    rot, trans, fx, fy, dx, dy = world_to_camera(prediction)
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = rot.T, trans
    world = torch.tensor(np.linalg.inv(np.linalg.inv(view)).astype(np.float32), device="cuda").T
    near, far = 0.01, 100.0
    proj = torch.tensor([
        [1 / math.tan(fx / 2), 0, dx, 0],
        [0, 1 / math.tan(fy / 2), dy, 0],
        [0, 0, far / (far - near), -far * near / (far - near)],
        [0, 0, 1, 0],
    ], device="cuda", dtype=torch.float32).T
    return dict(name=name, image_width=shape[-1], image_height=shape[-2],
                FoVx=fx, FoVy=fy, znear=near, zfar=far,
                world_view_transform=world.tolist(), projection_matrix=proj.tolist(),
                full_proj_transform=(world[None].bmm(proj[None]))[0].tolist(),
                camera_center=world.inverse()[3, :3].tolist())


@contextlib.contextmanager
def worker(role, directory, seed, seconds, target):
    env = dict(os.environ, PYTHONHASHSEED=str(seed), AUDIT_SEED=str(seed),
               OMP_NUM_THREADS="2" if role == "render" else "4",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", RSI_FIT_LIMIT=str(seconds),
               RSI_E2E_SECONDS=str(seconds))
    if role != "render" and target is not None:
        env.update(PRODUCT_MODE="single", RD_TARGET_BYTES=str(target), RD_LEVELS=json.dumps([target]))
    with tempfile.TemporaryDirectory() as scratch, contextlib.ExitStack() as owned:
        parent, child = socket.socketpair()
        owned.enter_context(parent)
        owned.enter_context(child)
        cmd = [sys.executable, "-B", ENGINE / "compact_worker.py", role, str(seed),
               str(seconds), directory, scratch]
        proc = subprocess.Popen(cmd, stdin=child, env=env, cwd=scratch, stdout=sys.stderr)
        child.close()
        parent.settimeout(180)
        try:
            yield parent
            if proc.wait(timeout=30):
                raise RuntimeError(f"{role} worker failed")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def receive(link, mem, stack, cap):
    import torch

    descriptor = bytes(recv(link, rsi_package.PACKET))
    info = rsi_package.parse(descriptor)
    if cap is not None and (len(info.fields) != 1 or next(iter(info.fields.values()))["dtype"] != "uint8"
            or not 0 < info.size <= cap):
        raise ValueError("Unexpected encoded scene buffer")
    shared, handle = stack.enter_context(mem.export(info.size))
    private = torch.empty(info.size, dtype=torch.uint8, device="cuda")
    mem.call("cuMemsetD8_v2", PTR(shared), 255, SIZE(info.size))
    mem.call("cuCtxSynchronize")
    link.sendall(handle)
    expect(link, b"F")
    mem.copy(private.data_ptr(), shared, info.size, torch.cuda.current_stream().cuda_stream)
    mem.call("cuCtxSynchronize")
    if cap is None:
        return descriptor, info, private
    return private.cpu().numpy().tobytes(), info.count


def reconstruct(args, trial, directory, split, cpu):
    import torch

    aliases, names, train, held = split
    pos = {name: i for i, name in enumerate(names)}
    rgb_sha = digest(names, cpu)
    torch.cuda.set_device(0)
    torch.zeros(1, device="cuda")
    mem = DeviceMemory()
    with contextlib.ExitStack() as stack:
        solver, fitter, client = [
            stack.enter_context(worker(role, directory, args.seed, args.seconds, args.target))
            for role in ("pose", "fit", "render")
        ]
        for channel in (solver, fitter, client):
            expect(channel, b"R")
        # Measure one cold scene after synthetic worker warm-up. No reference poses.
        start = CLOCK()
        address, handle = stack.enter_context(mem.export(cpu.nbytes))
        mem.call("cuMemcpyHtoD_v2", PTR(address), PTR(cpu.ctypes.data), SIZE(cpu.nbytes))
        uploaded = CLOCK()
        message(solver, dict(start_ns=round(start * 1e9), names=names, shape=cpu.shape, handle=handle.hex()))
        frame = cpu[0].nbytes
        dst, fit_handle = stack.enter_context(mem.export(frame * len(train)))
        for j, name in enumerate(train):
            mem.copy(dst + j * frame, address + pos[name] * frame, frame, None)
        mem.call("cuCtxSynchronize")
        cal, ext, cloud = recv(solver, 1 << 20), recv(solver, 256 << 20), recv(solver, 256 << 20)
        if (cloud[:1] != b"X" or (len(cloud) - 1) % 12
                or not np.isfinite(np.frombuffer(cloud, dtype="<f4", offset=1)).all()):
            raise ValueError("Invalid sparse geometry")
        solver.sendall(b"K")
        pred, ci, ce = decode(bytes(cal), bytes(ext), aliases, train)
        posed = CLOCK()
        message(fitter, dict(start_ns=round(start * 1e9), names=train,
                             shape=(len(train), *cpu.shape[1:]), handle=fit_handle.hex()))
        for data in (ci, ce, cloud):
            send(fitter, data)
        raw, count = receive(fitter, mem, stack, args.target)
        delivered = CLOCK()
        if not args.target * 7 // 8 <= len(raw) <= args.target:
            raise ValueError(f"Encoded size outside target band: {len(raw)} bytes")
        queries = held or sorted(train, key=aliases.get)
        n = queries[0]
        pose = query(aliases[n], pred[n], cpu.shape)
        send(client, raw)
        message(client, dict(pose, image_name="0", uid=0, colmap_id=0))
        pixels = take(client, frame)
        first = CLOCK()
        client.sendall(b"K")
        fitter.sendall(b"K")
    cameras = [query(aliases[n], pred[n], cpu.shape) for n in queries]
    elapsed = delivered - start
    meta = dict(profile=args.profile, trial=trial, seed=args.seed, all_views=args.all_views,
                input_sha256=rgb_sha, registered=len(names), train_views=len(train), held_views=len(held),
                model_bytes=len(raw), target_bytes=args.target, gaussians=count,
                upload_s=uploaded-start, geometry_s=posed-uploaded, fit_encode_s=delivered-posed,
                file_s=elapsed, first_s=first-start, first_rgb_sha256=hashlib.sha256(pixels).hexdigest(),
                budget_s=args.seconds, individual_over_target=elapsed > args.seconds,
                time_rule="mean_per_cap_13" if args.seconds == .5 else "per_file",
                on_time=None if args.seconds == .5 else elapsed <= args.seconds,
                hashes={"scene.bin": hashlib.sha256(raw).hexdigest()})
    return raw, cameras, meta


def fit(args, trial, directory):
    if args.out.exists():
        raise FileExistsError(f"Choose a new directory for --out: {args.out}")
    split = photo_split(args.scene, args.seed, args.all_views)
    batch = photos(args.scene, split[0], split[1])
    raw, cameras, record = reconstruct(args, trial, directory, split, batch)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".agentic-") as tmp:
        dest = Path(tmp) / "run"
        (dest / "model").mkdir(parents=True)
        (dest / "model/scene.bin").write_bytes(raw)
        for name, obj in [("cameras", cameras), ("fit", record)]:
            (dest / (name + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
        dest.rename(args.out)
    print(json.dumps(record, indent=2))
