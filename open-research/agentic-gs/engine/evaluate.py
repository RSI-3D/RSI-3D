"""Time shuffled GPU sweeps and score their delivered RGB8 pixels."""

import hashlib
import json
import math
from pathlib import Path
import random
import socket
import statistics
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from cuda_ipc import DeviceMemory
from dataset import rendered_camera, size
from frame_wire import MATRICES, pack_metadata


def warm_camera():
    view = torch.eye(4)
    view[3, 2] = 8.0
    p = torch.zeros(4, 4)
    p[0, 0] = p[1, 1] = 1 / math.tan(0.5)
    p[2, 2] = 100 / 99.99
    p[2, 3] = 1
    p[3, 2] = -1 / 99.99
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
        full_proj_transform=(view @ p).tolist(),
        projection_matrix=p.tolist(),
        camera_center=[0.0, 0.0, -8.0],
    )


def capture(profile, package, cameras, order):
    rows = [dict(vars(cameras[i]), image_name=str(k), uid=k, colmap_id=k) for k, i in enumerate(order)]
    shapes = [(r["image_width"], r["image_height"]) for r in rows]
    sizes = [3 * w * h for w, h in shapes]
    packed = torch.cat([r[k].flatten() for r in rows for k in MATRICES])
    metadata = pack_metadata(rows)
    private = torch.empty(sum(sizes), dtype=torch.uint8, device="cuda")
    mem = DeviceMemory()
    stream = torch.cuda.current_stream()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    stop.record(stream)
    host, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with host, child, mem.export(packed.nbytes) as (poses, ph), mem.export(sum(sizes)) as (frames, fh):
        init = json.dumps(
            dict(dimensions=shapes, poses=ph.hex(), frames=fh.hex(), warm=warm_camera())
        ).encode()
        torch.cuda.synchronize()
        cmd = [
            sys.executable,
            "-B",
            Path(__file__).with_name("draw.py"),
            profile,
            package,
            str(child.fileno()),
        ]
        with subprocess.Popen(cmd, pass_fds=(child.fileno(),)) as proc:
            child.close()
            try:
                host.sendall(init)
                if host.recv(2) != b"R":
                    raise RuntimeError("Renderer failed to load the model")
                start.record(stream)
                mem.copy(poses, packed.data_ptr(), packed.nbytes, stream.cuda_stream)
                stream.synchronize()
                host.sendall(metadata)
                if host.recv(2) != b"F":
                    raise RuntimeError("Renderer stopped during a sweep")
                mem.copy(private.data_ptr(), frames, sum(sizes), stream.cuda_stream)
                stop.record(stream)
                stop.synchronize()
                elapsed = start.elapsed_time(stop)
                host.sendall(b"K")
                if proc.wait():
                    raise RuntimeError("Renderer failed")
            finally:
                if proc.poll() is None:
                    proc.kill()
    chunks = private.cpu().split(sizes)
    return elapsed, {i: x.reshape(3, h, w) for i, x, (w, h) in zip(order, chunks, shapes)}


def score(pred, target, window, loss):
    x = pred.cuda().float().div_(255)[None]
    y = target.cuda().float().div_(255)[None]
    mse = (x - y).square().mean()
    # Keep JSON finite for a perfect RGB8 match.
    psnr = 20 * torch.log10(1 / mse.clamp_min(1.0e-16).sqrt())

    def smooth(img):
        return F.conv2d(img, window, padding=5, groups=3)

    a, b = smooth(x), smooth(y)
    aa, bb, ab = a.square(), b.square(), a * b
    numerator = (2 * ab + 0.01**2) * (2 * (smooth(x * y) - ab) + 0.03**2)
    denominator = (aa + bb + 0.01**2) * ((smooth(x * x) - aa) + (smooth(y * y) - bb) + 0.03**2)
    result = dict(psnr=psnr.item(), ssim=(numerator / denominator).mean().item())
    if loss is not None:
        # The archived FastGS evaluator supplies [0,1] inputs directly.
        result["lpips"] = loss(x, y, normalize=False).item()
    return result


@torch.inference_mode()
def run(profile, package, poses, scene=None, images=None, lpips=False, repeats=3):
    if not poses:
        raise ValueError("Empty camera list")
    if profile.startswith(("compact-", "pose-free-")):
        from compact import compact_camera

        cameras = [compact_camera(row) for row in poses]
    else:
        cameras = [rendered_camera(row, i) for i, row in enumerate(poses)]
    rng = random.Random(0)
    measurements = []
    for _ in range(repeats):
        ids = list(range(len(cameras)))
        rng.shuffle(ids)
        measurements.append(capture(profile, package, cameras, ids))
    times = [r[0] for r in measurements]
    elapsed = statistics.median(times)
    frames = measurements[times.index(elapsed)][1]
    stable = all(torch.equal(batch[k], frames[k]) for _, batch in measurements for k in frames)
    result = dict(
        views=len(poses),
        sweep_ms=times,
        fps=1000 * len(poses) / elapsed,
        ms_per_frame=elapsed / len(poses),
        identical_rgb=stable if repeats > 1 else None,
    )
    if images is not None:
        images.mkdir(exist_ok=False, parents=True)
    loss = None
    if lpips:
        from lpips import LPIPS

        loss = LPIPS(net="vgg", verbose=False).eval().cuda()
    g = torch.tensor([math.exp(-((x - 5) ** 2) / 4.5) for x in range(11)])
    g /= g.sum()
    window = torch.outer(g, g)[None, None].expand(3, 1, 11, 11).contiguous().cuda()
    records = {}
    for i, pose in enumerate(poses):
        name = pose["name"]
        img = frames[i]
        item = {"rgb_sha256": hashlib.sha256(img.numpy().tobytes()).hexdigest()}
        if images is not None:
            Image.fromarray(img.permute(1, 2, 0).numpy()).save(images / f"{Path(name).stem}.png")
        if scene is not None:
            with Image.open(scene / "images" / name) as original:
                if size(*original.size) != (img.shape[2], img.shape[1]):
                    raise ValueError(f"Mixed view dimensions are unsupported ({name})")
                rgb = np.array(original.convert("RGB").resize((img.shape[2], img.shape[1])))
            target = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
            item.update(score(img, target, window, loss))
        records[name] = item
    if scene is not None:
        for metric in ("psnr", "ssim", "lpips"):
            if metric in next(iter(records.values())):
                result[metric] = statistics.fmean(x[metric] for x in records.values())
    result["per_view"] = records
    return result
