"""Common GPU preparation shared by the four frozen methods."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from bootstrap.jpeg import decode_images
from bootstrap.native import Renderer, addr, make_cameras, subsample
from dataset import cloud, cloud_hash, matrix, read_cameras, size, split


def seed_model(xyz, rgb, radius):
    device = "cuda"
    points = torch.as_tensor(xyz, device=device).contiguous()
    colors = torch.as_tensor(rgb.astype(np.float64) / 255.0, dtype=torch.float32, device=device)
    n = len(xyz)
    distances = torch.zeros(n, device=device)
    knn = ct.CDLL(str(Path(__file__).parent / "bootstrap/knn.so"))
    knn.initialDistances.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
    rc = knn.initialDistances(n, addr(points), addr(distances))
    if rc:
        raise RuntimeError(f"Initial 3-NN distance kernel failed with CUDA error {rc}")
    rotation = torch.zeros((n, 4), device=device)
    rotation[:, 0] = 1.0
    opacity = torch.full((n, 1), 0.1, device=device)
    return SimpleNamespace(
        spatial_lr_scale=radius,
        _xyz=points,
        _rotation=rotation,
        _opacity=torch.log(opacity / (1 - opacity)),
        _scaling=distances.clamp_min(1.0e-7).sqrt().log()[:, None].repeat(1, 3),
        _features_dc=((colors - 0.5) / 0.28209479177387814)[:, None, :],
        _features_rest=torch.zeros((n, 15, 3), device=device),
    )


def load_images(paths):
    with Image.open(paths[0]) as im:
        target = size(*im.size)
    try:
        decoded = decode_images(paths, target)
        if decoded is not None:
            return decoded, "nvjpeg"
    except (OSError, RuntimeError) as exc:
        print(f"Using Pillow for training images ({exc})", flush=True)

    def read(path):
        with Image.open(path) as im:
            return torch.from_numpy(np.array(im.convert("RGB").resize(size(*im.size))))

    with ThreadPoolExecutor(max_workers=4) as pool:
        images = [
            im.cuda(non_blocking=True).permute(2, 0, 1).contiguous().float().mul_(1 / 255.0).half()
            for im in pool.map(read, paths)
        ]
    return images, "pillow"


def spatial_order(positions, radius):
    p = positions[:, :3] - positions[:, :3].mean(0)
    v = ((p / (p.abs() + radius) + 1) * 511.5).int()

    def spread(n):
        n = (n | (n << 16)) & 0x030000FF
        n = (n | (n << 8)) & 0x0300F00F
        n = (n | (n << 4)) & 0x030C30C3
        return (n | (n << 2)) & 0x09249249

    x, y, z = spread(v).unbind(1)
    return (x | (y << 1) | (z << 2)).argsort()


@torch.no_grad()
def prepare(scene, all_views):
    sparse = scene / "sparse/0"
    cameras, held = split(read_cameras(sparse), all_views)
    if len(cameras) < 2:
        raise ValueError("Need at least two training cameras")
    xyz, rgb = cloud(sparse, {r["id"] for r in cameras})
    cameras.sort(key=lambda c: c["name"])
    random.shuffle(cameras)
    paths = [scene / "images" / c["name"] for c in cameras]
    matrices = np.stack([matrix(c).astype(np.float32).T for c in cameras])
    centers = np.linalg.inv(matrices)[:, 3, :3].copy()
    radius = 1.1 * float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Training cameras must have nonzero spatial extent")
    pc = seed_model(xyz, rgb, radius)
    images, decoder = load_images(paths)
    if len({tuple(im.shape) for im in images}) != 1:
        raise ValueError("Use a common image resolution within each scene")
    projections = []
    for cam, m in zip(cameras, matrices):
        tx, ty = cam["width"] / (2 * cam["fx"]), cam["height"] / (2 * cam["fy"])
        proj = np.diag(np.float32([1 / tx, 1 / ty, 100 / 99.99, 0]))
        proj[2, 3], proj[3, 2] = -1 / 99.99, 1
        projections.append((proj @ m.T).T)
    projections = torch.tensor(np.stack(projections), device="cuda").contiguous()
    matrices = torch.tensor(matrices, device="cuda").contiguous()
    centers = torch.tensor(centers, device="cuda")
    views = []
    for i, c in enumerate(cameras):
        views.append(
            SimpleNamespace(
                image=images[i],
                matrix=matrices[i],
                projection=projections[i],
                center=centers[i],
                tanx=c["width"] / (2 * c["fx"]),
                tany=c["height"] / (2 * c["fy"]),
            )
        )
    engine = Renderer(pc, views, False)
    engine.align(spatial_order(engine.params[0], radius).int())
    small = []
    for view in views:
        im = view.image
        if im.size(1) % 2 == 0 and im.size(2) % 2 == 0:
            low = F.avg_pool2d(im, 2, 2)
        else:
            low = F.interpolate(
                im[None], (im.size(1) // 2, im.size(2) // 2), mode="bilinear", align_corners=False
            )[0]
        small.append(SimpleNamespace(**{**vars(view), "image": low}))
    reduced = make_cameras(small)
    phases = [subsample(engine.cameras, x, y) for y in range(2) for x in range(2)]
    offsets = torch.zeros((len(views), 4), device="cuda")
    for group in [engine.cameras, reduced, *phases]:
        for i, c in enumerate(group):
            c.offset = offsets.data_ptr() + 16 * i
    ctx = SimpleNamespace(
        pc=pc, views=views, engine=engine, reduced=reduced, phases=phases, offsets=offsets
    )
    details = dict(
        train_views=len(cameras),
        held_views=len(held),
        initial_points=len(xyz),
        cloud_sha256=cloud_hash(xyz, rgb),
        decoder=decoder,
        resolution=list(reversed(images[0].shape[1:])),
    )
    return ctx, details
