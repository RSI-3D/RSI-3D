"""COLMAP training input. The benchmark has already split the cameras."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple
import random
import numpy as np
from PIL import Image
import torch

from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary, qvec2rotmat
from scene.dataset_readers import fetchPly
from scene.jpeg import decode_images


class View(NamedTuple):
    image: torch.Tensor
    matrix: torch.Tensor
    projection: torch.Tensor
    center: torch.Tensor
    tanx: float
    tany: float


def dimensions(w, h, resolution):
    if resolution in (1, 2, 4, 8):
        return round(w / resolution), round(h / resolution)
    scale = w / (min(w, 1600) if resolution == -1 else resolution)
    return int(w / scale), int(h / scale)


def decode(path, resolution):
    with Image.open(path) as image:
        size = dimensions(*image.size, resolution)
        if image.mode != "RGB":
            image = image.convert("RGB")
        if size != image.size:
            image = image.resize(size)
        return torch.from_numpy(np.array(image))


def load_images(paths, resolution):
    with Image.open(paths[0]) as im:
        target_size = dimensions(*im.size, resolution)
    try:
        images = decode_images(paths, target_size)
        if images is not None:
            return images
    except (OSError, RuntimeError) as exc:
        print("Using Pillow to decode images after", exc)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(decode, p, resolution) for p in paths]
        return [job.result().cuda(non_blocking=True).permute(2, 0, 1).contiguous()
                .float().mul_(1/255.).half() for job in jobs]


def load_training(args, model):
    source = Path(args.source_path)
    sparse = source / "sparse" / "0"
    extr = read_extrinsics_binary(sparse / "images.bin", read_observations=False)
    intr = read_intrinsics_binary(sparse / "cameras.bin")
    cams = sorted(extr.values(), key=lambda c: c.name)
    random.shuffle(cams)
    paths = [source / args.images / Path(c.name).name for c in cams]
    matrices, projections, fields = [], [], []
    for cam in cams:
        calibration = intr[cam.camera_id]
        fx, fy = calibration.params[:2]
        if calibration.model == 'SIMPLE_PINHOLE':
            fy = fx
        tanx, tany = calibration.width / (2*fx), calibration.height / (2*fy)
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = qvec2rotmat(cam.qvec)
        view[:3, 3] = cam.tvec
        proj = np.diag(np.float32([1/tanx, 1/tany, 100/99.99, 0]))
        proj[2, 3], proj[3, 2] = -1/99.99, 1
        matrices.append(view.T)
        projections.append((proj @ view).T)
        fields.append((float(tanx), float(tany)))
    centers = np.linalg.inv(np.stack(matrices))[:, 3, :3].copy()
    radius = 1.1 * float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
    model.create_from_pcd(fetchPly(sparse / 'points3D.ply'), radius)
    matrices = torch.tensor(np.stack(matrices), device='cuda').contiguous()
    projections = torch.tensor(np.stack(projections), device='cuda').contiguous()
    centers = torch.tensor(centers, device='cuda')
    images = load_images(paths, args.resolution)
    return [View(img, matrices[i], projections[i], centers[i], *fields[i])
            for i, img in enumerate(images)]
