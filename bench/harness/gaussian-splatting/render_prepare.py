"""Freeze camera metadata, RGB8 targets and upstream trained Gaussian models for the rendering pilot."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from scene.dataset_readers import readColmapSceneInfo
from utils.camera_utils import loadCam

raw, target = map(Path, sys.argv[1:])
infos = readColmapSceneInfo(str(raw), "images", True).test_cameras
cameras = []
targets = {}
for i, info in enumerate(infos):
    cam = loadCam(SimpleNamespace(resolution=-1, data_device="cuda"), i, info, 1.0)
    attrs = {
        k: getattr(cam, k)
        for k in (
            "image_width",
            "image_height",
            "FoVx",
            "FoVy",
            "znear",
            "zfar",
            "image_name",
            "uid",
            "colmap_id",
        )
    }
    for k in (
        "world_view_transform",
        "full_proj_transform",
        "projection_matrix",
        "camera_center",
    ):
        attrs[k] = getattr(cam, k).cpu()
    cameras.append(attrs)
    targets[cam.image_name] = (
        cam.original_image[:3].mul(255).add_(0.5).clamp_(0, 255).byte().cpu()
    )
torch.save(cameras, target / "cameras.pt")
torch.save(targets, target / "targets.pt")
