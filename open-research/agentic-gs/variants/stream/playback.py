"""Standalone PNG export. Only a packet sequence and query cameras are needed."""

import ctypes as C
import json

import numpy as np
from PIL import Image

from .clip import FRAMES, packets
from .n3dv import H, W
from .player.lgs import Player


def queries(path):
    items = json.loads(path.read_text())
    if not isinstance(items, list) or not 1 <= len(items) <= FRAMES:
        raise ValueError("Provide a list with one camera or one per frame")
    poses = []
    for item in items:
        if not isinstance(item, dict) or not {"w2c", "K"} <= item.keys():
            raise ValueError("Each camera requires w2c and K")
        w2c = np.asarray(item["w2c"], dtype=np.float32)
        intr = np.asarray(item["K"], dtype=np.float32)
        if (
            w2c.shape != (4, 4)
            or intr.shape != (3, 3)
            or not np.isfinite(w2c).all()
            or not np.isfinite(intr).all()
            or min(intr[0, 0], intr[1, 1]) <= 0
            or not np.allclose(w2c[3], [0, 0, 0, 1])
            or not np.allclose(intr[2], [0, 0, 1])
            or intr[0, 1]
            or intr[1, 0]
        ):
            raise ValueError("Expected a finite 4x4 world-to-camera pose and a 3x3 pinhole K")
        poses.append((w2c.tolist(), intr.tolist()))
    return poses


def render(args):
    poses = queries(args.cameras)
    player = Player()
    lib = player.lib
    lib.display_target.argtypes = []
    lib.display_target.restype = C.c_void_p
    lib.download_rgb.argtypes = [C.c_void_p, C.c_size_t]
    target = lib.display_target()
    if not target:
        raise RuntimeError("Could not allocate the player display")
    rgb = np.empty((3, H, W), dtype=np.float32)
    with args.input.open("rb") as f:
        args.out.mkdir(parents=True, exist_ok=False)
        for t, payload in packets(f):
            if len(poses) > 1 and t >= len(poses):
                raise ValueError("Missing camera for this frame")
            player.push(t, payload)
            player.render(*poses[0 if len(poses) == 1 else t], target)
            if lib.download_rgb(rgb.ctypes.data, rgb.nbytes):
                raise RuntimeError("CUDA display download failed")
            pixels = np.rint(255 * rgb.transpose(1, 2, 0)).astype(np.uint8)
            Image.fromarray(pixels).save(args.out / f"{t:04d}.png", compress_level=1)
    if len(poses) not in (1, t + 1):
        raise ValueError("More cameras than frames")
    return dict(frames=t + 1, width=W, height=H, cameras=len(poses))
