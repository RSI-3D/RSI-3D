#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
from PIL import Image
import torch

from scene.cameras import Camera
from utils.graphics_utils import fov2focal

WARNED = False

def _resize_image(args, cam_info, resolution_scale):
    orig_w, orig_h = cam_info.image.size

    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))

    # Reopen file-backed images so the full-size decoded buffers can be freed
    # immediately after resizing. Blender frames can also be supplied in memory.
    if getattr(cam_info.image, "filename", None) == cam_info.image_path:
        with Image.open(cam_info.image_path) as image:
            resized = np.asarray(image.resize(resolution))
    else:
        resized = np.asarray(cam_info.image.resize(resolution))
    pixels = resized
    if pixels.dtype != np.uint8 or pixels.ndim != 3:
        pixels = np.divide(pixels, np.float32(255.0), dtype=np.float32)
    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    return torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))

def _make_camera(args, id, cam_info, resized_image_rgb):
    gt_image = resized_image_rgb[:3, ...]
    loaded_mask = None

    if resized_image_rgb.shape[0] == 4:
        loaded_mask = resized_image_rgb[3:4, ...]

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, 
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device)

def loadCam(args, id, cam_info, resolution_scale):
    return _make_camera(args, id, cam_info, _resize_image(args, cam_info, resolution_scale))

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    if len(cam_infos) <= 1:
        return [loadCam(args, i, c, resolution_scale) for i, c in enumerate(cam_infos)]
    workers = min(4, len(cam_infos), len(os.sched_getaffinity(0)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        images = pool.map(lambda camera: _resize_image(args, camera, resolution_scale), cam_infos)
        return [
            _make_camera(args, i, camera, pixels)
            for i, (camera, pixels) in enumerate(zip(cam_infos, images))
        ]

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry
