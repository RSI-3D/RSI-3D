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

import os
from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal
from concurrent.futures import ThreadPoolExecutor

WARNED = False

def _load_cam_image(args, cam_info, resolution_scale):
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

    resized_image_rgb = PILtoTorch(cam_info.image, resolution)

    gt_image = resized_image_rgb[:3, ...]
    loaded_mask = None

    if resized_image_rgb.shape[1] == 4:
        loaded_mask = resized_image_rgb[3:4, ...]

    return gt_image, loaded_mask

def loadCam(args, id, cam_info, resolution_scale):
    gt_image, loaded_mask = _load_cam_image(args, cam_info, resolution_scale)
    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, 
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    camera_list = []
    # JPEG decoding and resizing are independent for every camera.  Pillow's
    # image operations release the GIL, so a small bounded thread pool keeps
    # all CPU cores busy while preserving exact per-image results.  Process in
    # chunks to avoid retaining a second full copy of the training images.
    workers = min(24, max(1, 6 * (os.cpu_count() or 1)), max(1, len(cam_infos)))
    chunk_size = 32
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(cam_infos), chunk_size):
            chunk = cam_infos[start:start + chunk_size]
            prepared = list(pool.map(
                lambda c: _load_cam_image(args, c, resolution_scale),
                chunk,
            ))
            for offset, (c, (gt_image, loaded_mask)) in enumerate(zip(chunk, prepared)):
                camera_list.append(Camera(
                    colmap_id=c.uid, R=c.R, T=c.T,
                    FoVx=c.FovX, FoVy=c.FovY,
                    image=gt_image, gt_alpha_mask=loaded_mask,
                    image_name=c.image_name, uid=start + offset,
                    data_device=args.data_device,
                ))

    return camera_list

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
