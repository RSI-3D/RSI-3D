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

from scene.cameras import Camera
import numpy as np
import os
import torch
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal
from concurrent.futures import ThreadPoolExecutor

WARNED = False
_DIV255 = {}


def _SCALAR_255(t):
    """Cached 0-dim 255.0 tensor (device keyed) for an exact IEEE division."""
    d = _DIV255.get(t.device)
    if d is None:
        d = torch.tensor(255.0, dtype=torch.float32, device=t.device)
        _DIV255[t.device] = d
    return d

def resolve_resolution(args, cam_info, resolution_scale):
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
    return resolution

def loadCam(args, id, cam_info, resolution_scale, image_tensor=None):
    if image_tensor is None:
        resolution = resolve_resolution(args, cam_info, resolution_scale)
        image_tensor = PILtoTorch(cam_info.image, resolution, getattr(args, "data_device", "cuda"))

    if image_tensor.dtype == torch.uint8:
        # 8-bit pixels were uploaded by the decode threads; do the (exactly
        # representable) uint8 -> float32 conversion and the /255 division on
        # the GPU.  Identical values to the CPU path, 4x fewer bytes over PCIe.
        # NOTE: dividing by a python scalar makes PyTorch multiply by the
        # reciprocal on CUDA (1 ULP off); dividing by a 0-dim tensor performs
        # the same correctly-rounded IEEE division as the host path.
        image_tensor = image_tensor.to(torch.float32)
        image_tensor = torch.div(image_tensor, _SCALAR_255(image_tensor))
        image_tensor = image_tensor.permute(2, 0, 1).contiguous()

    resized_image_rgb = image_tensor
    gt_image = resized_image_rgb[:3, ...]
    loaded_mask = None

    if resized_image_rgb.shape[1] == 4:
        loaded_mask = resized_image_rgb[3:4, ...]

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, 
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    n = len(cam_infos)
    if n == 0:
        return []

    # Decoding and rescaling the training images dominates scene setup.  The
    # work is independent per camera and libjpeg/PIL release the GIL, so do it
    # on a small thread pool instead of one image at a time.
    resolutions = [resolve_resolution(args, c, resolution_scale) for c in cam_infos]
    # Size the pool by the CPUs this process is actually allowed to run on
    # (nproc is not reliable: it honours OMP_NUM_THREADS).  The decode/resize
    # work is independent per camera and releases the GIL.
    try:
        avail = len(os.sched_getaffinity(0))
    except Exception:
        avail = os.cpu_count() or 1
    workers = min(n, max(8, min(24, avail)))
    data_device = getattr(args, "data_device", "cuda")
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tensors = list(pool.map(lambda im, r: PILtoTorch(im, r, data_device),
                                    [c.image for c in cam_infos], resolutions))
    else:
        tensors = [PILtoTorch(c.image, r, data_device) for c, r in zip(cam_infos, resolutions)]

    return [loadCam(args, id, c, resolution_scale, image_tensor=tensors[id])
            for id, c in enumerate(cam_infos)]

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
