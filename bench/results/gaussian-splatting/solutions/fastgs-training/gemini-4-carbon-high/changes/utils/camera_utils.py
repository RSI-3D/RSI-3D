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
import math
import torch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal, getWorld2View2, getProjectionMatrix

WARNED = False

def _compute_target_resolution(args, orig_w, orig_h, resolution_scale):
    global WARNED
    if args.resolution in [1, 2, 4, 8]:
        return round(orig_w / (resolution_scale * args.resolution)), round(orig_h / (resolution_scale * args.resolution))
    else:
        if args.resolution == -1:
            if orig_w > 1600:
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
        return (int(orig_w / scale), int(orig_h / scale))

def _decode_resize_worker(args, cam_info, resolution_scale):
    own_img = cam_info.image is None
    pil_img = Image.open(cam_info.image_path) if own_img else cam_info.image
    try:
        orig_w, orig_h = pil_img.size
        resolution = _compute_target_resolution(args, orig_w, orig_h, resolution_scale)
        if pil_img.size == resolution:
            arr = np.array(pil_img, copy=True)
        else:
            resized = pil_img.resize(resolution)
            arr = np.array(resized, copy=True)
    finally:
        if own_img:
            pil_img.close()

    # Pure-NumPy matrix precomputation (zero PyTorch OpenMP contention across worker threads!)
    w2v_np = np.ascontiguousarray(getWorld2View2(cam_info.R, cam_info.T).T, dtype=np.float32)
    znear, zfar = 0.01, 100.0
    top = math.tan(cam_info.FovY * 0.5) * znear
    right = math.tan(cam_info.FovX * 0.5) * znear
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = 2.0 * znear / (2.0 * right)
    P[1, 1] = 2.0 * znear / (2.0 * top)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    proj_np = np.ascontiguousarray(P.T, dtype=np.float32)
    full_proj_np = np.ascontiguousarray(w2v_np @ proj_np, dtype=np.float32)
    cam_center_np = np.ascontiguousarray(np.linalg.inv(w2v_np)[3, :3], dtype=np.float32)

    packed_np = np.empty(51, dtype=np.float32)
    packed_np[0:16] = w2v_np.ravel()
    packed_np[16:32] = proj_np.ravel()
    packed_np[32:48] = full_proj_np.ravel()
    packed_np[48:51] = cam_center_np
    return arr, packed_np

def _u8_array_to_camera(args, id, cam_info, arr, packed_np=None):
    try:
        target_dev = torch.device(args.data_device)
    except Exception:
        target_dev = torch.device("cuda")
    t_u8 = torch.from_numpy(arr)
    if target_dev.type == "cuda":
        t_u8_dev = t_u8.to(device=target_dev, non_blocking=False)
        if t_u8_dev.ndim == 3:
            t_chw = t_u8_dev.permute(2, 0, 1).contiguous()
        else:
            t_chw = t_u8_dev.unsqueeze(-1).permute(2, 0, 1).contiguous()
        resized_image_rgb = t_chw.to(torch.float32).div_(255.0)
    else:
        if t_u8.ndim == 3:
            t_chw = t_u8.permute(2, 0, 1).contiguous()
        else:
            t_chw = t_u8.unsqueeze(-1).permute(2, 0, 1).contiguous()
        resized_image_rgb = t_chw.to(torch.float32).div_(255.0).to(target_dev)

    if resized_image_rgb.shape[0] == 3:
        gt_image = resized_image_rgb
        loaded_mask = None
    else:
        gt_image = resized_image_rgb[:3, ...].contiguous()
        loaded_mask = resized_image_rgb[3:4, ...].contiguous() if resized_image_rgb.shape[0] == 4 else None

    packed_cpu = torch.from_numpy(packed_np) if packed_np is not None else None
    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device,
                  packed_matrices_cpu=packed_cpu, already_clamped=True)

def loadCam(args, id, cam_info, resolution_scale):
    arr, packed_cpu = _decode_resize_worker(args, cam_info, resolution_scale)
    return _u8_array_to_camera(args, id, cam_info, arr, packed_cpu)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    n = len(cam_infos)
    if n == 0:
        return []
    max_workers = min(32, n, os.cpu_count() or 16)
    camera_list = [None] * n
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_decode_resize_worker, args, c, resolution_scale) for c in cam_infos]
        for id, (c, fut) in enumerate(zip(cam_infos, futures)):
            arr, packed_cpu = fut.result()
            camera_list[id] = _u8_array_to_camera(args, id, c, arr, packed_cpu)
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
