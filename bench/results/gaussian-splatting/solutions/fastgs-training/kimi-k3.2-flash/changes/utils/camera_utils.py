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
import torch
from torch import nn
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scene.cameras import Camera
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal, getWorld2View2, getProjectionMatrix

WARNED = False

def _get_resolution(cam_info, resolution_scale, args):
    global WARNED
    orig_w, orig_h = cam_info.image.size
    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w / (resolution_scale * args.resolution)), round(orig_h / (resolution_scale * args.resolution))
    else:
        if args.resolution == -1:
            if orig_w > 1600:
                if not WARNED:
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution
        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))
    return resolution

def loadCam(args, id, cam_info, resolution_scale):
    orig_w, orig_h = cam_info.image.size
    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:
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
    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device)

def _cpu_resize_one(args_item):
    cam_info, resolution = args_item
    pil_r = cam_info.image.resize(resolution)
    arr = np.array(pil_r)  # uint8 HWC or HW
    return torch.from_numpy(arr)

def _make_camera_from_tensors(img_gpu, wvt_gpu, proj_gpu, cam_info, id, args, device):
    cam = Camera.__new__(Camera)
    nn.Module.__init__(cam)
    cam.uid = id
    cam.colmap_id = cam_info.uid
    cam.R = cam_info.R
    cam.T = cam_info.T
    cam.FoVx = cam_info.FovX
    cam.FoVy = cam_info.FovY
    cam.image_name = cam_info.image_name
    cam.data_device = device
    cam.original_image = img_gpu
    cam.image_width = img_gpu.shape[2]
    cam.image_height = img_gpu.shape[1]
    cam.zfar = 100.0
    cam.znear = 0.01
    cam.trans = np.array([0.0, 0.0, 0.0])
    cam.scale = 1.0
    cam.world_view_transform = wvt_gpu
    cam.projection_matrix = proj_gpu
    cam.full_proj_transform = (wvt_gpu.unsqueeze(0).bmm(proj_gpu.unsqueeze(0))).squeeze(0)
    cam.camera_center = wvt_gpu.inverse()[3, :3]
    return cam

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    n = len(cam_infos)
    if n == 0:
        return []
    if n <= 4:
        return [loadCam(args, i, c, resolution_scale) for i, c in enumerate(cam_infos)]

    global WARNED
    orig_w = cam_infos[0].image.size[0]
    if args.resolution == -1 and orig_w > 1600 and not WARNED:
        WARNED = True
        print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
              "If this is not desired, please explicitly specify '--resolution/-r' as 1")

    resolutions = [_get_resolution(c, resolution_scale, args) for c in cam_infos]
    items = list(zip(cam_infos, resolutions))
    with ThreadPoolExecutor(max_workers=min(4, n)) as ex:
        u8_list = list(ex.map(_cpu_resize_one, items))

    dev = args.data_device
    try:
        device = torch.device(dev)
    except Exception:
        device = torch.device("cuda")
    is_cuda = device.type == "cuda"

    cams = []
    B = 32
    for start in range(0, n, B):
        end = min(n, start + B)
        chunk_u8 = torch.stack([u.permute(2, 0, 1) if u.dim() == 3 else u.unsqueeze(0) for u in u8_list[start:end]], dim=0)
        if is_cuda:
            chunk_img = chunk_u8.to(device=device, dtype=torch.float32, non_blocking=True).div(255.0).clamp_(0.0, 1.0)
        else:
            chunk_img = chunk_u8.to(dtype=torch.float32).div(255.0).clamp_(0.0, 1.0)
        wvts_cpu = torch.stack([torch.tensor(getWorld2View2(c.R, c.T), dtype=torch.float32).transpose(0, 1) for c in cam_infos[start:end]], dim=0)
        projs_cpu = torch.stack([getProjectionMatrix(znear=0.01, zfar=100.0, fovX=c.FovX, fovY=c.FovY).transpose(0, 1).float() for c in cam_infos[start:end]], dim=0)
        wvts = wvts_cpu.to(device) if is_cuda else wvts_cpu
        projs = projs_cpu.to(device) if is_cuda else projs_cpu
        for j in range(end - start):
            idx = start + j
            img = chunk_img[j].contiguous()
            wvt = wvts[j].contiguous()
            proj = projs[j].contiguous()
            if chunk_img.shape[1] == 4:
                img_use = (img[:3] * img[3:4]).contiguous()
            else:
                img_use = img
            cam = _make_camera_from_tensors(img_use, wvt, proj, cam_infos[idx], idx, args, device)
            cams.append(cam)
    if is_cuda:
        torch.cuda.synchronize()
    return cams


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
