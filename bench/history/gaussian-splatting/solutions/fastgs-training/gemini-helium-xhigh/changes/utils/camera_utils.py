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
import concurrent.futures
import os
import numpy as np
import torch
from PIL import Image
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal

WARNED = False

def _compute_resolution(args, orig_w, orig_h, resolution_scale):
    if args.resolution in [1, 2, 4, 8]:
        return round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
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
    return (int(orig_w / scale), int(orig_h / scale))

def _decode_cam_image(cam_info, args, resolution_scale):
    if cam_info.image is not None:
        orig_w, orig_h = cam_info.image.size
        resolution = _compute_resolution(args, orig_w, orig_h, resolution_scale)
        im = cam_info.image.resize(resolution, Image.BICUBIC) if cam_info.image.size != resolution else cam_info.image
        arr = np.array(im, copy=True)
    else:
        with Image.open(cam_info.image_path) as im:
            orig_w, orig_h = im.size
            resolution = _compute_resolution(args, orig_w, orig_h, resolution_scale)
            if im.size != resolution:
                im = im.resize(resolution, Image.BICUBIC)
            arr = np.array(im, copy=True)
    return arr

def _arr_to_chw_tensor(arr, data_device):
    t = torch.from_numpy(arr)
    if t.ndim == 2:
        t = t.unsqueeze(-1)
    dev = torch.device(data_device)
    has_alpha = (t.shape[2] == 4)
    if dev.type == "cuda":
        t_gpu = t.to(dev, non_blocking=True)
        if has_alpha:
            gt_image = t_gpu[..., :3].permute(2, 0, 1).contiguous().float().mul_(1.0 / 255.0)
            loaded_mask = t_gpu[..., 3:4].permute(2, 0, 1).contiguous().float().mul_(1.0 / 255.0)
        else:
            gt_image = t_gpu.permute(2, 0, 1).contiguous().float().mul_(1.0 / 255.0)
            loaded_mask = None
    else:
        t_chw = t.permute(2, 0, 1)
        gt_image = t_chw[:3, ...].contiguous().float().mul_(1.0 / 255.0)
        loaded_mask = t_chw[3:4, ...].contiguous().float().mul_(1.0 / 255.0) if has_alpha else None
    return gt_image, loaded_mask

def loadCam(args, id, cam_info, resolution_scale):
    arr = _decode_cam_image(cam_info, args, resolution_scale)
    gt_image, loaded_mask = _arr_to_chw_tensor(arr, args.data_device)
    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    if not cam_infos:
        return []
    # Prime resolution warning once on main thread
    if cam_infos[0].image is not None:
        _compute_resolution(args, cam_infos[0].image.size[0], cam_infos[0].image.size[1], resolution_scale)
    else:
        with Image.open(cam_infos[0].image_path) as im0:
            _compute_resolution(args, im0.size[0], im0.size[1], resolution_scale)

    max_workers = min(24, max(4, os.cpu_count() or 4), len(cam_infos))
    camera_list = []
    if max_workers <= 1:
        for id, c in enumerate(cam_infos):
            camera_list.append(loadCam(args, id, c, resolution_scale))
        return camera_list

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        arrs = ex.map(lambda c: _decode_cam_image(c, args, resolution_scale), cam_infos)
        for id, (c, arr) in enumerate(zip(cam_infos, arrs)):
            gt_image, loaded_mask = _arr_to_chw_tensor(arr, args.data_device)
            camera_list.append(Camera(colmap_id=c.uid, R=c.R, T=c.T,
                                      FoVx=c.FovX, FoVy=c.FovY,
                                      image=gt_image, gt_alpha_mask=loaded_mask,
                                      image_name=c.image_name, uid=id, data_device=args.data_device))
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
