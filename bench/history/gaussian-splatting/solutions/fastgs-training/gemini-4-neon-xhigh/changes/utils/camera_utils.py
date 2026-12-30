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
from PIL import Image
from scene.cameras import Camera, decode_and_resize_image
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal

WARNED = False

def _compute_resolution(orig_w, orig_h, resolution_scale, args):
    if args.resolution in [1, 2, 4, 8]:
        return round(orig_w / (resolution_scale * args.resolution)), round(orig_h / (resolution_scale * args.resolution))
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
        return (int(orig_w / scale), int(orig_h / scale))

def loadCam(args, id, cam_info, resolution_scale, cache_float=True):
    if cam_info.image is not None:
        orig_w, orig_h = cam_info.image.size
        resolution = _compute_resolution(orig_w, orig_h, resolution_scale, args)
        resized_image_rgb = PILtoTorch(cam_info.image, resolution)
        gt_image = resized_image_rgb[:3, ...]
        loaded_mask = None
        if resized_image_rgb.shape[0] == 4:
            loaded_mask = resized_image_rgb[3:4, ...]
        return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                      FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                      image=gt_image, gt_alpha_mask=loaded_mask,
                      image_name=cam_info.image_name, uid=id, data_device=args.data_device,
                      cache_float=cache_float)
    else:
        with Image.open(cam_info.image_path) as im:
            orig_w, orig_h = im.size
        resolution = _compute_resolution(orig_w, orig_h, resolution_scale, args)
        return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                      FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                      image=None, gt_alpha_mask=None,
                      image_name=cam_info.image_name, uid=id, data_device=args.data_device,
                      image_path=cam_info.image_path, target_resolution=resolution,
                      cache_float=cache_float)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    if not cam_infos:
        return []
    # Check total float32 VRAM budget to decide float32 vs uint8 GPU caching
    est_bytes = 0
    sizes = []
    for c in cam_infos:
        if c.image is not None:
            ow, oh = c.image.size
        else:
            with Image.open(c.image_path) as im:
                ow, oh = im.size
        res = _compute_resolution(ow, oh, resolution_scale, args)
        sizes.append(res)
        est_bytes += res[0] * res[1] * 3 * 4
    cache_float = est_bytes <= 8 * 1024 * 1024 * 1024

    camera_list = []
    for id, (c, res) in enumerate(zip(cam_infos, sizes)):
        if c.image is not None:
            resized_image_rgb = PILtoTorch(c.image, res)
            gt_image = resized_image_rgb[:3, ...]
            loaded_mask = resized_image_rgb[3:4, ...] if resized_image_rgb.shape[0] == 4 else None
            cam = Camera(colmap_id=c.uid, R=c.R, T=c.T,
                         FoVx=c.FovX, FoVy=c.FovY,
                         image=gt_image, gt_alpha_mask=loaded_mask,
                         image_name=c.image_name, uid=id, data_device=args.data_device,
                         cache_float=cache_float)
        else:
            cam = Camera(colmap_id=c.uid, R=c.R, T=c.T,
                         FoVx=c.FovX, FoVy=c.FovY,
                         image=None, gt_alpha_mask=None,
                         image_name=c.image_name, uid=id, data_device=args.data_device,
                         image_path=c.image_path, target_resolution=res,
                         cache_float=cache_float)
        camera_list.append(cam)
    return camera_list

def start_async_image_loading(cameras, order=None, max_workers=16):
    if not cameras:
        return None
    indices = order if order is not None else range(len(cameras))
    pending = [cameras[i] for i in indices if cameras[i]._original_image is None and cameras[i]._gt_uint8 is None and cameras[i]._image_path is not None]
    if not pending:
        return None
    executor = ThreadPoolExecutor(max_workers=max_workers)
    for cam in pending:
        cam._future = executor.submit(decode_and_resize_image, cam._image_path, cam._target_resolution)
    return executor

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
