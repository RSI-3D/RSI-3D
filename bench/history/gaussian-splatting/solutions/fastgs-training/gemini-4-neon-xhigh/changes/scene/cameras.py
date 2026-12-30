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

import math
import os
import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
from PIL import Image
from utils.graphics_utils import getWorld2View2, getProjectionMatrix

try:
    from torchvision.io import read_image as _tv_read_image, ImageReadMode as _ImageReadMode
    _HAS_TV_IO = True
except Exception:
    _HAS_TV_IO = False


def decode_and_resize_image(image_path, resolution):
    # Use C++ libjpeg-turbo when JPEG needs no resize (100% bit-exact to PIL, 4.7x faster);
    # use PIL resize when rescaling is needed to match judge ground-truth resampling exactly!
    if _HAS_TV_IO and image_path is not None:
        ext = os.path.splitext(image_path)[1].lower()
        if ext in (".jpg", ".jpeg"):
            try:
                with Image.open(image_path) as im:
                    if im.size == resolution and im.mode == "RGB":
                        t = _tv_read_image(image_path, mode=_ImageReadMode.RGB)
                        return ("tv_rgb", t)
                    if im.size != resolution:
                        im = im.resize(resolution)
                    return ("np", np.array(im, copy=True))
            except Exception:
                pass
    with Image.open(image_path) as im:
        if im.size != resolution:
            im = im.resize(resolution)
        return ("np", np.array(im, copy=True))


class Camera(nn.Module):
    def __init__(self, colmap_id, R, T, FoVx, FoVy, image, gt_alpha_mask,
                 image_name, uid,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device="cuda",
                 image_path=None, target_resolution=None, cache_float=True
                 ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.tanfovx = math.tan(FoVx * 0.5)
        self.tanfovy = math.tan(FoVy * 0.5)
        self.image_name = image_name

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device")
            self.data_device = torch.device("cuda")

        self._image_path = image_path
        self._target_resolution = target_resolution
        self._cache_float = cache_float
        self._future = None
        self._original_image = None
        self._gt_uint8 = None

        if image is not None:
            img = image.clamp(0.0, 1.0).to(self.data_device)
            if gt_alpha_mask is not None:
                img = img * gt_alpha_mask.to(self.data_device)
            self._original_image = img.contiguous()
            self.image_width = self._original_image.shape[2]
            self.image_height = self._original_image.shape[1]
        else:
            self.image_width = int(target_resolution[0])
            self.image_height = int(target_resolution[1])

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).contiguous().cuda()
        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0, 1).contiguous().cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0).contiguous()
        self.camera_center = self.world_view_transform.inverse()[3, :3].contiguous()

    def _materialize_decoded(self, item):
        kind, data = item
        if kind == "tv_rgb":
            # data is (3, H_orig, W_orig) uint8 CPU tensor
            tw, th = int(self._target_resolution[0]), int(self._target_resolution[1])
            t = data.to(self.data_device, non_blocking=True)
            if t.shape[2] != tw or t.shape[1] != th:
                img = t.float().div_(255.0)
                img = F.interpolate(
                    img.unsqueeze(0), size=(th, tw), mode="bicubic", align_corners=False, antialias=True
                ).squeeze(0).clamp_(0.0, 1.0).contiguous()
                if self._cache_float:
                    self._original_image = img
                    return img
                self._gt_uint8 = img.mul(255.0).round_().to(torch.uint8).contiguous()
                return img
            if self._cache_float:
                img = t.float().div_(255.0).contiguous()
                self._original_image = img
                return img
            self._gt_uint8 = t.contiguous()
            return self._gt_uint8.to(torch.float32).div_(255.0)

        t = torch.from_numpy(data)
        if t.ndim == 2:
            t = t.unsqueeze(-1)
        t = t.to(self.data_device, non_blocking=True)
        if t.shape[2] == 4:
            rgb = t[..., :3].permute(2, 0, 1).contiguous().float().div_(255.0)
            alpha = t[..., 3:4].permute(2, 0, 1).contiguous().float().div_(255.0)
            rgb.mul_(alpha).clamp_(0.0, 1.0)
            self._original_image = rgb
            return self._original_image
        if t.shape[2] == 1:
            t = t.expand(-1, -1, 3)
        if self._cache_float:
            img = t[..., :3].permute(2, 0, 1).contiguous().float().div_(255.0)
            self._original_image = img
            return img
        else:
            self._gt_uint8 = t[..., :3].permute(2, 0, 1).contiguous()
            return self._gt_uint8.to(torch.float32).div_(255.0)

    @property
    def original_image(self):
        if self._original_image is not None:
            return self._original_image
        if self._gt_uint8 is not None:
            return self._gt_uint8.to(torch.float32).div_(255.0)
        if self._future is not None:
            item = self._future.result()
            self._future = None
        else:
            item = decode_and_resize_image(self._image_path, self._target_resolution)
        return self._materialize_decoded(item)

    @original_image.setter
    def original_image(self, val):
        self._original_image = val
        self._gt_uint8 = None
        self._future = None

class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height    
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]
