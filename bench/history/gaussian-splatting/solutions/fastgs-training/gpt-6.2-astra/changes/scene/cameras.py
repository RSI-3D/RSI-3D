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

import torch
from torch import nn
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrix

class Camera(nn.Module):
    def __init__(self, colmap_id, R, T, FoVx, FoVy, image, gt_alpha_mask,
                 image_name, uid,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda", dimensions=None, transforms=None
                 ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        self._pixels = None
        self._pixel_future = None
        if dimensions is None:
            self.image_width, self.image_height = image.shape[2], image.shape[1]
        else:
            self.image_width, self.image_height = dimensions
        if image is not None:
            self._set_image(image, gt_alpha_mask)

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        if transforms is None:
            self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).contiguous().cuda()
            self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).contiguous().cuda()
            self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
            self.camera_center = self.world_view_transform.inverse()[3, :3]
        else:
            self.world_view_transform,self.projection_matrix,self.full_proj_transform,self.camera_center=transforms

    def _set_image(self, image, mask):
        if image.dtype == torch.uint8:
            self._pixels = image.to(device=self.data_device, dtype=torch.float32).div_(255.)
        else:
            self._pixels = image.clamp(0., 1.).to(self.data_device)
        if mask is not None:
            self._pixels.mul_(mask.to(self.data_device))

    @property
    def original_image(self):
        if self._pixels is None:
            pixels = self._pixel_future.result()
            self._pixel_future = None
            mask = pixels[3:4].float().div_(255.) if pixels.shape[0] == 4 else None
            self._set_image(pixels[:3], mask)
        return self._pixels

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

