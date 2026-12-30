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
import torch
from torch import nn
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrix

class Camera(nn.Module):
    def __init__(self, colmap_id, R, T, FoVx, FoVy, image, gt_alpha_mask,
                 image_name, uid,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda",
                 packed_matrices_cpu=None, already_clamped=False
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
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        if image.device == self.data_device and image.dtype == torch.float32:
            self.original_image = image if (already_clamped and image.is_contiguous()) else image.clamp(0.0, 1.0).contiguous()
        else:
            img_t = image if already_clamped else image.clamp(0.0, 1.0)
            self.original_image = img_t.to(self.data_device).contiguous()
        self.image_width = self.original_image.shape[2]
        self.image_height = self.original_image.shape[1]

        if gt_alpha_mask is not None:
            self.original_image *= gt_alpha_mask.to(self.data_device)

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        if packed_matrices_cpu is not None:
            packed_gpu = packed_matrices_cpu.cuda()
            self.world_view_transform = packed_gpu[0:16].view(4, 4)
            self.projection_matrix = packed_gpu[16:32].view(4, 4)
            self.full_proj_transform = packed_gpu[32:48].view(4, 4)
            self.camera_center = packed_gpu[48:51]
        else:
            w2v_cpu = torch.from_numpy(getWorld2View2(R, T, trans, scale)).transpose(0, 1).contiguous()
            proj_cpu = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0, 1).contiguous()
            full_proj_cpu = (w2v_cpu.unsqueeze(0).bmm(proj_cpu.unsqueeze(0))).squeeze(0).contiguous()
            cam_center_cpu = torch.linalg.inv(w2v_cpu)[3, :3].contiguous()

            self.world_view_transform = w2v_cpu.cuda()
            self.projection_matrix = proj_cpu.cuda()
            self.full_proj_transform = full_proj_cpu.cuda()
            self.camera_center = cam_center_cpu.cuda()

        self._w2v_ptr = self.world_view_transform.data_ptr()
        self._proj_ptr = self.full_proj_transform.data_ptr()
        self._center_ptr = self.camera_center.data_ptr()
        self._img_ptr = self.original_image.data_ptr()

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

