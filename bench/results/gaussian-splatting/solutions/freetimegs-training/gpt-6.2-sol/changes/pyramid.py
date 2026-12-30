# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Resize the training images and intrinsics together for early fitting."""

import torch
from torch.nn import functional as F


def coarse_shape(shape):
    return tuple(max(1, size // 2) for size in shape)


def image_pyramid_level(rgb, shape):
    planar = rgb.permute(0, 3, 1, 2).float()
    coarse = F.interpolate(planar, size=shape, mode="area") * (1 / 255)
    return coarse.permute(0, 2, 3, 1).contiguous()


def resized_intrinsics(intrinsics, original_shape, coarse):
    height, width = original_shape
    coarse_height, coarse_width = coarse
    result = intrinsics.clone()
    result[..., 0, :] *= coarse_width / width
    result[..., 1, :] *= coarse_height / height
    return result
