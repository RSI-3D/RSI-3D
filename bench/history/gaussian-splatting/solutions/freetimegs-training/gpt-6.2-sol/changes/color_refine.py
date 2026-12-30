# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Refine the affine camera calibration after parameter averaging."""

import math

import torch

from ftgspp.models.fast_rgb import fast_rgb
from ftgspp.train.view_stream import training_views


@torch.no_grad()
def refine_colors(gs, colors, training, views, intrinsics, times, camera_ids, settings):
    height, width = training.height, training.width
    stride = max(1, math.ceil(math.sqrt(height * width / 65536)))
    count = training.num_frames
    anchors = min(12, count)
    frames = [((2 * index + 1) * count) // (2 * anchors) for index in range(anchors)]
    normals = colors.offsets.new_zeros((len(colors.offsets), 4, 4))
    projection = torch.zeros_like(colors.offsets)
    observations = colors.offsets.new_zeros((len(colors.offsets), 1, 1))
    identity = torch.eye(4, dtype=colors.offsets.dtype, device=colors.offsets.device)
    plan = ((frame, [camera]) for frame in frames for camera in range(training.num_cameras))

    for sample, (frame, cameras, index, rgb) in enumerate(training_views(training.rgb, plan)):
        position = cameras[0]
        camera = camera_ids[frame][position]
        cached = settings.get((camera, gs.sh_degree)) if settings is not None else None
        prediction, _, _ = fast_rgb(
            gs, times[frame, position], views[frame, index], intrinsics[frame, index],
            (height, width), sh_degree=gs.sh_degree, settings=cached,
        )
        rows = slice((sample // stride) % stride, None, stride)
        columns = slice(sample % stride, None, stride)
        predicted = prediction[0, rows, columns].reshape(-1, 3)
        expected = rgb[0, rows, columns].reshape(-1, 3).float() / 255
        design = torch.cat((predicted, torch.ones_like(predicted[:, :1])), dim=1)
        residual = expected - design @ colors.transform(camera)
        normals[camera].addmm_(design.T, design)
        projection[camera].addmm_(design.T, residual)
        observations[camera].add_(len(design))

    # The regularizer centers each solve on the transform learned jointly
    # during training and keeps low-contrast cameras well conditioned.
    normals.add_(identity * (0.01 * observations.clamp_min(1)))
    correction = torch.linalg.solve(normals, projection)
    colors.offsets.add_(correction, alpha=0.5)
