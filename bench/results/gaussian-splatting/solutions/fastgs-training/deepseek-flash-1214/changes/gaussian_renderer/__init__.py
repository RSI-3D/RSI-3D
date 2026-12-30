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
import math
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from diff_gaussian_rasterization_fastgs import GaussianRasterizationSettings, rasterize_gaussians

_NULL_METRIC_MAP = None
_EMPTY_TENSOR = torch.Tensor([])

def render_fastgs(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, mult, scaling_modifier = 1.0, override_color = None, get_flag=None, metric_map = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    if torch.is_grad_enabled():
        # The rasterizer never reads the input value of this tensor; the
        # custom backward returns the 2D-mean gradients through it.  An empty
        # allocation avoids zero-filling P*4 values on every render.
        screenspace_points = torch.empty(
            (pc.get_xyz.shape[0], 4),
            dtype=pc.get_xyz.dtype,
            requires_grad=True,
            device="cuda",
        )
        try:
            screenspace_points.retain_grad()
        except:
            pass
    else:
        # Scoring passes are forward-only and never consume this buffer.
        screenspace_points = None

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if metric_map is None:
        if get_flag:
            metric_map = torch.zeros(
                int(viewpoint_camera.image_height) * int(viewpoint_camera.image_width),
                dtype=torch.int,
                device="cuda",
            )
        else:
            # The metric map is only read by the rasterizer when get_flag is
            # true.  A one-element placeholder avoids clearing an image-sized
            # tensor on every ordinary training render.
            global _NULL_METRIC_MAP
            if _NULL_METRIC_MAP is None:
                _NULL_METRIC_MAP = torch.zeros(1, dtype=torch.int, device="cuda")
            metric_map = _NULL_METRIC_MAP

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        mult = mult,
        prefiltered=False,
        debug=pipe.debug,
        get_flag=get_flag,
        metric_map = metric_map
    )

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    dc = None
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            dc, shs = pc.get_features_dc, pc.get_features_rest
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    rendered_image, radii, accum_metric_counts = rasterize_gaussians(
        means3D = means3D,
        means2D = means2D,
        dc = dc if dc is not None else _EMPTY_TENSOR,
        sh = shs if shs is not None else _EMPTY_TENSOR,
        colors_precomp = colors_precomp if colors_precomp is not None else _EMPTY_TENSOR,
        opacities = opacity,
        scales = scales if scales is not None else _EMPTY_TENSOR,
        rotations = rotations if rotations is not None else _EMPTY_TENSOR,
        cov3Ds_precomp = cov3D_precomp if cov3D_precomp is not None else _EMPTY_TENSOR,
        raster_settings = raster_settings,
    )

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": None,
            "radii": radii,
            "accum_metric_counts" : accum_metric_counts}
