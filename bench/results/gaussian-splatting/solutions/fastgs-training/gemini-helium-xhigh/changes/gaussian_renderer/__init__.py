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
from diff_gaussian_rasterization_fastgs import GaussianRasterizationSettings, GaussianRasterizer
from fastgs_opt import is_available as _fast_avail, raster_forward_raw_into as _fast_fwd_raw, accum_metric_cached as _fast_accum

_ZERO_METRIC_MAPS = {}
_SCORE_BUFS = {}

def _get_zero_metric_map(h, w, device):
    key = (h, w, device)
    t = _ZERO_METRIC_MAPS.get(key)
    if t is None:
        t = torch.zeros(h * w, dtype=torch.int32, device=device)
        _ZERO_METRIC_MAPS[key] = t
    return t

def render_fastgs(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, mult, scaling_modifier = 1.0, override_color = None, get_flag=None, metric_map = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    xyz = pc.get_xyz
    h = int(viewpoint_camera.image_height)
    w = int(viewpoint_camera.image_width)
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    use_fast_nograd = (
        not torch.is_grad_enabled()
        and _fast_avail()
        and pc.sh_soa
        and pc._features_rest.ndim == 2
        and override_color is None
        and not pipe.compute_cov3D_python
        and not pipe.convert_SHs_python
        and not pipe.debug
        and not get_flag
        and xyz.is_cuda
    )
    if use_fast_nograd:
        P = xyz.shape[0]
        img_key = (h, w)
        img_buf = _SCORE_BUFS.get(img_key)
        if img_buf is None:
            img_buf = torch.empty((3, h, w), dtype=torch.float32, device=xyz.device)
            _SCORE_BUFS[img_key] = img_buf
        rad_buf = torch.empty((P,), dtype=torch.int32, device=xyz.device)
        _fast_fwd_raw(
            bg_color, xyz, pc._features_dc, pc._features_rest,
            pc._opacity, pc._scaling, pc._rotation, scaling_modifier,
            viewpoint_camera.world_view_transform,
            viewpoint_camera.full_proj_transform,
            viewpoint_camera.camera_center,
            pc.active_sh_degree, mult, tanfovx, tanfovy, h, w,
            False, img_buf, rad_buf, torch.cuda.current_stream().cuda_stream
        )
        return {"render": img_buf,
                "viewspace_points": None,
                "visibility_filter" : rad_buf > 0,
                "radii": rad_buf,
                "accum_metric_counts" : None}

    screenspace_points = torch.zeros((xyz.shape[0], 4), dtype=xyz.dtype, device=xyz.device, requires_grad=True)
    if metric_map is None:
        metric_map = _get_zero_metric_map(h, w, xyz.device)

    raster_settings = GaussianRasterizationSettings(
        image_height=h,
        image_width=w,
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

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    dc = None
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            dc, shs = pc.get_features_dc, pc.get_features_rest
    else:
        colors_precomp = override_color

    rendered_image, radii, accum_metric_counts = rasterizer(
        means3D = means3D,
        means2D = means2D,
        dc = dc,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "accum_metric_counts" : accum_metric_counts}