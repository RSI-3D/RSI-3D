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
from diff_gaussian_rasterization_fastgs import GaussianRasterizationSettings, GaussianRasterizer, _C

_FASTGS_EMPTY = torch.Tensor([])
_FASTGS_EMPTY_INT = torch.empty(0, dtype=torch.int32)

def render_fastgs(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, mult, scaling_modifier = 1.0, override_color = None, get_flag=None, metric_map = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    # screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=torch.is_grad_enabled(), device="cuda")
    inference = not torch.is_grad_enabled()
    if inference:
        screenspace_points = getattr(pc, "_fastgs_empty_screenspace", None)
        if screenspace_points is None:
            screenspace_points = torch.empty((0, 4), dtype=pc.get_xyz.dtype, device="cuda")
            pc._fastgs_empty_screenspace = screenspace_points
    else:
        screenspace_points = torch.zeros((pc.get_xyz.shape[0], 4), dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda")
        screenspace_points.retain_grad()

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if metric_map == None:
        if get_flag:
            metric_map = torch.zeros(int(viewpoint_camera.image_height) * int(viewpoint_camera.image_width), dtype=torch.int, device="cuda")
        else:
            # The rasterizer only dereferences this map when metric counting is enabled.
            metric_map = _FASTGS_EMPTY_INT

    use_direct = inference and not pipe.debug
    rasterizer = None
    if not use_direct:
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
        rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
        opacity = pc.get_opacity
    else:
        if inference:
            # The checkpoints are frozen throughout an evaluation process.  The
            # first (warm-up) render can therefore materialize these three
            # view-independent activations once instead of launching sigmoid,
            # exp and normalization kernels for every camera.
            activations = getattr(pc, "_fastgs_inference_activations", None)
            if activations is None:
                activations = (pc.get_opacity, pc.get_scaling, pc.get_rotation)
                pc._fastgs_inference_activations = activations
            opacity, scales, rotations = activations
        else:
            opacity = pc.get_opacity
            scales = pc.get_scaling
            rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    dc = _FASTGS_EMPTY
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
    try:
        if use_direct:
            raster_result = _C.rasterize_gaussians(
                bg_color,
                means3D,
                _FASTGS_EMPTY if colors_precomp is None else colors_precomp,
                opacity,
                _FASTGS_EMPTY if scales is None else scales,
                _FASTGS_EMPTY if rotations is None else rotations,
                scaling_modifier,
                _FASTGS_EMPTY if cov3D_precomp is None else cov3D_precomp,
                metric_map,
                viewpoint_camera.world_view_transform,
                viewpoint_camera.full_proj_transform,
                tanfovx,
                tanfovy,
                int(viewpoint_camera.image_height),
                int(viewpoint_camera.image_width),
                dc,
                _FASTGS_EMPTY if shs is None else shs,
                pc.active_sh_degree,
                viewpoint_camera.camera_center,
                mult,
                False,
                False,
                False if get_flag is None else get_flag,
                True,
            )
            rendered_image = raster_result[2]
            radii = raster_result[3]
            accum_metric_counts = raster_result[8]
        else:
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
    except Exception as exc:
        print("FASTGS_RENDER_ERROR", type(exc).__name__, repr(exc), flush=True)
        raise

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    result = {"render": rendered_image,
              "viewspace_points": screenspace_points,
              "radii": radii,
              "accum_metric_counts": accum_metric_counts}
    if not inference:
        result["visibility_filter"] = (radii > 0).nonzero()
    else:
        # Nonzero would synchronize to obtain its output shape.  Visibility is
        # only consumed by training densification, never by RGB inference.
        result["visibility_filter"] = None
    return result
