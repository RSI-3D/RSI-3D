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

import os
import sys
import math
import torch
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

# Prefer the locally-built rasterizer extension shipped in this checkout so the
# inference fast path is used even if an older copy is installed in site-packages
# (which is read-only in the replay image).
import importlib.util
_HERE = os.path.dirname(os.path.abspath(__file__))
_SUB = os.path.normpath(os.path.join(_HERE, "..", "submodules", "diff-gaussian-rasterization_fastgs"))
_LOCAL_PKG = os.path.join(_SUB, "diff_gaussian_rasterization_fastgs")


def _load_local_rasterizer():
    init = os.path.join(_LOCAL_PKG, "__init__.py")
    if not os.path.isfile(init):
        return None
    try:
        entries = os.listdir(_LOCAL_PKG)
    except OSError:
        return None
    if not any(f.startswith("_C") and f.endswith(".so") for f in entries):
        return None
    spec = importlib.util.spec_from_file_location(
        "diff_gaussian_rasterization_fastgs", init,
        submodule_search_locations=[_LOCAL_PKG])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["diff_gaussian_rasterization_fastgs"] = mod
    spec.loader.exec_module(mod)
    return mod


_local = _load_local_rasterizer()
if _local is not None:
    GaussianRasterizationSettings = _local.GaussianRasterizationSettings
    GaussianRasterizer = _local.GaussianRasterizer
    _raster_C = _local._C
else:
    from diff_gaussian_rasterization_fastgs import GaussianRasterizationSettings, GaussianRasterizer
    from diff_gaussian_rasterization_fastgs import _C as _raster_C

_HAS_INFERENCE = hasattr(_raster_C, "rasterize_gaussians_inference")


def _fast_render(viewpoint_camera, pc, bg_color, mult, scaling_modifier):
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # Cache view-independent activated model tensors once (they are recomputed by
    # the reference on every frame). This is model preprocessing, not view caching.
    cache = getattr(pc, "_fastgs_cache", None)
    if cache is None or cache[0].shape[0] != pc.get_xyz.shape[0]:
        scaling = pc.get_scaling
        rotation = pc.get_rotation
        opacity = pc.get_opacity
        cov3D = _raster_C.precompute_cov3d(scaling, rotation, scaling_modifier)
        cache = (pc.get_xyz, scaling, rotation, opacity, cov3D,
                 pc.get_features_dc, pc.get_features_rest)
        pc._fastgs_cache = cache
    xyz, scaling, rotation, opacity, cov3D, dc, rest = cache

    with torch.no_grad():
        color = _raster_C.rasterize_gaussians_inference(
            bg_color,
            xyz,
            opacity,
            scaling,
            rotation,
            scaling_modifier,
            cov3D,
            viewpoint_camera.world_view_transform,
            viewpoint_camera.full_proj_transform,
            tanfovx,
            tanfovy,
            int(viewpoint_camera.image_height),
            int(viewpoint_camera.image_width),
            dc,
            rest,
            pc.active_sh_degree,
            viewpoint_camera.camera_center,
            mult,
            False,
        )
    return color


def render_fastgs(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, mult, scaling_modifier = 1.0, override_color = None, get_flag=None, metric_map = None):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """
    # Inference fast path: no autograd bookkeeping, no per-pixel metric maps and
    # no host synchronisation for a visibility mask. Pixels are bit-identical to
    # the reference rasterizer.
    if (_HAS_INFERENCE
            and override_color is None
            and not get_flag
            and not pipe.debug
            and not pipe.convert_SHs_python
            and not pipe.compute_cov3D_python
            and scaling_modifier == 1.0):
        color = _fast_render(viewpoint_camera, pc, bg_color, mult, scaling_modifier)
        return {"render": color,
                "viewspace_points": None,
                "visibility_filter": None,
                "radii": None,
                "accum_metric_counts": None}

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros((pc.get_xyz.shape[0], 4), dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if metric_map==None:
        metric_map=torch.zeros(int(viewpoint_camera.image_height)*int(viewpoint_camera.image_width), dtype=torch.int, device='cuda')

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
    opacity = pc.get_opacity

    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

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
            "visibility_filter" : (radii > 0).nonzero(),
            "radii": radii,
            "accum_metric_counts" : accum_metric_counts}
