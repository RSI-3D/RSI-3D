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
import os
import glob
import importlib.util
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from diff_gaussian_rasterization_fastgs import GaussianRasterizationSettings, GaussianRasterizer, _C


_FAST_EXT_STATE = "unknown"
_FAST_EXT = None


def _load_fast_ext():
    global _FAST_EXT_STATE, _FAST_EXT
    if _FAST_EXT_STATE == "ready":
        return _FAST_EXT
    if _FAST_EXT_STATE == "missing":
        return None
    try:
        from fastgs_mini import _C as ext

        _FAST_EXT = ext
    except Exception:
        try:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidates = sorted(glob.glob(os.path.join(root, "fastgs_mini", "_C*.so")))
            if not candidates:
                raise ImportError("fastgs_mini extension not built")
            spec = importlib.util.spec_from_file_location("fastgs_mini._C", candidates[-1])
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _FAST_EXT = module
        except Exception:
            _FAST_EXT_STATE = "missing"
            return None
    _FAST_EXT_STATE = "ready"
    return _FAST_EXT


_EMPTY_CPU = None
_EMPTY_I32_CUDA = None


def _empty_cpu():
    global _EMPTY_CPU
    if _EMPTY_CPU is None:
        _EMPTY_CPU = torch.empty(0)
    return _EMPTY_CPU


def _empty_i32_cuda():
    global _EMPTY_I32_CUDA
    if _EMPTY_I32_CUDA is None:
        _EMPTY_I32_CUDA = torch.empty(0, dtype=torch.int32, device="cuda")
    return _EMPTY_I32_CUDA


def _param_key(param):
    return (id(param), param.data_ptr(), tuple(param.shape), param.dtype)


def _cached_activation(pc, attr, param, fn):
    cache = pc.__dict__.get("_fastgs_activation_cache")
    if cache is None:
        cache = {}
        pc.__dict__["_fastgs_activation_cache"] = cache
    key = _param_key(param)
    hit = cache.get(attr)
    if hit is not None and hit[0] == key:
        return hit[1]
    value = fn(param)
    cache[attr] = (key, value)
    return value


class _RenderDict(dict):
    """Rendering result mapping with deferred auxiliary computation."""

    def __init__(self, render, radii, accum_metric_counts, count, dtype, device):
        super().__init__(
            render=render,
            radii=radii,
            accum_metric_counts=accum_metric_counts,
        )
        self._visibility_filter = None
        self._means2d = None
        self._count = count
        self._dtype = dtype
        self._device = device

    def __getitem__(self, key):
        if key == "viewspace_points":
            means2d = self._means2d
            if means2d is None:
                means2d = torch.zeros(
                    (self._count, 4), dtype=self._dtype, device=self._device
                )
                self._means2d = means2d
            return means2d
        if key == "visibility_filter":
            vis = self._visibility_filter
            if vis is None:
                vis = (self["radii"] > 0).nonzero()
                self._visibility_filter = vis
            return vis
        return super().__getitem__(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


def _render_fastgs_fast(viewpoint_camera, pc, pipe, bg_color, mult, scaling_modifier, get_flag, metric_map):
    """Inference-only path: identical rasterizer arguments, fewer per-frame ops."""
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    height = int(viewpoint_camera.image_height)
    width = int(viewpoint_camera.image_width)

    dc = pc.get_features_dc
    shs = pc.get_features_rest
    colors_precomp = _empty_cpu()

    if getattr(pipe, "compute_cov3D_python", False):
        cov3d = _cached_activation(
            pc, ("covariance", scaling_modifier), pc._scaling,
            lambda p: pc.covariance_activation(p, scaling_modifier, pc._rotation),
        )
        scales = None
        rotations = None
    else:
        cov3d = _empty_cpu()
        scales = _cached_activation(pc, "scaling", pc._scaling, pc.scaling_activation)
        rotations = _cached_activation(pc, "rotation", pc._rotation, pc.rotation_activation)

    opacity = _cached_activation(pc, "opacity", pc._opacity, pc.opacity_activation)
    xyz = pc.get_xyz

    if metric_map is None:
        metric_map = _empty_i32_cuda()

    args = (
        bg_color,
        xyz,
        colors_precomp,
        opacity,
        scales,
        rotations,
        scaling_modifier,
        cov3d,
        metric_map,
        viewpoint_camera.world_view_transform,
        viewpoint_camera.full_proj_transform,
        tanfovx,
        tanfovy,
        height,
        width,
        dc,
        shs,
        pc.active_sh_degree,
        viewpoint_camera.camera_center,
        mult,
        False,
        getattr(pipe, "debug", False),
        get_flag,
    )
    fast_ext = _load_fast_ext()
    if fast_ext is not None:
        out_color, radii = fast_ext.rasterize_gaussians(
            bg_color,
            xyz,
            colors_precomp,
            opacity,
            scales if scales is not None else _empty_cpu(),
            rotations if rotations is not None else _empty_cpu(),
            scaling_modifier,
            cov3d,
            viewpoint_camera.world_view_transform,
            viewpoint_camera.full_proj_transform,
            tanfovx,
            tanfovy,
            height,
            width,
            dc,
            shs,
            pc.active_sh_degree,
            viewpoint_camera.camera_center,
            mult,
            False,
        )
        return _RenderDict(out_color, radii, _empty_i32_cuda(), xyz.shape[0], xyz.dtype, xyz.device)

    out = _C.rasterize_gaussians(*args)
    return _RenderDict(out[2], out[3], out[8], xyz.shape[0], xyz.dtype, xyz.device)


def render_fastgs(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, mult, scaling_modifier = 1.0, override_color = None, get_flag=None, metric_map = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    if (
        override_color is None
        and not getattr(pipe, "convert_SHs_python", False)
        and (get_flag is None or get_flag is False)
    ):
        return _render_fastgs_fast(
            viewpoint_camera, pc, pipe, bg_color, mult, scaling_modifier,
            bool(get_flag), metric_map,
        )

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

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : (radii > 0).nonzero(),
            "radii": radii,
            "accum_metric_counts" : accum_metric_counts}
