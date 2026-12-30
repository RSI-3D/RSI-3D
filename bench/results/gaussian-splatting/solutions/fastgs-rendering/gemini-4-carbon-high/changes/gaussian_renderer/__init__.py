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

import sys
from pathlib import Path

_SRC_ROOT_PATH = Path(__file__).resolve().parent.parent
if (_SRC_ROOT_PATH / "diff_gaussian_rasterization_fastgs").is_dir():
    _SRC_ROOT = str(_SRC_ROOT_PATH)
    if _SRC_ROOT in sys.path:
        if sys.path[0] != _SRC_ROOT:
            sys.path.remove(_SRC_ROOT)
            sys.path.insert(0, _SRC_ROOT)
    else:
        sys.path.insert(0, _SRC_ROOT)

import math
import torch
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from diff_gaussian_rasterization_fastgs import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    _C,
)

_HAS_FAST_INFER = hasattr(_C, "rasterize_gaussians_infer") and hasattr(_C, "precompute_cov3d")
_USE_MORTON_SORT = True


def _get_infer_cache(pc: GaussianModel):
    xyz = pc._xyz
    op_raw = pc._opacity
    sc_raw = pc._scaling
    rot_raw = pc._rotation
    dc_raw = pc._features_dc
    sh_raw = pc._features_rest

    key = (
        xyz.data_ptr(),
        xyz.shape[0],
        op_raw.data_ptr(),
        sc_raw.data_ptr(),
        rot_raw.data_ptr(),
        dc_raw.data_ptr(),
        sh_raw.data_ptr(),
        pc.active_sh_degree,
        pc.opacity_activation,
        pc.scaling_activation,
        pc.rotation_activation,
        _USE_MORTON_SORT,
    )

    cache = getattr(pc, "_fastgs_infer_cache", None)
    if cache is not None and cache[0] == key:
        return cache

    with torch.no_grad():
        op = pc.get_opacity
        valid = op.squeeze(-1) >= (1.0 / 255.0)
        if not bool(valid.all().item()):
            xyz_v = xyz[valid]
            op_v = op[valid]
            scales = pc.scaling_activation(sc_raw[valid]).contiguous()
            rots = pc.rotation_activation(rot_raw[valid]).contiguous()
            dc_v = dc_raw[valid]
            sh_v = sh_raw[valid]
        else:
            xyz_v = xyz
            op_v = op
            scales = pc.get_scaling.contiguous()
            rots = pc.get_rotation.contiguous()
            dc_v = dc_raw
            sh_v = sh_raw

        if _USE_MORTON_SORT and xyz_v.shape[0] > 1 and hasattr(_C, "compute_morton_codes"):
            n_pts = xyz_v.shape[0]
            # Subsample up to 65536 points deterministically for fast robust quartiles
            stride = max(1, n_pts // 65536)
            sub = xyz_v[::stride]
            sn = sub.shape[0]
            med = sub.kthvalue(max(1, sn // 2), dim=0).values
            q25 = sub.kthvalue(max(1, sn // 4), dim=0).values
            q75 = sub.kthvalue(max(1, (sn * 3) // 4), dim=0).values
            iqr = torch.clamp(q75 - q25, min=1e-4)
            normed = (torch.atan((xyz_v - med) / iqr) * (1.0 / math.pi) + 0.5).contiguous()
            morton_codes = _C.compute_morton_codes(normed)
            perm = torch.argsort(morton_codes, stable=True)
            xyz_v = xyz_v[perm]
            op_v = op_v[perm]
            scales = scales[perm].contiguous()
            rots = rots[perm].contiguous()
            dc_v = dc_v[perm]
            sh_v = sh_v[perm]

        xyz_op = torch.cat((xyz_v, op_v), dim=1).contiguous()
        cov3d_a, cov3d_b = _C.precompute_cov3d(scales, rots)
        dc_flat = dc_v.reshape(-1, 3)
        dc4 = torch.cat((dc_flat, torch.zeros((dc_flat.shape[0], 1), dtype=dc_flat.dtype, device=dc_flat.device)), dim=1).contiguous()
        max_coeffs = int(sh_v.shape[1]) if sh_v.numel() > 0 else 0
        if max_coeffs == 15:
            sh_flat = sh_v.reshape(-1, 45).to(torch.float16)
            sh_fp16 = torch.cat((sh_flat, torch.zeros((sh_flat.shape[0], 3), dtype=torch.float16, device=sh_flat.device)), dim=1).contiguous()
        elif max_coeffs > 0:
            sh_fp16 = sh_v.reshape(-1, max_coeffs * 3).to(torch.float16).contiguous()
        else:
            sh_fp16 = torch.empty((0,), dtype=torch.float16, device=xyz_op.device)

    cache = (key, xyz_op, cov3d_a, cov3d_b, dc4, sh_fp16, max_coeffs)
    pc._fastgs_infer_cache = cache
    return cache


def render_fastgs(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    mult,
    scaling_modifier=1.0,
    override_color=None,
    get_flag=None,
    metric_map=None,
):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """
    if (
        _HAS_FAST_INFER
        and not torch.is_grad_enabled()
        and not get_flag
        and override_color is None
        and scaling_modifier == 1.0
        and not pipe.compute_cov3D_python
        and not pipe.convert_SHs_python
        and not pipe.debug
    ):
        _, xyz_op, cov3d_a, cov3d_b, dc4, sh_fp16, max_coeffs = _get_infer_cache(pc)
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
        rendered_image = _C.rasterize_gaussians_infer(
            bg_color,
            xyz_op,
            cov3d_a,
            cov3d_b,
            dc4,
            sh_fp16,
            viewpoint_camera.world_view_transform,
            viewpoint_camera.full_proj_transform,
            viewpoint_camera.camera_center,
            tanfovx,
            tanfovy,
            int(viewpoint_camera.image_height),
            int(viewpoint_camera.image_width),
            int(pc.active_sh_degree),
            max_coeffs,
            float(mult),
        )
        return {
            "render": rendered_image,
            "viewspace_points": None,
            "visibility_filter": None,
            "radii": None,
            "accum_metric_counts": None,
        }

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros((pc.get_xyz.shape[0], 4), dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if metric_map is None:
        metric_map = torch.zeros(int(viewpoint_camera.image_height) * int(viewpoint_camera.image_width), dtype=torch.int, device="cuda")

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
        mult=mult,
        prefiltered=False,
        debug=pipe.debug,
        get_flag=get_flag,
        metric_map=metric_map,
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

    dc = None
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1)
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            dc, shs = pc.get_features_dc, pc.get_features_rest
    else:
        colors_precomp = override_color

    rendered_image, radii, accum_metric_counts = rasterizer(
        means3D=means3D,
        means2D=means2D,
        dc=dc,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
    )

    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": (radii > 0).nonzero(),
        "radii": radii,
        "accum_metric_counts": accum_metric_counts,
    }
