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
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from diff_gaussian_rasterization_fastgs import GaussianRasterizationSettings, GaussianRasterizer

try:
    from gaussian_renderer import _fast_render
except ImportError:
    _fast_render = None

_TAN = math.tan
_ATEN_WARMED = False


def _warmup_aten_cuda():
    global _ATEN_WARMED
    if _ATEN_WARMED:
        return
    _ATEN_WARMED = True
    with torch.no_grad():
        tmp = torch.zeros((3, 64, 64), dtype=torch.float32, device="cuda")
        tmp_c = tmp.clamp(0.0, 1.0)
        tmp_m = tmp_c.mul(255.0)
        tmp_r = tmp_m.round()
        tmp_u8 = tmp_r.to(torch.uint8)
        _ = (tmp_c * 255.0 + 0.5).to(torch.uint8)
        _ = tmp_u8.permute(1, 2, 0).contiguous()
        _ = tmp_c.permute(1, 2, 0).contiguous()
        dst_u8 = torch.empty_like(tmp_u8)
        dst_u8.copy_(tmp_u8)
        dst_f = torch.empty_like(tmp)
        dst_f.copy_(tmp)
        _ = tmp.to(torch.float16)
        _ = (tmp > 0).nonzero()
        # Pre-warm caching allocator with a reusable block (freed back to allocator cache)
        _pool = torch.empty(320 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        del _pool, tmp, tmp_c, tmp_m, tmp_r, tmp_u8, dst_u8, dst_f


def _get_fast_cache(pc: GaussianModel, scaling_modifier: float):
    xyz = pc._xyz
    cache = getattr(pc, "_fast_cache", None)
    if (
        cache is not None
        and cache[0] is xyz
        and cache[1] == scaling_modifier
        and cache[2] == xyz.data_ptr()
    ):
        return cache
    _warmup_aten_cuda()
    with torch.no_grad():
        xyz_op, cov3D_t, dc, sh_h16, cluster_aabb = _fast_render.prepare_model(
            xyz.detach(),
            pc._features_dc.detach(),
            pc._features_rest.detach(),
            pc._opacity.detach(),
            pc._scaling.detach(),
            pc._rotation.detach(),
            float(scaling_modifier),
        )
    cache = (xyz, scaling_modifier, xyz.data_ptr(), xyz_op, cov3D_t, dc, sh_h16, cluster_aabb)
    pc._fast_cache = cache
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
        _fast_render is not None
        and not torch.is_grad_enabled()
        and override_color is None
        and not get_flag
        and not pipe.convert_SHs_python
        and not pipe.compute_cov3D_python
        and not pipe.debug
        and pc.opacity_activation is torch.sigmoid
        and pc.scaling_activation is torch.exp
        and pc.active_sh_degree <= 3
        and pc._xyz.shape[0] < (1 << 22)
    ):
        cache = _get_fast_cache(pc, scaling_modifier)
        rendered_image = _fast_render.render_forward(
            cache[3],
            cache[4],
            cache[5],
            cache[6],
            cache[7],
            bg_color,
            viewpoint_camera.world_view_transform,
            viewpoint_camera.full_proj_transform,
            viewpoint_camera.camera_center,
            int(viewpoint_camera.image_width),
            int(viewpoint_camera.image_height),
            _TAN(viewpoint_camera.FoVx * 0.5),
            _TAN(viewpoint_camera.FoVy * 0.5),
            int(pc.active_sh_degree),
            float(mult),
            False,
        )
        return {"render": rendered_image}

    # Fallback path (training / debug / custom override_color / get_flag)
    screenspace_points = (
        torch.zeros((pc.get_xyz.shape[0], 4), dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    )
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if metric_map is None:
        metric_map = torch.zeros(
            int(viewpoint_camera.image_height) * int(viewpoint_camera.image_width),
            dtype=torch.int,
            device="cuda",
        )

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
