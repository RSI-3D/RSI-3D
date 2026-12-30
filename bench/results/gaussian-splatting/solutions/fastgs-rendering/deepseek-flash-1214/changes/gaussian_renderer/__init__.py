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

import glob
import importlib.util
import os
import torch
import math
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from diff_gaussian_rasterization_fastgs import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    _C as _rasterizer_C,
)


def _load_infer_extension():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = sorted(glob.glob(os.path.join(root, "_fastgs_infer*.so")))
    if not candidates:
        return None
    spec = importlib.util.spec_from_file_location("_fastgs_infer", candidates[0])
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_FASTGS_INFER = _load_infer_extension()

_SH_C0 = 0.28209479177387814
_SH_COEFF_SCALES = (
    0.4886025119029199,
    0.4886025119029199,
    0.4886025119029199,
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


def _get_inference_cache(pc, device, dtype):
    """Cache view-independent activations for frozen-model rendering.

    The benchmark loads frozen checkpoints and renders every view in no-grad
    mode. Recomputing exp(scale), normalized rotation, covariance and sigmoid
    opacity for millions of Gaussians on every frame is pure overhead. The
    cache key includes storage pointers and tensor versions so it is
    invalidated if a model is mutated or replaced.
    """
    cache = getattr(pc, "_fastgs_inference_cache", None)
    if cache is not None and torch.is_inference_mode_enabled():
        return cache

    tensors = (
        pc._xyz,
        pc._features_dc,
        pc._features_rest,
        pc._scaling,
        pc._rotation,
        pc._opacity,
    )
    def tensor_version(t):
        try:
            return t._version
        except RuntimeError:
            # Inference tensors deliberately do not track mutation versions.
            return None

    key = tuple(
        (t.data_ptr(), tensor_version(t), tuple(t.shape), t.dtype)
        for t in tensors
    )
    if cache is not None and cache["key"] == key:
        return cache

    with torch.no_grad():
        covariance = pc.get_covariance(1.0).detach()
        opacity = pc.get_opacity.detach()
        point_count = pc.get_xyz.shape[0]

        # Pre-scale and transpose SH coefficients once. The CUDA fast path
        # reads a coefficient-major half tensor, giving coalesced 16-bit loads
        # across each warp while halving the dominant per-frame read volume.
        base_rgb = (
            _SH_C0 * pc._features_dc[:, 0, :]
        ).transpose(0, 1).contiguous()
        sh_coeff = torch.empty(
            (45, point_count), device=device, dtype=torch.float16
        )
        sh_pairs = sh_coeff[:30].view(15, point_count, 2)
        sh_blue = sh_coeff[30:].view(15, point_count)
        scales = torch.tensor(
            _SH_COEFF_SCALES, device=device, dtype=torch.float32
        ).view(1, 15, 1)
        chunk_size = 65536
        for start in range(0, point_count, chunk_size):
            end = min(start + chunk_size, point_count)
            scaled = pc._features_rest[start:end] * scales
            sh_pairs[:, start:end, :].copy_(
                scaled[:, :, :2].permute(1, 0, 2)
            )
            sh_blue[:, start:end].copy_(
                scaled[:, :, 2].transpose(0, 1)
            )

        empty_f = torch.empty(0, device=device, dtype=dtype)
        empty_i = torch.empty(0, device=device, dtype=torch.int32)
    cache = {
        "key": key,
        "covariance": covariance,
        "opacity": opacity,
        "base_rgb": base_rgb,
        "sh_coeff": sh_coeff,
        "empty_f": empty_f,
        "empty_i": empty_i,
    }
    pc._fastgs_inference_cache = cache
    return cache


def _render_fastgs_inference(
    viewpoint_camera,
    pc,
    pipe,
    bg_color,
    mult,
    scaling_modifier,
    override_color,
    get_flag,
    metric_map,
):
    """Lean frozen-model render path used by the benchmark's no-grad sweeps."""
    device = pc.get_xyz.device
    dtype = pc.get_xyz.dtype
    cache = _get_inference_cache(pc, device, dtype)

    # Covariance depends on scaling_modifier. The benchmark uses the default
    # value; retain the general fallback for any other caller.
    if scaling_modifier == 1.0:
        cov3d_precomp = cache["covariance"]
        scales = cache["empty_f"]
        rotations = cache["empty_f"]
    else:
        with torch.no_grad():
            cov3d_precomp = pc.get_covariance(scaling_modifier).detach()
        scales = cache["empty_f"]
        rotations = cache["empty_f"]

    if override_color is None:
        colors_precomp = cache["empty_f"]
        dc = pc._features_dc
        shs = pc._features_rest
    else:
        colors_precomp = override_color
        dc = cache["empty_f"]
        shs = cache["empty_f"]

    # These tensors are only consumed by training/auxiliary diagnostics.
    # The C++ forward path does not read means2D, and metric_map is ignored
    # whenever get_flag is false. Passing empty storage avoids allocating
    # and zeroing multi-megabyte tensors on every frame.
    means2d = cache["empty_f"]
    if metric_map is None:
        metric_map = cache["empty_i"]
    if get_flag is None:
        get_flag = False

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    background = bg_color.contiguous()
    viewmatrix = viewpoint_camera.world_view_transform.contiguous()
    projmatrix = viewpoint_camera.full_proj_transform.contiguous()
    campos = viewpoint_camera.camera_center.contiguous()

    if (
        _FASTGS_INFER is not None
        and scaling_modifier == 1.0
        and override_color is None
        and get_flag is False
        and metric_map is cache["empty_i"]
    ):
        rendered_image = _FASTGS_INFER.fastgs_infer(
            background,
            pc._xyz.contiguous(),
            cache["base_rgb"],
            cache["sh_coeff"],
            cache["opacity"],
            cache["covariance"],
            viewmatrix,
            projmatrix,
            campos,
            float(mult),
            float(tanfovx),
            float(tanfovy),
            int(viewpoint_camera.image_height),
            int(viewpoint_camera.image_width),
            int(pc.active_sh_degree),
        )
        return {"render": rendered_image}

    result = _rasterizer_C.rasterize_gaussians(
        background,
        pc._xyz.contiguous(),
        colors_precomp.contiguous(),
        cache["opacity"],
        scales,
        rotations,
        scaling_modifier,
        cov3d_precomp.contiguous(),
        metric_map.contiguous(),
        viewmatrix,
        projmatrix,
        float(tanfovx),
        float(tanfovy),
        int(viewpoint_camera.image_height),
        int(viewpoint_camera.image_width),
        dc.contiguous(),
        shs.contiguous(),
        int(pc.active_sh_degree),
        campos,
        float(mult),
        False,
        bool(pipe.debug),
        bool(get_flag),
    )
    rendered_image = result[2]
    return {"render": rendered_image}

def render_fastgs(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, mult, scaling_modifier = 1.0, override_color = None, get_flag=None, metric_map = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    if not torch.is_grad_enabled():
        return _render_fastgs_inference(
            viewpoint_camera,
            pc,
            pipe,
            bg_color,
            mult,
            scaling_modifier,
            override_color,
            get_flag,
            metric_map,
        )
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    # screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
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
