# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Autograd wrapper for the stream/pinned-sync optimized FastGS RGB rasterizer."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import torch
from torch import nn

_RASTER_MOD = None
_RASTER_TRIED = False


def load_raster_mod():
    global _RASTER_MOD, _RASTER_TRIED
    if _RASTER_TRIED:
        return _RASTER_MOD
    _RASTER_TRIED = True
    cands = []
    env_so = os.environ.get("FTGS_RASTER_SO")
    if env_so:
        cands.append(env_so)
    cands.append("/source/ftgs_raster_build/ftgs_raster.so")
    here = Path(__file__).resolve().parent
    cands.append(str(here / "ftgs_raster_build" / "ftgs_raster.so"))
    for p in cands:
        if p and os.path.isfile(p):
            try:
                spec = importlib.util.spec_from_file_location("ftgs_raster", p)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _RASTER_MOD = mod
                return mod
            except Exception:
                continue
    return None


def rasterize_gaussians_custom(
    means3D, means2D, dc=None, shs=None, colors_precomp=None, opacities=None,
    scales=None, rotations=None, cov3D_precomp=None, raster_settings=None,
):
    # Exact None-to-empty conversion as baseline GaussianRasterizer.forward.
    if dc is None:
        dc = torch.Tensor([])
    if shs is None:
        shs = torch.Tensor([])
    if colors_precomp is None:
        colors_precomp = torch.Tensor([])
    if scales is None:
        scales = torch.Tensor([])
    if rotations is None:
        rotations = torch.Tensor([])
    if cov3D_precomp is None:
        cov3D_precomp = torch.Tensor([])
    return _RasterizeGaussians.apply(
        means3D, means2D, dc, shs, colors_precomp, opacities, scales, rotations, cov3D_precomp, raster_settings
    )


class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        dc,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings
    ):

        # Restructure arguments the way that the C++ lib expects them
        get_flag = raster_settings.get_flag
        if get_flag == None:
            get_flag = False

        args = (
            raster_settings.bg, 
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.metric_map,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            dc,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.mult,
            raster_settings.prefiltered,
            raster_settings.debug,
            get_flag
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                num_rendered, num_buckets, color, radii, depth, geomBuffer, binningBuffer, imgBuffer = load_raster_mod().rasterize_gaussians(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, num_buckets, color, radii, depth, geomBuffer, binningBuffer, imgBuffer, sampleBuffer, accum_metric_counts = load_raster_mod().rasterize_gaussians(*args)

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.num_buckets = num_buckets
        ctx.save_for_backward(colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, dc, sh, geomBuffer, binningBuffer, imgBuffer, sampleBuffer)
        return color, radii, depth, accum_metric_counts

    @staticmethod
    def backward(ctx, grad_out_color, _, grad_out_depth, g_metric):

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        num_buckets = ctx.num_buckets
        raster_settings = ctx.raster_settings
        colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, dc, sh, geomBuffer, binningBuffer, imgBuffer, sampleBuffer = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args = (raster_settings.bg,
                means3D, 
                radii, 
                colors_precomp, 
                scales, 
                rotations, 
                raster_settings.scale_modifier, 
                cov3Ds_precomp, 
                raster_settings.viewmatrix, 
                raster_settings.projmatrix, 
                raster_settings.tanfovx, 
                raster_settings.tanfovy, 
                grad_out_color, 
                dc,
                sh, 
                raster_settings.sh_degree, 
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                num_buckets,
                sampleBuffer,
                raster_settings.debug)

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_dc, grad_sh, grad_scales, grad_rotations = load_raster_mod().rasterize_gaussians_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
             grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_dc, grad_sh, grad_scales, grad_rotations = load_raster_mod().rasterize_gaussians_backward(*args)

        grads = (
            grad_means3D,
            grad_means2D,
            grad_dc,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,
        )

        return grads



def fast_rgb_custom(gs, t, w2c, intrinsic, shape, sh_degree=None, settings=None):
    # Bitwise-equivalent to ftgspp.models.fast_rgb.fast_rgb using custom raster module.
    from ftgspp.models.fast_rgb import camera_settings
    view = w2c[0]
    if settings is None:
        settings = camera_settings(view, intrinsic[0], shape, gs.sh_degree if sh_degree is None else sh_degree)
    screen = view.new_zeros((len(gs), 4), requires_grad=torch.is_grad_enabled())
    opacity = gs.opacities_t(t)
    means = gs.means_t(t)
    dc = gs.dc_for_view(means, settings.campos) if hasattr(gs, "dc_for_view") else gs.sh_0
    log_scales = gs.scales
    if hasattr(gs, "appearance"):
        dc, log_scales = gs.appearance.values(dc, log_scales, t)
    image, radii, _, _ = rasterize_gaussians_custom(
        means3D=means,
        means2D=screen,
        opacities=opacity,
        dc=dc,
        shs=gs.sh_n,
        scales=log_scales.exp(),
        rotations=torch.nn.functional.normalize(gs.quats, dim=-1),
        raster_settings=settings,
    )
    return image.permute(1, 2, 0)[None].clamp(0, 1), None, {"means2d": screen, "fast_radii": radii}
