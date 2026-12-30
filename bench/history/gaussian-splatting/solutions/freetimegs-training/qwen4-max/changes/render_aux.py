# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""FastGS RGB pass that reuses renderer intermediates for regularizers."""

import torch
from diff_gaussian_rasterization_fastgs import GaussianRasterizer
from ftgspp.models.fast_rgb import camera_settings


def fast_rgb_aux(
    gs, t, w2c, intrinsic, shape, sh_degree=None, static_dropout=0.0, settings=None
):
    if len(w2c) != 1:
        raise ValueError("The FastGS RGB adapter expects one view per pass")
    view = w2c[0]
    if settings is None:
        settings = camera_settings(
            view, intrinsic[0], shape, gs.sh_degree if sh_degree is None else sh_degree
        )
    screen = view.new_zeros((len(gs), 4), requires_grad=torch.is_grad_enabled())

    gate = gs.gate()
    if gs.max_duration == float("inf"):
        tscale = torch.exp(gs.durations)
    else:
        tscale = gs.max_duration / 6 * torch.sigmoid(gs.durations)
    temporal = gate + (1 - gate) * torch.exp(-0.5 * ((t - gs.times) / tscale) ** 2)
    if hasattr(gs, "static_mask"):
        temporal = temporal.masked_fill(gs.static_mask[:, None], 1.0)
    opacity_sig = gs.opacities.sigmoid()
    opacity = opacity_sig * temporal
    if static_dropout:
        dropped = gs.static_mask & (
            torch.rand(len(gs), device=opacity.device) < static_dropout
        )
        opacity = opacity.masked_fill(dropped[:, None], 0)

    means = gs.means_t(t)
    dc = (
        gs.dc_for_view(means, settings.campos)
        if hasattr(gs, "dc_for_view")
        else gs.sh_0
    )
    log_scales = gs.scales
    if hasattr(gs, "appearance"):
        dc, log_scales = gs.appearance.values(dc, log_scales, t)
    scales_exp = log_scales.exp()
    image, radii, _, _ = GaussianRasterizer(settings)(
        means3D=means,
        means2D=screen,
        opacities=opacity,
        dc=dc,
        shs=gs.sh_n,
        scales=scales_exp,
        rotations=torch.nn.functional.normalize(gs.quats, dim=-1),
    )
    return (
        image.permute(1, 2, 0)[None].clamp(0, 1),
        None,
        {
            "means2d": screen,
            "fast_radii": radii,
            "temporal_opacity": temporal,
            "gate": gate,
            "scales_exp": scales_exp,
            "opacities_sigmoid": opacity_sig,
        },
    )
