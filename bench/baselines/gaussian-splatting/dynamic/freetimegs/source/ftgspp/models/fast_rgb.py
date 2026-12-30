# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Single-view FastGS RGB pass used by the benchmark's train and eval loops."""

import torch
from diff_gaussian_rasterization_fastgs import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)


def camera_settings(view, k, shape, sh_degree):
    height, width = shape
    proj = torch.zeros_like(view)
    proj[0, 0] = 2 * k[0, 0] / width
    proj[1, 1] = 2 * k[1, 1] / height
    proj[0, 2] = (2 * k[0, 2]) / width - 1
    proj[1, 2] = (2 * k[1, 2]) / height - 1
    near, far = 0.01, 1e4
    proj[2, 2] = far / (far - near)
    proj[2, 3] = -far * near / (far - near)
    proj[3, 2] = 1
    center = -(view[:3, :3].T @ view[:3, 3])
    return GaussianRasterizationSettings(
        image_height=height,
        image_width=width,
        tanfovx=float(width / (2 * k[0, 0])),
        tanfovy=float(height / (2 * k[1, 1])),
        bg=view.new_zeros(3),
        scale_modifier=1.0,
        viewmatrix=view.T.contiguous(),
        projmatrix=(proj @ view).T.contiguous(),
        sh_degree=sh_degree,
        campos=center,
        mult=1.0,
        prefiltered=False,
        debug=False,
        get_flag=False,
        metric_map=torch.empty(0, device=view.device, dtype=torch.int32),
    )


def fast_rgb(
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
    opacity = gs.opacities_t(t)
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
    image, radii, _, _ = GaussianRasterizer(settings)(
        means3D=means,
        means2D=screen,
        opacities=opacity,
        dc=dc,
        shs=gs.sh_n,
        scales=log_scales.exp(),
        rotations=torch.nn.functional.normalize(gs.quats, dim=-1),
    )
    return (
        image.permute(1, 2, 0)[None].clamp(0, 1),
        None,
        {"means2d": screen, "fast_radii": radii},
    )
