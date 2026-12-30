# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""FastGS training adapter for fused explicit motion."""

from ftgspp.models.fast_rgb import camera_settings
from ftgspp.train.geometry import activate
from ftgspp.train.training_raster import raster_rgb


def render_explicit(gs, t, view, intrinsics, shape, degree, weights, settings):
    if settings is None:
        settings = camera_settings(view[0], intrinsics[0], shape, degree)
    position, scale, rotation, opacity, regularizer = activate(gs, t, weights)
    screen = position.new_zeros((len(gs), 4), requires_grad=True)
    image, radii = raster_rgb(
        settings, position, screen, gs.sh_0, gs.sh_n, opacity, scale, rotation,
    )
    return image.permute(1, 2, 0)[None], {"means2d": screen, "fast_radii": radii}, regularizer
