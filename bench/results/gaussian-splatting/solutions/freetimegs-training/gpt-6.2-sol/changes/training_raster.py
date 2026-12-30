# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Reuse FastGS forward buffers with a faster deterministic backward pass."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path

import torch
from diff_gaussian_rasterization_fastgs import _C as reference


_ALLOCATE = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t)


@lru_cache(maxsize=1)
def raster_backend():
    selected = os.environ.get("FTGS_RASTER_EXTENSION")
    candidates = [Path("/source/ftgs_raster.so"), Path(__file__).with_name("ftgs_raster.so")]
    if selected:
        candidates.insert(0, Path(selected))
    for path in candidates:
        if path.is_file():
            try:
                library = ctypes.CDLL(str(path))
                forward = library.ftgs_forward
                backward = library.ftgs_backward
            except (OSError, AttributeError):
                continue
            forward.argtypes = (
                [ctypes.c_int] * 5 + [ctypes.c_float] * 4 + [ctypes.c_void_p] * 13
                + [_ALLOCATE, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
            )
            forward.restype = ctypes.c_int
            backward.argtypes = [ctypes.c_int] * 7 + [ctypes.c_float] * 3 + [ctypes.c_void_p] * 25
            backward.restype = ctypes.c_int
            return library
    return reference


class _RasterRGB(torch.autograd.Function):
    @staticmethod
    def forward(ctx, settings, means, screen, dc, sh, opacity, scales, quats):
        empty = torch.empty(0, dtype=means.dtype)
        backend = raster_backend()
        ctx.native = backend is not reference and len(means) > 0 and not settings.prefiltered
        if ctx.native:
            width, height = settings.image_width, settings.image_height
            image = means.new_empty((3, height, width))
            depth = means.new_empty((1, height, width))
            radii = means.new_empty((len(means),), dtype=torch.int32)
            buffers = [None] * 4
            errors = []

            @_ALLOCATE
            def allocate(index, size):
                try:
                    buffers[index] = means.new_empty((size,), dtype=torch.uint8)
                    return buffers[index].data_ptr()
                except Exception as error:
                    errors.append(error)
                    return None

            occurrences = ctypes.c_int()
            bucket_capacity = ctypes.c_int()
            inputs = (
                settings.bg, means, dc, sh, opacity, scales, quats, settings.viewmatrix,
                settings.projmatrix, settings.campos, image, depth, radii,
            )
            error = backend.ftgs_forward(
                len(means), settings.sh_degree, sh.size(1), width, height,
                settings.scale_modifier, settings.tanfovx, settings.tanfovy, settings.mult,
                *(value.data_ptr() for value in inputs), allocate,
                ctypes.byref(occurrences), ctypes.byref(bucket_capacity),
            )
            if errors:
                raise errors[0]
            if error:
                raise RuntimeError(f"FastGS training forward launch failed with CUDA error {error}")
            rendered, buckets = occurrences.value, bucket_capacity.value
            geometry, binning, pixels, samples = buffers
        else:
            rendered, buckets, image, radii, _, geometry, binning, pixels, samples, _ = (
                reference.rasterize_gaussians(
                    settings.bg, means, empty, opacity, scales, quats,
                    settings.scale_modifier, empty, settings.metric_map,
                    settings.viewmatrix, settings.projmatrix, settings.tanfovx, settings.tanfovy,
                    settings.image_height, settings.image_width, dc, sh, settings.sh_degree,
                    settings.campos, settings.mult, settings.prefiltered, False, False,
                )
            )
        ctx.save_for_backward(means, dc, sh, scales, quats, radii, geometry, binning, pixels, samples, empty)
        ctx.settings = settings
        ctx.rendered = rendered
        ctx.buckets = buckets
        ctx.mark_non_differentiable(radii)
        return image, radii

    @staticmethod
    def backward(ctx, gradient, _):
        means, dc, sh, scales, quats, radii, geometry, binning, pixels, samples, empty = ctx.saved_tensors
        settings = ctx.settings
        backend = raster_backend()
        if not ctx.native:
            screen, _, opacity, means, _, dc, sh, scales, quats = (
                reference.rasterize_gaussians_backward(
                    settings.bg, means, radii, empty, scales, quats, settings.scale_modifier, empty,
                    settings.viewmatrix, settings.projmatrix, settings.tanfovx, settings.tanfovy,
                    gradient, dc, sh, settings.sh_degree, settings.campos, geometry, ctx.rendered,
                    binning, pixels, ctx.buckets, samples, False,
                )
            )
            return None, means, screen, dc, sh, opacity, scales, quats

        count = len(means)
        # The tile reduction writes all rows of these four buffers.
        screen = means.new_empty((count, 4))
        conics = means.new_empty((count, 4))
        g_opacity = means.new_empty((count, 1))
        rgb = means.new_empty((count, 3))
        g_means = torch.zeros_like(means)
        covariance = means.new_zeros((count, 6))
        g_dc = torch.zeros_like(dc)
        g_sh = torch.zeros_like(sh)
        g_scales = torch.zeros_like(scales)
        g_quats = torch.zeros_like(quats)
        inputs = (
            settings.bg, means, dc, sh, scales, quats, settings.viewmatrix, settings.projmatrix,
            settings.campos, radii, geometry, binning, pixels, samples, gradient.contiguous(),
        )
        outputs = (screen, conics, g_opacity, rgb, g_means, covariance, g_dc, g_sh, g_scales, g_quats)
        error = backend.ftgs_backward(
            count, settings.sh_degree, sh.size(1), ctx.rendered, ctx.buckets,
            settings.image_width, settings.image_height, settings.scale_modifier,
            settings.tanfovx, settings.tanfovy,
            *(value.data_ptr() for value in (*inputs, *outputs)),
        )
        if error:
            raise RuntimeError(f"FastGS training backward launch failed with CUDA error {error}")
        return None, g_means, screen, g_dc, g_sh, g_opacity, g_scales, g_quats


def raster_rgb(settings, means, screen, dc, sh, opacity, scales, quats):
    return _RasterRGB.apply(settings, means, screen, dc, sh, opacity, scales, quats)
