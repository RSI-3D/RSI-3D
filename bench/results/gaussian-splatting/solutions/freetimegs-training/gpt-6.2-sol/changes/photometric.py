# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Prepare planar photometric losses and accumulate affine color gradients."""

import torch
import triton
from triton import language as tl


@triton.jit
def _observations(
    image, rgb, affine, predicted, target, l1_partials,
    Height: tl.constexpr, Width: tl.constexpr,
    YStride: tl.constexpr, XStride: tl.constexpr, CStride: tl.constexpr,
    Correct: tl.constexpr, RGB8: tl.constexpr, Block: tl.constexpr,
):
    block = tl.program_id(0)
    pixel = block * Block + tl.arange(0, Block)
    pixels = Height * Width
    valid = pixel < pixels
    offset = pixel // Width * YStride + pixel % Width * XStride
    r = tl.clamp(tl.load(image + offset, valid, 0.0), 0.0, 1.0)
    g = tl.clamp(tl.load(image + offset + CStride, valid, 0.0), 0.0, 1.0)
    b = tl.clamp(tl.load(image + offset + 2 * CStride, valid, 0.0), 0.0, 1.0)
    l1 = tl.full((Block,), 0, tl.float32)
    for color in tl.static_range(3):
        if Correct:
            value = (
                r * tl.load(affine + color)
                + g * tl.load(affine + 3 + color)
                + b * tl.load(affine + 6 + color)
                + tl.load(affine + 9 + color)
            )
        elif color == 0:
            value = r
        elif color == 1:
            value = g
        else:
            value = b
        expected = tl.load(rgb + 3 * pixel + color, valid, 0).to(tl.float32)
        if RGB8:
            expected *= 1.0 / 255
        planar = color * pixels + pixel
        tl.store(predicted + planar, value, valid)
        tl.store(target + planar, expected, valid)
        l1 += tl.abs(value - expected)
    tl.store(l1_partials + block, tl.sum(tl.where(valid, l1, 0.0), axis=0))


@triton.jit
def _gradients(
    image, affine, predicted, target, g_predicted, g_l1, g_image, g_affine,
    Height: tl.constexpr, Width: tl.constexpr,
    YStride: tl.constexpr, XStride: tl.constexpr, CStride: tl.constexpr,
    Correct: tl.constexpr, Block: tl.constexpr,
):
    block = tl.program_id(0)
    pixel = block * Block + tl.arange(0, Block)
    pixels = Height * Width
    valid = pixel < pixels
    scale = tl.load(g_l1) / (3 * pixels)
    dr = tl.full((Block,), 0, tl.float32)
    dg = tl.full((Block,), 0, tl.float32)
    db = tl.full((Block,), 0, tl.float32)
    offset = pixel // Width * YStride + pixel % Width * XStride
    r = tl.load(image + offset, valid, 0.0)
    g = tl.load(image + offset + CStride, valid, 0.0)
    b = tl.load(image + offset + 2 * CStride, valid, 0.0)
    blocks = tl.cdiv(pixels, Block)
    for color in tl.static_range(3):
        planar = color * pixels + pixel
        difference = tl.load(predicted + planar, valid, 0.0) - tl.load(target + planar, valid, 0.0)
        incoming = tl.load(g_predicted + planar, valid, 0.0)
        incoming += scale * tl.where(difference > 0, 1.0, tl.where(difference < 0, -1.0, 0.0))
        if Correct:
            dr += incoming * tl.load(affine + color)
            dg += incoming * tl.load(affine + 3 + color)
            db += incoming * tl.load(affine + 6 + color)
            tl.store(g_affine + color * blocks + block,
                     tl.sum(incoming * tl.clamp(r, 0.0, 1.0), axis=0))
            tl.store(g_affine + (3 + color) * blocks + block,
                     tl.sum(incoming * tl.clamp(g, 0.0, 1.0), axis=0))
            tl.store(g_affine + (6 + color) * blocks + block,
                     tl.sum(incoming * tl.clamp(b, 0.0, 1.0), axis=0))
            tl.store(g_affine + (9 + color) * blocks + block,
                     tl.sum(incoming, axis=0))
        elif color == 0:
            dr = incoming
        elif color == 1:
            dg = incoming
        else:
            db = incoming
    tl.store(g_image + pixel, tl.where((r >= 0) & (r <= 1), dr, 0.0), valid)
    tl.store(g_image + pixels + pixel, tl.where((g >= 0) & (g <= 1), dg, 0.0), valid)
    tl.store(g_image + 2 * pixels + pixel, tl.where((b >= 0) & (b <= 1), db, 0.0), valid)


class _PhotometricInputs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, rgb, affine):
        _, height, width, _ = image.shape
        block = 512
        blocks = triton.cdiv(height * width, block)
        expected = torch.empty((1, 3, height, width), device=image.device, dtype=image.dtype)
        predicted = torch.empty_like(expected)
        partial = torch.empty(blocks, device=image.device, dtype=image.dtype)
        correct = affine is not None
        if not correct:
            affine = image
        constants = (height, width, *image.stride()[1:], correct, block)
        _observations[(blocks,)](
            image, rgb, affine, predicted, expected, partial,
            *constants[:-1], rgb.dtype == torch.uint8, block,
        )
        ctx.save_for_backward(image, affine, predicted, expected)
        ctx.launch = blocks, constants, correct
        ctx.mark_non_differentiable(expected)
        return predicted, expected, partial.sum() / expected.numel()

    @staticmethod
    def backward(ctx, g_predicted, _, g_l1):
        image, affine, predicted, expected = ctx.saved_tensors
        blocks, constants, correct = ctx.launch
        g_image = torch.empty_like(predicted)
        partial_affine = torch.empty(
            (12, blocks), device=image.device, dtype=image.dtype
        ) if correct else g_image
        _gradients[(blocks,)](
            image, affine, predicted, expected, g_predicted.contiguous(), g_l1,
            g_image, partial_affine, *constants,
        )
        g_affine = partial_affine.sum(1).view(4, 3) if correct else None
        return g_image.permute(0, 2, 3, 1), None, g_affine


def photometric_inputs(image, rgb, transform):
    return _PhotometricInputs.apply(image, rgb.contiguous(), transform)
