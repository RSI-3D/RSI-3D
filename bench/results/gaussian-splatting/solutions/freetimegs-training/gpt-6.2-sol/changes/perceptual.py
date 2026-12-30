# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Training path for the supplied frozen LPIPS network."""

import torch
import triton
from triton import language as tl
from torch import nn


@triton.jit
def _feature_distance(
    prediction, target, weight, result, upstream,
    Pixels: tl.constexpr, Channels: tl.constexpr,
    Rows: tl.constexpr, Cols: tl.constexpr, Backward: tl.constexpr,
):
    block = tl.program_id(0)
    row = block * Rows + tl.arange(0, Rows)
    channel = tl.arange(0, Cols)
    index = row[:, None] * Channels + channel[None, :]
    valid = (row[:, None] < Pixels) & (channel[None, :] < Channels)
    a = tl.load(prediction + index, valid, 0).to(tl.float32)
    b = tl.load(target + index, valid, 0).to(tl.float32)
    weights = tl.load(weight + channel, channel < Channels, 0)
    inv_a = tl.rsqrt(tl.sum(a * a, axis=1) + 1e-8)
    inv_b = tl.rsqrt(tl.sum(b * b, axis=1) + 1e-8)
    a_unit = a * inv_a[:, None]
    delta = a_unit - b * inv_b[:, None]
    weighted = delta * weights[None, :]
    if Backward:
        dot = tl.sum(a_unit * weighted, axis=1)
        scale = (2.0 / Pixels) * tl.load(upstream)
        gradient = scale * inv_a[:, None] * (weighted - a_unit * dot[:, None])
        tl.store(result + index, gradient, valid)
    else:
        distance = tl.sum(tl.sum(delta * weighted, axis=1), axis=0)
        tl.store(result + block, distance)


class _FeatureDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prediction, target, weight):
        prediction = prediction.contiguous(memory_format=torch.channels_last)
        target = target.contiguous(memory_format=torch.channels_last)
        channels = prediction.size(1)
        pixels = prediction.numel() // channels
        rows = 16 if channels <= 64 else 8
        blocks = triton.cdiv(pixels, rows)
        partial = torch.empty(blocks, dtype=torch.float32, device=prediction.device)
        _feature_distance[(blocks,)](
            prediction, target, weight, partial, partial,
            pixels, channels, rows, triton.next_power_of_2(channels), False,
        )
        ctx.save_for_backward(prediction, target, weight)
        ctx.dimensions = (pixels, channels, rows, blocks)
        return partial.sum() / pixels

    @staticmethod
    def backward(ctx, upstream):
        prediction, target, weight = ctx.saved_tensors
        pixels, channels, rows, blocks = ctx.dimensions
        gradient = torch.empty_like(prediction, memory_format=torch.channels_last)
        _feature_distance[(blocks,)](
            prediction, target, weight, gradient, upstream,
            pixels, channels, rows, triton.next_power_of_2(channels), True,
        )
        return gradient, None, None


@triton.jit
def _prepare_image(
    image, output, gradient, shift, scale,
    Batch: tl.constexpr, Height: tl.constexpr, Width: tl.constexpr,
    NStride: tl.constexpr, CStride: tl.constexpr, HStride: tl.constexpr, WStride: tl.constexpr,
    Clamp: tl.constexpr, Backward: tl.constexpr, Block: tl.constexpr,
):
    index = tl.program_id(0) * Block + tl.arange(0, Block)
    valid = index < Batch * Height * Width * 3
    column = index // 3 % Width
    row = index // (3 * Width) % Height
    batch = index // (3 * Width * Height)
    color = index % 3
    location = batch * NStride + color * CStride + row * HStride + column * WStride
    values = tl.load(image + location, valid, 0).to(tl.float32)
    divisor = tl.load(scale + color)
    if Backward:
        incoming = tl.load(gradient + index, valid, 0).to(tl.float32)
        result = incoming * ((2.0 / 1024) / divisor)
        if Clamp:
            result = tl.where((values >= 0) & (values <= 1), result, 0.0)
    else:
        offset = tl.load(shift + color)
        if Clamp:
            values = tl.clamp(values, 0.0, 1.0)
        result = (2.0 * values - 1.0 - offset) / divisor
    tl.store(output + index, result, valid)


class _NormalizedImage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, shift, scale, clamp, feature_dtype):
        out = torch.empty_like(image, dtype=feature_dtype, memory_format=torch.channels_last)
        batch, _, height, width = image.shape
        ctx.save_for_backward(image, shift, scale)
        ctx.dimensions = (batch, height, width, *image.stride(), clamp)
        _prepare_image[(triton.cdiv(image.numel(), 1024),)](
            image, out, out, shift, scale, *ctx.dimensions, False, 1024,
        )
        return out

    @staticmethod
    def backward(ctx, gradient):
        image, shift, scale = ctx.saved_tensors
        gradient = gradient.contiguous(memory_format=torch.channels_last)
        result = torch.empty_like(image, memory_format=torch.channels_last)
        _prepare_image[(triton.cdiv(image.numel(), 1024),)](
            image, result, gradient, shift, scale, *ctx.dimensions, True, 1024,
        )
        return result, None, None, None, None


class _ScaleLossGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, loss):
        return loss

    @staticmethod
    def backward(ctx, gradient):
        return gradient * 1024


class TrainingLPIPS(nn.Module):
    def __init__(self, metric, feature_dtype=torch.float32):
        super().__init__()
        backbone = metric.net.net.to(dtype=feature_dtype, memory_format=torch.channels_last)
        self.features = nn.ModuleList([
            backbone.slice1, backbone.slice2, backbone.slice3, backbone.slice4, backbone.slice5
        ])
        self.feature_dtype = feature_dtype
        self.scaling = metric.net.scaling_layer
        for index, layer in enumerate(metric.net.lins):
            self.register_buffer(f"weight_{index}", layer.model[-1].weight.detach().flatten())

    def target_features(self, target):
        target = _NormalizedImage.apply(
            target, self.scaling.shift, self.scaling.scale, False, self.feature_dtype
        )
        observed = []
        for stage in self.features:
            target = stage(target)
            observed.append(target)
        return tuple(observed)

    def score(self, prediction, observed):
        prediction = _NormalizedImage.apply(
            prediction, self.scaling.shift, self.scaling.scale, True, self.feature_dtype
        )
        distances = []
        for index, (stage, target) in enumerate(zip(self.features, observed)):
            prediction = stage(prediction)
            distances.append(_FeatureDistance.apply(
                prediction, target, getattr(self, f"weight_{index}")
            ))
        return _ScaleLossGradient.apply(sum(distances))

    def forward(self, prediction, target):
        return self.score(prediction, self.target_features(target))
