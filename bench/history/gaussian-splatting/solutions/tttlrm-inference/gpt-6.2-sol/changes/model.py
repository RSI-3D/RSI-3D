import copy
import os
import time
import math
import cv2

import lpips
import numpy as np
import torch
import triton
import triton.language as tl
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision
from easydict import EasyDict as edict
from einops.layers.torch import Rearrange
from einops import rearrange
from PIL import Image

from .loss import PerceptualLoss

from functools import partial

from utils.metrics import compute_psnr, compute_lpips, compute_ssim
from utils import camera_utils 
from .block import Block, _init_weights
from .lact_ttt import (
    ar_ttt_op, full_ttt_op, silu_backprop, zeropower_via_newtonschulz5,
)
from utils import sp_support

import matplotlib.pyplot as plt
from gsplat import rasterization
from .gaussian_renderer import GaussianRenderer

def _select_gaussians(opacity, prune_ratio, random_ratio, min_logit=None):
    batch, count, _ = opacity.shape
    keep_count = int(prune_ratio * count)
    sort_indices = opacity.argsort(dim=1, descending=True).squeeze(-1)
    indices = sort_indices[:, :keep_count]
    extra = int((1.0 - prune_ratio) * random_ratio * count)
    if extra:
        random_indices = torch.randperm(count - keep_count)[:extra]
        indices = torch.cat((indices, sort_indices[:, keep_count:][:, random_indices]), dim=1)
    if min_logit is not None and batch == 1:
        # These splats have subthreshold alpha even at their projected centers.
        selected_opacity = opacity.gather(1, indices[:, :, None]).flatten().float()
        retained = indices[0, selected_opacity >= min_logit]
        if retained.numel():
            indices = retained[None]
    return indices


# The retained count depends on opacity. Keep it dynamic across warm-up and reconstruction.
@triton.jit(do_not_specialize=("retained", "full_count"))
def _gather_gaussian_fields(
    Raw, Indices, Features, Scale, Rotation, Opacity,
    retained, full_count, sh_features: tl.constexpr,
    max_scaling: tl.constexpr, row_block: tl.constexpr, col_block: tl.constexpr,
):
    row = tl.program_id(0) * row_block + tl.arange(0, row_block)
    col = tl.arange(0, col_block)
    batch = tl.program_id(1)
    dim: tl.constexpr = 11 + sh_features
    raw_row = tl.load(Indices + batch * retained + row, row < retained, 0)
    value = tl.load(
        Raw + (batch * full_count + raw_row[:, None]) * dim + col[None, :],
        (row[:, None] < retained) & (col[None, :] < dim), 0,
    )
    dtype: tl.constexpr = value.dtype
    value = value.to(tl.float32)
    valid = row[:, None] < retained
    output_row = batch * retained + row[:, None]
    is_feature = (col[None, :] >= 3) & (col[None, :] < 3 + sh_features)
    tl.store(Features + output_row * sh_features + col[None, :] - 3, value, valid & is_feature)
    scale_feature = col[None, :] - 3 - sh_features
    adjusted_scale = tl.minimum(
        (value - 2.3).to(dtype).to(tl.float32),
        tl.full((), max_scaling, dtype).to(tl.float32),
    )
    tl.store(Scale + output_row * 3 + scale_feature, adjusted_scale,
             valid & (scale_feature >= 0) & (scale_feature < 3))
    rotation_feature = scale_feature - 3
    tl.store(Rotation + output_row * 4 + rotation_feature, value,
             valid & (rotation_feature >= 0) & (rotation_feature < 4))
    tl.store(Opacity + output_row + col[None, :] - (dim - 1), (value - 2.0).to(dtype),
             valid & (col[None, :] == dim - 1))


@triton.jit(do_not_specialize=("retained", "full_count"))
def _gather_aligned_xyz(
    Raw, Indices, C2W, RayDirections, XYZ,
    retained, full_count, dim: tl.constexpr,
    height: tl.constexpr, width: tl.constexpr, patch: tl.constexpr,
    c2w_batch: tl.constexpr, c2w_view: tl.constexpr, c2w_row: tl.constexpr, c2w_col: tl.constexpr,
    ray_batch: tl.constexpr, ray_view: tl.constexpr, ray_channel: tl.constexpr,
    ray_row: tl.constexpr, ray_col: tl.constexpr,
    max_dist: tl.constexpr, block: tl.constexpr,
):
    row = tl.program_id(0) * block + tl.arange(0, block)
    batch = tl.program_id(1)
    selected = tl.load(Indices + batch * retained + row, row < retained, 0)
    source = Raw + (batch * full_count + selected) * dim
    x = tl.load(source, row < retained, 0)
    y = tl.load(source + 1, row < retained, 0)
    z = tl.load(source + 2, row < retained, 0)
    dtype: tl.constexpr = x.dtype
    logit = ((x.to(tl.float32) + y.to(tl.float32) + z.to(tl.float32)) * (1.0 / 3.0)).to(dtype)
    fraction = tl.sigmoid(logit.to(tl.float32)).to(dtype)
    depth = (fraction.to(tl.float32) * max_dist).to(dtype).to(tl.float32)

    view = selected // (height * width)
    patch_id = (selected % (height * width)) // (patch * patch)
    local = selected % (patch * patch)
    image_row = (patch_id // (width // patch)) * patch + local // patch
    image_col = (patch_id % (width // patch)) * patch + local % patch
    ray_offset = batch * ray_batch + view * ray_view + image_row * ray_row + image_col * ray_col
    pose_offset = batch * c2w_batch + view * c2w_view + 3 * c2w_col
    for channel in tl.static_range(3):
        direction = tl.load(RayDirections + ray_offset + channel * ray_channel, row < retained, 0)
        origin = tl.load(C2W + pose_offset + channel * c2w_row, row < retained, 0).to(tl.float32)
        travel = depth * direction.to(tl.float32)
        if direction.dtype == dtype:
            travel = travel.to(dtype).to(tl.float32)
        tl.store(XYZ + (batch * retained + row) * 3 + channel, origin + travel, row < retained)


def _pack_aligned_gaussians(gaussians, indices, virtual, height, width, patch_size, config):
    batch, full_count, dim = gaussians.shape
    sh_count = (config.gaussians.sh_degree + 1) ** 2
    indices = indices.contiguous()
    retained = indices.shape[1]
    device = gaussians.device
    xyz = torch.empty((batch, retained, 3), device=device, dtype=torch.float32)
    feature = torch.empty((batch, retained, sh_count, 3), device=device, dtype=torch.float32)
    scale = torch.empty_like(xyz)
    rotation = torch.empty((batch, retained, 4), device=device, dtype=torch.float32)
    opacity = torch.empty((batch, retained, 1), device=device, dtype=torch.float32)
    _gather_gaussian_fields[(triton.cdiv(retained, 16), batch)](
        gaussians, indices, feature, scale, rotation, opacity, retained, full_count, 3 * sh_count,
        config.gaussians.get("max_scaling", -1.2), 16, triton.next_power_of_2(dim),
    )
    c2w, rays = virtual["c2w"], virtual["ray_d"]
    _gather_aligned_xyz[(triton.cdiv(retained, 128), batch)](
        gaussians, indices, c2w, rays, xyz, retained, full_count, dim,
        height, width, patch_size, *c2w.stride(), *rays.stride(),
        config.get("max_dist", 500), 128, enable_fp_fusion=False,
    )
    return dict(xyz=xyz, feature=feature, scale=scale, rotation=rotation, opacity=opacity)


# The q/k RMS normalization shares a read of the QKV projection and writes the
# layout consumed by attention. V can be read directly from the projection.
@triton.jit
def _prepare_int8_attention(
    QKV, QGain, KGain, Q, K, V, QScale, KScale,
    tokens: tl.constexpr, length: tl.constexpr, heads: tl.constexpr, channels: tl.constexpr,
    eps: tl.constexpr, rows: tl.constexpr,
):
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    head = row % heads
    token = row // heads
    feature = tl.arange(0, channels)
    dim: tl.constexpr = heads * channels
    qkv_index = token[:, None] * (3 * dim) + head[:, None] * channels + feature[None, :]
    valid = token[:, None] < tokens
    q = tl.load(QKV + qkv_index, valid, 0).to(tl.float32)
    k = tl.load(QKV + qkv_index + dim, valid, 0).to(tl.float32)
    v = tl.load(QKV + qkv_index + 2 * dim, valid, 0)
    q_gain = tl.load(QGain + feature).to(tl.float32)
    k_gain = tl.load(KGain + feature).to(tl.float32)
    q_rms = tl.rsqrt(tl.sum(q * q, 1) * (1.0 / channels) + eps)
    k_rms = tl.rsqrt(tl.sum(k * k, 1) * (1.0 / channels) + eps)
    q = (q * q_rms[:, None]).to(tl.bfloat16).to(tl.float32) * q_gain[None, :]
    k = (k * k_rms[:, None]).to(tl.bfloat16).to(tl.float32) * k_gain[None, :]
    q = q.to(tl.bfloat16).to(tl.float32)
    k = k.to(tl.bfloat16).to(tl.float32)
    q_scale = tl.maximum(tl.max(tl.abs(q), 1), 1.0e-8) * (1.0 / 127.0)
    k_scale = tl.maximum(tl.max(tl.abs(k), 1), 1.0e-8) * (1.0 / 127.0)
    q = tl.extra.cuda.libdevice.rint(q / q_scale[:, None]).to(tl.int8)
    k = tl.extra.cuda.libdevice.rint(k / k_scale[:, None]).to(tl.int8)
    plane = (token // length) * heads + head
    head_row = plane * length + token % length
    output_index = head_row[:, None] * channels + feature[None, :]
    tl.store(Q + output_index, q, valid)
    tl.store(K + output_index, k, valid)
    tl.store(V + output_index, v.to(tl.float16), valid)
    tl.store(QScale + head_row, q_scale, token < tokens)
    tl.store(KScale + head_row, k_scale, token < tokens)


@triton.jit
def _accumulate_int8_attention(
    q, q_scale, K, KScale, V, key, feature, row_max, row_sum, result,
    length: tl.constexpr, channels: tl.constexpr, tail: tl.constexpr,
):
    k_offset = key[None, :] * channels + feature[:, None]
    v_offset = key[:, None] * channels + feature[None, :]
    if tail:
        k = tl.load(K + k_offset, key[None, :] < length, 0)
        k_scale = tl.load(KScale + key, key < length, 0)
        v = tl.load(V + v_offset, key[:, None] < length, 0)
    else:
        k = tl.load(K + k_offset)
        k_scale = tl.load(KScale + key)
        v = tl.load(V + v_offset)
    scores = tl.dot(q, k).to(tl.float32) * q_scale[:, None] * k_scale[None, :]
    if tail:
        scores = tl.where(key[None, :] < length, scores, -float("inf"))
    vmax = tl.maximum(row_max, tl.max(scores, 1))
    alpha = tl.exp2(row_max - vmax)
    p = tl.exp2(scores - vmax[:, None])
    row_sum = row_sum * alpha + tl.sum(p, 1)
    result = tl.dot(p.to(tl.float16), v, result * alpha[:, None])
    return vmax, row_sum, result


@triton.jit
def _packed_int8_attention(
    Q, K, V, QScale, KScale, Output,
    length: tl.constexpr, heads: tl.constexpr, channels: tl.constexpr,
    query_tile: tl.constexpr, key_tile: tl.constexpr,
):
    block = tl.program_id(0)
    head_id = tl.program_id(1)
    query = block * query_tile + tl.arange(0, query_tile)
    keys = tl.arange(0, key_tile)
    feature = tl.arange(0, channels)
    data_offset = head_id * length * channels
    scale_offset = head_id * length
    q = tl.load(Q + data_offset + query[:, None] * channels + feature[None, :], query[:, None] < length, 0)
    q_scale = tl.load(QScale + scale_offset + query, query < length, 0)
    q_scale *= (1.4426950408889634 / (channels ** 0.5))
    row_max = tl.full((query_tile,), -float("inf"), tl.float32)
    row_sum = tl.full((query_tile,), 0, tl.float32)
    result = tl.full((query_tile, channels), 0, tl.float32)

    for start in range(0, (length // key_tile) * key_tile, key_tile):
        row_max, row_sum, result = _accumulate_int8_attention(
            q, q_scale, K + data_offset, KScale + scale_offset, V + data_offset,
            start + keys, feature, row_max, row_sum, result,
            length, channels, False,
        )
    if length % key_tile:
        row_max, row_sum, result = _accumulate_int8_attention(
            q, q_scale, K + data_offset, KScale + scale_offset, V + data_offset,
            (length // key_tile) * key_tile + keys, feature, row_max, row_sum, result,
            length, channels, True,
        )
    view = head_id // heads
    head = head_id % heads
    target = (view * length + query[:, None]) * (heads * channels) + head * channels + feature[None, :]
    tl.store(Output + target, result / row_sum[:, None], query[:, None] < length)


def _quantized_view_attention(attention, x, tile=(128, 64), stages=3, warps=4):
    qkv = attention.to_qkv(x)
    views, length, triple_dim = qkv.shape
    dim = triple_dim // 3
    channels = attention.head_dim
    heads = dim // channels
    shape = (views, heads, length, channels)
    q = torch.empty(shape, device=qkv.device, dtype=torch.int8)
    k = torch.empty_like(q)
    v = torch.empty_like(q, dtype=torch.float16)
    q_scale = torch.empty(shape[:-1], device=qkv.device, dtype=torch.float32)
    k_scale = torch.empty_like(q_scale)
    eps = attention.q_norm.eps
    if eps is None:
        eps = torch.finfo(qkv.dtype).eps
    _prepare_int8_attention[(triton.cdiv(views * length * heads, 16),)](
        qkv, attention.q_norm.weight, attention.k_norm.weight, q, k, v, q_scale, k_scale,
        views * length, length, heads, channels, eps, 16, num_warps=4,
    )
    output = torch.empty((views, length, dim), device=qkv.device, dtype=qkv.dtype)
    bm, bn = tile
    _packed_int8_attention[(triton.cdiv(length, bm), views * heads)](
        q, k, v, q_scale, k_scale, output, length, heads, channels, bm, bn,
        num_warps=warps, num_stages=stages,
    )
    return attention.c_proj(output)


@triton.jit
def _layer_norm_residual(
    X, Delta, Gain, Residual, Normalized,
    rows: tl.constexpr, dim: tl.constexpr, eps: tl.constexpr,
    row_tile: tl.constexpr, features: tl.constexpr, has_delta: tl.constexpr,
):
    row = tl.program_id(0) * row_tile + tl.arange(0, row_tile)
    col = tl.arange(0, features)
    offset = row[:, None] * dim + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < dim)
    x = tl.load(X + offset, valid, 0).to(tl.float32)
    if has_delta:
        delta = tl.load(Delta + offset, valid, 0).to(tl.float32)
        x += delta
        tl.store(Residual + offset, x, valid)
    gain = tl.load(Gain + col, col < dim, 0).to(tl.float32)
    center = x - tl.sum(x, 1)[:, None] * (1.0 / dim)
    active = tl.where(col[None, :] < dim, center, 0)
    rsigma = tl.rsqrt(tl.sum(active * active, 1) * (1.0 / dim) + eps)
    normalized = center * rsigma[:, None] * gain[None, :]
    tl.store(Normalized + offset, normalized, valid)


def _norm_with_residual(norm, x, delta, output_dtype):
    dim = x.shape[-1]
    rows = x.numel() // dim
    normalized = torch.empty_like(x, dtype=output_dtype)
    residual = x if delta is None else torch.empty_like(x)
    features = triton.next_power_of_2(dim)
    _layer_norm_residual[(triton.cdiv(rows, 4),)](
        x, x if delta is None else delta, norm.weight, residual, normalized,
        rows, dim, norm.eps, 4, features, delta is not None, num_warps=4,
    )
    return residual, normalized


@triton.jit
def _ttt_silu(value):
    activation = value.to(tl.float32)
    return (activation * tl.sigmoid(activation)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _ttt_normalize(value):
    row_norm = tl.sqrt(tl.sum(value * value, 1))
    return value / (row_norm + 1.0e-5)[:, None]


@triton.jit
def _encode_ttt_queries(
    QKV, Query,
    rows: tl.constexpr, dim: tl.constexpr, width: tl.constexpr,
    row_tile: tl.constexpr,
):
    row = tl.program_id(0) * row_tile + tl.arange(0, row_tile)
    col = tl.arange(0, width)
    valid = (row[:, None] < rows) & (col[None, :] < dim)
    source_offset = row[:, None] * (3 * dim) + col[None, :]
    target_offset = row[:, None] * dim + col[None, :]
    q = _ttt_silu(tl.load(QKV + source_offset, valid, 0))
    q = _ttt_normalize(q)
    tl.store(Query + target_offset, q, valid)


@triton.jit
def _ttt_pair_distance(k0, k1, v0, v1, norm0, norm1):
    dk = k0 - k1
    dv = v0 - v1
    return tl.sum(dk * dk, 1) + tl.sum(dv * dv, 1) / (norm0 + norm1 + 1.0e-6)


@triton.jit
def _ttt_centroid(mask, x0, x1, x2, x3, w0, w1, w2, w3):
    a = tl.where((mask & 1) != 0, w0, 0.0)
    b = tl.where((mask & 2) != 0, w1, 0.0)
    c = tl.where((mask & 4) != 0, w2, 0.0)
    d = tl.where((mask & 8) != 0, w3, 0.0)
    denom = (a + b + c + d)[:, None]
    return (a[:, None] * x0 + b[:, None] * x1 + c[:, None] * x2 + d[:, None] * x3) / denom


@triton.jit
def _merge_ttt_updates(
    QKV, LRs, Key, Value, Rates,
    groups: tl.constexpr, dim: tl.constexpr, width: tl.constexpr,
    group_tile: tl.constexpr,
    patch_rows: tl.constexpr, patch_cols: tl.constexpr,
):
    group = tl.program_id(0) * group_tile + tl.arange(0, group_tile)
    col = tl.arange(0, width)
    valid = (group[:, None] < groups) & (col[None, :] < dim)
    tile_count: tl.constexpr = patch_rows * patch_cols // 4
    rect_count: tl.constexpr = (patch_rows // 2) * (patch_cols // 2)
    tile = group % tile_count
    top_left = (tile // (patch_cols // 2)) * (2 * patch_cols) + (tile % (patch_cols // 2)) * 2
    last_row = (patch_rows - 1) * patch_cols + (tile - rect_count) * 4
    base = (group // tile_count) * (patch_rows * patch_cols)
    start = base + tl.where(tile < rect_count, top_left, last_row)
    next_row = tl.where(tile < rect_count, patch_cols, 2)
    stride: tl.constexpr = 3 * dim
    source0 = start[:, None] * stride + col[None, :]
    source1 = source0 + stride
    source2 = source0 + next_row[:, None] * stride
    source3 = source2 + stride

    k0 = _ttt_normalize(_ttt_silu(tl.load(QKV + source0 + dim, valid, 0)))
    k1 = _ttt_normalize(_ttt_silu(tl.load(QKV + source1 + dim, valid, 0)))
    k2 = _ttt_normalize(_ttt_silu(tl.load(QKV + source2 + dim, valid, 0)))
    k3 = _ttt_normalize(_ttt_silu(tl.load(QKV + source3 + dim, valid, 0)))
    v0 = _ttt_silu(tl.load(QKV + source0 + 2 * dim, valid, 0))
    v1 = _ttt_silu(tl.load(QKV + source1 + 2 * dim, valid, 0))
    v2 = _ttt_silu(tl.load(QKV + source2 + 2 * dim, valid, 0))
    v3 = _ttt_silu(tl.load(QKV + source3 + 2 * dim, valid, 0))

    n0 = tl.sum(v0 * v0, 1)
    n1 = tl.sum(v1 * v1, 1)
    n2 = tl.sum(v2 * v2, 1)
    n3 = tl.sum(v3 * v3, 1)
    d01 = _ttt_pair_distance(k0, k1, v0, v1, n0, n1)
    d02 = _ttt_pair_distance(k0, k2, v0, v2, n0, n2)
    d03 = _ttt_pair_distance(k0, k3, v0, v3, n0, n3)
    d12 = _ttt_pair_distance(k1, k2, v1, v2, n1, n2)
    d13 = _ttt_pair_distance(k1, k3, v1, v3, n1, n3)
    d23 = _ttt_pair_distance(k2, k3, v2, v3, n2, n3)
    rate_feature = tl.arange(0, 4)
    lr_addr = start[:, None] * 3 + rate_feature[None, :]
    lr_valid = (group[:, None] < groups) & (rate_feature[None, :] < 3)
    lr0 = tl.load(LRs + lr_addr, lr_valid, 0)
    lr1 = tl.load(LRs + lr_addr + 3, lr_valid, 0)
    lr2 = tl.load(LRs + lr_addr + next_row[:, None] * 3, lr_valid, 0)
    lr3 = tl.load(LRs + lr_addr + (next_row[:, None] + 1) * 3, lr_valid, 0)
    w0 = tl.sum(lr0, 1) + 1.0e-8
    w1 = tl.sum(lr1, 1) + 1.0e-8
    w2 = tl.sum(lr2, 1) + 1.0e-8
    w3 = tl.sum(lr3, 1) + 1.0e-8
    d01 *= w0 * w1
    d02 *= w0 * w2
    d03 *= w0 * w3
    d12 *= w1 * w2
    d13 *= w1 * w3
    d23 *= w2 * w3
    c01 = d01 / (w0 + w1)
    c02 = d02 / (w0 + w2)
    c03 = d03 / (w0 + w3)
    c12 = d12 / (w1 + w2)
    c13 = d13 / (w1 + w3)
    c23 = d23 / (w2 + w3)
    two_cost = c01 + c23
    two_mask = tl.full((group_tile,), 3, tl.int32)
    candidate = c02 + c13
    two_mask = tl.where(candidate < two_cost, 5, two_mask)
    two_cost = tl.minimum(candidate, two_cost)
    candidate = c03 + c12
    two_mask = tl.where(candidate < two_cost, 9, two_mask)
    two_cost = tl.minimum(candidate, two_cost)
    candidate = (d12 + d13 + d23) / (w1 + w2 + w3)
    two_mask = tl.where(candidate < two_cost, 1, two_mask)
    two_cost = tl.minimum(candidate, two_cost)
    candidate = (d02 + d03 + d23) / (w0 + w2 + w3)
    two_mask = tl.where(candidate < two_cost, 2, two_mask)
    two_cost = tl.minimum(candidate, two_cost)
    candidate = (d01 + d03 + d13) / (w0 + w1 + w3)
    two_mask = tl.where(candidate < two_cost, 4, two_mask)
    two_cost = tl.minimum(candidate, two_cost)
    candidate = (d01 + d02 + d12) / (w0 + w1 + w2)
    two_mask = tl.where(candidate < two_cost, 8, two_mask)
    two_cost = tl.minimum(candidate, two_cost)

    three_cost = c01
    three_mask = tl.full((group_tile,), 3, tl.int32)
    three_mask = tl.where(c02 < three_cost, 5, three_mask)
    three_cost = tl.minimum(c02, three_cost)
    three_mask = tl.where(c03 < three_cost, 9, three_mask)
    three_cost = tl.minimum(c03, three_cost)
    three_mask = tl.where(c12 < three_cost, 6, three_mask)
    three_cost = tl.minimum(c12, three_cost)
    three_mask = tl.where(c13 < three_cost, 10, three_mask)
    three_cost = tl.minimum(c13, three_cost)
    three_mask = tl.where(c23 < three_cost, 12, three_mask)
    three_cost = tl.minimum(c23, three_cost)
    three_other = 15 ^ three_mask
    three_second = three_other & (-three_other)
    third = three_other ^ three_second

    # Allocate the extra centroid to the group with the larger error reduction.
    local = tl.arange(0, group_tile)
    gain = two_cost - three_cost
    first_gain = tl.sum(tl.where(local == 0, gain, 0.0), 0)
    second_gain = tl.sum(tl.where(local == 1, gain, 0.0), 0)
    first_gets_three = first_gain >= second_gain
    give_three = tl.where(local == 0, first_gets_three, ~first_gets_three)
    mask = tl.where(give_three, three_mask, two_mask)
    second = tl.where(give_three, three_second, 15 ^ two_mask)
    group_offset = group // 2 * 5 + (local & 1) * (3 - give_three.to(tl.int32))

    for center in tl.static_range(3):
        if center == 0:
            selected = mask
        elif center == 1:
            selected = second
        else:
            selected = third
        merged_k = _ttt_centroid(selected, k0, k1, k2, k3, w0, w1, w2, w3)
        merged_v = _ttt_centroid(selected, v0, v1, v2, v3, w0, w1, w2, w3)
        merged_lr = (
            tl.where(((selected & 1) != 0)[:, None], lr0, 0.0)
            + tl.where(((selected & 2) != 0)[:, None], lr1, 0.0)
            + tl.where(((selected & 4) != 0)[:, None], lr2, 0.0)
            + tl.where(((selected & 8) != 0)[:, None], lr3, 0.0)
        )
        target_row = group_offset + center
        active = (center < 2) | give_three[:, None]
        target = target_row[:, None] * dim + col[None, :]
        rates = target_row[:, None] * 3 + rate_feature[None, :]
        tl.store(Key + target, merged_k, valid & active)
        tl.store(Value + target, merged_v, valid & active)
        tl.store(Rates + rates, merged_lr, lr_valid & active)


@torch.compile(fullgraph=True, dynamic=False)
def _fit_full_scan_weights(gate, projection, up, key, value, lr0, lr1, lr2, muon_steps):
    projected = key @ torch.cat((gate, up), dim=-1)
    pre_gate, hidden = projected.chunk(2, dim=-1)
    activated = F.silu(pre_gate)
    dhidden = value @ projection.transpose(1, 2)
    dgate = silu_backprop(dhidden * hidden, pre_gate)
    dup = dhidden * activated
    update_gate = (key * lr0).transpose(1, 2) @ dgate
    update_projection = (activated * hidden * lr1).transpose(1, 2) @ value
    update_up = (key * lr2).transpose(1, 2) @ dup

    batch = gate.shape[0]
    together = torch.cat((update_gate, update_projection.transpose(1, 2), update_up), dim=0)
    update_gate, update_projection, update_up = zeropower_via_newtonschulz5(together, muon_steps).split(batch, dim=0)
    update_projection = update_projection.transpose(1, 2)

    fitted_gate = gate + update_gate
    fitted_projection = projection + update_projection
    fitted_up = up + update_up
    fitted_gate = fitted_gate / (fitted_gate.norm(dim=1, keepdim=True) + 1e-5) * gate.norm(dim=1, keepdim=True)
    fitted_projection = fitted_projection / (fitted_projection.norm(dim=1, keepdim=True) + 1e-5) * projection.norm(dim=1, keepdim=True)
    fitted_up = fitted_up / (fitted_up.norm(dim=1, keepdim=True) + 1e-5) * up.norm(dim=1, keepdim=True)
    return fitted_gate, fitted_projection, fitted_up


@triton.jit
def _glu_projection(
    X, Gate, Up, Hidden,
    rows: tl.constexpr, in_dim: tl.constexpr, hidden_dim: tl.constexpr,
    block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
    group_size: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(rows, block_m)
    num_n = tl.cdiv(hidden_dim, block_n)
    group_id = pid // (group_size * num_n)
    first_m = group_id * group_size
    group_m = tl.minimum(num_m - first_m, group_size)
    within_group = pid % (group_size * num_n)
    tile_row = first_m + within_group % group_m
    tile_col = within_group // group_m
    row = tile_row * block_m + tl.arange(0, block_m)
    col = tile_col * block_n + tl.arange(0, block_n)
    inner = tl.arange(0, block_k)
    x_offset = row[:, None] * in_dim + inner[None, :]
    w_offset = inner[:, None] * hidden_dim + col[None, :]
    gate_acc = tl.full((block_m, block_n), 0.0, tl.float32)
    up_acc = tl.full((block_m, block_n), 0.0, tl.float32)
    for step in range(tl.cdiv(in_dim, block_k)):
        k = inner + step * block_k
        x = tl.load(X + x_offset, (row[:, None] < rows) & (k[None, :] < in_dim), 0).to(tl.bfloat16)
        valid = (k[:, None] < in_dim) & (col[None, :] < hidden_dim)
        wg = tl.load(Gate + w_offset, valid, 0)
        wu = tl.load(Up + w_offset, valid, 0)
        gate_acc = tl.dot(x, wg, gate_acc)
        up_acc = tl.dot(x, wu, up_acc)
        x_offset += block_k
        w_offset += block_k * hidden_dim

    gate = gate_acc.to(tl.bfloat16).to(tl.float32)
    up = up_acc.to(tl.bfloat16).to(tl.float32)
    silu = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    output = silu * up
    offset = row[:, None] * hidden_dim + col[None, :]
    tl.store(Hidden + offset, output, (row[:, None] < rows) & (col[None, :] < hidden_dim))


def fused_glu(x, gate, up, tile=(64, 64, 64), warps=4, stages=3):
    in_dim, hidden_dim = gate.shape
    rows = x.numel() // in_dim
    hidden = torch.empty((*x.shape[:-1], hidden_dim), dtype=torch.bfloat16, device=x.device)
    bm, bn, bk = tile
    _glu_projection[(triton.cdiv(rows, bm) * triton.cdiv(hidden_dim, bn),)](
        x, gate, up, hidden, rows, in_dim, hidden_dim, bm, bn, bk, 8,
        num_warps=warps, num_stages=stages,
    )
    return hidden



def _apply_full_scan_weights(query, gate, projection, up):
    hidden = fused_glu(query, gate[0].to(torch.bfloat16), up[0].to(torch.bfloat16))
    return hidden @ projection


@triton.jit
def _ttt_output_norm(
    Input, Gain, Output, tokens: tl.constexpr, dim: tl.constexpr,
    width: tl.constexpr, row_block: tl.constexpr, eps: tl.constexpr,
):
    row = tl.program_id(0) * row_block + tl.arange(0, row_block)
    col = tl.arange(0, width)
    offset = row[:, None] * dim + col[None, :]
    active = (row[:, None] < tokens) & (col[None, :] < dim)
    x = tl.load(Input + offset, active, 0).to(tl.float32)
    scale = tl.load(Gain + col, col < dim, 0).to(tl.float32)
    inverse_rms = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / dim) + eps)
    normalized = (x * inverse_rms[:, None]).to(tl.bfloat16).to(tl.float32)
    tl.store(Output + offset, normalized * scale[None, :], active)


def _project_ttt_output(module, output):
    tokens = output.numel() // output.shape[-1]
    dim = output.shape[-1]
    projected = torch.empty_like(output, dtype=torch.bfloat16)
    _ttt_output_norm[(triton.cdiv(tokens, 4),)](
        output, module.o_norm.weight, projected, tokens, dim, triton.next_power_of_2(dim), 4,
        module.o_norm.eps, num_warps=4,
    )
    return module.c_proj(projected)


def _projected_fast_weight_forward(module, x, patch_grid):
    batch, length, dim = x.shape
    qkv = module.to_qkv(x)
    q = torch.empty_like(x, dtype=torch.bfloat16)
    with torch.autocast(device_type="cuda", enabled=False):
        lr = module.lr_fc(x)
    lr = F.softplus(lr + module.base_lr_inv)
    update_length = length * 5 // 8
    k = torch.empty((batch, update_length, dim), dtype=torch.float32, device=x.device)
    v = torch.empty_like(k, dtype=torch.bfloat16)
    _encode_ttt_queries[(triton.cdiv(batch * length, 4),)](
        qkv, q, batch * length, dim, triton.next_power_of_2(dim), 4,
        num_warps=4, enable_fp_fusion=False,
    )
    rates = lr.new_empty((batch, update_length, 3))
    _merge_ttt_updates[(triton.cdiv(batch * length // 4, 2),)](
        qkv, lr, k, v, rates, batch * length // 4, dim, triton.next_power_of_2(dim), 2, *patch_grid,
        num_warps=8, enable_fp_fusion=False,
    )
    lr = rates
    del qkv
    lr0, lr1, lr2 = lr.split(1, dim=-1)
    gate, projection, up = _fit_full_scan_weights(
        module.w0.expand(batch, -1, -1), module.w1.expand(batch, -1, -1), module.w2.expand(batch, -1, -1),
        k, v, lr0, lr1, lr2, module.muon_update_steps,
    )
    output = _apply_full_scan_weights(q, gate, projection, up)
    return _project_ttt_output(module, output)


def _fast_full_block(block, x, info, previous_update):
    attention, fast_weights, mlp = block.module_list
    batch, length, dim = x.shape
    x, normalized = _norm_with_residual(attention["ln"], x, previous_update, torch.bfloat16)
    normalized = normalized.reshape(-1, info["num_img_tokens"], dim)
    update = _quantized_view_attention(attention["f"], normalized).reshape(batch, length, dim)
    x, normalized = _norm_with_residual(fast_weights["ln"], x, update, torch.float32)
    update = _projected_fast_weight_forward(fast_weights["f"], normalized, patch_grid=info["patch_grid"])
    x, normalized = _norm_with_residual(mlp["ln"], x, update, torch.bfloat16)
    update, _ = mlp["f"](normalized)
    return x, update


def _supports_fast_block(block, x):
    if not x.is_cuda or x.dtype != torch.float32:
        return False
    if not torch.is_autocast_enabled() or torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return False
    if block.length_dim_list != ["l", "vl", "vl"]:
        return False
    attention = block.module_list[0]["f"]
    fast_weights = block.module_list[1]["f"]
    return (
        fast_weights.num_heads == 1 and x.shape[0] == 1
        and not fast_weights.elastic_lambda
        and x.shape[1] % 8 == 0
        and attention.head_dim == 64
        and attention.use_qk_norm
        and not attention.causal
        and attention.q_norm.eps == attention.k_norm.eps
    )


def compute_rays(fxfycxcy, c2w, h, w):
    """Transform target before computing loss
    Args:
        fxfycxcy (torch.tensor): [b, v, 4]
        c2w (torch.tensor): [b, v, 4, 4]
    Returns:
        ray_o: (b, v, 3, h, w)
        ray_d: (b, v, 3, h, w)
    """
    b, v = fxfycxcy.size(0), fxfycxcy.size(1)

    # Efficient meshgrid equivalent using broadcasting
    idx_x = torch.arange(w, device=c2w.device)[None, :].expand(h, -1)  # [h, w]
    idx_y = torch.arange(h, device=c2w.device)[:, None].expand(-1, w)  # [h, w]

    # Reshape for batched matrix multiplication
    idx_x = idx_x.flatten().expand(b * v, -1)           # [b*v, h*w]
    idx_y = idx_y.flatten().expand(b * v, -1)           # [b*v, h*w]

    fxfycxcy = fxfycxcy.reshape(b * v, 4)               # [b*v, 4]
    c2w = c2w.reshape(b * v, 4, 4)                      # [b*v, 4, 4]

    x = (idx_x + 0.5 - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]     # [b*v, h*w]
    y = (idx_y + 0.5 - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]     # [b*v, h*w]
    z = torch.ones_like(x)                                      # [b*v, h*w]

    ray_d = torch.stack([x, y, z], dim=1)                       # [b*v, 3, h*w]
    ray_d = torch.bmm(c2w[:, :3, :3], ray_d)                    # [b*v, 3, h*w]
    ray_d = ray_d / torch.norm(ray_d, dim=1, keepdim=True)      # [b*v, 3, h*w]

    ray_o = c2w[:, :3, 3:4].expand(b * v, -1, h*w)              # [b*v, 3, h*w]

    ray_o = ray_o.reshape(b, v, 3, h, w)                        # [b, v, 3, h, w]
    ray_d = ray_d.reshape(b, v, 3, h, w)                        # [b, v, 3, h, w]

    return ray_o, ray_d

gs_renderer = GaussianRenderer.apply

class Renderer(nn.Module):
    def __init__(self, config, sh_degree=None):
        super().__init__()
        self.config = config

    @torch.amp.custom_fwd(cast_inputs=torch.float32, device_type='cuda')
    def forward(self, xyz, features, scaling, rotation, opacity, C2W, fxfycxcy, W, H, sh_degree, near_plane, far_plane):
        renderings = gs_renderer(xyz, features, scaling, rotation, opacity, C2W, fxfycxcy, W, H, sh_degree, near_plane, far_plane).permute(0, 1, 4, 2, 3)
        depth = renderings[:, :, 3:4]
        return edict(render=renderings[:, :, :3], depth=depth)

def prepare_input_target(data, config):
    input, target, virtual = {}, {}, {}
    if config.training.get("sample_ar", False) or config.training.get("sample_mixed_length", False):
        num_input_views = data['num_input_views'][0].item()
        num_virtual_views = num_input_views
        num_target_views = num_input_views
    else:
        num_input_views = config.training.num_input_views
        num_target_views = config.training.num_target_views
        num_virtual_views = config.training.num_virtual_views
    
    target_idx = None
    for key, value in data.items():
        if key.startswith('virtual'):
            continue
        elif key in ['apos', 'scene_scale', 'num_input_views', 'scene_name']:
            input[key] = value
            continue
        # The first num_input_views views are always used as input
        input[key] = value[:, :num_input_views]
        if target_idx is None:
            bsz, num_views = value.shape[:2]
            if config.training.target_has_input:
                target_idx = np.array([random.sample(range(num_views), num_target_views) for _ in range(bsz)])
            else: # For inference, the target views are the remaining views
                target_idx = np.array([np.arange(num_input_views, data['image'][i].size(0)).tolist() for i in range(bsz)])
            target_idx = torch.from_numpy(target_idx).long().to(value.device)
        value_index = target_idx.reshape(target_idx.size(0), target_idx.size(1), *[1] * (value.dim() - 2)) if value.dim() > 2 else target_idx
        target[key] = torch.gather(value, dim=1, index=value_index.expand(-1, -1, *value.size()[2:]))
    virtual = {k[len("virtual_"):]: data[k] for k in data.keys() if k.startswith("virtual_")}

    return edict(input), edict(target), edict(virtual)

class tttLRM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        if self.config.training.depth_loss_weight > 0.0:
            if self.config.model.get('use_moge', False):
                from moge.model.v2 import MoGeModel
                self.depth_anything = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl")
            else:
                from depth_anything_v2.dpt import DepthAnythingV2
                '''
                self.depth_anything = DepthAnything.from_pretrained('LiheYoung/depth_anything_{:}14'.format('vits')).eval()
                '''
                model_configs = {
                    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
                    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
                    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
                }
                encoder = 'vits' # or 'vitb', 'vits'
                self.depth_anything = DepthAnythingV2(**model_configs[encoder])
                self.depth_anything.load_state_dict(torch.load(f'depth_anything_v2/depth_anything_{encoder}.pth'))

            for param in self.depth_anything.parameters():
                param.requires_grad = False
        
        if self.config.training.perceptual_loss_weight > 0.0:
            self.perceptual_loss_module = PerceptualLoss()
            self.perceptual_loss_module.eval()
            # freeze the perceptual loss module
            for param in self.perceptual_loss_module.parameters():
                param.requires_grad = False

        self.dim = config.model.transformer.d
        self.num_input_views = config.training.num_input_views 
        self.ttt_scan = config.model.ttt_scan
        self.num_layers = config.model.transformer.n_layer
        self.dim = config.model.transformer.d
        self.patch_size = config.model.patch_size

        self.blocks = nn.ModuleList()
        for _ in range(self.num_layers):
            self.blocks.append(Block(dim=self.dim, bias=False, block_config=config.model.block_config))
        self.blocks.apply(_init_weights)

        self.tokenizer = nn.Sequential(
            Rearrange('b v c (hh ph) (ww pw) -> (b v) (hh ww) (ph pw c)', ph=self.patch_size, pw=self.patch_size),
            nn.Linear(config.model.in_channels * self.patch_size**2, self.dim, bias=False)
        )
        self.tokenizer.apply(_init_weights)
        self.input_layernorm = nn.LayerNorm(self.dim, bias=False)
        self.decoder = nn.Sequential(
            nn.LayerNorm(self.dim, bias=False),
            nn.Linear(self.dim, (3 + (config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1) * self.patch_size ** 2, bias=False)
        )
        self.decoder.apply(_init_weights)
        self.renderer = Renderer(config)

    def train(self, mode=True):
        # override the train method to keep the fronzon modules in eval mode
        super().train(mode)
        if self.config.training.perceptual_loss_weight > 0.0:
            self.perceptual_loss_module.eval()
        if self.config.training.depth_loss_weight > 0.0:
            self.depth_anything.eval()

    def get_overview(self):
        count_train_params = lambda model: sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )

        overview = edict(
            tokenizer=count_train_params(self.tokenizer),
            blocks=count_train_params(self.blocks)
            + count_train_params(self.input_layernorm),
            image_token_decoder=count_train_params(self.decoder),
        )
        return overview

    def compute_loss(self, rendering, target, xyz, c2w, opacity, disp_rel=None):
        B, V, _, H, W = rendering.size()
        rendering = rendering.reshape(B * V, -1, H, W)
        target = target.reshape(B * V, -1, H, W)

        l2_loss = F.mse_loss(rendering, target)
        psnr = -10.0 * torch.log10(l2_loss)
        psnr_values = compute_psnr(target, rendering)
        psnr_real = psnr_values.reshape(B, V).mean(dim=0).mean()

        perceptual_loss = torch.tensor(0.0).to(l2_loss.device)
        if self.config.training.get('perceptual_loss_weight', 0.0) > 0.0:
            perceptual_loss = self.perceptual_loss_module(rendering, target)

        opacity_loss = torch.tensor(0.0).to(l2_loss.device)
        if self.config.training.get('opacity_loss_weight', 0.0) > 0.0:
            opacity_loss = opacity.sigmoid().mean()

        depth_loss = torch.tensor(0.0).to(l2_loss.device)
        if self.config.training.get('depth_loss_weight', 0.0) > 0.0:
            xyz = xyz.flatten(3, 4)
            w2c = c2w.inverse()

            xyz_cam = torch.matmul(w2c[:, :, :3, :3], xyz) + w2c[:, :, :3, 3:4]
            depth = xyz_cam[:, :, 2:3, :]
            disp_rel = disp_rel.flatten(3,4)
            disp = 1.0 / depth.clamp(min=1e-2)
            disp_median = torch.median(disp, dim=-1, keepdim=True)[0]
            disp_var = (disp - disp_median).abs().mean(dim=-1, keepdim=True)
            disp_rel_median = torch.median(disp_rel, dim=-1, keepdim=True)[0]
            disp_rel_var = (disp_rel - disp_rel_median).abs().mean(dim=-1, keepdim=True)
            disp = (disp - disp_median) / (disp_var + 1e-6)
            disp_rel = (disp_rel - disp_rel_median) / (disp_rel_var + 1e-6)
            depth_loss = F.smooth_l1_loss(disp, disp_rel)

        loss = (
            self.config.training.l2_loss_weight * l2_loss
            + self.config.training.perceptual_loss_weight * perceptual_loss
            + self.config.training.opacity_loss_weight * opacity_loss
            + self.config.training.depth_loss_weight * depth_loss
        )

        loss_dict = {
            'loss': loss,
            'l2_loss': l2_loss,
            'psnr': psnr,
            'psnr_real': psnr_real,
            'perceptual_loss': perceptual_loss,
            'opacity_loss': opacity_loss,
            'depth_loss': depth_loss,
        }
        return edict(loss_dict)

    def reconstruct(self, input, virtual):
        num_input_views = input.image.size(1)
        num_virtual_views = virtual.c2w.size(1) 
        sp_world_size = sp_support.get_sp_world_size()
        num_input_views = num_input_views // sp_world_size
        num_virtual_views = num_virtual_views // sp_world_size

        if self.config.training.depth_loss_weight > 0.0:
            input_image_local = sp_support.sp_input_broadcast_scatter(input.image)
            b, v, _, h, w = input_image_local.size()
            h_ = (h // 14) * 14
            w_ = (w // 14) * 14
            imgs_ = nn.functional.interpolate(input_image_local.reshape(b*v,_,h,w), (h_,w_), mode='bilinear') # bv x 3 x h x w
            with torch.no_grad():
                if self.config.model.get('use_moge', False):
                    disp_rel = self.depth_anything.infer(imgs_)['depth'].unsqueeze(1)
                    disp_rel = 1 / disp_rel
                else:
                    disp_rel = self.depth_anything(imgs_).unsqueeze(1) # bv x 1 x h x w
            disp_rel = nn.functional.interpolate(disp_rel, (h, w), mode='nearest').reshape(b,v,1,h,w).to(input.image.dtype) # bv x 1 x h x w
     
        B, V, C, H, W = input['image'].shape
        shared_views = None
        shared_in_order = False
        if 'input_indices' in virtual:
            view_indices = virtual['input_indices'].long().reshape(B, -1)
            idx = view_indices[:, :, None, None, None].expand(-1, -1, C, H, W)
            if sp_world_size == 1 and self.ttt_scan == "full" and not torch.is_grad_enabled():
                poses = input['c2w'].gather(1, view_indices[:, :, None, None].expand(-1, -1, 4, 4))
                intrinsics = input['fxfycxcy'].gather(1, view_indices[:, :, None].expand(-1, -1, 4))
                equivalent = (poses == virtual['c2w']).all() & (intrinsics == virtual['fxfycxcy']).all()
                identity_status = equivalent.to(torch.int32)
                if V == num_virtual_views:
                    in_order = (view_indices == torch.arange(V, device=poses.device)).all()
                    identity_status = identity_status + (equivalent & in_order).to(torch.int32)
                identity_status = identity_status.item()
                if identity_status:
                    shared_views = view_indices
                    shared_in_order = identity_status == 2
            if shared_in_order:
                virtual['image'] = input['image']
            else:
                virtual['image'] = torch.gather(input['image'], dim=1, index=idx)

        elif sp_world_size == 1 and self.ttt_scan == "full" and not torch.is_grad_enabled():
            if V == num_virtual_views and virtual["image"].shape == input["image"].shape:
                matching_cameras = ((input["c2w"] == virtual["c2w"]).all()
                                    & (input["fxfycxcy"] == virtual["fxfycxcy"]).all())
                if matching_cameras.item() and (
                    input["image"].is_set_to(virtual["image"]) or torch.equal(input["image"], virtual["image"])
                ):
                    shared_views = torch.arange(V, device=input["c2w"].device).expand(B, -1)
                    shared_in_order = True

        input['ray_o'], input['ray_d'] = compute_rays(input['fxfycxcy'], input['c2w'], H, W)
        if shared_in_order:
            virtual['ray_o'], virtual['ray_d'] = input['ray_o'], input['ray_d']
        else:
            virtual['ray_o'], virtual['ray_d'] = compute_rays(virtual['fxfycxcy'], virtual['c2w'], H, W)

        input_c2w_local = sp_support.sp_input_broadcast_scatter(input['c2w'])
        posed_input = torch.cat([input['ray_o'], input['ray_d'], torch.cross(input['ray_o'], input['ray_d'], dim=2), input['image'] * 2.0 - 1.0], dim=2)
        posed_input = sp_support.sp_input_broadcast_scatter(posed_input, scatter_dim=1)
        if sp_world_size > 1:
            for key in virtual:
                virtual[key] = sp_support.sp_input_broadcast_scatter(virtual[key].contiguous(), scatter_dim=1)
        B, V, C, H, W = posed_input.size()
        if shared_views is None:
            posed_query = torch.cat([virtual['ray_o'], virtual['ray_d'], torch.cross(virtual['ray_o'], virtual['ray_d'], dim=2), virtual['image'] * 2.0 - 1.0], dim=2)
            model_input = torch.cat((posed_input, posed_query), dim=1)
        else:
            # Per-image attention and the full-scan update give identical
            # outputs for an observed view and its matching virtual view.
            model_input = posed_input

        # Start Model Forward
        image_tokens = self.tokenizer(model_input)  # [b*v, n_patches, d]
        _, N_patches, D = image_tokens.shape
        image_tokens = image_tokens.reshape(B, -1, D)
        image_tokens = self.input_layernorm(image_tokens)
          
        num_img_tokens = H * W // (self.patch_size**2)
        num_input_tokens = num_input_views * num_img_tokens
        num_target_tokens = num_virtual_views * num_img_tokens if shared_views is None else 0
        if self.ttt_scan == "ar":
            ttt_config = ar_ttt_op(
                update_minibatch=num_img_tokens * self.config.model.get("miniupdate_views", 4) // sp_world_size,
                length=num_input_tokens + num_target_tokens,
                update_length=num_input_tokens,
            )
        elif self.ttt_scan == "full":
            ttt_config = full_ttt_op(
                update_minibatch=num_input_tokens,
                apply_only_minibatch=0,
                length=num_input_tokens + num_target_tokens,
                update_length=num_input_tokens,
            )
        info = {
            "num_img_tokens": num_img_tokens,
            "patch_grid": (H // self.patch_size, W // self.patch_size),
            "num_input_tokens": num_input_tokens,
            "num_target_tokens": num_target_tokens,
            "ttt_config": ttt_config
        }

        if (
            shared_views is not None and self.blocks and info["patch_grid"][1] % 4 == 0
            and _supports_fast_block(self.blocks[0], image_tokens)
        ):
            update = None
            for block in self.blocks:
                image_tokens, update = _fast_full_block(block, image_tokens, info, update)
            image_tokens = image_tokens + update
        else:
            for block in self.blocks:
                image_tokens, _ = block(image_tokens, shape_info=info)
        
        if shared_views is None:
            query_tokens = image_tokens[:, num_input_tokens:]
        elif shared_in_order:
            query_tokens = image_tokens
        else:
            tokens_by_view = image_tokens.reshape(B, num_input_views, N_patches, D)
            query_indices = shared_views[:, :, None, None].expand(-1, -1, N_patches, D)
            query_tokens = tokens_by_view.gather(1, query_indices).reshape(B, -1, D)
        gaussians = self.decoder(query_tokens)
        gaussians = gaussians.reshape(B, -1, (3 + (self.config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1))
        num_local_gaussians = gaussians.size(1)
        prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
        if shared_views is not None and prune_ratio > 0 and gaussians.is_cuda:
            indices = _select_gaussians(
                gaussians[..., -1:] - 2.0, prune_ratio,
                self.config.model.gaussians.get("random_ratio", 0.0),
                min_logit=-5.7,
            )
            return _pack_aligned_gaussians(
                gaussians, indices, virtual, H, W, self.patch_size, self.config.model,
            )
     
        xyz, features, scaling, rotation, opacity = gaussians.split([3, (self.config.model.gaussians.sh_degree + 1) ** 2 * 3, 3, 4, 1], dim=2)
        features = features.reshape(features.size(0), features.size(1), (self.config.model.gaussians.sh_degree + 1) ** 2, 3).contiguous()
        scaling = (scaling - 2.3).clamp(max=self.config.model.gaussians.get('max_scaling', -1.2))
        opacity = opacity - 2.0

        # Align position to each ray
        xyz = rearrange(xyz, "b (v h w ph pw) c -> b v c (h ph) (w pw)", v=num_virtual_views, h=H // self.patch_size, w=W // self.patch_size, ph=self.patch_size, pw=self.patch_size)
        xyz = xyz.mean(dim=2, keepdim=True).sigmoid() * self.config.model.get('max_dist', 500)
        xyz = virtual['ray_o'] + xyz * virtual['ray_d']
        xyz_local = xyz.clone()
        xyz = rearrange(xyz, "b v c (h ph) (w pw) -> b (v h w ph pw) c", ph=self.patch_size, pw=self.patch_size)

        # Save local xyz and opacity for loss computation
        opacity_local = opacity.clone()  

        # Gather Gaussians for the same sequence for rendering
        xyz = sp_support.sp_all_gather(xyz, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        features = sp_support.sp_all_gather(features, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        scaling = sp_support.sp_all_gather(scaling, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        rotation = sp_support.sp_all_gather(rotation, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        opacity = sp_support.sp_all_gather(opacity, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
     
        # Gaussian Pruning
        threshold = None
        keep_idx = None
        gaussian_usage = (opacity.sigmoid() > self.config.get('usage_threshold', 0.001)).float().mean(dim=1).squeeze(-1) # (B,)
        prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
        if prune_ratio > 0.0:
            random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
            if num_input_views >= 64: # assuming batch size is 1
                prune_ratio = self.config.model.gaussians.get("prune_ratio_64", 0.30)
                random_ratio = self.config.model.gaussians.get("random_ratio_64", 0.05)

            random_ratio = (1 - prune_ratio) * random_ratio
            keepnum = int(prune_ratio * xyz.size(1))
            sort_idx = opacity.argsort(dim=1, descending=True)
            keep_idx = sort_idx[:, :keepnum]
            rest_idx = sort_idx[:, keepnum:]
            if random_ratio > 0.0:
                randnum = int(random_ratio * xyz.size(1))
                rand_idx = torch.randperm(rest_idx.size(1))[:randnum]
                keep_idx = torch.cat((keep_idx, rest_idx[:, rand_idx]), dim=1)
            xyz = xyz.gather(1, keep_idx.expand(-1, -1, xyz.size(2)))
            features = features.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, features.size(2), features.size(3)))
            scaling = scaling.gather(1, keep_idx.expand(-1, -1, scaling.size(2)))
            rotation = rotation.gather(1, keep_idx.expand(-1, -1, rotation.size(2)))
            opacity = opacity.gather(1, keep_idx.expand(-1, -1, opacity.size(2)))

        return dict(xyz=xyz.float(), feature=features.float(), scale=scaling.float(), rotation=rotation.float(), opacity=opacity.float())
    def save_gaussian_ply(self, gaussian_dict, save_path, opacity_threshold=None):
        """
        Adapted from the original 3D GS implementation
        https://github.com/graphdeco-inria/gaussian-splatting/blob/main/scene/gaussian_model.py
        """
        from plyfile import PlyData, PlyElement
        xyz = gaussian_dict["xyz"].detach().cpu().float() # (N, 3)
        normal = torch.zeros_like(xyz) # (N, 3)
        N = xyz.shape[0]
        feature = gaussian_dict["feature"].detach().cpu().float() # (N, (sh_degree+1)**2, 3)
        f_dc = feature[:, 0].contiguous() # (N, 3)
        f_rest_full = torch.zeros(N, 3*(3+1)**2-3).float()
        if feature.shape[1] > 1:
            f_rest = feature[:, 1:].transpose(1, 2).reshape(N, -1) # (N, 3*(sh_degree+1)**2-3)
            f_rest_full[:, :f_rest.shape[1]] = f_rest
        f_rest_full = f_rest_full.contiguous()
        scale = gaussian_dict["scale"].detach().cpu().float() # (N, 3)
        opacity = gaussian_dict["opacity"].detach().cpu().float() # (N, 1)
        rotation = gaussian_dict["rotation"].detach().cpu().float() # (N, 4)
        attributes = np.concatenate([xyz.numpy(), 
                                     normal.numpy().astype(np.uint8),
                                     f_dc.numpy(),
                                     f_rest_full.numpy(),
                                     opacity.numpy(),
                                     scale.numpy(),
                                     rotation.numpy()
                                    ], axis=1)
        if opacity_threshold is not None:                             
            attributes = attributes[opacity.squeeze(-1).sigmoid().numpy() > opacity_threshold]
        attribute_list = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        attribute_list += ['f_dc_{}'.format(i) for i in range(f_dc.shape[1])]
        attribute_list += ['f_rest_{}'.format(i) for i in range(f_rest_full.shape[1])]
        attribute_list += ['opacity']
        attribute_list += ['scale_{}'.format(i) for i in range(scale.shape[1])]
        attribute_list += ['rot_{}'.format(i) for i in range(rotation.shape[1])]
        dtype_full = [(attribute, 'f4') for attribute in attribute_list]
        dtype_full[3:6] = [(attribute, 'u1') for attribute in attribute_list[3:6]]
        elements = np.empty(attributes.shape[0], dtype=dtype_full)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(save_path)
    
    def save_input_video(self, input_intr, input_c2ws, gaussian_dict, H, W, save_path, insert_frame_num = 8):
        """
        Interpolate input frames and save rendered video
        input_intr: (V, 4), (fx, fy, cx, cy)
        input_c2ws: (V, 4, 4)
        """
        import cv2
        import subprocess
        V = input_intr.shape[0]
        device = input_intr.device
        input_intr = input_intr.detach().cpu().float()
        input_c2ws = input_c2ws.detach().cpu().float()

        input_intr_mat = torch.zeros((V, 3, 3))
        input_intr_mat[:, 0, 0] = input_intr[:, 0]
        input_intr_mat[:, 1, 1] = input_intr[:, 1]
        input_intr_mat[:, 0, 2] = input_intr[:, 2]
        input_intr_mat[:, 1, 2] = input_intr[:, 3]
        input_c2ws = torch.cat([input_c2ws, input_c2ws[:1]], dim=0) # wrap around
        input_intr_mat = torch.cat([input_intr_mat, input_intr_mat[:1]], dim=0) # wrap around
        c2ws, intr_mat, _ = camera_utils.get_interpolated_poses_many(input_c2ws[:, :3, :4], input_intr_mat, steps_per_transition = insert_frame_num)
        V = c2ws.shape[0]
        c2ws_mat = torch.eye(4).unsqueeze(0).repeat(V, 1, 1)
        c2ws_mat[:, :3, :4] = c2ws
        intr_fxfycxcy = torch.zeros(V, 4)
        intr_fxfycxcy[:, 0] = intr_mat[:, 0, 0]
        intr_fxfycxcy[:, 1] = intr_mat[:, 1, 1]
        intr_fxfycxcy[:, 2] = intr_mat[:, 0, 2]
        intr_fxfycxcy[:, 3] = intr_mat[:, 1, 2]
        c2ws_mat = c2ws_mat.to(device)
        intr_fxfycxcy = intr_fxfycxcy.to(device)

        xyz = gaussian_dict["xyz"].detach().float().to(device) # (N, 3)
        feature = gaussian_dict["feature"].detach().float().to(device) # (N, (sh_degree+1)**2, 3)
        scale = gaussian_dict["scale"].detach().float().to(device) # (N, 3)
        rotation = gaussian_dict["rotation"].detach().float().to(device) # (N, 4)
        opacity = gaussian_dict["opacity"].detach().float().to(device) # (N, 1)

        renderings = []
        with torch.autocast(enabled=False, device_type="cuda"):
            for i in range(V):
                rendering = GaussianRenderer.render(xyz, feature, scale, rotation, opacity,
                                                    c2ws_mat[i], intr_fxfycxcy[i], W, H,
                                                    self.config.model.gaussians.sh_degree,
                                                    self.config.model.get("near_plane", 0.1),
                                                    self.config.model.get("far_plane", 10000000000.0))
                rendering = rendering.squeeze(0).clamp(0, 1).cpu().numpy() # (H, W, 3)
                rendering = (rendering * 255).astype(np.uint8)
                rendering = cv2.cvtColor(rendering, cv2.COLOR_RGB2BGR)
                renderings.append(rendering)
        tmp_save_path = save_path.replace(".mp4", "_tmp.mp4")
        video_writer = cv2.VideoWriter(tmp_save_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (W, H))
        for r in renderings:
            video_writer.write(r)
        video_writer.release()
        subprocess.run(f"ffmpeg -y -i {tmp_save_path} -vcodec libx264 -f mp4 {save_path} -loglevel quiet", shell=True) 
        os.remove(tmp_save_path)

    def save_evaluations(self, save_dir, output_dict, batch):
        import torchvision

        input_images = output_dict["input"]["image"] # (B, Vin, 3, H, W)
        target_images = output_dict["target"]["image"] # (B, V, 3, H, W)
        renderings = output_dict["render"]["render"] # (B, V, H, W, 3)
        gaussians = output_dict["gaussians"]
        gaussian_usage = output_dict["loss_metrics"]["gaussian_usage"] # (B,)
        B, V, _, H, W = target_images.shape

        for i in range(B):
            uid = output_dict['input']['index'][i, 0, -1].item()
            scene_name = batch["scene_name"][i]
            scene_dir = os.path.join(save_dir, "%06d_%s" % (uid, scene_name))
            os.makedirs(scene_dir, exist_ok=True)

            # evaluation metrics
            psnr = compute_psnr(renderings[i], target_images[i]) # (V,)
            ssim = compute_ssim(renderings[i], target_images[i]) # (V,)
            lpips = compute_lpips(renderings[i], target_images[i]) # (V,)
            with open(os.path.join(scene_dir, "metrics.csv"), "w") as f:
                f.write("index, psnr, ssim, lpips\n")
                for j in range(V):
                    f.write(f"{j}, {psnr[j].item()}, {ssim[j].item()}, {lpips[j].item()}\n")
                f.write(f"mean, {psnr.mean().item()}, {ssim.mean().item()}, {lpips.mean().item()}\n")
                f.write(f"gaussian_usage, {gaussian_usage[i].item()}\n")
                f.close()
            print(f'uid: {uid}, psnr: {psnr.mean().item()}, ssim: {ssim.mean().item()}, lpips: {lpips.mean().item()}')

            if self.config.get('metrics_only', True):
                continue

            # save images
            input_images_path = os.path.join(scene_dir, "input_images.png")
            input_image = input_images[i].permute(1, 2, 0, 3).flatten(2, 3) # (3, H, Vin*W)
            torchvision.utils.save_image(input_image, input_images_path)
            os.makedirs(os.path.join(scene_dir, "target"), exist_ok=True)
            os.makedirs(os.path.join(scene_dir, "rendering"), exist_ok=True)
            for j in range(V):
                target_path = os.path.join(scene_dir, "target", f"{j}.png")
                rendering_path = os.path.join(scene_dir, "rendering", f"{j}.png")
                torchvision.utils.save_image(target_images[i, j], target_path)
                torchvision.utils.save_image(renderings[i, j], rendering_path)

            # save gaussian ply
            gaussian = {k: v[i] for k, v in gaussians.items()}
            opacity_threshold = self.config.model.gaussians.get("usage_threshold", 0.001)
            self.save_gaussian_ply(gaussian, os.path.join(scene_dir, f"gaussians_{str(opacity_threshold).split('.')[-1]}.ply"), opacity_threshold)

            # save input traj video
            input_intr = output_dict['input']["fxfycxcy"][i]
            input_c2ws = output_dict['input']["c2w"][i]
            self.save_input_video(input_intr, input_c2ws, gaussian, H, W, os.path.join(scene_dir, "input_traj.mp4"), insert_frame_num=8)
