import copy
import os
import time
import math
import cv2

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision
import triton
import triton.language as tl
from easydict import EasyDict as edict
from einops.layers.torch import Rearrange
from einops import rearrange
from PIL import Image

from .loss import PerceptualLoss

from functools import partial

from utils.metrics import compute_psnr, compute_lpips, compute_ssim
from utils import camera_utils 
from .block import Block, _init_weights
from .lact_ttt import full_ttt_op, ar_ttt_op
from utils import sp_support

import matplotlib.pyplot as plt
from gsplat import rasterization
from .gaussian_renderer import GaussianRenderer


# -----------------------------------------------------------------------------
# Fused Triton Kernels & L2-Tiled Inference Engine
# -----------------------------------------------------------------------------

@triton.jit
def _fused_rays_patchify_bf16_kernel(
    IMG_ptr, C2W_ptr, FX_ptr, OUT_ptr,
    H, W, HH, WW,
    PH: tl.constexpr, PW: tl.constexpr,
):
    pid = tl.program_id(0)
    np_per_view = HH * WW
    bv = pid // np_per_view
    rem = pid - bv * np_per_view
    hh = rem // WW
    ww = rem - hh * WW

    fx = tl.load(FX_ptr + bv * 4 + 0).to(tl.float32)
    fy = tl.load(FX_ptr + bv * 4 + 1).to(tl.float32)
    cx = tl.load(FX_ptr + bv * 4 + 2).to(tl.float32)
    cy = tl.load(FX_ptr + bv * 4 + 3).to(tl.float32)

    cbase = C2W_ptr + bv * 16
    r00 = tl.load(cbase + 0).to(tl.float32)
    r01 = tl.load(cbase + 1).to(tl.float32)
    r02 = tl.load(cbase + 2).to(tl.float32)
    ox  = tl.load(cbase + 3).to(tl.float32)
    r10 = tl.load(cbase + 4).to(tl.float32)
    r11 = tl.load(cbase + 5).to(tl.float32)
    r12 = tl.load(cbase + 6).to(tl.float32)
    oy  = tl.load(cbase + 7).to(tl.float32)
    r20 = tl.load(cbase + 8).to(tl.float32)
    r21 = tl.load(cbase + 9).to(tl.float32)
    r22 = tl.load(cbase + 10).to(tl.float32)
    oz  = tl.load(cbase + 11).to(tl.float32)

    pix = tl.arange(0, PH * PW)
    py = pix // PW
    px = pix - py * PW
    y = hh * PH + py
    x = ww * PW + px

    rx = (x.to(tl.float32) + 0.5 - cx) / fx
    ry = (y.to(tl.float32) + 0.5 - cy) / fy

    dx = r00 * rx + r01 * ry + r02
    dy = r10 * rx + r11 * ry + r12
    dz = r20 * rx + r21 * ry + r22
    inv_n = tl.rsqrt(dx * dx + dy * dy + dz * dz)
    dx = dx * inv_n
    dy = dy * inv_n
    dz = dz * inv_n

    mx = oy * dz - oz * dy
    my = oz * dx - ox * dz
    mz = ox * dy - oy * dx

    hw = H * W
    ibase = IMG_ptr + bv * 3 * hw + y * W + x
    im0 = tl.load(ibase + 0 * hw).to(tl.float32) * 2.0 - 1.0
    im1 = tl.load(ibase + 1 * hw).to(tl.float32) * 2.0 - 1.0
    im2 = tl.load(ibase + 2 * hw).to(tl.float32) * 2.0 - 1.0

    obase = OUT_ptr + pid * (PH * PW * 12) + pix * 12
    tl.store(obase + 0, tl.full([PH * PW], ox, dtype=tl.float32).to(tl.bfloat16))
    tl.store(obase + 1, tl.full([PH * PW], oy, dtype=tl.float32).to(tl.bfloat16))
    tl.store(obase + 2, tl.full([PH * PW], oz, dtype=tl.float32).to(tl.bfloat16))
    tl.store(obase + 3, dx.to(tl.bfloat16))
    tl.store(obase + 4, dy.to(tl.bfloat16))
    tl.store(obase + 5, dz.to(tl.bfloat16))
    tl.store(obase + 6, mx.to(tl.bfloat16))
    tl.store(obase + 7, my.to(tl.bfloat16))
    tl.store(obase + 8, mz.to(tl.bfloat16))
    tl.store(obase + 9, im0.to(tl.bfloat16))
    tl.store(obase + 10, im1.to(tl.bfloat16))
    tl.store(obase + 11, im2.to(tl.bfloat16))


@triton.jit
def _dual_ln_init_kernel(
    TOK_ptr, W0_ptr, W1_ptr, X_FP32_ptr, XN_BF16_ptr,
    stride_m, N, eps0, eps1,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    off = row * stride_m + cols
    t = tl.load(TOK_ptr + off, mask=mask, other=0.0).to(tl.float32)
    m0 = tl.sum(t, axis=0) / N
    d0 = tl.where(mask, t - m0, 0.0)
    rstd0 = tl.rsqrt(tl.sum(d0 * d0, axis=0) / N + eps0)
    w0 = tl.load(W0_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.where(mask, d0 * rstd0 * w0, 0.0)
    tl.store(X_FP32_ptr + off, x, mask=mask)

    m1 = tl.sum(x, axis=0) / N
    d1 = tl.where(mask, x - m1, 0.0)
    rstd1 = tl.rsqrt(tl.sum(d1 * d1, axis=0) / N + eps1)
    w1 = tl.load(W1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(XN_BF16_ptr + off, (d1 * rstd1 * w1).to(tl.bfloat16), mask=mask)


@triton.jit
def _ln_to_bf16_kernel(
    X_ptr, W_ptr, Y_ptr,
    stride_xm, stride_ym,
    N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / N + eps)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y_ptr + row * stride_ym + cols, (diff * rstd * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _res_add_ln_bf16_kernel(
    X_ptr, D_ptr, W_ptr, Y_ptr,
    stride_xm, stride_dm, stride_ym,
    N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(D_ptr + row * stride_dm + cols, mask=mask, other=0.0).to(tl.float32)
    x = x + d
    tl.store(X_ptr + row * stride_xm + cols, x, mask=mask)
    mean = tl.sum(tl.where(mask, x, 0.0), axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / N + eps)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y_ptr + row * stride_ym + cols, (diff * rstd * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _res_add_ln_bf16_and_lr_kernel(
    X_ptr, D_ptr, W_ptr, LRW_ptr, LRB_ptr,
    Y_ptr, LR0_ptr, LR1_ptr, LR2_ptr,
    stride_xm, stride_dm, stride_ym,
    N, eps, base_lr_inv,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(D_ptr + row * stride_dm + cols, mask=mask, other=0.0).to(tl.float32)
    x = x + d
    tl.store(X_ptr + row * stride_xm + cols, x, mask=mask)

    mean = tl.sum(tl.where(mask, x, 0.0), axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / N + eps)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = tl.where(mask, diff * rstd * w, 0.0)
    tl.store(Y_ptr + row * stride_ym + cols, normed.to(tl.bfloat16), mask=mask)

    lrw0 = tl.load(LRW_ptr + 0 * N + cols, mask=mask, other=0.0).to(tl.float32)
    lrw1 = tl.load(LRW_ptr + 1 * N + cols, mask=mask, other=0.0).to(tl.float32)
    lrw2 = tl.load(LRW_ptr + 2 * N + cols, mask=mask, other=0.0).to(tl.float32)
    b0 = tl.load(LRB_ptr + 0).to(tl.float32) + base_lr_inv
    b1 = tl.load(LRB_ptr + 1).to(tl.float32) + base_lr_inv
    b2 = tl.load(LRB_ptr + 2).to(tl.float32) + base_lr_inv

    s0 = tl.sum(normed * lrw0, axis=0) + b0
    s1 = tl.sum(normed * lrw1, axis=0) + b1
    s2 = tl.sum(normed * lrw2, axis=0) + b2

    tl.store(LR0_ptr + row, tl.where(s0 > 20.0, s0, tl.log(1.0 + tl.exp(s0))))
    tl.store(LR1_ptr + row, tl.where(s1 > 20.0, s1, tl.log(1.0 + tl.exp(s1))))
    tl.store(LR2_ptr + row, tl.where(s2 > 20.0, s2, tl.log(1.0 + tl.exp(s2))))


@triton.jit
def _qk_rmsnorm_inplace_kernel(
    QKV_ptr, QW_ptr, KW_ptr,
    stride_m,
    NH: tl.constexpr, DH: tl.constexpr, BLOCK_H: tl.constexpr,
    eps,
):
    m = tl.program_id(0)
    h = tl.arange(0, BLOCK_H)[:, None]
    d = tl.arange(0, DH)[None, :]
    mask = h < NH

    qw = tl.load(QW_ptr + d).to(tl.float32)
    kw = tl.load(KW_ptr + d).to(tl.float32)

    q_off = m * stride_m + h * DH + d
    k_off = m * stride_m + NH * DH + h * DH + d

    q = tl.load(QKV_ptr + q_off, mask=mask, other=0.0).to(tl.float32)
    rstd_q = tl.rsqrt(tl.sum(q * q, axis=1, keep_dims=True) / DH + eps)
    tl.store(QKV_ptr + q_off, (q * rstd_q * qw).to(tl.bfloat16), mask=mask)

    k = tl.load(QKV_ptr + k_off, mask=mask, other=0.0).to(tl.float32)
    rstd_k = tl.rsqrt(tl.sum(k * k, axis=1, keep_dims=True) / DH + eps)
    tl.store(QKV_ptr + k_off, (k * rstd_k * kw).to(tl.bfloat16), mask=mask)


@triton.jit
def _ttt_qkv_prep_v2_kernel(
    QKV_ptr, LR0_ptr, LR1_ptr, LR2_ptr,
    Q_ptr, K_ptr, V_ptr, KLR0_ptr, VLR1_ptr, KLR2_ptr,
    stride_qkv, stride_out,
    D, eps,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D

    q_raw = tl.load(QKV_ptr + m * stride_qkv + cols, mask=mask, other=0.0).to(tl.float32)
    k_raw = tl.load(QKV_ptr + m * stride_qkv + D + cols, mask=mask, other=0.0).to(tl.float32)
    v_raw = tl.load(QKV_ptr + m * stride_qkv + 2 * D + cols, mask=mask, other=0.0).to(tl.float32)

    q_silu = (q_raw * tl.sigmoid(q_raw)).to(tl.bfloat16).to(tl.float32)
    k_silu = (k_raw * tl.sigmoid(k_raw)).to(tl.bfloat16).to(tl.float32)
    v_silu_bf16 = (v_raw * tl.sigmoid(v_raw)).to(tl.bfloat16)

    q_norm = tl.sqrt(tl.sum(tl.where(mask, q_silu * q_silu, 0.0), axis=0)) + eps
    k_norm = tl.sqrt(tl.sum(tl.where(mask, k_silu * k_silu, 0.0), axis=0)) + eps

    q_n = (q_silu / q_norm).to(tl.bfloat16)
    k_n_f = k_silu / k_norm
    k_n_bf16 = k_n_f.to(tl.bfloat16)

    lr0 = tl.load(LR0_ptr + m).to(tl.float32)
    lr1 = tl.load(LR1_ptr + m).to(tl.float32)
    lr2 = tl.load(LR2_ptr + m).to(tl.float32)

    off = m * stride_out + cols
    tl.store(Q_ptr + off, q_n, mask=mask)
    tl.store(K_ptr + off, k_n_bf16, mask=mask)
    tl.store(V_ptr + off, v_silu_bf16, mask=mask)
    tl.store(KLR0_ptr + off, (k_n_f * lr0).to(tl.bfloat16), mask=mask)
    tl.store(VLR1_ptr + off, (v_silu_bf16.to(tl.float32) * lr1).to(tl.bfloat16), mask=mask)
    tl.store(KLR2_ptr + off, (k_n_f * lr2).to(tl.bfloat16), mask=mask)


@triton.jit
def _swiglu_bwd_v2_inplace_kernel(
    GU_ptr, DH_ptr,
    stride_gu_m, stride_dh_m,
    H,
    BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    pid_n = tl.program_id(1)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < H

    g = tl.load(GU_ptr + m * stride_gu_m + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + m * stride_gu_m + H + cols, mask=mask, other=0.0).to(tl.float32)
    dh = tl.load(DH_ptr + m * stride_dh_m + cols, mask=mask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(g)
    silu_g = (g * sig).to(tl.bfloat16).to(tl.float32)
    hid = (silu_g * u).to(tl.bfloat16)

    dup = (dh * silu_g).to(tl.bfloat16)
    dgate_pre = (dh * u).to(tl.bfloat16).to(tl.float32)
    dgate = (dgate_pre * sig * (1.0 + g * (1.0 - sig))).to(tl.bfloat16)

    tl.store(DH_ptr + m * stride_dh_m + cols, hid, mask=mask)
    tl.store(GU_ptr + m * stride_gu_m + cols, dgate, mask=mask)
    tl.store(GU_ptr + m * stride_gu_m + H + cols, dup, mask=mask)


@triton.jit
def _swiglu_fwd_kernel(
    GU_ptr, H_ptr,
    stride_gu_m, stride_h_m,
    H,
    BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    pid_n = tl.program_id(1)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < H

    g = tl.load(GU_ptr + m * stride_gu_m + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + m * stride_gu_m + H + cols, mask=mask, other=0.0).to(tl.float32)
    silu_g = (g * tl.sigmoid(g)).to(tl.bfloat16).to(tl.float32)
    tl.store(H_ptr + m * stride_h_m + cols, (silu_g * u).to(tl.bfloat16), mask=mask)


@triton.jit
def _rmsnorm_bf16_inplace_kernel(
    X_ptr, W_ptr,
    stride_xm,
    N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(X_ptr + row * stride_xm + cols, (x * rstd * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _gelu_bf16_inplace_kernel(
    X_ptr, total_elems,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_elems
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
    tl.store(X_ptr + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _fused_decode_gather_fp32_kernel(
    G_ptr, IDX_ptr, C2W_ptr, FX_ptr,
    XYZ_ptr, FEAT_ptr, SCALE_ptr, ROT_ptr, OPAC_ptr,
    K, HH, WW,
    max_scaling, max_dist,
    FEAT_DIM: tl.constexpr, TOTAL_C: tl.constexpr,
    PH: tl.constexpr, PW: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    k = tl.program_id(0)
    if k >= K:
        return
    idx = tl.load(IDX_ptr + k)
    gbase = G_ptr + idx * TOTAL_C

    fcols = tl.arange(0, BLOCK_F)
    fmask = fcols < FEAT_DIM
    fvals = tl.load(gbase + 3 + fcols, mask=fmask, other=0.0).to(tl.float32)
    tl.store(FEAT_ptr + k * FEAT_DIM + fcols, fvals, mask=fmask)

    g0 = tl.load(gbase + 0).to(tl.float32)
    g1 = tl.load(gbase + 1).to(tl.float32)
    g2 = tl.load(gbase + 2).to(tl.float32)
    mean_g = ((g0 + g1 + g2) * (1.0 / 3.0)).to(tl.bfloat16).to(tl.float32)
    dist = (tl.sigmoid(mean_g).to(tl.bfloat16).to(tl.float32) * max_dist).to(tl.bfloat16).to(tl.float32)

    t1 = idx // PW
    px = idx - t1 * PW
    t2 = t1 // PH
    py = t1 - t2 * PH
    t3 = t2 // WW
    ww = t2 - t3 * WW
    v = t3 // HH
    hh = t3 - v * HH

    y = (hh * PH + py).to(tl.float32)
    x = (ww * PW + px).to(tl.float32)

    fx = tl.load(FX_ptr + v * 4 + 0).to(tl.float32)
    fy = tl.load(FX_ptr + v * 4 + 1).to(tl.float32)
    cx = tl.load(FX_ptr + v * 4 + 2).to(tl.float32)
    cy = tl.load(FX_ptr + v * 4 + 3).to(tl.float32)
    rx = (x + 0.5 - cx) / fx
    ry = (y + 0.5 - cy) / fy

    cbase = C2W_ptr + v * 16
    dx = tl.load(cbase + 0).to(tl.float32) * rx + tl.load(cbase + 1).to(tl.float32) * ry + tl.load(cbase + 2).to(tl.float32)
    dy = tl.load(cbase + 4).to(tl.float32) * rx + tl.load(cbase + 5).to(tl.float32) * ry + tl.load(cbase + 6).to(tl.float32)
    dz = tl.load(cbase + 8).to(tl.float32) * rx + tl.load(cbase + 9).to(tl.float32) * ry + tl.load(cbase + 10).to(tl.float32)
    inv_n = tl.rsqrt(dx * dx + dy * dy + dz * dz)
    ox = tl.load(cbase + 3).to(tl.float32)
    oy = tl.load(cbase + 7).to(tl.float32)
    oz = tl.load(cbase + 11).to(tl.float32)

    tl.store(XYZ_ptr + k * 3 + 0, ox + dist * (dx * inv_n))
    tl.store(XYZ_ptr + k * 3 + 1, oy + dist * (dy * inv_n))
    tl.store(XYZ_ptr + k * 3 + 2, oz + dist * (dz * inv_n))

    sbase = 3 + FEAT_DIM
    for i in tl.static_range(3):
        sv = (tl.load(gbase + sbase + i).to(tl.float32) - 2.3).to(tl.bfloat16).to(tl.float32)
        sv = tl.minimum(sv, max_scaling)
        tl.store(SCALE_ptr + k * 3 + i, sv)
    for i in tl.static_range(4):
        rv = tl.load(gbase + sbase + 3 + i).to(tl.float32)
        tl.store(ROT_ptr + k * 4 + i, rv)
    ov = (tl.load(gbase + sbase + 7).to(tl.float32) - 2.0).to(tl.bfloat16).to(tl.float32)
    tl.store(OPAC_ptr + k, ov)


@torch.compile
def _ns5_and_weightnorm_compiled(
    G3: torch.Tensor,
    w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    w0_norm: torch.Tensor, w1_norm: torch.Tensor, w2_norm: torch.Tensor,
    steps: int = 5,
):
    a, b, c = (3.4445, -4.775, 2.0315)
    X = G3.bfloat16()
    X = X / (X.norm(dim=(1, 2), keepdim=True) + 1e-07)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    w0_now = w0 + X[0]
    w1_now = w1 + X[1].transpose(0, 1)
    w2_now = w2 + X[2]
    w0_now = (w0_now / (w0_now.norm(dim=0, keepdim=True) + 1e-5) * w0_norm).to(torch.bfloat16)
    w1_now = (w1_now / (w1_now.norm(dim=0, keepdim=True) + 1e-5) * w1_norm).to(torch.bfloat16)
    w2_now = (w2_now / (w2_now.norm(dim=0, keepdim=True) + 1e-5) * w2_norm).to(torch.bfloat16)
    w02_now = torch.cat([w0_now, w2_now], dim=-1)
    return w02_now, w1_now


class _FastWorkspace:
    def __init__(self, M: int, D: int, H: int, out_dim: int, sh_coeffs: int, max_keep: int, upd_chunk: int, app_chunk: int, device: torch.device):
        self.M = M
        self.D = D
        self.H = H
        self.max_keep = max_keep
        self.upd_chunk = upd_chunk
        self.app_chunk = app_chunk
        max_c = max(upd_chunk, app_chunk)

        self.x_fp32 = torch.empty((M, D), device=device, dtype=torch.float32)
        self.x_norm = torch.empty((M, D), device=device, dtype=torch.bfloat16)
        self.delta = torch.empty((M, D), device=device, dtype=torch.bfloat16)
        self.qkv = torch.empty((M, 3 * D), device=device, dtype=torch.bfloat16)

        self.lr0 = torch.empty((M,), device=device, dtype=torch.float32)
        self.lr1 = torch.empty((M,), device=device, dtype=torch.float32)
        self.lr2 = torch.empty((M,), device=device, dtype=torch.float32)

        self.qt = torch.empty((M, D), device=device, dtype=torch.bfloat16)
        self.kt = torch.empty((M, D), device=device, dtype=torch.bfloat16)
        self.vt = torch.empty((M, D), device=device, dtype=torch.bfloat16)
        self.klr0 = torch.empty((M, D), device=device, dtype=torch.bfloat16)
        self.vlr1 = torch.empty((M, D), device=device, dtype=torch.bfloat16)
        self.klr2 = torch.empty((M, D), device=device, dtype=torch.bfloat16)

        self.gu = torch.empty((max_c, 2 * H), device=device, dtype=torch.bfloat16)
        self.dh = torch.empty((max_c, H), device=device, dtype=torch.bfloat16)
        self.oc = torch.empty((app_chunk, D), device=device, dtype=torch.bfloat16)
        self.dc = torch.empty((app_chunk, D), device=device, dtype=torch.bfloat16)

        self.w0_grad = torch.empty((D, H), device=device, dtype=torch.float32)
        self.w1_grad = torch.empty((H, D), device=device, dtype=torch.float32)
        self.w2_grad = torch.empty((D, H), device=device, dtype=torch.float32)
        self.gaussians = torch.empty((M, out_dim), device=device, dtype=torch.bfloat16)

        self.out_xyz = torch.empty((1, max_keep, 3), device=device, dtype=torch.float32)
        self.out_feat = torch.empty((1, max_keep, sh_coeffs, 3), device=device, dtype=torch.float32)
        self.out_scale = torch.empty((1, max_keep, 3), device=device, dtype=torch.float32)
        self.out_rot = torch.empty((1, max_keep, 4), device=device, dtype=torch.float32)
        self.out_opac = torch.empty((1, max_keep, 1), device=device, dtype=torch.float32)


class _CompiledLayerCache:
    def __init__(self, blk: nn.Module):
        m_attn = blk.module_list[0]
        m_ttt = blk.module_list[1]
        m_mlp = blk.module_list[2]

        self.attn_ln_w = m_attn['ln'].weight
        self.attn_ln_eps = m_attn['ln'].eps
        attn = m_attn['f']
        self.attn_qkv_w = attn.to_qkv.weight.detach().to(torch.bfloat16).contiguous()
        self.attn_proj_w = attn.c_proj.weight.detach().to(torch.bfloat16).contiguous()
        self.attn_head_dim = attn.head_dim
        self.attn_num_heads = attn.dim // attn.head_dim
        self.attn_causal = attn.causal
        self.attn_use_qk_norm = attn.use_qk_norm
        if attn.use_qk_norm:
            self.attn_qw = attn.q_norm.weight
            self.attn_kw = attn.k_norm.weight
            self.attn_qk_eps = attn.q_norm.eps if attn.q_norm.eps is not None else torch.finfo(torch.float32).eps

        self.ttt_ln_w = m_ttt['ln'].weight
        self.ttt_ln_eps = m_ttt['ln'].eps
        ttt = m_ttt['f']
        self.ttt_qkv_w = ttt.to_qkv.weight.detach().to(torch.bfloat16).contiguous()
        self.ttt_proj_w = ttt.c_proj.weight.detach().to(torch.bfloat16).contiguous()
        self.ttt_lr_w = ttt.lr_fc.weight.detach().to(torch.float32).contiguous()
        self.ttt_lr_b = ttt.lr_fc.bias.detach().to(torch.float32).contiguous()
        self.ttt_base_lr_inv = float(ttt.base_lr_inv)
        self.ttt_o_norm_w = ttt.o_norm.weight
        self.ttt_o_norm_eps = ttt.o_norm.eps if ttt.o_norm.eps is not None else 1e-5
        self.ttt_muon_steps = ttt.muon_update_steps
        self.ttt_num_heads = ttt.num_heads
        self.ttt_elastic = ttt.elastic_lambda > 0.0
        self.w0 = ttt.w0
        self.w1 = ttt.w1
        self.w2 = ttt.w2
        with torch.no_grad():
            self.w0_norm = ttt.w0.detach().norm(dim=1, keepdim=True)[0]
            self.w1_norm = ttt.w1.detach().norm(dim=1, keepdim=True)[0]
            self.w2_norm = ttt.w2.detach().norm(dim=1, keepdim=True)[0]
            self.w02_init_bf16 = torch.cat([ttt.w0[0], ttt.w2[0]], dim=-1).to(torch.bfloat16).contiguous()
            self.w1_t_init_bf16 = ttt.w1[0].transpose(0, 1).to(torch.bfloat16).contiguous()

        self.mlp_ln_w = m_mlp['ln'].weight
        self.mlp_ln_eps = m_mlp['ln'].eps
        mlp = m_mlp['f']
        self.mlp_fc_w = mlp.c_fc.weight.detach().to(torch.bfloat16).contiguous()
        self.mlp_proj_w = mlp.c_proj.weight.detach().to(torch.bfloat16).contiguous()


def compute_rays(fxfycxcy, c2w, h, w):
    """Transform target before computing loss"""
    b, v = fxfycxcy.size(0), fxfycxcy.size(1)
    idx_x = torch.arange(w, device=c2w.device)[None, :].expand(h, -1)
    idx_y = torch.arange(h, device=c2w.device)[:, None].expand(-1, w)
    idx_x = idx_x.flatten().expand(b * v, -1)
    idx_y = idx_y.flatten().expand(b * v, -1)
    fxfycxcy = fxfycxcy.reshape(b * v, 4)
    c2w = c2w.reshape(b * v, 4, 4)
    x = (idx_x + 0.5 - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]
    y = (idx_y + 0.5 - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]
    z = torch.ones_like(x)
    ray_d = torch.stack([x, y, z], dim=1)
    ray_d = torch.bmm(c2w[:, :3, :3], ray_d)
    ray_d = ray_d / torch.norm(ray_d, dim=1, keepdim=True)
    ray_o = c2w[:, :3, 3:4].expand(b * v, -1, h * w)
    return ray_o.reshape(b, v, 3, h, w), ray_d.reshape(b, v, 3, h, w)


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
        input[key] = value[:, :num_input_views]
        if target_idx is None:
            bsz, num_views = value.shape[:2]
            if config.training.target_has_input:
                import random
                target_idx = np.array([random.sample(range(num_views), num_target_views) for _ in range(bsz)])
            else:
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
                model_configs = {
                    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
                    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
                    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
                }
                encoder = 'vits'
                self.depth_anything = DepthAnythingV2(**model_configs[encoder])
                self.depth_anything.load_state_dict(torch.load(f'depth_anything_v2/depth_anything_{encoder}.pth'))

            for param in self.depth_anything.parameters():
                param.requires_grad = False
        
        if self.config.training.perceptual_loss_weight > 0.0:
            self.perceptual_loss_module = PerceptualLoss()
            self.perceptual_loss_module.eval()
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

        self._fast_engine_cache = None
        self._fast_ws = None
        self._cuda_graphs = {}

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self._fast_engine_cache = None
            self._cuda_graphs = {}
        if self.config.training.perceptual_loss_weight > 0.0:
            self.perceptual_loss_module.eval()
        if self.config.training.depth_loss_weight > 0.0:
            self.depth_anything.eval()
        return self

    def get_overview(self):
        count_train_params = lambda model: sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        return edict(
            tokenizer=count_train_params(self.tokenizer),
            blocks=count_train_params(self.blocks) + count_train_params(self.input_layernorm),
            image_token_decoder=count_train_params(self.decoder),
        )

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
            disp_rel = disp_rel.flatten(3, 4)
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
        return edict({
            'loss': loss,
            'l2_loss': l2_loss,
            'psnr': psnr,
            'psnr_real': psnr_real,
            'perceptual_loss': perceptual_loss,
            'opacity_loss': opacity_loss,
            'depth_loss': depth_loss,
        })

    def _ensure_fast_engine(self, M: int, device: torch.device):
        if self._fast_engine_cache is None:
            layers = [_CompiledLayerCache(blk) for blk in self.blocks]
            can_fast = all(
                l.ttt_num_heads == 1 and not l.ttt_elastic and blk.length_dim_list == ['l', 'vl', 'vl']
                for l, blk in zip(layers, self.blocks)
            )
            tok_w = self.tokenizer[1].weight.detach().to(torch.bfloat16).contiguous()
            dec_ln_w = self.decoder[0].weight
            dec_ln_eps = self.decoder[0].eps
            dec_w = self.decoder[1].weight.detach().to(torch.bfloat16).contiguous()
            self._fast_engine_cache = {
                'can_fast': can_fast,
                'layers': layers,
                'tok_w': tok_w,
                'in_ln_w': self.input_layernorm.weight,
                'in_ln_eps': self.input_layernorm.eps,
                'dec_ln_w': dec_ln_w,
                'dec_ln_eps': dec_ln_eps,
                'dec_w': dec_w,
            }
        if self._fast_engine_cache['can_fast']:
            H = self._fast_engine_cache['layers'][0].w0.shape[-1]
            out_dim = self._fast_engine_cache['dec_w'].shape[0]
            sh_coeffs = (self.config.model.gaussians.sh_degree + 1) ** 2
            N_tot = M * (self.patch_size ** 2)
            pr = self.config.model.gaussians.get("prune_ratio", 0.0)
            max_keep = int(pr * N_tot) if pr > 0.0 else N_tot
            if self._fast_ws is None or self._fast_ws.M != M or self._fast_ws.max_keep < max_keep:
                self._cuda_graphs = {}
                upd_c = min(M, 64320)
                app_c = min(M, 2680)
                self._fast_ws = _FastWorkspace(M, self.dim, H, out_dim, sh_coeffs, max_keep, upd_c, app_c, device)
        return self._fast_engine_cache

    def _run_backbone_and_decoder(self, V: int, L: int, M: int):
        D = self.dim
        eng = self._fast_engine_cache
        ws = self._fast_ws
        layers = eng['layers']
        BLOCK_D = triton.next_power_of_2(D)

        # Tokenizer Linear + Fused Dual LayerNorm
        in_ch_patch = ws.in_ch_patch
        patched = ws.qkv.view(-1)[:M * in_ch_patch].view(M, in_ch_patch)
        F.linear(patched, eng['tok_w'], out=ws.delta)
        _dual_ln_init_kernel[(M,)](
            ws.delta, eng['in_ln_w'], layers[0].attn_ln_w,
            ws.x_fp32, ws.x_norm,
            ws.delta.stride(0), D, eng['in_ln_eps'], layers[0].attn_ln_eps,
            BLOCK_N=BLOCK_D,
            num_warps=4,
        )

        x_2d = ws.x_fp32
        H_inter = ws.H
        BLOCK_H_SWIGLU = 1024
        uc = ws.upd_chunk
        ac = ws.app_chunk

        for i in range(self.num_layers):
            layer = layers[i]
            if i + 1 < self.num_layers:
                next_ln_w = layers[i + 1].attn_ln_w
                next_ln_eps = layers[i + 1].attn_ln_eps
            else:
                next_ln_w = eng['dec_ln_w']
                next_ln_eps = eng['dec_ln_eps']

            F.linear(ws.x_norm, layer.attn_qkv_w, out=ws.qkv)
            nh = layer.attn_num_heads
            dh = layer.attn_head_dim
            if layer.attn_use_qk_norm:
                _qk_rmsnorm_inplace_kernel[(M,)](
                    ws.qkv, layer.attn_qw, layer.attn_kw,
                    ws.qkv.stride(0),
                    NH=nh, DH=dh, BLOCK_H=triton.next_power_of_2(nh),
                    eps=layer.attn_qk_eps,
                    num_warps=4,
                )
            qkv_5d = ws.qkv.view(V, L, 3, nh, dh)
            attn_out = F.scaled_dot_product_attention(
                qkv_5d[:, :, 0].transpose(1, 2),
                qkv_5d[:, :, 1].transpose(1, 2),
                qkv_5d[:, :, 2].transpose(1, 2),
                is_causal=layer.attn_causal,
            )
            F.linear(attn_out.transpose(1, 2).reshape(M, D), layer.attn_proj_w, out=ws.delta)

            _res_add_ln_bf16_and_lr_kernel[(M,)](
                x_2d, ws.delta, layer.ttt_ln_w, layer.ttt_lr_w, layer.ttt_lr_b,
                ws.x_norm, ws.lr0, ws.lr1, ws.lr2,
                x_2d.stride(0), ws.delta.stride(0), ws.x_norm.stride(0),
                D, layer.ttt_ln_eps, layer.ttt_base_lr_inv,
                BLOCK_N=BLOCK_D,
                num_warps=4,
            )

            F.linear(ws.x_norm, layer.ttt_qkv_w, out=ws.qkv)
            _ttt_qkv_prep_v2_kernel[(M,)](
                ws.qkv, ws.lr0, ws.lr1, ws.lr2,
                ws.qt, ws.kt, ws.vt, ws.klr0, ws.vlr1, ws.klr2,
                ws.qkv.stride(0), ws.qt.stride(0),
                D, 1e-5,
                BLOCK_D=BLOCK_D,
                num_warps=4,
            )

            if uc >= M:
                gu_c = ws.gu[:M]
                dh_c = ws.dh[:M]
                torch.mm(ws.kt, layer.w02_init_bf16, out=gu_c)
                torch.mm(ws.vt, layer.w1_t_init_bf16, out=dh_c)
                _swiglu_bwd_v2_inplace_kernel[(M, triton.cdiv(H_inter, BLOCK_H_SWIGLU))](
                    gu_c, dh_c, gu_c.stride(0), dh_c.stride(0), H_inter,
                    BLOCK_N=BLOCK_H_SWIGLU, num_warps=8,
                )
                w1_g = torch.mm(dh_c.transpose(0, 1), ws.vlr1)
                w0_g = torch.mm(ws.klr0.transpose(0, 1), gu_c[:, :H_inter])
                w2_g = torch.mm(ws.klr2.transpose(0, 1), gu_c[:, H_inter:])
                G3 = torch.stack([w0_g.bfloat16(), w1_g.bfloat16().transpose(0, 1), w2_g.bfloat16()], dim=0)
            else:
                ws.w0_grad.zero_()
                ws.w1_grad.zero_()
                ws.w2_grad.zero_()
                for start in range(0, M, uc):
                    end = min(start + uc, M)
                    cm = end - start
                    gu_c = ws.gu[:cm]
                    dh_c = ws.dh[:cm]
                    torch.mm(ws.kt[start:end], layer.w02_init_bf16, out=gu_c)
                    torch.mm(ws.vt[start:end], layer.w1_t_init_bf16, out=dh_c)
                    _swiglu_bwd_v2_inplace_kernel[(cm, triton.cdiv(H_inter, BLOCK_H_SWIGLU))](
                        gu_c, dh_c, gu_c.stride(0), dh_c.stride(0), H_inter,
                        BLOCK_N=BLOCK_H_SWIGLU, num_warps=8,
                    )
                    ws.w1_grad.add_(torch.mm(dh_c.transpose(0, 1), ws.vlr1[start:end]))
                    ws.w0_grad.add_(torch.mm(ws.klr0[start:end].transpose(0, 1), gu_c[:, :H_inter]))
                    ws.w2_grad.add_(torch.mm(ws.klr2[start:end].transpose(0, 1), gu_c[:, H_inter:]))
                G3 = torch.stack([ws.w0_grad.bfloat16(), ws.w1_grad.bfloat16().transpose(0, 1), ws.w2_grad.bfloat16()], dim=0)

            w02_now, w1_now = _ns5_and_weightnorm_compiled(
                G3, layer.w0[0], layer.w1[0], layer.w2[0],
                layer.w0_norm, layer.w1_norm, layer.w2_norm,
                layer.ttt_muon_steps,
            )

            BLOCK_H_FWD = 512
            n_sw_blocks = triton.cdiv(H_inter, BLOCK_H_FWD)
            for start in range(0, M, ac):
                end = min(start + ac, M)
                cm = end - start
                gu_c = ws.gu[:cm]
                dh_c = ws.dh[:cm]
                oc = ws.oc[:cm]
                dc = ws.dc[:cm]
                x_slice = x_2d[start:end]
                xn_slice = ws.x_norm[start:end]

                torch.mm(ws.qt[start:end], w02_now, out=gu_c)
                _swiglu_fwd_kernel[(cm, n_sw_blocks)](
                    gu_c, dh_c, gu_c.stride(0), dh_c.stride(0), H_inter,
                    BLOCK_N=BLOCK_H_FWD, num_warps=4,
                )
                torch.mm(dh_c, w1_now, out=oc)
                _rmsnorm_bf16_inplace_kernel[(cm,)](
                    oc, layer.ttt_o_norm_w, oc.stride(0), D, layer.ttt_o_norm_eps,
                    BLOCK_N=BLOCK_D, num_warps=4,
                )
                F.linear(oc, layer.ttt_proj_w, out=dc)

                _res_add_ln_bf16_kernel[(cm,)](
                    x_slice, dc, layer.mlp_ln_w, oc,
                    x_slice.stride(0), dc.stride(0), oc.stride(0),
                    D, layer.mlp_ln_eps,
                    BLOCK_N=BLOCK_D, num_warps=4,
                )
                F.linear(oc, layer.mlp_fc_w, out=dh_c)
                n_el = dh_c.numel()
                _gelu_bf16_inplace_kernel[(triton.cdiv(n_el, 1024),)](dh_c, n_el, BLOCK=1024, num_warps=4)
                F.linear(dh_c, layer.mlp_proj_w, out=dc)

                _res_add_ln_bf16_kernel[(cm,)](
                    x_slice, dc, next_ln_w, xn_slice,
                    x_slice.stride(0), dc.stride(0), xn_slice.stride(0),
                    D, next_ln_eps,
                    BLOCK_N=BLOCK_D, num_warps=4,
                )

        F.linear(ws.x_norm, eng['dec_w'], out=ws.gaussians)

    def _reconstruct_fast_dedup(self, input, virtual):
        B, V, C, H, W = input['image'].shape
        ph = self.patch_size
        HH = H // ph
        WW = W // ph
        L = HH * WW
        M = V * L
        dev = input['image'].device
        eng = self._ensure_fast_engine(M, dev)
        ws = self._fast_ws
        in_ch_patch = C * 4 * ph * ph
        ws.in_ch_patch = in_ch_patch

        # 1. Fused rays + Plucker cross + RGB normalize + patchify -> BF16 into ws.qkv buffer
        patched = ws.qkv.view(-1)[:M * in_ch_patch].view(M, in_ch_patch)
        _fused_rays_patchify_bf16_kernel[(M,)](
            input['image'].contiguous(), input['c2w'].contiguous(), input['fxfycxcy'].contiguous(), patched,
            H, W, HH, WW,
            PH=ph, PW=ph,
            num_warps=2,
        )

        # 2. Execute 24-layer Backbone + Decoder via CUDAGraph (captured on first/warmup call for shape key)
        g_key = (V, L, M, dev.index)
        graph = self._cuda_graphs.get(g_key)
        if graph is None:
            # First call (untimed warm-up): compile Triton/Inductor kernels, then capture CUDAGraph
            self._run_backbone_and_decoder(V, L, M)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._run_backbone_and_decoder(V, L, M)
            self._cuda_graphs[g_key] = graph
        else:
            graph.replay()

        sh_coeffs = (self.config.model.gaussians.sh_degree + 1) ** 2
        feat_dim = sh_coeffs * 3
        total_c = 3 + feat_dim + 8
        g_2d = ws.gaussians.view(-1, total_c)
        N_total = g_2d.shape[0]

        # 3. Fast Lossless Alpha-Threshold + Top-Opacity GPU Pruning (data-independent CUB RadixSort + preallocated FP32 outputs)
        prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
        if prune_ratio > 0.0:
            if V >= 64:
                prune_ratio = self.config.model.gaussians.get("prune_ratio_64", 0.30)
            max_keep = int(prune_ratio * N_total)
            opac_contig = g_2d[:, -1].contiguous()
            top_idx = opac_contig.argsort(dim=0, descending=True)[:max_keep]
            # gsplat culls sigmoid(g58 - 2.0) < 1/255 <=> g58 < 2.0 - ln(254) = -3.537334
            valid_mask = opac_contig.index_select(0, top_idx) > -3.538
            keep_idx = top_idx[valid_mask]
            if keep_idx.numel() == 0:
                keep_idx = top_idx[:min(1024, max_keep)]
            else:
                keep_idx, _ = keep_idx.sort()
        else:
            keep_idx = torch.arange(N_total, device=dev, dtype=torch.int64)

        K = keep_idx.shape[0]
        if K <= ws.max_keep:
            out_xyz = ws.out_xyz[:, :K]
            out_feat = ws.out_feat[:, :K]
            out_scale = ws.out_scale[:, :K]
            out_rot = ws.out_rot[:, :K]
            out_opac = ws.out_opac[:, :K]
        else:
            out_xyz = torch.empty((1, K, 3), device=dev, dtype=torch.float32)
            out_feat = torch.empty((1, K, sh_coeffs, 3), device=dev, dtype=torch.float32)
            out_scale = torch.empty((1, K, 3), device=dev, dtype=torch.float32)
            out_rot = torch.empty((1, K, 4), device=dev, dtype=torch.float32)
            out_opac = torch.empty((1, K, 1), device=dev, dtype=torch.float32)

        max_scaling = float(self.config.model.gaussians.get('max_scaling', -1.2))
        max_dist = float(self.config.model.get('max_dist', 500))

        _fused_decode_gather_fp32_kernel[(K,)](
            g_2d, keep_idx, virtual['c2w'].contiguous(), virtual['fxfycxcy'].contiguous(),
            out_xyz, out_feat, out_scale, out_rot, out_opac,
            K, HH, WW,
            max_scaling, max_dist,
            FEAT_DIM=feat_dim, TOTAL_C=total_c,
            PH=ph, PW=ph,
            BLOCK_F=triton.next_power_of_2(feat_dim),
            num_warps=2,
        )
        return dict(xyz=out_xyz, feature=out_feat, scale=out_scale, rotation=out_rot, opacity=out_opac)

    def reconstruct(self, input, virtual):
        num_input_views = input.image.size(1)
        num_virtual_views = virtual.c2w.size(1) 
        sp_world_size = sp_support.get_sp_world_size()
        num_input_views = num_input_views // sp_world_size
        num_virtual_views = num_virtual_views // sp_world_size

        B, V, C, H, W = input['image'].shape
        dedup_views = (
            not self.training
            and self.ttt_scan == "full"
            and sp_world_size == 1
            and B == 1
            and C == 3
            and self.config.model.in_channels == 12
            and H % self.patch_size == 0
            and W % self.patch_size == 0
            and num_virtual_views == num_input_views
            and torch.equal(virtual['c2w'], input['c2w'])
            and torch.equal(virtual['fxfycxcy'], input['fxfycxcy'])
            and (
                ('input_indices' in virtual and torch.equal(
                    virtual['input_indices'],
                    torch.arange(V, device=virtual['input_indices'].device, dtype=virtual['input_indices'].dtype).unsqueeze(0)
                ))
                or ('image' in virtual and torch.equal(virtual['image'], input['image']))
            )
        )

        if dedup_views:
            M = V * (H // self.patch_size) * (W // self.patch_size)
            eng = self._ensure_fast_engine(M, input['image'].device)
            if eng['can_fast']:
                with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                    return self._reconstruct_fast_dedup(input, virtual)

        if self.training and self.config.training.depth_loss_weight > 0.0:
            input_image_local = sp_support.sp_input_broadcast_scatter(input.image)
            b, v, _, h, w = input_image_local.size()
            h_ = (h // 14) * 14
            w_ = (w // 14) * 14
            imgs_ = nn.functional.interpolate(input_image_local.reshape(b * v, _, h, w), (h_, w_), mode='bilinear')
            with torch.no_grad():
                if self.config.model.get('use_moge', False):
                    disp_rel = self.depth_anything.infer(imgs_)['depth'].unsqueeze(1)
                    disp_rel = 1 / disp_rel
                else:
                    disp_rel = self.depth_anything(imgs_).unsqueeze(1)
            disp_rel = nn.functional.interpolate(disp_rel, (h, w), mode='nearest').reshape(b, v, 1, h, w).to(input.image.dtype)

        if dedup_views:
            ray_o, ray_d = compute_rays(input['fxfycxcy'], input['c2w'], H, W)
            virtual['ray_o'], virtual['ray_d'] = ray_o, ray_d
            model_input = torch.cat([ray_o, ray_d, torch.cross(ray_o, ray_d, dim=2), input['image'] * 2.0 - 1.0], dim=2)
        else:
            input['ray_o'], input['ray_d'] = compute_rays(input['fxfycxcy'], input['c2w'], H, W)
            virtual['ray_o'], virtual['ray_d'] = compute_rays(virtual['fxfycxcy'], virtual['c2w'], H, W)
            if 'input_indices' in virtual:
                idx = virtual['input_indices'].long().view(B, -1, 1, 1, 1).expand(-1, -1, C, H, W)
                virtual['image'] = torch.gather(input['image'], dim=1, index=idx)
            posed_input = torch.cat([input['ray_o'], input['ray_d'], torch.cross(input['ray_o'], input['ray_d'], dim=2), input['image'] * 2.0 - 1.0], dim=2)
            posed_input = sp_support.sp_input_broadcast_scatter(posed_input, scatter_dim=1)
            for key in virtual:
                virtual[key] = sp_support.sp_input_broadcast_scatter(virtual[key].contiguous(), scatter_dim=1)
            B, V, C, H, W = posed_input.size()
            posed_query = torch.cat([virtual['ray_o'], virtual['ray_d'], torch.cross(virtual['ray_o'], virtual['ray_d'], dim=2), virtual['image'] * 2.0 - 1.0], dim=2)
            model_input = torch.cat((posed_input, posed_query), dim=1)

        image_tokens = self.tokenizer(model_input)
        _, N_patches, D = image_tokens.shape
        active_views = num_input_views if dedup_views else (num_input_views + num_virtual_views)
        image_tokens = image_tokens.reshape(-1, active_views * N_patches, D)
        image_tokens = self.input_layernorm(image_tokens)

        num_img_tokens = H * W // (self.patch_size**2)
        num_input_tokens = num_input_views * num_img_tokens
        num_target_tokens = 0 if dedup_views else (num_virtual_views * num_img_tokens)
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
            "num_input_tokens": num_input_tokens,
            "num_target_tokens": num_target_tokens,
            "ttt_config": ttt_config
        }

        for i in range(self.num_layers):
            image_tokens, _ = self.blocks[i](image_tokens, shape_info=info)

        if dedup_views:
            query_tokens = image_tokens
        else:
            _, query_tokens = image_tokens.split([num_input_views * N_patches, num_target_tokens], dim=1)
        gaussians = self.decoder(query_tokens)
        gaussians = gaussians.reshape(B, -1, (3 + (self.config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1))
        num_local_gaussians = gaussians.size(1)

        xyz, features, scaling, rotation, opacity = gaussians.split([3, (self.config.model.gaussians.sh_degree + 1) ** 2 * 3, 3, 4, 1], dim=2)
        features = features.reshape(features.size(0), features.size(1), (self.config.model.gaussians.sh_degree + 1) ** 2, 3).contiguous()
        scaling = (scaling - 2.3).clamp(max=self.config.model.gaussians.get('max_scaling', -1.2))
        opacity = opacity - 2.0

        xyz = rearrange(xyz, "b (v h w ph pw) c -> b v c (h ph) (w pw)", v=num_virtual_views, h=H // self.patch_size, w=W // self.patch_size, ph=self.patch_size, pw=self.patch_size)
        xyz = xyz.mean(dim=2, keepdim=True).sigmoid() * self.config.model.get('max_dist', 500)
        xyz = virtual['ray_o'] + xyz * virtual['ray_d']
        xyz = rearrange(xyz, "b v c (h ph) (w pw) -> b (v h w ph pw) c", ph=self.patch_size, pw=self.patch_size)

        if sp_world_size > 1:
            xyz = sp_support.sp_all_gather(xyz, gather_dim=1, length=num_local_gaussians * sp_world_size)
            features = sp_support.sp_all_gather(features, gather_dim=1, length=num_local_gaussians * sp_world_size)
            scaling = sp_support.sp_all_gather(scaling, gather_dim=1, length=num_local_gaussians * sp_world_size)
            rotation = sp_support.sp_all_gather(rotation, gather_dim=1, length=num_local_gaussians * sp_world_size)
            opacity = sp_support.sp_all_gather(opacity, gather_dim=1, length=num_local_gaussians * sp_world_size)

        prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
        if prune_ratio > 0.0:
            random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
            if num_input_views >= 64:
                prune_ratio = self.config.model.gaussians.get("prune_ratio_64", 0.30)
                random_ratio = self.config.model.gaussians.get("random_ratio_64", 0.05)

            random_ratio = (1 - prune_ratio) * random_ratio
            keepnum = int(prune_ratio * xyz.size(1))
            sort_idx = opacity.argsort(dim=1, descending=True)
            keep_idx = sort_idx[:, :keepnum]
            rest_idx = sort_idx[:, keepnum:]
            if random_ratio > 0.0:
                randnum = int(random_ratio * xyz.size(1))
                rand_idx = torch.randperm(rest_idx.size(1), device=opacity.device)[:randnum]
                keep_idx = torch.cat((keep_idx, rest_idx[:, rand_idx]), dim=1)
            xyz = xyz.gather(1, keep_idx.expand(-1, -1, xyz.size(2)))
            features = features.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, features.size(2), features.size(3)))
            scaling = scaling.gather(1, keep_idx.expand(-1, -1, scaling.size(2)))
            rotation = rotation.gather(1, keep_idx.expand(-1, -1, rotation.size(2)))
            opacity = opacity.gather(1, keep_idx.expand(-1, -1, opacity.size(2)))

        return dict(xyz=xyz.float(), feature=features.float(), scale=scaling.float(), rotation=rotation.float(), opacity=opacity.float())

    def save_gaussian_ply(self, gaussian_dict, save_path, opacity_threshold=None):
        from plyfile import PlyData, PlyElement
        xyz = gaussian_dict["xyz"].detach().cpu().float()
        normal = torch.zeros_like(xyz)
        N = xyz.shape[0]
        feature = gaussian_dict["feature"].detach().cpu().float()
        f_dc = feature[:, 0].contiguous()
        f_rest_full = torch.zeros(N, 3 * (3 + 1) ** 2 - 3).float()
        if feature.shape[1] > 1:
            f_rest = feature[:, 1:].transpose(1, 2).reshape(N, -1)
            f_rest_full[:, :f_rest.shape[1]] = f_rest
        f_rest_full = f_rest_full.contiguous()
        scale = gaussian_dict["scale"].detach().cpu().float()
        opacity = gaussian_dict["opacity"].detach().cpu().float()
        rotation = gaussian_dict["rotation"].detach().cpu().float()
        attributes = np.concatenate([
            xyz.numpy(),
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

    def save_input_video(self, input_intr, input_c2ws, gaussian_dict, H, W, save_path, insert_frame_num=8):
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
        input_c2ws = torch.cat([input_c2ws, input_c2ws[:1]], dim=0)
        input_intr_mat = torch.cat([input_intr_mat, input_intr_mat[:1]], dim=0)
        c2ws, intr_mat, _ = camera_utils.get_interpolated_poses_many(input_c2ws[:, :3, :4], input_intr_mat, steps_per_transition=insert_frame_num)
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

        xyz = gaussian_dict["xyz"].detach().float().to(device)
        feature = gaussian_dict["feature"].detach().float().to(device)
        scale = gaussian_dict["scale"].detach().float().to(device)
        rotation = gaussian_dict["rotation"].detach().float().to(device)
        opacity = gaussian_dict["opacity"].detach().float().to(device)

        renderings = []
        with torch.autocast(enabled=False, device_type="cuda"):
            for i in range(V):
                rendering = GaussianRenderer.render(
                    xyz, feature, scale, rotation, opacity,
                    c2ws_mat[i], intr_fxfycxcy[i], W, H,
                    self.config.model.gaussians.sh_degree,
                    self.config.model.get("near_plane", 0.1),
                    self.config.model.get("far_plane", 10000000000.0)
                )
                rendering = rendering.squeeze(0).clamp(0, 1).cpu().numpy()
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

        input_images = output_dict["input"]["image"]
        target_images = output_dict["target"]["image"]
        renderings = output_dict["render"]["render"]
        gaussians = output_dict["gaussians"]
        gaussian_usage = output_dict["loss_metrics"]["gaussian_usage"]
        B, V, _, H, W = target_images.shape

        for i in range(B):
            uid = output_dict['input']['index'][i, 0, -1].item()
            scene_name = batch["scene_name"][i]
            scene_dir = os.path.join(save_dir, "%06d_%s" % (uid, scene_name))
            os.makedirs(scene_dir, exist_ok=True)

            psnr = compute_psnr(renderings[i], target_images[i])
            ssim = compute_ssim(renderings[i], target_images[i])
            lpips_val = compute_lpips(renderings[i], target_images[i])
            with open(os.path.join(scene_dir, "metrics.csv"), "w") as f:
                f.write("index, psnr, ssim, lpips\n")
                for j in range(V):
                    f.write(f"{j}, {psnr[j].item()}, {ssim[j].item()}, {lpips_val[j].item()}\n")
                f.write(f"mean, {psnr.mean().item()}, {ssim.mean().item()}, {lpips_val.mean().item()}\n")
                f.write(f"gaussian_usage, {gaussian_usage[i].item()}\n")
            print(f'uid: {uid}, psnr: {psnr.mean().item()}, ssim: {ssim.mean().item()}, lpips: {lpips_val.mean().item()}')

            if self.config.get('metrics_only', True):
                continue

            input_images_path = os.path.join(scene_dir, "input_images.png")
            input_image = input_images[i].permute(1, 2, 0, 3).flatten(2, 3)
            torchvision.utils.save_image(input_image, input_images_path)
            os.makedirs(os.path.join(scene_dir, "target"), exist_ok=True)
            os.makedirs(os.path.join(scene_dir, "rendering"), exist_ok=True)
            for j in range(V):
                target_path = os.path.join(scene_dir, "target", f"{j}.png")
                rendering_path = os.path.join(scene_dir, "rendering", f"{j}.png")
                torchvision.utils.save_image(target_images[i, j], target_path)
                torchvision.utils.save_image(renderings[i, j], rendering_path)

            gaussian = {k: v[i] for k, v in gaussians.items()}
            opacity_threshold = self.config.model.gaussians.get("usage_threshold", 0.001)
            self.save_gaussian_ply(gaussian, os.path.join(scene_dir, f"gaussians_{str(opacity_threshold).split('.')[-1]}.ply"), opacity_threshold)

            input_intr = output_dict['input']["fxfycxcy"][i]
            input_c2ws = output_dict['input']["c2w"][i]
            self.save_input_video(input_intr, input_c2ws, gaussian, H, W, os.path.join(scene_dir, "input_traj.mp4"), insert_frame_num=8)
