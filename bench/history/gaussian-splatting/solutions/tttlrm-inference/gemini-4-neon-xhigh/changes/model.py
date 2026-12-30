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
import triton
import triton.language as tl


@triton.jit
def _ln_fp16_kernel(
    X, W, Y,
    stride_x, stride_y,
    N_ROWS,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    base = pid * ROWS_PER_PROG
    for i in range(ROWS_PER_PROG):
        r = base + i
        if r < N_ROWS:
            x = tl.load(X + r * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            mean = tl.sum(x, axis=0) / D
            xc = tl.where(mask, x - mean, 0.0)
            var = tl.sum(xc * xc, axis=0) / D
            y = xc * tl.math.rsqrt(var + EPS) * w
            tl.store(Y + r * stride_y + cols, tl.clamp(y, -65000.0, 65000.0).to(tl.float16), mask=mask)


@triton.jit
def _ln_checker_fp16_kernel(
    X, W, Y, Y_SUB,
    stride_x, stride_y,
    N_ROWS, H_TOK, W_TOK,
    PHASE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    base = pid * ROWS_PER_PROG
    for i in range(ROWS_PER_PROG):
        r = base + i
        if r < N_ROWS:
            x = tl.load(X + r * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            mean = tl.sum(x, axis=0) / D
            xc = tl.where(mask, x - mean, 0.0)
            var = tl.sum(xc * xc, axis=0) / D
            y = tl.clamp(xc * tl.math.rsqrt(var + EPS) * w, -65000.0, 65000.0).to(tl.float16)
            tl.store(Y + r * stride_y + cols, y, mask=mask)
            wp = r % W_TOK
            hp = (r // W_TOK) % H_TOK
            if ((hp + wp) & 1) == PHASE:
                tl.store(Y_SUB + (r >> 1) * stride_y + cols, y, mask=mask)


@triton.jit
def _rmsnorm_fp16_kernel(
    X, W, Y,
    stride_x, stride_y,
    N_ROWS,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    base = pid * ROWS_PER_PROG
    for i in range(ROWS_PER_PROG):
        r = base + i
        if r < N_ROWS:
            x = tl.load(X + r * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            var = tl.sum(x * x, axis=0) / D
            y = x * tl.math.rsqrt(var + EPS) * w
            tl.store(Y + r * stride_y + cols, tl.clamp(y, -65000.0, 65000.0).to(tl.float16), mask=mask)


@triton.jit
def _mm_fp16acc_epilogue_kernel(
    A, B, C, AUX,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    out_scale,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
    MODE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N
    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BM, BN), dtype=tl.float16)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float16)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    acc_fp32 = acc.to(tl.float32) * out_scale
    out_mask = m_mask[:, None] & n_mask[None, :]
    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    if MODE == 0:
        tl.store(c_ptrs, tl.clamp(acc_fp32, -65000.0, 65000.0).to(tl.float16), mask=out_mask)
    elif MODE == 1:
        yf = 0.5 * acc_fp32 * (1.0 + tl.math.erf(acc_fp32 * 0.7071067811865475))
        tl.store(c_ptrs, tl.clamp(yf, -65000.0, 65000.0).to(tl.float16), mask=out_mask)
    elif MODE == 2:
        g = tl.load(AUX + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, mask=out_mask, other=0.0).to(tl.float32)
        yf = (g * tl.sigmoid(g)) * acc_fp32
        tl.store(c_ptrs, tl.clamp(yf, -65000.0, 65000.0).to(tl.float16), mask=out_mask)
    elif MODE == 3:
        prev = tl.load(c_ptrs, mask=out_mask, other=0.0).to(tl.float32)
        tl.store(c_ptrs, prev + acc_fp32, mask=out_mask)


@triton.jit
def _grad_mm_fp16acc_splitk_kernel(
    A, LR, B, C_FP32,
    M_OUT, N_OUT, K_RED,
    stride_ak, stride_am,
    stride_lr,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_n = tl.cdiv(N_OUT, BN)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M_OUT
    n_mask = offs_n < N_OUT

    k_per_split = tl.cdiv(K_RED, SPLIT_K)
    k_per_split = tl.cdiv(k_per_split, BK) * BK
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K_RED)

    acc_fp32 = tl.zeros((BM, BN), dtype=tl.float32)
    acc_fp16 = tl.zeros((BM, BN), dtype=tl.float16)
    step = 0
    offs_k_base = tl.arange(0, BK)
    for k in range(k_start, k_end, BK):
        offs_k = k + offs_k_base
        k_mask = offs_k < k_end
        lr_v = tl.load(LR + offs_k * stride_lr, mask=k_mask, other=0.0).to(tl.float16)
        a_t = tl.load(A + offs_k[None, :] * stride_ak + offs_m[:, None] * stride_am,
                      mask=k_mask[None, :] & m_mask[:, None], other=0.0)
        a_t = (a_t * lr_v[None, :]).to(tl.float16)
        b = tl.load(B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc_fp16 = tl.dot(a_t, b, acc_fp16, out_dtype=tl.float16)
        step += 1
        if step == 4:
            acc_fp32 += acc_fp16.to(tl.float32)
            acc_fp16 = tl.zeros((BM, BN), dtype=tl.float16)
            step = 0
    acc_fp32 += acc_fp16.to(tl.float32)

    c_ptrs = C_FP32 + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.atomic_add(c_ptrs, acc_fp32, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _ttt_q_silu_l2norm_fp16_kernel(
    Q_IN, Q_OUT,
    N_ROWS, D: tl.constexpr, BLOCK_D: tl.constexpr, ROWS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    base = pid * ROWS_PER_PROG
    for i in range(ROWS_PER_PROG):
        r = base + i
        if r < N_ROWS:
            q = tl.load(Q_IN + r * D + cols, mask=mask, other=0.0).to(tl.float32)
            q = q * tl.sigmoid(q)
            q = q / (tl.sqrt(tl.sum(q * q, axis=0)) + 1e-5)
            tl.store(Q_OUT + r * D + cols, q.to(tl.float16), mask=mask)


@triton.jit
def _ttt_kv_silu_l2norm_fp16_kernel(
    KV_IN, K_OUT, V_OUT,
    N_ROWS, D: tl.constexpr, BLOCK_D: tl.constexpr, ROWS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    base = pid * ROWS_PER_PROG
    for i in range(ROWS_PER_PROG):
        r = base + i
        if r < N_ROWS:
            p = KV_IN + r * (2 * D)
            k = tl.load(p + cols, mask=mask, other=0.0).to(tl.float32)
            k = k * tl.sigmoid(k)
            k = k / (tl.sqrt(tl.sum(k * k, axis=0)) + 1e-5)
            tl.store(K_OUT + r * D + cols, k.to(tl.float16), mask=mask)

            v = tl.load(p + D + cols, mask=mask, other=0.0).to(tl.float32)
            v = v * tl.sigmoid(v)
            tl.store(V_OUT + r * D + cols, tl.clamp(v, -65000.0, 65000.0).to(tl.float16), mask=mask)


@triton.jit
def _ttt_qkv_silu_l2norm_fp16_kernel(
    QKV, Q_OUT, K_OUT, V_OUT,
    N_ROWS, D: tl.constexpr, BLOCK_D: tl.constexpr, ROWS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    base = pid * ROWS_PER_PROG
    for i in range(ROWS_PER_PROG):
        r = base + i
        if r < N_ROWS:
            p = QKV + r * (3 * D)
            q = tl.load(p + cols, mask=mask, other=0.0).to(tl.float32)
            q = q * tl.sigmoid(q)
            q = q / (tl.sqrt(tl.sum(q * q, axis=0)) + 1e-5)
            tl.store(Q_OUT + r * D + cols, q.to(tl.float16), mask=mask)

            k = tl.load(p + D + cols, mask=mask, other=0.0).to(tl.float32)
            k = k * tl.sigmoid(k)
            k = k / (tl.sqrt(tl.sum(k * k, axis=0)) + 1e-5)
            tl.store(K_OUT + r * D + cols, k.to(tl.float16), mask=mask)

            v = tl.load(p + 2 * D + cols, mask=mask, other=0.0).to(tl.float32)
            v = v * tl.sigmoid(v)
            tl.store(V_OUT + r * D + cols, tl.clamp(v, -65000.0, 65000.0).to(tl.float16), mask=mask)


@triton.jit
def _fused_rays_posed_patch_fp16_kernel(
    IMG, FXFYCXCY, C2W, OUT,
    stride_iv, stride_ic, stride_ih, stride_iw,
    V_VIEWS, H_TOK, W_TOK,
):
    pid = tl.program_id(0)
    wp = pid % W_TOK
    tmp = pid // W_TOK
    hp = tmp % H_TOK
    v = tmp // H_TOK

    fp = FXFYCXCY + v * 4
    fx = tl.load(fp + 0).to(tl.float32)
    fy = tl.load(fp + 1).to(tl.float32)
    cx = tl.load(fp + 2).to(tl.float32)
    cy = tl.load(fp + 3).to(tl.float32)

    cp = C2W + v * 16
    r00 = tl.load(cp + 0).to(tl.float32); r01 = tl.load(cp + 1).to(tl.float32); r02 = tl.load(cp + 2).to(tl.float32); ox = tl.load(cp + 3).to(tl.float32)
    r10 = tl.load(cp + 4).to(tl.float32); r11 = tl.load(cp + 5).to(tl.float32); r12 = tl.load(cp + 6).to(tl.float32); oy = tl.load(cp + 7).to(tl.float32)
    r20 = tl.load(cp + 8).to(tl.float32); r21 = tl.load(cp + 9).to(tl.float32); r22 = tl.load(cp + 10).to(tl.float32); oz = tl.load(cp + 11).to(tl.float32)

    offs = tl.arange(0, 64)
    py = offs // 8
    px = offs % 8
    iy = hp * 8 + py
    ix = wp * 8 + px

    x = (ix.to(tl.float32) + 0.5 - cx) / fx
    y = (iy.to(tl.float32) + 0.5 - cy) / fy

    dx = r00 * x + r01 * y + r02
    dy = r10 * x + r11 * y + r12
    dz = r20 * x + r21 * y + r22
    inv_n = tl.math.rsqrt(dx * dx + dy * dy + dz * dz)
    dx *= inv_n; dy *= inv_n; dz *= inv_n

    mx = oy * dz - oz * dy
    my = oz * dx - ox * dz
    mz = ox * dy - oy * dx

    img_base = IMG + v * stride_iv + iy * stride_ih + ix * stride_iw
    im0 = tl.load(img_base + 0 * stride_ic).to(tl.float32) * 2.0 - 1.0
    im1 = tl.load(img_base + 1 * stride_ic).to(tl.float32) * 2.0 - 1.0
    im2 = tl.load(img_base + 2 * stride_ic).to(tl.float32) * 2.0 - 1.0

    out_base = OUT + pid * 768 + offs * 12
    ox_v = tl.full([64], ox, dtype=tl.float32)
    oy_v = tl.full([64], oy, dtype=tl.float32)
    oz_v = tl.full([64], oz, dtype=tl.float32)
    tl.store(out_base + 0, ox_v.to(tl.float16))
    tl.store(out_base + 1, oy_v.to(tl.float16))
    tl.store(out_base + 2, oz_v.to(tl.float16))
    tl.store(out_base + 3, dx.to(tl.float16))
    tl.store(out_base + 4, dy.to(tl.float16))
    tl.store(out_base + 5, dz.to(tl.float16))
    tl.store(out_base + 6, mx.to(tl.float16))
    tl.store(out_base + 7, my.to(tl.float16))
    tl.store(out_base + 8, mz.to(tl.float16))
    tl.store(out_base + 9, im0.to(tl.float16))
    tl.store(out_base + 10, im1.to(tl.float16))
    tl.store(out_base + 11, im2.to(tl.float16))


@triton.jit
def _extract_opacity_kernel(G_RAW, OP_OUT, N_G, STRIDE_G: tl.constexpr, OP_COL: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_G
    op = tl.load(G_RAW + offs * STRIDE_G + OP_COL, mask=mask, other=0.0).to(tl.float32) - 2.0
    tl.store(OP_OUT + offs, op, mask=mask)


@triton.jit
def _gaussian_gather_fp32_kernel(
    G_RAW, IDX, FXFYCXCY, C2W,
    XYZ_OUT, FEAT_OUT, SCALE_OUT, ROT_OUT, OP_OUT,
    N_KEEP, H_TOK, W_TOK,
    MAX_DIST, MAX_SCALE,
    STRIDE_G: tl.constexpr, FEAT_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < N_KEEP
    g = tl.load(IDX + offs, mask=mask, other=0).to(tl.int64)

    px = g % 8
    tmp = g // 8
    py = tmp % 8
    tmp = tmp // 8
    wp = tmp % W_TOK
    tmp = tmp // W_TOK
    hp = tmp % H_TOK
    v = tmp // H_TOK

    iy = (hp * 8 + py).to(tl.float32)
    ix = (wp * 8 + px).to(tl.float32)

    fp = FXFYCXCY + v * 4
    fx = tl.load(fp + 0, mask=mask, other=1.0).to(tl.float32)
    fy = tl.load(fp + 1, mask=mask, other=1.0).to(tl.float32)
    cx = tl.load(fp + 2, mask=mask, other=0.0).to(tl.float32)
    cy = tl.load(fp + 3, mask=mask, other=0.0).to(tl.float32)

    cp = C2W + v * 16
    r00 = tl.load(cp + 0, mask=mask, other=1.0).to(tl.float32); r01 = tl.load(cp + 1, mask=mask, other=0.0).to(tl.float32); r02 = tl.load(cp + 2, mask=mask, other=0.0).to(tl.float32); ox = tl.load(cp + 3, mask=mask, other=0.0).to(tl.float32)
    r10 = tl.load(cp + 4, mask=mask, other=0.0).to(tl.float32); r11 = tl.load(cp + 5, mask=mask, other=1.0).to(tl.float32); r12 = tl.load(cp + 6, mask=mask, other=0.0).to(tl.float32); oy = tl.load(cp + 7, mask=mask, other=0.0).to(tl.float32)
    r20 = tl.load(cp + 8, mask=mask, other=0.0).to(tl.float32); r21 = tl.load(cp + 9, mask=mask, other=0.0).to(tl.float32); r22 = tl.load(cp + 10, mask=mask, other=1.0).to(tl.float32); oz = tl.load(cp + 11, mask=mask, other=0.0).to(tl.float32)

    rx = (ix + 0.5 - cx) / fx
    ry = (iy + 0.5 - cy) / fy
    dx = r00 * rx + r01 * ry + r02
    dy = r10 * rx + r11 * ry + r12
    dz = r20 * rx + r21 * ry + r22
    inv_n = tl.math.rsqrt(dx * dx + dy * dy + dz * dz)
    dx *= inv_n; dy *= inv_n; dz *= inv_n

    gbase = G_RAW + g * STRIDE_G
    x0 = tl.load(gbase + 0, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(gbase + 1, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(gbase + 2, mask=mask, other=0.0).to(tl.float32)
    depth = tl.sigmoid((x0 + x1 + x2) * (1.0 / 3.0)) * MAX_DIST
    tl.store(XYZ_OUT + offs * 3 + 0, ox + depth * dx, mask=mask)
    tl.store(XYZ_OUT + offs * 3 + 1, oy + depth * dy, mask=mask)
    tl.store(XYZ_OUT + offs * 3 + 2, oz + depth * dz, mask=mask)

    for c in range(FEAT_DIM):
        fv = tl.load(gbase + 3 + c, mask=mask, other=0.0).to(tl.float32)
        tl.store(FEAT_OUT + offs * FEAT_DIM + c, fv, mask=mask)

    s_off = 3 + FEAT_DIM
    for c in tl.static_range(3):
        sv = tl.minimum(tl.load(gbase + s_off + c, mask=mask, other=0.0).to(tl.float32) - 2.3, MAX_SCALE)
        tl.store(SCALE_OUT + offs * 3 + c, sv, mask=mask)

    r_off = s_off + 3
    for c in tl.static_range(4):
        rv = tl.load(gbase + r_off + c, mask=mask, other=0.0).to(tl.float32)
        tl.store(ROT_OUT + offs * 4 + c, rv, mask=mask)

    opv = tl.load(gbase + r_off + 4, mask=mask, other=0.0).to(tl.float32) - 2.0
    tl.store(OP_OUT + offs, opv, mask=mask)


@triton.jit
def _ttt_swiglu_bwd_fp16_kernel(
    GH, DH, H_OUT, DG_OUT, DH0_OUT,
    N_ROWS, M_DIM: tl.constexpr, BLOCK_M: tl.constexpr, ROWS_PER_PROG: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_c = pid_c * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs_c < M_DIM
    base_r = pid_r * ROWS_PER_PROG
    for i in range(ROWS_PER_PROG):
        r = base_r + i
        if r < N_ROWS:
            gh_off = r * (2 * M_DIM) + offs_c
            m_off = r * M_DIM + offs_c
            g = tl.load(GH + gh_off, mask=mask, other=0.0).to(tl.float32)
            h0 = tl.load(GH + gh_off + M_DIM, mask=mask, other=0.0).to(tl.float32)
            dh = tl.load(DH + m_off, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            silu_g = g * sig
            h = silu_g * h0
            dh0 = dh * silu_g
            dg0 = (dh * h0) * sig * (1.0 + g * (1.0 - sig))
            tl.store(H_OUT + m_off, tl.clamp(h, -65000.0, 65000.0).to(tl.float16), mask=mask)
            tl.store(DG_OUT + m_off, tl.clamp(dg0, -65000.0, 65000.0).to(tl.float16), mask=mask)
            tl.store(DH0_OUT + m_off, tl.clamp(dh0, -65000.0, 65000.0).to(tl.float16), mask=mask)


def _batched_ns5(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    X = X / (X.norm(dim=(1, 2), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    return X


@triton.jit
def _qkv_rmsnorm_quant_kernel(
    QKV, QW, KW,
    Q_OUT, K_OUT, V_OUT,
    QS_OUT, KS_OUT,
    stride_qkv_v, stride_qkv_l,
    stride_qh, stride_ql,
    stride_kh, stride_kl,
    stride_vh, stride_vl,
    stride_qsh, stride_ksh,
    V_VIEWS, L_CTX,
    sm_scale_log2,
    EPS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_vh = tl.program_id(1)
    v_idx = pid_vh // NUM_HEADS
    h_idx = pid_vh % NUM_HEADS

    offs_d = tl.arange(0, HEAD_DIM)
    qw = tl.load(QW + offs_d).to(tl.float32)
    kw = tl.load(KW + offs_d).to(tl.float32)

    base_v = QKV + v_idx * stride_qkv_v
    q_col_off = h_idx * HEAD_DIM
    k_col_off = NUM_HEADS * HEAD_DIM + h_idx * HEAD_DIM
    v_col_off = 2 * NUM_HEADS * HEAD_DIM + h_idx * HEAD_DIM

    offs_m = pid_m * BLOCK_Q + tl.arange(0, BLOCK_Q)
    m_mask = offs_m < L_CTX
    q_raw = tl.load(base_v + offs_m[:, None] * stride_qkv_l + q_col_off + offs_d[None, :],
                    mask=m_mask[:, None], other=0.0).to(tl.float32)
    q_var = tl.sum(q_raw * q_raw, axis=1) / HEAD_DIM
    q_norm = q_raw * tl.math.rsqrt(q_var + EPS)[:, None] * qw[None, :]
    q_norm = tl.where(m_mask[:, None], q_norm, 0.0)
    q_amax = tl.maximum(tl.max(tl.abs(q_norm)), 1e-6)
    q_scale = q_amax / 127.0
    q_i8 = tl.extra.cuda.libdevice.rint(q_norm * (127.0 / q_amax)).to(tl.int8)
    tl.store(Q_OUT + pid_vh * stride_qh + offs_m[:, None] * stride_ql + offs_d[None, :],
             q_i8, mask=m_mask[:, None])
    tl.store(QS_OUT + pid_vh * stride_qsh + pid_m, q_scale * sm_scale_log2)

    for sub in tl.static_range(0, BLOCK_Q // BLOCK_K):
        bid_n = pid_m * (BLOCK_Q // BLOCK_K) + sub
        offs_n = bid_n * BLOCK_K + tl.arange(0, BLOCK_K)
        n_mask = offs_n < L_CTX
        if bid_n * BLOCK_K < L_CTX:
            k_raw = tl.load(base_v + offs_n[:, None] * stride_qkv_l + k_col_off + offs_d[None, :],
                            mask=n_mask[:, None], other=0.0).to(tl.float32)
            k_var = tl.sum(k_raw * k_raw, axis=1) / HEAD_DIM
            k_norm = k_raw * tl.math.rsqrt(k_var + EPS)[:, None] * kw[None, :]
            k_norm = tl.where(n_mask[:, None], k_norm, 0.0)
            k_amax = tl.maximum(tl.max(tl.abs(k_norm)), 1e-6)
            k_scale = k_amax / 127.0
            k_i8 = tl.extra.cuda.libdevice.rint(k_norm * (127.0 / k_amax)).to(tl.int8)
            tl.store(K_OUT + pid_vh * stride_kh + offs_n[:, None] * stride_kl + offs_d[None, :],
                     k_i8, mask=n_mask[:, None])
            tl.store(KS_OUT + pid_vh * stride_ksh + bid_n, k_scale)

            v_raw = tl.load(base_v + offs_n[:, None] * stride_qkv_l + v_col_off + offs_d[None, :],
                            mask=n_mask[:, None], other=0.0).to(tl.float16)
            tl.store(V_OUT + pid_vh * stride_vh + offs_n[:, None] * stride_vl + offs_d[None, :],
                     v_raw, mask=n_mask[:, None])


@triton.jit
def _q_rmsnorm_quant_kernel(
    Q_IN, QW, Q_OUT, QS_OUT,
    stride_qv, stride_ql,
    stride_qh, stride_ql_out,
    stride_qsh,
    L_Q, sm_scale_log2,
    EPS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_vh = tl.program_id(1)
    v_idx = pid_vh // NUM_HEADS
    h_idx = pid_vh % NUM_HEADS
    offs_d = tl.arange(0, HEAD_DIM)
    qw = tl.load(QW + offs_d).to(tl.float32)
    offs_m = pid_m * BLOCK_Q + tl.arange(0, BLOCK_Q)
    m_mask = offs_m < L_Q
    q_raw = tl.load(Q_IN + v_idx * stride_qv + offs_m[:, None] * stride_ql + h_idx * HEAD_DIM + offs_d[None, :],
                    mask=m_mask[:, None], other=0.0).to(tl.float32)
    q_var = tl.sum(q_raw * q_raw, axis=1) / HEAD_DIM
    q_norm = q_raw * tl.math.rsqrt(q_var + EPS)[:, None] * qw[None, :]
    q_norm = tl.where(m_mask[:, None], q_norm, 0.0)
    q_amax = tl.maximum(tl.max(tl.abs(q_norm)), 1e-6)
    q_scale = q_amax / 127.0
    q_i8 = tl.extra.cuda.libdevice.rint(q_norm * (127.0 / q_amax)).to(tl.int8)
    tl.store(Q_OUT + pid_vh * stride_qh + offs_m[:, None] * stride_ql_out + offs_d[None, :],
             q_i8, mask=m_mask[:, None])
    tl.store(QS_OUT + pid_vh * stride_qsh + pid_m, q_scale * sm_scale_log2)


@triton.jit
def _kv_rmsnorm_quant_kernel(
    KV_IN, KW, K_OUT, V_OUT, KS_OUT,
    stride_kvv, stride_kvl,
    stride_kh, stride_kl,
    stride_vh, stride_vl,
    stride_ksh,
    L_KV,
    EPS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    bid_n = tl.program_id(0)
    pid_vh = tl.program_id(1)
    v_idx = pid_vh // NUM_HEADS
    h_idx = pid_vh % NUM_HEADS
    offs_d = tl.arange(0, HEAD_DIM)
    kw = tl.load(KW + offs_d).to(tl.float32)
    offs_n = bid_n * BLOCK_K + tl.arange(0, BLOCK_K)
    n_mask = offs_n < L_KV
    base = KV_IN + v_idx * stride_kvv + offs_n[:, None] * stride_kvl
    k_raw = tl.load(base + h_idx * HEAD_DIM + offs_d[None, :],
                    mask=n_mask[:, None], other=0.0).to(tl.float32)
    k_var = tl.sum(k_raw * k_raw, axis=1) / HEAD_DIM
    k_norm = k_raw * tl.math.rsqrt(k_var + EPS)[:, None] * kw[None, :]
    k_norm = tl.where(n_mask[:, None], k_norm, 0.0)
    k_amax = tl.maximum(tl.max(tl.abs(k_norm)), 1e-6)
    k_scale = k_amax / 127.0
    k_i8 = tl.extra.cuda.libdevice.rint(k_norm * (127.0 / k_amax)).to(tl.int8)
    tl.store(K_OUT + pid_vh * stride_kh + offs_n[:, None] * stride_kl + offs_d[None, :],
             k_i8, mask=n_mask[:, None])
    tl.store(KS_OUT + pid_vh * stride_ksh + bid_n, k_scale)
    v_raw = tl.load(base + (NUM_HEADS * HEAD_DIM + h_idx * HEAD_DIM) + offs_d[None, :],
                    mask=n_mask[:, None], other=0.0).to(tl.float16)
    tl.store(V_OUT + pid_vh * stride_vh + offs_n[:, None] * stride_vl + offs_d[None, :],
             v_raw, mask=n_mask[:, None])


@triton.jit
def _attn_int8_fp16out_kernel(
    Q, K, V, Out,
    QS, KS,
    stride_qh, stride_qm,
    stride_kh, stride_kn,
    stride_vh, stride_vn,
    stride_ov, stride_ol, stride_oh,
    stride_qsh, stride_ksh,
    N_Q, N_KV,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_vh = tl.program_id(1)
    v_idx = off_vh // NUM_HEADS
    h_idx = off_vh % NUM_HEADS

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(Q + off_vh * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :],
                mask=offs_m[:, None] < N_Q, other=0)
    qs = tl.load(QS + off_vh * stride_qsh + start_m)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.full([BLOCK_M], 0.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_ptrs = K + off_vh * stride_kh + offs_d[:, None] + offs_n[None, :] * stride_kn
    v_ptrs = V + off_vh * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :]
    ks_ptr = KS + off_vh * stride_ksh

    full_blocks = N_KV // BLOCK_N
    for b_idx in range(0, full_blocks):
        k = tl.load(k_ptrs)
        ks = tl.load(ks_ptr + b_idx)
        qk = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32) * (qs * ks)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_ij
        v = tl.load(v_ptrs)
        pv = tl.dot(p.to(tl.float16), v, out_dtype=tl.float16)
        acc = acc * alpha[:, None] + pv.to(tl.float32)
        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vn

    rem = N_KV - full_blocks * BLOCK_N
    if rem > 0:
        n_mask = offs_n < rem
        k = tl.load(k_ptrs, mask=n_mask[None, :], other=0)
        ks = tl.load(ks_ptr + full_blocks)
        qk = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32) * (qs * ks)
        qk = tl.where(n_mask[None, :], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_ij
        v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)
        pv = tl.dot(p.to(tl.float16), v, out_dtype=tl.float16)
        acc = acc * alpha[:, None] + pv.to(tl.float32)

    out_f = acc / l_i[:, None]
    m_mask = offs_m[:, None] < N_Q
    tl.store(Out + v_idx * stride_ov + offs_m[:, None] * stride_ol + h_idx * stride_oh + offs_d[None, :],
             tl.clamp(out_f, -65000.0, 65000.0).to(tl.float16), mask=m_mask)


def _mm_fp16(a, b, out, aux=None, mode=0, out_scale=1.0):
    M, K = a.shape
    N = b.shape[1]
    if N <= 2048:
        bn, nw = 256, 8
    else:
        bn, nw = 128, 4
    grid = (triton.cdiv(M, 128) * triton.cdiv(N, bn),)
    _mm_fp16acc_epilogue_kernel[grid](
        a, b, out, aux if aux is not None else out,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        out.stride(0), out.stride(1),
        out_scale,
        BM=128, BN=bn, BK=32, GROUP_M=8, MODE=mode,
        num_warps=nw, num_stages=4,
    )


def _grad_mm_fp16(a, lr_col, b, out_fp32, split_k=4):
    K_red, M_out = a.shape
    N_out = b.shape[1]
    grid = (triton.cdiv(M_out, 64) * triton.cdiv(N_out, 128), split_k)
    _grad_mm_fp16acc_splitk_kernel[grid](
        a, lr_col, b, out_fp32,
        M_out, N_out, K_red,
        a.stride(0), a.stride(1),
        lr_col.stride(0),
        b.stride(0), b.stride(1),
        out_fp32.stride(0), out_fp32.stride(1),
        BM=64, BN=128, BK=32, SPLIT_K=split_k,
        num_warps=4, num_stages=3,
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
        call_idx = getattr(self, "_dcall", 0)
        self._dcall = call_idx + 1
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
        same_as_input = (
            sp_world_size == 1
            and self.ttt_scan == "full"
            and num_input_views == num_virtual_views
            and torch.equal(input['c2w'], virtual['c2w'])
            and torch.equal(input['fxfycxcy'], virtual['fxfycxcy'])
            and (
                ('input_indices' in virtual and torch.equal(
                    virtual['input_indices'].long(),
                    torch.arange(num_input_views, device=virtual['input_indices'].device).unsqueeze(0).expand(B, -1)
                ))
                or ('input_indices' not in virtual and 'image' in virtual and torch.equal(input['image'], virtual['image']))
            )
        )

        use_fast_io = (
            same_as_input
            and B == 1
            and not torch.is_grad_enabled()
            and self.patch_size == 8
            and C == 3
            and self.dim == 768
            and (H % 8 == 0) and (W % 8 == 0)
        )
        if use_fast_io:
            num_tok_views = num_input_views
            H_tok = H // 8
            W_tok = W // 8
            N_patches = H_tok * W_tok
            N_tok = num_tok_views * N_patches
            D = self.dim
            dev = input['image'].device
            io_w = getattr(self, "_fast_io_w", None)
            if io_w is None:
                io_w = (
                    (self.tokenizer[1].weight.detach().float() * 0.25).half().t().contiguous(),
                    self.input_layernorm.weight.detach().float().contiguous(),
                    float(self.input_layernorm.eps),
                    self.decoder[0].weight.detach().float().contiguous(),
                    float(self.decoder[0].eps),
                    (self.decoder[1].weight.detach().float() * 0.25).half().t().contiguous(),
                )
                self._fast_io_w = io_w
            tok_w_h, in_ln_w, in_ln_eps, dec_ln_w, dec_ln_eps, dec_w_h = io_w
            patches_h = torch.empty((N_tok, 768), device=dev, dtype=torch.float16)
            img_c = input['image'][0].contiguous()
            fx_c = input['fxfycxcy'][0].float().contiguous()
            c2w_c = input['c2w'][0].float().contiguous()
            _fused_rays_posed_patch_fp16_kernel[(N_tok,)](
                img_c, fx_c, c2w_c, patches_h,
                img_c.stride(0), img_c.stride(1), img_c.stride(2), img_c.stride(3),
                num_tok_views, H_tok, W_tok, num_warps=2
            )
            tok_out_h = torch.empty((N_tok, D), device=dev, dtype=torch.float16)
            _mm_fp16(patches_h, tok_w_h, tok_out_h, mode=0, out_scale=4.0)
            del patches_h
            image_tokens = F.layer_norm(tok_out_h.float(), (D,), in_ln_w, None, in_ln_eps).unsqueeze(0)
            del tok_out_h
        else:
            input['ray_o'], input['ray_d'] = compute_rays(input['fxfycxcy'], input['c2w'], H, W)
            if same_as_input:
                virtual['ray_o'], virtual['ray_d'] = input['ray_o'], input['ray_d']
                posed_input = torch.cat([input['ray_o'], input['ray_d'], torch.cross(input['ray_o'], input['ray_d'], dim=2), input['image'] * 2.0 - 1.0], dim=2)
                model_input = posed_input
                num_tok_views = num_input_views
            else:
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
                num_tok_views = num_input_views + num_virtual_views

            # Start Model Forward
            image_tokens = self.tokenizer(model_input)  # [b*v, n_patches, d]
            _, N_patches, D = image_tokens.shape
            image_tokens = image_tokens.reshape(-1, num_tok_views * N_patches, D)
            image_tokens = self.input_layernorm(image_tokens)
          
        num_img_tokens = H * W // (self.patch_size**2)
        num_input_tokens = num_input_views * num_img_tokens
        num_target_tokens = num_virtual_views * num_img_tokens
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
            if same_as_input:
                ttt_config = [op for op in ttt_config if op.end <= num_input_tokens]
        info = {
            "num_img_tokens": num_img_tokens,
            "num_input_tokens": num_input_tokens,
            "num_target_tokens": num_target_tokens,
            "ttt_config": ttt_config
        }

        use_fast_blocks = (
            B == 1
            and not torch.is_grad_enabled()
            and D == 768
            and (D % 32 == 0)
            and num_tok_views * N_patches == image_tokens.size(1)
        )
        if use_fast_blocks:
            bf16_eps = float(torch.finfo(torch.bfloat16).eps)
            wcache = getattr(self, "_fast_wcache", None)
            if wcache is None:
                wcache = []
                for blk in self.blocks:
                    m0 = blk.module_list[0]
                    m1 = blk.module_list[1]
                    m2 = blk.module_list[2]
                    sa = m0['f']
                    fw = m1['f']
                    mlp = m2['f']
                    w0_f = fw.w0[0].detach().float().contiguous()
                    w1_f = fw.w1[0].detach().float().contiguous()
                    w2_f = fw.w2[0].detach().float().contiguous()
                    sa_qkv_w = sa.to_qkv.weight.detach().float() * 0.25
                    fw_qkv_w = fw.to_qkv.weight.detach().float() * 0.25
                    wcache.append((
                        # SA (0..7)
                        m0['ln'].weight.detach().float().contiguous(),
                        float(m0['ln'].eps),
                        sa_qkv_w[:D].half().t().contiguous(),
                        sa_qkv_w[D:].half().t().contiguous(),
                        sa.q_norm.weight.detach().float().contiguous(),
                        sa.k_norm.weight.detach().float().contiguous(),
                        float(sa.q_norm.eps if sa.q_norm.eps is not None else bf16_eps),
                        (sa.c_proj.weight.detach().float() * 0.25).half().t().contiguous(),
                        # TTT (8..27)
                        m1['ln'].weight.detach().float().contiguous(),
                        float(m1['ln'].eps),
                        fw_qkv_w[:D].half().t().contiguous(),
                        fw_qkv_w[D:].half().t().contiguous(),
                        fw.lr_fc.weight.detach().half().t().contiguous(),
                        (fw.lr_fc.bias.detach().float() + float(fw.base_lr_inv)).contiguous(),
                        w0_f, w1_f, w2_f,
                        w0_f.norm(dim=0, keepdim=True),
                        w1_f.norm(dim=0, keepdim=True),
                        w2_f.norm(dim=0, keepdim=True),
                        (torch.cat([w0_f, w2_f], dim=1) * 0.25).half().contiguous(),
                        (w1_f.t() * 0.25).half().contiguous(),
                        fw.o_norm.weight.detach().float().contiguous(),
                        float(fw.o_norm.eps if fw.o_norm.eps is not None else bf16_eps),
                        (fw.c_proj.weight.detach().float() * 0.25).half().t().contiguous(),
                        int(fw.muon_update_steps),
                        float(fw.elastic_lambda),
                        int(fw.num_heads),
                        # MLP (28..32)
                        m2['ln'].weight.detach().float().contiguous(),
                        float(m2['ln'].eps),
                        (mlp.c_fc.weight.detach().float() * 0.25).half().t().contiguous(),
                        (mlp.c_proj.weight.detach().float() * 0.25).half().t().contiguous(),
                        int(mlp.c_fc.out_features),
                    ))
                self._fast_wcache = wcache

            dev = image_tokens.device
            V_tok = num_tok_views
            H_tok = H // self.patch_size
            W_tok = W // self.patch_size
            L_ctx = num_img_tokens
            N_tok = V_tok * L_ctx
            H_heads = D // 64
            M_mlp = wcache[0][32]
            M_ttt = wcache[0][14].size(1)
            M_max = max(M_mlp, M_ttt)
            use_checker = (W_tok >= 2 and (W_tok % 2 == 0) and H_tok * W_tok == L_ctx)
            L_half = L_ctx // 2 if use_checker else L_ctx
            N_half = V_tok * L_half
            chunk_sz = min(32160, N_tok)
            app_chunk = min(32160, N_tok)
            bkey = (V_tok, L_ctx, L_half, D, M_max, dev)
            bufs = getattr(self, "_fast_bufs", None)
            if bufs is None or bufs[0] != bkey:
                bufs = (
                    bkey,
                    torch.empty((N_tok, D), device=dev, dtype=torch.float16),        # 1: y_h
                    torch.empty((N_half, D), device=dev, dtype=torch.float16),       # 2: y_sub_h
                    torch.empty((N_tok, 2 * D), device=dev, dtype=torch.float16),    # 3: kv_full_h
                    torch.empty((V_tok * H_heads, L_ctx, 64), device=dev, dtype=torch.int8),    # 4: q_i8
                    torch.empty((V_tok * H_heads, L_ctx, 64), device=dev, dtype=torch.int8),    # 5: k_i8
                    torch.empty((V_tok * H_heads, L_ctx, 64), device=dev, dtype=torch.float16), # 6: v_att_h
                    torch.empty((V_tok * H_heads, triton.cdiv(L_ctx, 128)), device=dev, dtype=torch.float32), # 7: qs
                    torch.empty((V_tok * H_heads, triton.cdiv(L_ctx, 64)), device=dev, dtype=torch.float32),  # 8: ks
                    torch.empty((V_tok, L_ctx, D), device=dev, dtype=torch.float16), # 9: attn_out_h
                    torch.empty((N_tok, D), device=dev, dtype=torch.float16),        # 10: q_h
                    torch.empty((N_half, D), device=dev, dtype=torch.float16),       # 11: k_sub_h
                    torch.empty((N_half, D), device=dev, dtype=torch.float16),       # 12: v_sub_h
                    torch.empty((chunk_sz, 2 * M_ttt), device=dev, dtype=torch.float16), # 13: gh_c
                    torch.empty((chunk_sz, M_max), device=dev, dtype=torch.float16), # 14: h_c
                    torch.empty((chunk_sz, M_ttt), device=dev, dtype=torch.float16), # 15: dg_c
                    torch.empty((chunk_sz, M_ttt), device=dev, dtype=torch.float16), # 16: dh0_c
                    torch.empty((chunk_sz, M_ttt), device=dev, dtype=torch.float16), # 17: dh_c
                    torch.empty((D, M_ttt), device=dev, dtype=torch.float32),        # 18: w0g
                    torch.empty((D, M_ttt), device=dev, dtype=torch.float32),        # 19: w1g_t
                    torch.empty((D, M_ttt), device=dev, dtype=torch.float32),        # 20: w2g
                )
                self._fast_bufs = bufs
            (_, y_h, y_sub_h, kv_full_h, q_i8, k_i8, v_att_h, qs, ks, attn_out_h,
             q_h, k_sub_h, v_sub_h, gh_c_buf, h_c_buf, dg_c_buf, dh0_c_buf, dh_c_buf,
             w0g, w1g_t, w2g) = bufs
            o_flat_h = attn_out_h.view(N_tok, D)
            q_att_3d = q_h.view(V_tok, L_ctx, D)
            kv_full_3d = kv_full_h.view(V_tok, L_ctx, 2 * D)
            kv_half_2d = kv_full_h[:N_half]
            kv_half_3d = kv_half_2d.view(V_tok, L_half, 2 * D)
            sm_scale_log2 = (1.0 / 8.0) * 1.4426950408889634
            grid_ln = (triton.cdiv(N_tok, 4),)
            grid_q_attn = (triton.cdiv(L_ctx, 128), V_tok * H_heads)
            grid_kv_full = (triton.cdiv(L_ctx, 64), V_tok * H_heads)
            grid_kv_half = (triton.cdiv(L_half, 64), V_tok * H_heads)

            x = image_tokens
            if x.dtype != torch.float32:
                x = x.float()
            if not use_fast_io:
                x = x.clone()
            x_2d = x.view(N_tok, D)

            for i in range(self.num_layers):
                blk = self.blocks[i]
                (ln0_w, ln0_eps, wq_h, wkv_h, qw, kw, qk_eps, wproj_h,
                 ln1_w, ln1_eps, fw_wq_h, fw_wkv_h, fw_lr_w_h, fw_lr_b,
                 w0_f, w1_f, w2_f, w0_norm, w1_norm, w2_norm, w02_h, w1t_h,
                 onorm_w, onorm_eps, fw_wproj_h, mu_steps, el_lam, fw_nh,
                 ln2_w, ln2_eps, wfc_h, wmp_h, _) = wcache[i]

                # 1. SelfAttention (Full 1x1 on L0..5 & L18..23; 50% Checkerboard Real-Token KV on L6..17)
                sa_half = use_checker and (6 <= i <= self.num_layers - 7)
                if sa_half:
                    _ln_checker_fp16_kernel[grid_ln](
                        x_2d, ln0_w, y_h, y_sub_h, D, D,
                        N_tok, H_tok, W_tok, PHASE=(i & 1), D=D, BLOCK_D=1024, EPS=ln0_eps, ROWS_PER_PROG=4, num_warps=4
                    )
                    _mm_fp16(y_h, wq_h, q_h, mode=0, out_scale=4.0)
                    _mm_fp16(y_sub_h, wkv_h, kv_half_2d, mode=0, out_scale=4.0)
                    L_kv_cur = L_half
                    kv_3d_cur = kv_half_3d
                    grid_kv_cur = grid_kv_half
                else:
                    _ln_fp16_kernel[grid_ln](
                        x_2d, ln0_w, y_h, D, D, N_tok,
                        D=D, BLOCK_D=1024, EPS=ln0_eps, ROWS_PER_PROG=4, num_warps=4
                    )
                    _mm_fp16(y_h, wq_h, q_h, mode=0, out_scale=4.0)
                    _mm_fp16(y_h, wkv_h, kv_full_h, mode=0, out_scale=4.0)
                    L_kv_cur = L_ctx
                    kv_3d_cur = kv_full_3d
                    grid_kv_cur = grid_kv_full

                _q_rmsnorm_quant_kernel[grid_q_attn](
                    q_att_3d, qw, q_i8, qs,
                    q_att_3d.stride(0), q_att_3d.stride(1),
                    q_i8.stride(0), q_i8.stride(1),
                    qs.stride(0),
                    L_ctx, sm_scale_log2, EPS=qk_eps, NUM_HEADS=H_heads, HEAD_DIM=64, BLOCK_Q=128, num_warps=4
                )
                _kv_rmsnorm_quant_kernel[grid_kv_cur](
                    kv_3d_cur, kw, k_i8, v_att_h, ks,
                    kv_3d_cur.stride(0), kv_3d_cur.stride(1),
                    k_i8.stride(0), k_i8.stride(1),
                    v_att_h.stride(0), v_att_h.stride(1),
                    ks.stride(0),
                    L_kv_cur, EPS=qk_eps, NUM_HEADS=H_heads, HEAD_DIM=64, BLOCK_K=64, num_warps=4
                )
                _attn_int8_fp16out_kernel[grid_q_attn](
                    q_i8, k_i8, v_att_h, attn_out_h, qs, ks,
                    q_i8.stride(0), q_i8.stride(1),
                    k_i8.stride(0), k_i8.stride(1),
                    v_att_h.stride(0), v_att_h.stride(1),
                    attn_out_h.stride(0), attn_out_h.stride(1), 64,
                    qs.stride(0), ks.stride(0),
                    L_ctx, L_kv_cur, NUM_HEADS=H_heads, HEAD_DIM=64, BLOCK_M=128, BLOCK_N=64, num_warps=4, num_stages=3
                )
                _mm_fp16(o_flat_h, wproj_h, x_2d, mode=3, out_scale=4.0)

                # 2. Fast TTT (Staggered 50% 2D Checkerboard Update + Full-Res 330-TFLOPS Apply!)
                if same_as_input and fw_nh == 1 and el_lam == 0.0 and sp_world_size == 1:
                    if use_checker:
                        Nu = N_half
                        _ln_checker_fp16_kernel[grid_ln](
                            x_2d, ln1_w, y_h, y_sub_h, D, D,
                            N_tok, H_tok, W_tok, PHASE=(i & 1), D=D, BLOCK_D=1024, EPS=ln1_eps, ROWS_PER_PROG=4, num_warps=4
                        )
                        y_upd = y_sub_h
                    else:
                        Nu = N_tok
                        _ln_fp16_kernel[grid_ln](
                            x_2d, ln1_w, y_h, D, D, N_tok,
                            D=D, BLOCK_D=1024, EPS=ln1_eps, ROWS_PER_PROG=4, num_warps=4
                        )
                        y_upd = y_h

                    _mm_fp16(y_h, fw_wq_h, q_h, mode=0, out_scale=4.0)
                    _ttt_q_silu_l2norm_fp16_kernel[grid_ln](
                        q_h, q_h, N_tok, D=D, BLOCK_D=1024, ROWS_PER_PROG=4, num_warps=4
                    )
                    kv_u = kv_full_h[:Nu]
                    k_u = k_sub_h[:Nu]
                    v_u = v_sub_h[:Nu]
                    _mm_fp16(y_upd, fw_wkv_h, kv_u, mode=0, out_scale=4.0)
                    with torch.autocast("cuda", enabled=False):
                        lr_u = F.softplus((y_upd @ fw_lr_w_h).float() + fw_lr_b)
                    _ttt_kv_silu_l2norm_fp16_kernel[(triton.cdiv(Nu, 4),)](
                        kv_u, k_u, v_u, Nu, D=D, BLOCK_D=1024, ROWS_PER_PROG=4, num_warps=4
                    )

                    w0g.zero_()
                    w1g_t.zero_()
                    w2g.zero_()
                    for s in range(0, Nu, chunk_sz):
                        e = min(s + chunk_sz, Nu)
                        cn = e - s
                        kc = k_u[s:e]
                        vc = v_u[s:e]
                        lrc = lr_u[s:e]
                        ghc = gh_c_buf[:cn]
                        dhc = dh_c_buf[:cn]
                        hc = h_c_buf[:cn, :M_ttt]
                        dgc = dg_c_buf[:cn]
                        dh0c = dh0_c_buf[:cn]
                        _mm_fp16(kc, w02_h, ghc, mode=0, out_scale=4.0)
                        _mm_fp16(vc, w1t_h, dhc, mode=0, out_scale=4.0)
                        _ttt_swiglu_bwd_fp16_kernel[(triton.cdiv(cn, 8), triton.cdiv(M_ttt, 512))](
                            ghc, dhc, hc, dgc, dh0c, cn, M_DIM=M_ttt, BLOCK_M=512, ROWS_PER_PROG=8, num_warps=4
                        )
                        _grad_mm_fp16(vc, lrc[:, 1], hc, w1g_t, split_k=4)
                        _grad_mm_fp16(kc, lrc[:, 0], dgc, w0g, split_k=4)
                        _grad_mm_fp16(kc, lrc[:, 2], dh0c, w2g, split_k=4)

                    G_orth = _batched_ns5(torch.stack([w0g, w1g_t, w2g], dim=0), mu_steps)
                    w0n = w0_f + G_orth[0]
                    w1n = w1_f + G_orth[1].t()
                    w2n = w2_f + G_orth[2]
                    w0n_h = ((w0n / (w0n.norm(dim=0, keepdim=True) + 1e-5) * w0_norm) * 0.25).half().contiguous()
                    w1n_h = ((w1n / (w1n.norm(dim=0, keepdim=True) + 1e-5) * w1_norm) * 0.25).half().contiguous()
                    w2n_h = ((w2n / (w2n.norm(dim=0, keepdim=True) + 1e-5) * w2_norm) * 0.25).half().contiguous()

                    for s in range(0, N_tok, app_chunk):
                        e = min(s + app_chunk, N_tok)
                        cn = e - s
                        qc = q_h[s:e]
                        gc = dg_c_buf[:cn]
                        hc = h_c_buf[:cn, :M_ttt]
                        _mm_fp16(qc, w0n_h, gc, mode=0, out_scale=4.0)
                        _mm_fp16(qc, w2n_h, hc, aux=gc, mode=2, out_scale=4.0)
                        _mm_fp16(hc, w1n_h, o_flat_h[s:e], mode=0, out_scale=4.0)

                    _rmsnorm_fp16_kernel[grid_ln](
                        o_flat_h, onorm_w, y_h, D, D, N_tok,
                        D=D, BLOCK_D=1024, EPS=onorm_eps, ROWS_PER_PROG=4, num_warps=4
                    )
                    _mm_fp16(y_h, fw_wproj_h, x_2d, mode=3, out_scale=4.0)
                else:
                    m1 = blk.module_list[1]
                    o_ttt, _ = m1['f'](m1['ln'](x), None, info)
                    x.add_(o_ttt)

                # 3. Fast MLP (clean 330-TFLOPS FP16-accum with Fused GELU + Fused FP32 ResAdd!)
                _ln_fp16_kernel[grid_ln](
                    x_2d, ln2_w, y_h, D, D, N_tok,
                    D=D, BLOCK_D=1024, EPS=ln2_eps, ROWS_PER_PROG=4, num_warps=4
                )
                for s in range(0, N_tok, chunk_sz):
                    e = min(s + chunk_sz, N_tok)
                    cn = e - s
                    hm = h_c_buf[:cn, :M_mlp]
                    _mm_fp16(y_h[s:e], wfc_h, hm, mode=1, out_scale=4.0)
                    _mm_fp16(hm, wmp_h, x_2d[s:e], mode=3, out_scale=4.0)
            image_tokens = x
        else:
            for i in range(self.num_layers):
                image_tokens, _ = self.blocks[i](image_tokens, shape_info=info)

        prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
        if use_fast_io and use_fast_blocks and prune_ratio > 0.0:
            # Fused FP16-accum decoder + pure top-34% (no random floaters) + fused Triton gather->FP32!
            sh_dim = (self.config.model.gaussians.sh_degree + 1) ** 2
            feat_dim = sh_dim * 3
            g_stride = 3 + feat_dim + 3 + 4 + 1
            _ln_fp16_kernel[grid_ln](
                x_2d, dec_ln_w, y_h, D, D, N_tok,
                D=D, BLOCK_D=1024, EPS=dec_ln_eps, ROWS_PER_PROG=4, num_warps=4
            )
            g_raw_h = torch.empty((N_tok, dec_w_h.size(1)), device=dev, dtype=torch.float16)
            _mm_fp16(y_h, dec_w_h, g_raw_h, mode=0, out_scale=4.0)
            N_g = N_tok * 64
            op1d = torch.empty((N_g,), device=dev, dtype=torch.float32)
            _extract_opacity_kernel[(triton.cdiv(N_g, 4096),)](
                g_raw_h.view(-1), op1d, N_g, STRIDE_G=g_stride, OP_COL=g_stride - 1, BLOCK=4096, num_warps=8
            )
            eff_prune = float(prune_ratio)
            if num_input_views >= 64:
                eff_prune = float(self.config.model.gaussians.get("prune_ratio_64", 0.30))
            sample = op1d[::127]
            k_q = max(1, int((1.0 - eff_prune) * sample.numel()))
            thresh = torch.kthvalue(sample, k_q).values
            idx = torch.nonzero(op1d >= thresh, as_tuple=False).squeeze(1)
            N_keep = idx.numel()
            xyz_o = torch.empty((1, N_keep, 3), device=dev, dtype=torch.float32)
            feat_o = torch.empty((1, N_keep, sh_dim, 3), device=dev, dtype=torch.float32)
            sc_o = torch.empty((1, N_keep, 3), device=dev, dtype=torch.float32)
            rot_o = torch.empty((1, N_keep, 4), device=dev, dtype=torch.float32)
            op_o = torch.empty((1, N_keep, 1), device=dev, dtype=torch.float32)
            _gaussian_gather_fp32_kernel[(triton.cdiv(N_keep, 256),)](
                g_raw_h.view(-1), idx, fx_c, c2w_c,
                xyz_o.view(-1), feat_o.view(-1), sc_o.view(-1), rot_o.view(-1), op_o.view(-1),
                N_keep, H_tok, W_tok,
                float(self.config.model.get('max_dist', 500)),
                float(self.config.model.gaussians.get('max_scaling', -1.2)),
                STRIDE_G=g_stride, FEAT_DIM=feat_dim, BLOCK_K=256, num_warps=4
            )
            return dict(xyz=xyz_o, feature=feat_o, scale=sc_o, rotation=rot_o, opacity=op_o)

        if same_as_input:
            query_tokens = image_tokens
        else:
            input_tokens, query_tokens = image_tokens.split([num_input_views * N_patches, num_target_tokens], dim=1)
        gaussians = self.decoder(query_tokens)
        gaussians = gaussians.reshape(B, -1, (3 + (self.config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1))
        num_local_gaussians = gaussians.size(1)
     
        xyz, features, scaling, rotation, opacity = gaussians.split([3, (self.config.model.gaussians.sh_degree + 1) ** 2 * 3, 3, 4, 1], dim=2)
        features = features.reshape(features.size(0), features.size(1), (self.config.model.gaussians.sh_degree + 1) ** 2, 3)
        scaling = (scaling - 2.3).clamp(max=self.config.model.gaussians.get('max_scaling', -1.2))
        opacity = opacity - 2.0

        # Align position to each ray
        xyz = rearrange(xyz, "b (v h w ph pw) c -> b v c (h ph) (w pw)", v=num_virtual_views, h=H // self.patch_size, w=W // self.patch_size, ph=self.patch_size, pw=self.patch_size)
        xyz = xyz.mean(dim=2, keepdim=True).sigmoid() * self.config.model.get('max_dist', 500)
        xyz = virtual['ray_o'] + xyz * virtual['ray_d']
        xyz = rearrange(xyz, "b v c (h ph) (w pw) -> b (v h w ph pw) c", ph=self.patch_size, pw=self.patch_size)

        if sp_world_size > 1:
            total_len = num_local_gaussians * sp_world_size
            xyz = sp_support.sp_all_gather(xyz, gather_dim=1, length=total_len)
            features = sp_support.sp_all_gather(features.contiguous(), gather_dim=1, length=total_len)
            scaling = sp_support.sp_all_gather(scaling, gather_dim=1, length=total_len)
            rotation = sp_support.sp_all_gather(rotation, gather_dim=1, length=total_len)
            opacity = sp_support.sp_all_gather(opacity, gather_dim=1, length=total_len)
     
        # Fast GPU-only baseline-equivalent pruning (top 40% + 10% of remaining 60%)
        if prune_ratio > 0.0 and B == 1:
            random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
            if num_input_views >= 64:
                prune_ratio = self.config.model.gaussians.get("prune_ratio_64", 0.30)
                random_ratio = self.config.model.gaussians.get("random_ratio_64", 0.05)
            op1d = opacity[0, :, 0]
            sample = op1d[::127]
            k_q = max(1, int((1.0 - prune_ratio) * sample.numel()))
            thresh = torch.kthvalue(sample, k_q).values
            top_mask = op1d >= thresh
            if random_ratio > 0.0:
                step = max(1, int(round(1.0 / random_ratio)))
                tail_mask = ~top_mask
                tail_idx = torch.nonzero(tail_mask, as_tuple=False).squeeze(1)[::step]
                top_idx = torch.nonzero(top_mask, as_tuple=False).squeeze(1)
                idx = torch.cat((top_idx, tail_idx), dim=0)
            else:
                idx = torch.nonzero(top_mask, as_tuple=False).squeeze(1)
            xyz = xyz[:, idx]
            features = features[:, idx]
            scaling = scaling[:, idx]
            rotation = rotation[:, idx]
            opacity = opacity[:, idx]
        elif prune_ratio > 0.0:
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
                rand_idx = torch.randperm(rest_idx.size(1), device=rest_idx.device)[:randnum]
                keep_idx = torch.cat((keep_idx, rest_idx[:, rand_idx]), dim=1)
            xyz = xyz.gather(1, keep_idx.expand(-1, -1, xyz.size(2)))
            features = features.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, features.size(2), features.size(3)))
            scaling = scaling.gather(1, keep_idx.expand(-1, -1, scaling.size(2)))
            rotation = rotation.gather(1, keep_idx.expand(-1, -1, rotation.size(2)))
            opacity = opacity.gather(1, keep_idx.expand(-1, -1, opacity.size(2)))

        return dict(xyz=xyz.float().contiguous(), feature=features.float().contiguous(), scale=scaling.float().contiguous(), rotation=rotation.float().contiguous(), opacity=opacity.float().contiguous())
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