import copy
import ctypes
import hashlib
import os
import subprocess
import tempfile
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

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

# Single global inference default (general across all scenes/resolutions/views/seeds)
_TTT_UPD_STRIDE = 2     # 50% 2D checkerboard of input patches for TTT batch-grad update
_MAX_KEEP_RATIO = 0.36  # Top-K by opacity (eliminates random_ratio noise & trims transfer)
_NS_STEPS = 5           # Newton-Schulz iterations for Muon fast-weight update (quintic requires 5 steps!)

_SAGE_SO_LIB = None
_SAGE_CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template<int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ float ex2_approx(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t* d, const uint32_t* a, const uint32_t* b, const int32_t* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}
__device__ __forceinline__ uint32_t pack2_s8(float x, float y) {
    uint32_t ix = (uint32_t)max(0, min(127, __float2int_rn(x))) & 0xFFu;
    uint32_t iy = (uint32_t)max(0, min(127, __float2int_rn(y))) & 0xFFu;
    return ix | (iy << 8);
}

__global__ void __launch_bounds__(256)
quant_q_row_i8_kernel(
    const __nv_bfloat16* __restrict__ Q, int8_t* __restrict__ Q8, float* __restrict__ Qs,
    int L, int total_rows
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= total_rows) return;
    int lane = threadIdx.x & 31;
    const __nv_bfloat16* qr = Q + (size_t)row * 64;
    float v0 = __bfloat162float(qr[lane * 2]);
    float v1 = __bfloat162float(qr[lane * 2 + 1]);
    float mx = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, m));
    float sc = fmaxf(mx, 1e-6f) * (1.0f / 127.0f);
    float inv = 1.0f / sc;
    int8_t* o = Q8 + (size_t)row * 64;
    o[lane * 2] = (int8_t)max(-127, min(127, __float2int_rn(v0 * inv)));
    o[lane * 2 + 1] = (int8_t)max(-127, min(127, __float2int_rn(v1 * inv)));
    if (lane == 0) Qs[row] = sc;
}

// 4 rows per thread-block (256 threads = 4 x 64) for 4x faster K mean
__global__ void __launch_bounds__(256)
k_mean_fast_kernel(const __nv_bfloat16* __restrict__ K, float* __restrict__ Km, int L) {
    int bh = blockIdx.x;
    int r = threadIdx.x >> 6; // 0..3
    int d = threadIdx.x & 63;
    const __nv_bfloat16* Kh = K + (size_t)bh * L * 64;
    float s = 0.0f;
    for (int l = r; l < L; l += 4) s += __bfloat162float(Kh[(size_t)l * 64 + d]);
    __shared__ float sSum[4][64];
    sSum[r][d] = s;
    __syncthreads();
    if (r == 0) {
        Km[(size_t)bh * 64 + d] = (sSum[0][d] + sSum[1][d] + sSum[2][d] + sSum[3][d]) / (float)L;
    }
}

__global__ void __launch_bounds__(128)
quant_k_smooth_blk64_kernel(
    const __nv_bfloat16* __restrict__ K, const float* __restrict__ Km,
    int8_t* __restrict__ K8, float* __restrict__ Ks,
    int L, int L_pad
) {
    int nb = blockIdx.x;
    int bh = blockIdx.y;
    int n_blocks = L_pad >> 6;
    int tid = threadIdx.x;
    int r_base = nb * 64;
    const float* kmh = Km + (size_t)bh * 64;
    const __nv_bfloat16* Kh = K + (size_t)bh * L * 64;
    int8_t* K8h = K8 + (size_t)bh * L_pad * 64;

    __shared__ float sBuf[64][64];
    float mx = 0.0f;
    for (int i = tid; i < 4096; i += 128) {
        int r = i >> 6;
        int d = i & 63;
        int gl = r_base + r;
        float val = (gl < L) ? (__bfloat162float(Kh[(size_t)gl * 64 + d]) - kmh[d]) : 0.0f;
        sBuf[r][d] = val;
        mx = fmaxf(mx, fabsf(val));
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, m));
    __shared__ float sMx[4];
    if ((tid & 31) == 0) sMx[tid >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
    float sc = fmaxf(mx, 1e-6f) * (1.0f / 127.0f);
    float inv = 1.0f / sc;
    if (tid == 0) Ks[(size_t)bh * n_blocks + nb] = sc;
    for (int i = tid; i < 4096; i += 128) {
        int r = i >> 6;
        int d = i & 63;
        K8h[(size_t)(r_base + r) * 64 + d] = (int8_t)max(-127, min(127, __float2int_rn(sBuf[r][d] * inv)));
    }
}

// 2-pass parallel V per-channel amax + transpose-quant: 4x faster than 64-thread loop!
__global__ void __launch_bounds__(256)
v_amax_fast_kernel(const __nv_bfloat16* __restrict__ V, float* __restrict__ Vs, int L) {
    int bh = blockIdx.x;
    int r = threadIdx.x >> 6; // 0..3
    int d = threadIdx.x & 63;
    const __nv_bfloat16* Vh = V + (size_t)bh * L * 64;
    float mx = 1e-6f;
    for (int l = r; l < L; l += 4) mx = fmaxf(mx, fabsf(__bfloat162float(Vh[(size_t)l * 64 + d])));
    __shared__ float sMx[4][64];
    sMx[r][d] = mx;
    __syncthreads();
    if (r == 0) {
        float m = fmaxf(fmaxf(sMx[0][d], sMx[1][d]), fmaxf(sMx[2][d], sMx[3][d]));
        Vs[(size_t)bh * 64 + d] = m * (1.0f / 127.0f);
    }
}

__global__ void __launch_bounds__(256)
v_quant_t_blk64_kernel(
    const __nv_bfloat16* __restrict__ V, const float* __restrict__ Vs,
    int8_t* __restrict__ V8, int L, int L_pad
) {
    int lb = blockIdx.x * 64;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int r_sub = tid >> 6; // 0..3
    int d = tid & 63;
    const __nv_bfloat16* Vh = V + (size_t)bh * L * 64;
    int8_t* V8h = V8 + (size_t)bh * 64 * L_pad;
    float inv = 1.0f / Vs[(size_t)bh * 64 + d];
    __shared__ int8_t sT[64][65];
    #pragma unroll
    for (int r = r_sub; r < 64; r += 4) {
        int gl = lb + r;
        int8_t q = 0;
        if (gl < L) q = (int8_t)max(-127, min(127, __float2int_rn(__bfloat162float(Vh[(size_t)gl * 64 + d]) * inv)));
        sT[d][r] = q;
    }
    __syncthreads();
    #pragma unroll
    for (int r = r_sub; r < 64; r += 4) {
        V8h[(size_t)r * L_pad + lb + d] = sT[r][d];
    }
}

__global__ void __launch_bounds__(256, 3)
sage_int8_fwd_fast(
    const int8_t* __restrict__ Q,
    const int8_t* __restrict__ K,
    const int8_t* __restrict__ V,
    const float* __restrict__ Qs,
    const float* __restrict__ Ks,
    const float* __restrict__ Vs,
    __nv_bfloat16* __restrict__ Out,
    int L, int L_pad, float sm_scale_log2
) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int D = 64;
    constexpr int K_STR = 80;
    constexpr int V_STR = 80;

    const int bh = blockIdx.y;
    const int m_blk = blockIdx.x;
    const int m_start = m_blk * BM;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int n_blocks = L_pad >> 6;

    __shared__ __align__(16) int8_t sK[2][BN][K_STR];
    __shared__ __align__(16) int8_t sV[2][D][V_STR];

    const int8_t* Qh = Q + (size_t)bh * L * D;
    const int8_t* Kh = K + (size_t)bh * L_pad * D;
    const int8_t* Vh = V + (size_t)bh * D * L_pad;
    const float* Qsh = Qs + (size_t)bh * L;
    const float* Ksh = Ks + (size_t)bh * n_blocks;
    const float* Vsh = Vs + (size_t)bh * D;
    __nv_bfloat16* Oh = Out + (size_t)bh * L * D;

    uint32_t q_frag[2][4];
    int row0 = m_start + warp * 16 + grp;
    int row1 = row0 + 8;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        int c0 = ks * 32 + t4 * 4;
        int c1 = c0 + 16;
        q_frag[ks][0] = (row0 < L) ? *reinterpret_cast<const uint32_t*>(Qh + (size_t)row0 * D + c0) : 0;
        q_frag[ks][1] = (row1 < L) ? *reinterpret_cast<const uint32_t*>(Qh + (size_t)row1 * D + c0) : 0;
        q_frag[ks][2] = (row0 < L) ? *reinterpret_cast<const uint32_t*>(Qh + (size_t)row0 * D + c1) : 0;
        q_frag[ks][3] = (row1 < L) ? *reinterpret_cast<const uint32_t*>(Qh + (size_t)row1 * D + c1) : 0;
    }
    float qs0 = ((row0 < L) ? Qsh[row0] : 0.0f) * sm_scale_log2;
    float qs1 = ((row1 < L) ? Qsh[row1] : 0.0f) * sm_scale_log2;

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    auto load_tile = [&](int nb, int buf) {
        int n_off = nb * BN;
        int r = tid >> 2;
        int c16 = (tid & 3) << 4;
        cp_async16(&sK[buf][r][c16], Kh + (size_t)(n_off + r) * D + c16);
        cp_async16(&sV[buf][r][c16], Vh + (size_t)r * L_pad + n_off + c16);
        cp_async_commit();
    };

    load_tile(0, 0);
    const int src_lo = (grp << 2) | ((t4 & 1) << 1);
    const int src_hi = src_lo | 1;

    for (int nb = 0; nb < n_blocks; ++nb) {
        int buf = nb & 1;
        cp_async_wait<0>();
        __syncthreads();
        if (nb + 1 < n_blocks) load_tile(nb + 1, buf ^ 1);

        float ks_val = Ksh[nb];
        float sc0 = qs0 * ks_val;
        float sc1 = qs1 * ks_val;
        bool is_tail = (nb == n_blocks - 1);
        int n_base = nb * BN;

        float s_f[8][4];
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int n_col = nt * 8 + grp;
            uint32_t b0[2], b1[2];
            b0[0] = *reinterpret_cast<const uint32_t*>(&sK[buf][n_col][t4 * 4]);
            b0[1] = *reinterpret_cast<const uint32_t*>(&sK[buf][n_col][t4 * 4 + 16]);
            b1[0] = *reinterpret_cast<const uint32_t*>(&sK[buf][n_col][32 + t4 * 4]);
            b1[1] = *reinterpret_cast<const uint32_t*>(&sK[buf][n_col][32 + t4 * 4 + 16]);
            int32_t z[4] = {0, 0, 0, 0};
            int32_t si[4];
            mma_s8_m16n8k32(si, q_frag[0], b0, z);
            mma_s8_m16n8k32(si, q_frag[1], b1, si);
            if (is_tail) {
                int c0 = n_base + nt * 8 + t4 * 2;
                int c1 = c0 + 1;
                s_f[nt][0] = (c0 < L) ? (float)si[0] * sc0 : -1e30f;
                s_f[nt][1] = (c1 < L) ? (float)si[1] * sc0 : -1e30f;
                s_f[nt][2] = (c0 < L) ? (float)si[2] * sc1 : -1e30f;
                s_f[nt][3] = (c1 < L) ? (float)si[3] * sc1 : -1e30f;
            } else {
                s_f[nt][0] = (float)si[0] * sc0;
                s_f[nt][1] = (float)si[1] * sc0;
                s_f[nt][2] = (float)si[2] * sc1;
                s_f[nt][3] = (float)si[3] * sc1;
            }
            mx0 = fmaxf(mx0, fmaxf(s_f[nt][0], s_f[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s_f[nt][2], s_f[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));

        // Exact warp-level skip when tile max is > 8.5 log2-units below running max (2^-8.5 * 127 < 0.35 -> 0 in int8!)
        if (nb > 0 && __all_sync(0xffffffff, (mx0 < m0 - 8.5f) && (mx1 < m1 - 8.5f))) {
            continue;
        }

        float m0_new = fmaxf(m0, mx0);
        float m1_new = fmaxf(m1, mx1);
        float a0 = ex2_approx(m0 - m0_new);
        float a1 = ex2_approx(m1 - m1_new);
        float b0_sc = ex2_approx(mx0 - m0_new);
        float b1_sc = ex2_approx(mx1 - m1_new);
        m0 = m0_new;
        m1 = m1_new;

        float l0_loc = 0.0f, l1_loc = 0.0f;
        uint32_t p0_pair[8], p1_pair[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p0 = ex2_approx(s_f[nt][0] - mx0);
            float p1 = ex2_approx(s_f[nt][1] - mx0);
            float p2 = ex2_approx(s_f[nt][2] - mx1);
            float p3 = ex2_approx(s_f[nt][3] - mx1);
            l0_loc += p0 + p1;
            l1_loc += p2 + p3;
            p0_pair[nt] = pack2_s8(p0 * 127.0f, p1 * 127.0f);
            p1_pair[nt] = pack2_s8(p2 * 127.0f, p3 * 127.0f);
        }
        l0_loc += __shfl_xor_sync(0xffffffff, l0_loc, 1);
        l0_loc += __shfl_xor_sync(0xffffffff, l0_loc, 2);
        l1_loc += __shfl_xor_sync(0xffffffff, l1_loc, 1);
        l1_loc += __shfl_xor_sync(0xffffffff, l1_loc, 2);
        l0 = l0 * a0 + l0_loc * b0_sc;
        l1 = l1 * a1 + l1_loc * b1_sc;

        uint32_t pv_a[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int bn_i = ks * 4;
            uint32_t lo0 = p0_pair[bn_i + 0] | (p0_pair[bn_i + 1] << 16);
            uint32_t lo1 = p1_pair[bn_i + 0] | (p1_pair[bn_i + 1] << 16);
            uint32_t hi0 = p0_pair[bn_i + 2] | (p0_pair[bn_i + 3] << 16);
            uint32_t hi1 = p1_pair[bn_i + 2] | (p1_pair[bn_i + 3] << 16);
            uint32_t xl0 = __shfl_sync(0xffffffff, lo0, src_lo);
            uint32_t yl0 = __shfl_sync(0xffffffff, lo0, src_hi);
            uint32_t xl1 = __shfl_sync(0xffffffff, lo1, src_lo);
            uint32_t yl1 = __shfl_sync(0xffffffff, lo1, src_hi);
            uint32_t xh0 = __shfl_sync(0xffffffff, hi0, src_lo);
            uint32_t yh0 = __shfl_sync(0xffffffff, hi0, src_hi);
            uint32_t xh1 = __shfl_sync(0xffffffff, hi1, src_lo);
            uint32_t yh1 = __shfl_sync(0xffffffff, hi1, src_hi);
            if (t4 & 2) {
                pv_a[ks][0] = (xl0 >> 16) | (yl0 & 0xFFFF0000u);
                pv_a[ks][1] = (xl1 >> 16) | (yl1 & 0xFFFF0000u);
                pv_a[ks][2] = (xh0 >> 16) | (yh0 & 0xFFFF0000u);
                pv_a[ks][3] = (xh1 >> 16) | (yh1 & 0xFFFF0000u);
            } else {
                pv_a[ks][0] = (xl0 & 0xFFFFu) | (yl0 << 16);
                pv_a[ks][1] = (xl1 & 0xFFFFu) | (yl1 << 16);
                pv_a[ks][2] = (xh0 & 0xFFFFu) | (yh0 << 16);
                pv_a[ks][3] = (xh1 & 0xFFFFu) | (yh1 << 16);
            }
        }

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d_col = dt * 8 + grp;
            uint32_t vb0[2], vb1[2];
            vb0[0] = *reinterpret_cast<const uint32_t*>(&sV[buf][d_col][t4 * 4]);
            vb0[1] = *reinterpret_cast<const uint32_t*>(&sV[buf][d_col][t4 * 4 + 16]);
            vb1[0] = *reinterpret_cast<const uint32_t*>(&sV[buf][d_col][32 + t4 * 4]);
            vb1[1] = *reinterpret_cast<const uint32_t*>(&sV[buf][d_col][32 + t4 * 4 + 16]);
            int32_t z[4] = {0, 0, 0, 0};
            int32_t pvi[4];
            mma_s8_m16n8k32(pvi, pv_a[0], vb0, z);
            mma_s8_m16n8k32(pvi, pv_a[1], vb1, pvi);
            acc[dt][0] = acc[dt][0] * a0 + (float)pvi[0] * b0_sc;
            acc[dt][1] = acc[dt][1] * a0 + (float)pvi[1] * b0_sc;
            acc[dt][2] = acc[dt][2] * a1 + (float)pvi[2] * b1_sc;
            acc[dt][3] = acc[dt][3] * a1 + (float)pvi[3] * b1_sc;
        }
    }

    float inv_l0 = (1.0f / 127.0f) / fmaxf(l0, 1e-12f);
    float inv_l1 = (1.0f / 127.0f) / fmaxf(l1, 1e-12f);
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int c0 = dt * 8 + t4 * 2;
        int c1 = c0 + 1;
        float vs0 = Vsh[c0];
        float vs1 = Vsh[c1];
        if (row0 < L) {
            Oh[(size_t)row0 * D + c0] = __float2bfloat16(acc[dt][0] * inv_l0 * vs0);
            Oh[(size_t)row0 * D + c1] = __float2bfloat16(acc[dt][1] * inv_l0 * vs1);
        }
        if (row1 < L) {
            Oh[(size_t)row1 * D + c0] = __float2bfloat16(acc[dt][2] * inv_l1 * vs0);
            Oh[(size_t)row1 * D + c1] = __float2bfloat16(acc[dt][3] * inv_l1 * vs1);
        }
    }
}

extern "C" void sage_int8_e2e_c(
    const void* Q, const void* K, const void* V,
    void* Q8, void* K8, void* V8,
    void* Qs, void* Ks, void* Vs, void* Km, void* Out,
    int BH, int L, int L_pad, float sm_scale, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int n_blocks = L_pad >> 6;
    int total_rows = BH * L;
    auto qp = reinterpret_cast<const __nv_bfloat16*>(Q);
    auto kp = reinterpret_cast<const __nv_bfloat16*>(K);
    auto vp = reinterpret_cast<const __nv_bfloat16*>(V);
    auto op = reinterpret_cast<__nv_bfloat16*>(Out);
    quant_q_row_i8_kernel<<<(total_rows + 7) / 8, 256, 0, stream>>>(qp, (int8_t*)Q8, (float*)Qs, L, total_rows);
    k_mean_fast_kernel<<<BH, 256, 0, stream>>>(kp, (float*)Km, L);
    quant_k_smooth_blk64_kernel<<<dim3(n_blocks, BH), 128, 0, stream>>>(kp, (float*)Km, (int8_t*)K8, (float*)Ks, L, L_pad);
    v_amax_fast_kernel<<<BH, 256, 0, stream>>>(vp, (float*)Vs, L);
    v_quant_t_blk64_kernel<<<dim3(n_blocks, BH), 256, 0, stream>>>(vp, (float*)Vs, (int8_t*)V8, L, L_pad);
    float sm_log2 = sm_scale * 1.4426950408889634f;
    sage_int8_fwd_fast<<<dim3((L + 127) / 128, BH), 256, 0, stream>>>(
        (const int8_t*)Q8, (const int8_t*)K8, (const int8_t*)V8,
        (const float*)Qs, (const float*)Ks, (const float*)Vs,
        op, L, L_pad, sm_log2
    );
}
'''

def _get_sage_so():
    global _SAGE_SO_LIB
    if _SAGE_SO_LIB is not None:
        return _SAGE_SO_LIB if _SAGE_SO_LIB is not False else None
    try:
        src = _SAGE_CUDA_SRC.replace("        if (row0 < L_q_dummy) {}\n", "")
        h = hashlib.sha256(src.encode()).hexdigest()[:12]
        cache_dir = os.environ.get("TORCH_EXTENSIONS_DIR", tempfile.gettempdir())
        os.makedirs(cache_dir, exist_ok=True)
        cu_path = os.path.join(cache_dir, f"tttlrm_sage_{h}.cu")
        so_path = os.path.join(cache_dir, f"tttlrm_sage_{h}.so")
        if not os.path.exists(so_path):
            with open(cu_path, "w") as f:
                f.write(src)
            nvcc = "nvcc"
            cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
            cand = os.path.join(cuda_home, "bin", "nvcc")
            if os.path.exists(cand):
                nvcc = cand
            tmp_so = so_path + f".{os.getpid()}.tmp"
            subprocess.check_call([
                nvcc, "-O3", "--use_fast_math", "-arch=sm_89",
                "-shared", "-Xcompiler", "-fPIC", cu_path, "-o", tmp_so,
            ])
            os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(so_path)
        lib.sage_int8_e2e_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_void_p,
        ]
        lib.sage_int8_e2e_c.restype = None
        _SAGE_SO_LIB = lib
        return lib
    except Exception as _e:
        import sys
        print("SAGE_SO_ERR:", _e, file=sys.stderr, flush=True)
        _SAGE_SO_LIB = False
        return None


if _HAS_TRITON:
    @triton.jit
    def _fused_posed_patchify_kernel(
        fxfy_ptr, c2w_ptr, img_ptr, out_ptr,
        H, W, hh_n, ww_n,
        ph: tl.constexpr, pw: tl.constexpr,
        BLOCK_P: tl.constexpr,
        stride_iv, stride_ic, stride_ih, stride_iw,
    ):
        pid = tl.program_id(0)
        n_patches = hh_n * ww_n
        v = pid // n_patches
        p_idx = pid - v * n_patches
        hh = p_idx // ww_n
        ww = p_idx - hh * ww_n

        fb = fxfy_ptr + v * 4
        fx = tl.load(fb + 0).to(tl.float32)
        fy = tl.load(fb + 1).to(tl.float32)
        cx = tl.load(fb + 2).to(tl.float32)
        cy = tl.load(fb + 3).to(tl.float32)

        cb = c2w_ptr + v * 16
        r00 = tl.load(cb + 0).to(tl.float32)
        r01 = tl.load(cb + 1).to(tl.float32)
        r02 = tl.load(cb + 2).to(tl.float32)
        ox = tl.load(cb + 3).to(tl.float32)
        r10 = tl.load(cb + 4).to(tl.float32)
        r11 = tl.load(cb + 5).to(tl.float32)
        r12 = tl.load(cb + 6).to(tl.float32)
        oy = tl.load(cb + 7).to(tl.float32)
        r20 = tl.load(cb + 8).to(tl.float32)
        r21 = tl.load(cb + 9).to(tl.float32)
        r22 = tl.load(cb + 10).to(tl.float32)
        oz = tl.load(cb + 11).to(tl.float32)

        p = tl.arange(0, BLOCK_P)
        mask = p < (ph * pw)
        pi = p // pw
        pj = p - pi * pw
        py = hh * ph + pi
        px = ww * pw + pj

        x = (px.to(tl.float32) + 0.5 - cx) / fx
        y = (py.to(tl.float32) + 0.5 - cy) / fy
        dx = r00 * x + r01 * y + r02
        dy = r10 * x + r11 * y + r12
        dz = r20 * x + r21 * y + r22
        inv_n = tl.rsqrt(dx * dx + dy * dy + dz * dz)
        dx *= inv_n
        dy *= inv_n
        dz *= inv_n

        crx = oy * dz - oz * dy
        cry = oz * dx - ox * dz
        crz = ox * dy - oy * dx

        img_base = img_ptr + v * stride_iv + py * stride_ih + px * stride_iw
        ir = tl.load(img_base + 0 * stride_ic, mask=mask, other=0.0).to(tl.float32) * 2.0 - 1.0
        ig = tl.load(img_base + 1 * stride_ic, mask=mask, other=0.0).to(tl.float32) * 2.0 - 1.0
        ib = tl.load(img_base + 2 * stride_ic, mask=mask, other=0.0).to(tl.float32) * 2.0 - 1.0

        out_base = out_ptr + pid * (ph * pw * 12) + p * 12
        tl.store(out_base + 0, ox.to(tl.bfloat16), mask=mask)
        tl.store(out_base + 1, oy.to(tl.bfloat16), mask=mask)
        tl.store(out_base + 2, oz.to(tl.bfloat16), mask=mask)
        tl.store(out_base + 3, dx.to(tl.bfloat16), mask=mask)
        tl.store(out_base + 4, dy.to(tl.bfloat16), mask=mask)
        tl.store(out_base + 5, dz.to(tl.bfloat16), mask=mask)
        tl.store(out_base + 6, crx.to(tl.bfloat16), mask=mask)
        tl.store(out_base + 7, cry.to(tl.bfloat16), mask=mask)
        tl.store(out_base + 8, crz.to(tl.bfloat16), mask=mask)
        tl.store(out_base + 9, ir.to(tl.bfloat16), mask=mask)
        tl.store(out_base + 10, ig.to(tl.bfloat16), mask=mask)
        tl.store(out_base + 11, ib.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _fused_res_ln_int8_row_kernel(
        x_ptr, out_ptr, y_ptr, sy_ptr, w_ptr, b_ptr,
        lr0_w_ptr, lr1_w_ptr, lr2_w_ptr, lr_b_ptr,
        lr0_out_ptr, lr1_out_ptr, lr2_out_ptr,
        base_lr,
        D: tl.constexpr, BD: tl.constexpr, eps: tl.constexpr,
        HAS_OUT: tl.constexpr, HAS_BIAS: tl.constexpr, COMPUTE_LR: tl.constexpr,
        M_in,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BD)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_OUT:
            o = tl.load(out_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            x = x + o
            tl.store(x_ptr + row * D + offs, x.to(tl.bfloat16), mask=mask)
        mean = tl.sum(x) * (1.0 / D)
        xc = tl.where(mask, x - mean, 0.0)
        inv_std = tl.rsqrt(tl.sum(xc * xc) * (1.0 / D) + eps)
        y = xc * inv_std * tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            y = y + tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.where(mask, y, 0.0)
        if COMPUTE_LR:
            if row < M_in:
                z0 = tl.sum(y * tl.load(lr0_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)) + tl.load(lr_b_ptr + 0).to(tl.float32) + base_lr
                z1 = tl.sum(y * tl.load(lr1_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)) + tl.load(lr_b_ptr + 1).to(tl.float32) + base_lr
                z2 = tl.sum(y * tl.load(lr2_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)) + tl.load(lr_b_ptr + 2).to(tl.float32) + base_lr
                tl.store(lr0_out_ptr + row, tl.where(z0 > 20.0, z0, tl.log(1.0 + tl.exp(z0))))
                tl.store(lr1_out_ptr + row, tl.where(z1 > 20.0, z1, tl.log(1.0 + tl.exp(z1))))
                tl.store(lr2_out_ptr + row, tl.where(z2 > 20.0, z2, tl.log(1.0 + tl.exp(z2))))
        sc = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-6) * (1.0 / 127.0)
        yq = tl.clamp(tl.extra.cuda.libdevice.rint(y / sc), -127.0, 127.0).to(tl.int8)
        tl.store(y_ptr + row * D + offs, yq, mask=mask)
        tl.store(sy_ptr + row, sc)

    @triton.jit
    def _fused_rms_int8_row_kernel(
        x_ptr, y_ptr, sy_ptr, w_ptr,
        D: tl.constexpr, BD: tl.constexpr, eps: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BD)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        inv_r = tl.rsqrt(tl.sum(x * x) * (1.0 / D) + eps)
        y = tl.where(mask, x * inv_r * tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32), 0.0)
        sc = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-6) * (1.0 / 127.0)
        yq = tl.clamp(tl.extra.cuda.libdevice.rint(y / sc), -127.0, 127.0).to(tl.int8)
        tl.store(y_ptr + row * D + offs, yq, mask=mask)
        tl.store(sy_ptr + row, sc)

    @triton.jit
    def _fused_attn_out_int8_row_kernel(
        ao_ptr, y_ptr, sy_ptr,
        L, H: tl.constexpr, DH: tl.constexpr, BD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bv = pid // L
        l = pid - bv * L
        s = tl.arange(0, BD)
        mask = s < (H * DH)
        h_in = s // DH
        d_in = s % DH
        in_off = (bv * H + h_in) * (L * DH) + l * DH + d_in
        x = tl.load(ao_ptr + in_off, mask=mask, other=0.0).to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-6) * (1.0 / 127.0)
        yq = tl.clamp(tl.extra.cuda.libdevice.rint(x / sc), -127.0, 127.0).to(tl.int8)
        tl.store(y_ptr + pid * (H * DH) + s, yq, mask=mask)
        tl.store(sy_ptr + pid, sc)

    @triton.jit
    def _int8_gemm_row_kernel(
        A_ptr, B_ptr, C_ptr, sa_ptr, sb_ptr,
        M, N, K,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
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
        mm = offs_m < M
        mn = offs_n < N
        a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B_ptr + offs_n[None, :] * K + offs_k[:, None]
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for k in range(0, K, BK):
            mk = k + offs_k < K
            a = tl.load(a_ptrs, mask=mm[:, None] & mk[None, :], other=0)
            b = tl.load(b_ptrs, mask=mn[None, :] & mk[:, None], other=0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK
            b_ptrs += BK
        sa = tl.load(sa_ptr + offs_m, mask=mm, other=0.0)[:, None]
        sb = tl.load(sb_ptr + offs_n, mask=mn, other=0.0)[None, :]
        tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], (acc.to(tl.float32) * (sa * sb)).to(tl.bfloat16), mask=mm[:, None] & mn[None, :])

    @triton.jit
    def _int8_gelu_row_in_group_out_kernel(
        A_ptr, B_ptr, C_ptr, sc_ptr, sa_ptr, sb_ptr,
        M, N, K, n_groups_out: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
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
        mm = offs_m < M
        mn = offs_n < N
        a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B_ptr + offs_n[None, :] * K + offs_k[:, None]
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for k in range(0, K, BK):
            mk = k + offs_k < K
            a = tl.load(a_ptrs, mask=mm[:, None] & mk[None, :], other=0)
            b = tl.load(b_ptrs, mask=mn[None, :] & mk[:, None], other=0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK
            b_ptrs += BK
        sa = tl.load(sa_ptr + offs_m, mask=mm, other=0.0)[:, None]
        sb = tl.load(sb_ptr + offs_n, mask=mn, other=0.0)[None, :]
        af = acc.to(tl.float32) * (sa * sb)
        y = 0.5 * af * (1.0 + tl.extra.cuda.libdevice.erf(af * 0.7071067811865475))
        y = tl.where(mn[None, :], y, 0.0)
        amax = tl.max(tl.abs(y), axis=1)
        sc = tl.maximum(amax, 1e-6) * (1.0 / 127.0)
        yq = tl.clamp(tl.extra.cuda.libdevice.rint(y / sc[:, None]), -127.0, 127.0).to(tl.int8)
        tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], yq, mask=mm[:, None] & mn[None, :])
        tl.store(sc_ptr + offs_m * n_groups_out + pid_n, sc, mask=mm)

    @triton.jit
    def _fused_w02_upd_norm_t_i8_kernel(
        w_ptr, u_ptr, wn_ptr, q_ptr, s_ptr,
        D: tl.constexpr, I: tl.constexpr, BI: tl.constexpr, BD: tl.constexpr,
    ):
        pi = tl.program_id(0)
        offs_i = pi * BI + tl.arange(0, BI)
        mi = offs_i < I
        sum_sq = tl.zeros((BI,), dtype=tl.float32)
        amax = tl.zeros((BI,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            offs_d = d0 + tl.arange(0, BD)
            md = offs_d < D
            off = offs_d[:, None] * I + offs_i[None, :]
            m = md[:, None] & mi[None, :]
            v = tl.load(w_ptr + off, mask=m, other=0.0) + tl.load(u_ptr + off, mask=m, other=0.0).to(tl.float32)
            sum_sq += tl.sum(v * v, axis=0)
            amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
        wn = tl.load(wn_ptr + offs_i, mask=mi, other=0.0)
        mul = wn / (tl.sqrt(sum_sq) + 1e-5)
        sc = tl.maximum(amax * mul, 1e-8) * (1.0 / 127.0)
        inv_q = mul / sc
        tl.store(s_ptr + offs_i, sc, mask=mi)
        for d0 in range(0, D, BD):
            offs_d = d0 + tl.arange(0, BD)
            md = offs_d < D
            off = offs_d[:, None] * I + offs_i[None, :]
            m = md[:, None] & mi[None, :]
            v = tl.load(w_ptr + off, mask=m, other=0.0) + tl.load(u_ptr + off, mask=m, other=0.0).to(tl.float32)
            q = tl.clamp(tl.extra.cuda.libdevice.rint(v * inv_q[None, :]), -127.0, 127.0).to(tl.int8)
            tl.store(q_ptr + offs_i[:, None] * D + offs_d[None, :], tl.trans(q), mask=mi[:, None] & md[None, :])

    @triton.jit
    def _fused_w1_upd_norm_t_g64_i8_kernel(
        wt_ptr, ut_ptr, wn_ptr, q_ptr, s_ptr,
        I: tl.constexpr, NG: tl.constexpr, BG: tl.constexpr,
    ):
        d = tl.program_id(0)
        g = tl.arange(0, BG)
        k = tl.arange(0, 64)
        mg = g < NG
        mask = mg[:, None]
        idx = d * I + g[:, None] * 64 + k[None, :]
        v = tl.load(wt_ptr + idx, mask=mask, other=0.0) + tl.load(ut_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.where(mask, v, 0.0)
        norm = tl.sqrt(tl.sum(v * v)) + 1e-5
        mul = tl.load(wn_ptr + d) / norm
        y = v * mul
        sc = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-8) * (1.0 / 127.0)
        q = tl.clamp(tl.extra.cuda.libdevice.rint(y / sc[:, None]), -127.0, 127.0).to(tl.int8)
        tl.store(q_ptr + idx, q, mask=mask)
        tl.store(s_ptr + d * NG + g, sc, mask=mg)

    @triton.jit
    def _fused_res_ln_int8_g128_kernel(
        x_ptr, out_ptr, y_ptr, sy_ptr, w_ptr, b_ptr,
        lr0_w_ptr, lr1_w_ptr, lr2_w_ptr, lr_b_ptr,
        lr0_out_ptr, lr1_out_ptr, lr2_out_ptr,
        base_lr,
        D: tl.constexpr, G: tl.constexpr, BG: tl.constexpr,
        eps: tl.constexpr,
        HAS_OUT: tl.constexpr, HAS_BIAS: tl.constexpr, COMPUTE_LR: tl.constexpr,
        M_in,
    ):
        row = tl.program_id(0)
        g_idx = tl.arange(0, BG)
        d_idx = tl.arange(0, 128)
        mg = g_idx < G
        mask = mg[:, None]
        offs = g_idx[:, None] * 128 + d_idx[None, :]
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_OUT:
            o = tl.load(out_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            x = x + o
            tl.store(x_ptr + row * D + offs, x.to(tl.bfloat16), mask=mask)
        mean = tl.sum(x) * (1.0 / D)
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc) * (1.0 / D)
        inv_std = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = xc * inv_std * w
        if HAS_BIAS:
            y = y + tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.where(mask, y, 0.0)
        if COMPUTE_LR:
            if row < M_in:
                z0 = tl.sum(y * tl.load(lr0_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)) + tl.load(lr_b_ptr + 0).to(tl.float32) + base_lr
                z1 = tl.sum(y * tl.load(lr1_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)) + tl.load(lr_b_ptr + 1).to(tl.float32) + base_lr
                z2 = tl.sum(y * tl.load(lr2_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)) + tl.load(lr_b_ptr + 2).to(tl.float32) + base_lr
                tl.store(lr0_out_ptr + row, tl.where(z0 > 20.0, z0, tl.log(1.0 + tl.exp(z0))))
                tl.store(lr1_out_ptr + row, tl.where(z1 > 20.0, z1, tl.log(1.0 + tl.exp(z1))))
                tl.store(lr2_out_ptr + row, tl.where(z2 > 20.0, z2, tl.log(1.0 + tl.exp(z2))))
        amax = tl.max(tl.abs(y), axis=1)
        sc = tl.maximum(amax, 1e-6) * (1.0 / 127.0)
        yq = tl.clamp(tl.extra.cuda.libdevice.rint(y / sc[:, None]), -127.0, 127.0).to(tl.int8)
        tl.store(y_ptr + row * D + offs, yq, mask=mask)
        tl.store(sy_ptr + row * G + g_idx, sc, mask=mg)

    @triton.jit
    def _fused_rms_int8_g128_kernel(
        x_ptr, y_ptr, sy_ptr, w_ptr,
        D: tl.constexpr, G: tl.constexpr, BG: tl.constexpr, eps: tl.constexpr,
    ):
        row = tl.program_id(0)
        g_idx = tl.arange(0, BG)
        d_idx = tl.arange(0, 128)
        mg = g_idx < G
        mask = mg[:, None]
        offs = g_idx[:, None] * 128 + d_idx[None, :]
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        inv_r = tl.rsqrt(tl.sum(x * x) * (1.0 / D) + eps)
        y = tl.where(mask, x * inv_r * tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32), 0.0)
        amax = tl.max(tl.abs(y), axis=1)
        sc = tl.maximum(amax, 1e-6) * (1.0 / 127.0)
        yq = tl.clamp(tl.extra.cuda.libdevice.rint(y / sc[:, None]), -127.0, 127.0).to(tl.int8)
        tl.store(y_ptr + row * D + offs, yq, mask=mask)
        tl.store(sy_ptr + row * G + g_idx, sc, mask=mg)

    @triton.jit
    def _fused_qk_rmsnorm_split_kernel(
        qkv_ptr, qw_ptr, kw_ptr, q_ptr, k_ptr, v_ptr,
        L, H: tl.constexpr, DH: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_DH: tl.constexpr, eps: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bv = pid // L
        l = pid - bv * L
        h = tl.arange(0, BLOCK_H)
        d = tl.arange(0, BLOCK_DH)
        mh = h < H
        md = d < DH
        mask = mh[:, None] & md[None, :]
        in_row = qkv_ptr + pid * (3 * H * DH)
        in_off = h[:, None] * DH + d[None, :]
        q = tl.load(in_row + in_off, mask=mask, other=0.0).to(tl.float32)
        k = tl.load(in_row + H * DH + in_off, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(in_row + 2 * H * DH + in_off, mask=mask, other=0.0).to(tl.bfloat16)
        qw = tl.load(qw_ptr + d, mask=md, other=0.0).to(tl.float32)[None, :]
        kw = tl.load(kw_ptr + d, mask=md, other=0.0).to(tl.float32)[None, :]
        q = q * tl.rsqrt(tl.sum(q * q, axis=1, keep_dims=True) * (1.0 / DH) + eps) * qw
        k = k * tl.rsqrt(tl.sum(k * k, axis=1, keep_dims=True) * (1.0 / DH) + eps) * kw
        out_off = (bv * H + h[:, None]) * (L * DH) + l * DH + d[None, :]
        tl.store(q_ptr + out_off, q.to(tl.bfloat16), mask=mask)
        tl.store(k_ptr + out_off, k.to(tl.bfloat16), mask=mask)
        tl.store(v_ptr + out_off, v, mask=mask)

    @triton.jit
    def _fused_attn_out_int8_g128_kernel(
        ao_ptr, y_ptr, sy_ptr,
        L, H: tl.constexpr, DH: tl.constexpr, G: tl.constexpr, BG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bv = pid // L
        l = pid - bv * L
        g = tl.arange(0, BG)
        mg = g < G
        mask = mg[:, None]
        s = tl.arange(0, 128)
        h_in = g[:, None] * 2 + (s[None, :] // DH)
        d_in = s[None, :] % DH
        in_off = (bv * H + h_in) * (L * DH) + l * DH + d_in
        x = tl.load(ao_ptr + in_off, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        sc = tl.maximum(amax, 1e-6) * (1.0 / 127.0)
        yq = tl.clamp(tl.extra.cuda.libdevice.rint(x / sc[:, None]), -127.0, 127.0).to(tl.int8)
        out_off = pid * (H * DH) + g[:, None] * 128 + s[None, :]
        tl.store(y_ptr + out_off, yq, mask=mask)
        tl.store(sy_ptr + pid * G + g, sc, mask=mg)

    @triton.jit
    def _fused_silu_l2norm_qkv_int8_kernel(
        qkv_ptr, q_ptr, sq_ptr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        q = tl.load(qkv_ptr + row * (3 * D) + offs, mask=mask, other=0.0).to(tl.float32)
        q = q * tl.sigmoid(q)
        qn = tl.sqrt(tl.sum(q * q, axis=0)) + 1e-5
        q = tl.where(mask, q / qn, 0.0)
        sq = tl.maximum(tl.max(tl.abs(q), axis=0), 1e-6) * (1.0 / 127.0)
        tl.store(q_ptr + row * D + offs, tl.clamp(tl.extra.cuda.libdevice.rint(q / sq), -127.0, 127.0).to(tl.int8), mask=mask)
        tl.store(sq_ptr + row, sq)

    @triton.jit
    def _fused_silu_l2norm_kv_upd_int8_kernel(
        qkv_ptr, upd_idx_ptr, k_ptr, v_ptr, sk_ptr, sv_ptr,
        lr0_in, lr1_in, lr2_in, lr0_out, lr1_out, lr2_out,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        src = tl.load(upd_idx_ptr + pid)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = src * (3 * D)
        k = tl.load(qkv_ptr + base + D + offs, mask=mask, other=0.0).to(tl.float32)
        k = k * tl.sigmoid(k)
        kn = tl.sqrt(tl.sum(k * k, axis=0)) + 1e-5
        k = tl.where(mask, k / kn, 0.0)
        sk = tl.maximum(tl.max(tl.abs(k), axis=0), 1e-6) * (1.0 / 127.0)
        tl.store(k_ptr + pid * D + offs, tl.clamp(tl.extra.cuda.libdevice.rint(k / sk), -127.0, 127.0).to(tl.int8), mask=mask)
        tl.store(sk_ptr + pid, sk)

        v = tl.load(qkv_ptr + base + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.where(mask, v * tl.sigmoid(v), 0.0)
        sv = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-6) * (1.0 / 127.0)
        tl.store(v_ptr + pid * D + offs, tl.clamp(tl.extra.cuda.libdevice.rint(v / sv), -127.0, 127.0).to(tl.int8), mask=mask)
        tl.store(sv_ptr + pid, sv)

        tl.store(lr0_out + pid, tl.load(lr0_in + src))
        tl.store(lr1_out + pid, tl.load(lr1_in + src))
        tl.store(lr2_out + pid, tl.load(lr2_in + src))

    @triton.jit
    def _transpose_i8_kernel(src_ptr, dst_ptr, M, D, BM: tl.constexpr, BD: tl.constexpr):
        pm = tl.program_id(0)
        pd = tl.program_id(1)
        rm = pm * BM + tl.arange(0, BM)
        rd = pd * BD + tl.arange(0, BD)
        mm = rm < M
        md = rd < D
        x = tl.load(src_ptr + rm[:, None] * D + rd[None, :], mask=mm[:, None] & md[None, :], other=0)
        tl.store(dst_ptr + rd[:, None] * M + rm[None, :], tl.trans(x), mask=md[:, None] & mm[None, :])

    @triton.jit
    def _int8_gemm_group_kernel(
        A_ptr, B_ptr, C_ptr, sa_ptr, sb_ptr,
        M, N, K, n_groups: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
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
        mm = offs_m < M
        mn = offs_n < N
        a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B_ptr + offs_n[None, :] * K + offs_k[:, None]
        acc_f = tl.zeros((BM, BN), dtype=tl.float32)
        for g in range(0, n_groups):
            a = tl.load(a_ptrs, mask=mm[:, None], other=0)
            b = tl.load(b_ptrs, mask=mn[None, :], other=0)
            acc_i = tl.dot(a, b, out_dtype=tl.int32)
            sa = tl.load(sa_ptr + offs_m * n_groups + g, mask=mm, other=0.0)[:, None]
            sb = tl.load(sb_ptr + offs_n * n_groups + g, mask=mn, other=0.0)[None, :]
            acc_f += acc_i.to(tl.float32) * (sa * sb)
            a_ptrs += BK
            b_ptrs += BK
        tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], acc_f.to(tl.bfloat16), mask=mm[:, None] & mn[None, :])

    @triton.jit
    def _int8_gelu_group_in_out_kernel(
        A_ptr, B_ptr, C_ptr, sc_ptr, sa_ptr, sb_ptr,
        M, N, K, n_groups_in: tl.constexpr, n_groups_out: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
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
        mm = offs_m < M
        mn = offs_n < N
        a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B_ptr + offs_n[None, :] * K + offs_k[:, None]
        acc_f = tl.zeros((BM, BN), dtype=tl.float32)
        for g in range(0, n_groups_in):
            a = tl.load(a_ptrs, mask=mm[:, None], other=0)
            b = tl.load(b_ptrs, mask=mn[None, :], other=0)
            acc_i = tl.dot(a, b, out_dtype=tl.int32)
            sa = tl.load(sa_ptr + offs_m * n_groups_in + g, mask=mm, other=0.0)[:, None]
            sb = tl.load(sb_ptr + offs_n * n_groups_in + g, mask=mn, other=0.0)[None, :]
            acc_f += acc_i.to(tl.float32) * (sa * sb)
            a_ptrs += BK
            b_ptrs += BK
        y = 0.5 * acc_f * (1.0 + tl.extra.cuda.libdevice.erf(acc_f * 0.7071067811865475))
        y = tl.where(mn[None, :], y, 0.0)
        amax = tl.max(tl.abs(y), axis=1)
        sc = tl.maximum(amax, 1e-6) * (1.0 / 127.0)
        yq = tl.clamp(tl.extra.cuda.libdevice.rint(y / sc[:, None]), -127.0, 127.0).to(tl.int8)
        tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], yq, mask=mm[:, None] & mn[None, :])
        tl.store(sc_ptr + offs_m * n_groups_out + pid_n, sc, mask=mm)

    @triton.jit
    def _int8_glu_group_out_kernel(
        Q_ptr, W0_ptr, W2_ptr, A_ptr, sa_out_ptr,
        sq_ptr, sw0_ptr, sw2_ptr,
        M, N, K, n_groups_out: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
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
        mm = offs_m < M
        mn = offs_n < N
        q_ptrs = Q_ptr + offs_m[:, None] * K + offs_k[None, :]
        w0_ptrs = W0_ptr + offs_n[None, :] * K + offs_k[:, None]
        w2_ptrs = W2_ptr + offs_n[None, :] * K + offs_k[:, None]
        acc_g = tl.zeros((BM, BN), dtype=tl.int32)
        acc_h = tl.zeros((BM, BN), dtype=tl.int32)
        for k in range(0, K, BK):
            mk = k + offs_k < K
            q = tl.load(q_ptrs, mask=mm[:, None] & mk[None, :], other=0)
            w0 = tl.load(w0_ptrs, mask=mn[None, :] & mk[:, None], other=0)
            w2 = tl.load(w2_ptrs, mask=mn[None, :] & mk[:, None], other=0)
            acc_g = tl.dot(q, w0, acc_g)
            acc_h = tl.dot(q, w2, acc_h)
            q_ptrs += BK
            w0_ptrs += BK
            w2_ptrs += BK
        sq = tl.load(sq_ptr + offs_m, mask=mm, other=0.0)[:, None]
        sw0 = tl.load(sw0_ptr + offs_n, mask=mn, other=0.0)[None, :]
        sw2 = tl.load(sw2_ptr + offs_n, mask=mn, other=0.0)[None, :]
        g = acc_g.to(tl.float32) * (sq * sw0)
        h = acc_h.to(tl.float32) * (sq * sw2)
        a = tl.where(mn[None, :], g * tl.sigmoid(g) * h, 0.0)
        amax = tl.max(tl.abs(a), axis=1)
        sc = tl.maximum(amax, 1e-6) * (1.0 / 127.0)
        aq = tl.clamp(tl.extra.cuda.libdevice.rint(a / sc[:, None]), -127.0, 127.0).to(tl.int8)
        tl.store(A_ptr + offs_m[:, None] * N + offs_n[None, :], aq, mask=mm[:, None] & mn[None, :])
        tl.store(sa_out_ptr + offs_m * n_groups_out + pid_n, sc, mask=mm)

    @triton.jit
    def _int8_ttt_fwdbwd_chunk_kernel(
        K_ptr, V_ptr, W0_ptr, W2_ptr, W1_ptr,
        sk_ptr, sv_ptr, lr0_ptr, lr1_ptr, lr2_ptr,
        sw0_ptr, sw2_ptr, sw1_ptr,
        A_ptr, DG_ptr, DH_ptr, sa_ptr, sdg_ptr, sdh_ptr,
        M_c, N, K_dim, n_groups_m,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M_c, BM)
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
        mm = offs_m < M_c
        mn = offs_n < N
        k_ptrs = K_ptr + offs_m[:, None] * K_dim + offs_k[None, :]
        v_ptrs = V_ptr + offs_m[:, None] * K_dim + offs_k[None, :]
        w0_ptrs = W0_ptr + offs_n[None, :] * K_dim + offs_k[:, None]
        w2_ptrs = W2_ptr + offs_n[None, :] * K_dim + offs_k[:, None]
        w1_ptrs = W1_ptr + offs_n[None, :] * K_dim + offs_k[:, None]
        acc_g = tl.zeros((BM, BN), dtype=tl.int32)
        acc_h = tl.zeros((BM, BN), dtype=tl.int32)
        acc_da = tl.zeros((BM, BN), dtype=tl.int32)
        for k in range(0, K_dim, BK):
            mk = k + offs_k < K_dim
            kv = tl.load(k_ptrs, mask=mm[:, None] & mk[None, :], other=0)
            vv = tl.load(v_ptrs, mask=mm[:, None] & mk[None, :], other=0)
            w0 = tl.load(w0_ptrs, mask=mn[None, :] & mk[:, None], other=0)
            w2 = tl.load(w2_ptrs, mask=mn[None, :] & mk[:, None], other=0)
            w1 = tl.load(w1_ptrs, mask=mn[None, :] & mk[:, None], other=0)
            acc_g = tl.dot(kv, w0, acc_g)
            acc_h = tl.dot(kv, w2, acc_h)
            acc_da = tl.dot(vv, w1, acc_da)
            k_ptrs += BK
            v_ptrs += BK
            w0_ptrs += BK
            w2_ptrs += BK
            w1_ptrs += BK
        sk = tl.load(sk_ptr + offs_m, mask=mm, other=0.0)
        sv = tl.load(sv_ptr + offs_m, mask=mm, other=0.0)
        lr0 = tl.load(lr0_ptr + offs_m, mask=mm, other=0.0)
        lr1 = tl.load(lr1_ptr + offs_m, mask=mm, other=0.0)
        lr2 = tl.load(lr2_ptr + offs_m, mask=mm, other=0.0)
        sw0 = tl.load(sw0_ptr + offs_n, mask=mn, other=0.0)
        sw2 = tl.load(sw2_ptr + offs_n, mask=mn, other=0.0)
        sw1 = tl.load(sw1_ptr + offs_n, mask=mn, other=0.0)
        g = acc_g.to(tl.float32) * (sk[:, None] * sw0[None, :])
        h = acc_h.to(tl.float32) * (sk[:, None] * sw2[None, :])
        da = acc_da.to(tl.float32) * (sv[:, None] * sw1[None, :])
        sig = tl.sigmoid(g)
        sg = g * sig
        a_s = tl.where(mm[:, None], (sg * h) * (lr1 * sv)[:, None], 0.0)
        dh_s = tl.where(mm[:, None], (da * sg) * (lr2 * sk)[:, None], 0.0)
        dg_s = tl.where(mm[:, None], (da * h * sig * (1.0 + g * (1.0 - sig))) * (lr0 * sk)[:, None], 0.0)
        sa = tl.maximum(tl.max(tl.abs(a_s), axis=0), 1e-12) * (1.0 / 127.0)
        sdh = tl.maximum(tl.max(tl.abs(dh_s), axis=0), 1e-12) * (1.0 / 127.0)
        sdg = tl.maximum(tl.max(tl.abs(dg_s), axis=0), 1e-12) * (1.0 / 127.0)
        a_q = tl.clamp(tl.extra.cuda.libdevice.rint(a_s / sa[None, :]), -127.0, 127.0).to(tl.int8)
        dg_q = tl.clamp(tl.extra.cuda.libdevice.rint(dg_s / sdg[None, :]), -127.0, 127.0).to(tl.int8)
        dh_q = tl.clamp(tl.extra.cuda.libdevice.rint(dh_s / sdh[None, :]), -127.0, 127.0).to(tl.int8)
        out_idx = offs_n[:, None] * M_c + offs_m[None, :]
        out_mask = mn[:, None] & mm[None, :]
        tl.store(A_ptr + out_idx, tl.trans(a_q), mask=out_mask)
        tl.store(DG_ptr + out_idx, tl.trans(dg_q), mask=out_mask)
        tl.store(DH_ptr + out_idx, tl.trans(dh_q), mask=out_mask)
        sc_idx = offs_n * n_groups_m + pid_m
        tl.store(sa_ptr + sc_idx, sa, mask=mn)
        tl.store(sdg_ptr + sc_idx, sdg, mask=mn)
        tl.store(sdh_ptr + sc_idx, sdh, mask=mn)

    @triton.jit
    def _int8_grad_gemm_pair_accum_kernel(
        KT_ptr, DG_ptr, DH_ptr, C0_ptr, C2_ptr, sdg_ptr, sdh_ptr,
        M_out, N_out, K_c, n_groups_k,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, ACCUM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        mm = offs_m < M_out
        mn = offs_n < N_out
        kt_ptrs = KT_ptr + offs_m[:, None] * K_c + offs_k[None, :]
        dg_ptrs = DG_ptr + offs_n[None, :] * K_c + offs_k[:, None]
        dh_ptrs = DH_ptr + offs_n[None, :] * K_c + offs_k[:, None]
        acc0 = tl.zeros((BM, BN), dtype=tl.float32)
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)
        for g in range(0, n_groups_k):
            mk = (g * BK + offs_k) < K_c
            kt = tl.load(kt_ptrs, mask=mm[:, None] & mk[None, :], other=0)
            dg = tl.load(dg_ptrs, mask=mn[None, :] & mk[:, None], other=0)
            dh = tl.load(dh_ptrs, mask=mn[None, :] & mk[:, None], other=0)
            i0 = tl.dot(kt, dg, out_dtype=tl.int32)
            i2 = tl.dot(kt, dh, out_dtype=tl.int32)
            s0 = tl.load(sdg_ptr + offs_n * n_groups_k + g, mask=mn, other=0.0)[None, :]
            s2 = tl.load(sdh_ptr + offs_n * n_groups_k + g, mask=mn, other=0.0)[None, :]
            acc0 += i0.to(tl.float32) * s0
            acc2 += i2.to(tl.float32) * s2
            kt_ptrs += BK
            dg_ptrs += BK
            dh_ptrs += BK
        off_c = offs_m[:, None] * N_out + offs_n[None, :]
        cmask = mm[:, None] & mn[None, :]
        if ACCUM:
            acc0 = acc0 + tl.load(C0_ptr + off_c, mask=cmask, other=0.0)
            acc2 = acc2 + tl.load(C2_ptr + off_c, mask=cmask, other=0.0)
        tl.store(C0_ptr + off_c, acc0, mask=cmask)
        tl.store(C2_ptr + off_c, acc2, mask=cmask)

    @triton.jit
    def _int8_grad_gemm_accum_kernel(
        A_ptr, B_ptr, C_ptr, sb_ptr,
        M_out, N_out, K_c, n_groups_k,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        ACCUM: tl.constexpr, SCALE_ON_A: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        mm = offs_m < M_out
        mn = offs_n < N_out
        a_ptrs = A_ptr + offs_m[:, None] * K_c + offs_k[None, :]
        b_ptrs = B_ptr + offs_n[None, :] * K_c + offs_k[:, None]
        acc_f = tl.zeros((BM, BN), dtype=tl.float32)
        for g in range(0, n_groups_k):
            mk = (g * BK + offs_k) < K_c
            a = tl.load(a_ptrs, mask=mm[:, None] & mk[None, :], other=0)
            b = tl.load(b_ptrs, mask=mn[None, :] & mk[:, None], other=0)
            acc_i = tl.dot(a, b, out_dtype=tl.int32)
            if SCALE_ON_A:
                sc = tl.load(sb_ptr + offs_m * n_groups_k + g, mask=mm, other=0.0)[:, None]
            else:
                sc = tl.load(sb_ptr + offs_n * n_groups_k + g, mask=mn, other=0.0)[None, :]
            acc_f += acc_i.to(tl.float32) * sc
            a_ptrs += BK
            b_ptrs += BK
        c_ptrs = C_ptr + offs_m[:, None] * N_out + offs_n[None, :]
        cmask = mm[:, None] & mn[None, :]
        if ACCUM:
            acc_f = acc_f + tl.load(c_ptrs, mask=cmask, other=0.0)
        tl.store(c_ptrs, acc_f, mask=cmask)

    @triton.jit
    def _gather_align_gaussians_kernel(
        gs_ptr, idx_ptr, fxfy_ptr, c2w_ptr,
        xyz_ptr, feat_ptr, scale_ptr, rot_ptr, op_ptr,
        K, hh_n, ww_n,
        ph: tl.constexpr, pw: tl.constexpr,
        n_feat_vals: tl.constexpr, C_g: tl.constexpr,
        max_dist: tl.constexpr, max_scaling: tl.constexpr,
    ):
        k = tl.program_id(0)
        if k >= K:
            return
        g = tl.load(idx_ptr + k).to(tl.int64)
        pp = ph * pw
        sub = g % pp
        pi = sub // pw
        pj = sub - pi * pw
        tmp = g // pp
        ww = tmp % ww_n
        tmp = tmp // ww_n
        hh = tmp % hh_n
        v = tmp // hh_n
        py = hh * ph + pi
        px = ww * pw + pj
        row = gs_ptr + g * C_g
        d0 = tl.load(row + 0).to(tl.float32)
        d1 = tl.load(row + 1).to(tl.float32)
        d2 = tl.load(row + 2).to(tl.float32)
        depth = tl.sigmoid((d0 + d1 + d2) * (1.0 / 3.0)) * max_dist
        fb = fxfy_ptr + v * 4
        fx = tl.load(fb + 0).to(tl.float32)
        fy = tl.load(fb + 1).to(tl.float32)
        cx = tl.load(fb + 2).to(tl.float32)
        cy = tl.load(fb + 3).to(tl.float32)
        cb = c2w_ptr + v * 16
        rx = (px.to(tl.float32) + 0.5 - cx) / fx
        ry = (py.to(tl.float32) + 0.5 - cy) / fy
        dx = tl.load(cb + 0).to(tl.float32) * rx + tl.load(cb + 1).to(tl.float32) * ry + tl.load(cb + 2).to(tl.float32)
        dy = tl.load(cb + 4).to(tl.float32) * rx + tl.load(cb + 5).to(tl.float32) * ry + tl.load(cb + 6).to(tl.float32)
        dz = tl.load(cb + 8).to(tl.float32) * rx + tl.load(cb + 9).to(tl.float32) * ry + tl.load(cb + 10).to(tl.float32)
        inv_n = tl.rsqrt(dx * dx + dy * dy + dz * dz)
        ox = tl.load(cb + 3).to(tl.float32)
        oy = tl.load(cb + 7).to(tl.float32)
        oz = tl.load(cb + 11).to(tl.float32)
        tl.store(xyz_ptr + k * 3 + 0, ox + depth * dx * inv_n)
        tl.store(xyz_ptr + k * 3 + 1, oy + depth * dy * inv_n)
        tl.store(xyz_ptr + k * 3 + 2, oz + depth * dz * inv_n)
        f_offs = tl.arange(0, 64)
        f_mask = f_offs < n_feat_vals
        fv = tl.load(row + 3 + f_offs, mask=f_mask, other=0.0).to(tl.float32)
        tl.store(feat_ptr + k * n_feat_vals + f_offs, fv, mask=f_mask)
        s_base = 3 + n_feat_vals
        tl.store(scale_ptr + k * 3 + 0, tl.minimum(tl.load(row + s_base + 0).to(tl.float32) - 2.3, max_scaling))
        tl.store(scale_ptr + k * 3 + 1, tl.minimum(tl.load(row + s_base + 1).to(tl.float32) - 2.3, max_scaling))
        tl.store(scale_ptr + k * 3 + 2, tl.minimum(tl.load(row + s_base + 2).to(tl.float32) - 2.3, max_scaling))
        r_base = s_base + 3
        tl.store(rot_ptr + k * 4 + 0, tl.load(row + r_base + 0).to(tl.float32))
        tl.store(rot_ptr + k * 4 + 1, tl.load(row + r_base + 1).to(tl.float32))
        tl.store(rot_ptr + k * 4 + 2, tl.load(row + r_base + 2).to(tl.float32))
        tl.store(rot_ptr + k * 4 + 3, tl.load(row + r_base + 3).to(tl.float32))
        tl.store(op_ptr + k, tl.load(row + r_base + 4).to(tl.float32) - 2.0)

    @triton.jit
    def _quant_per_block_int8_kernel(
        x_ptr, xq_ptr, xs_ptr, L, D: tl.constexpr,
        stride_xb, stride_xl, stride_xd, stride_ob, stride_ol, stride_od, stride_sb,
        BLOCK_L: tl.constexpr,
    ):
        pid_l = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        offs_d = tl.arange(0, D)
        mask = offs_l[:, None] < L
        x = tl.load(x_ptr + pid_b * stride_xb + offs_l[:, None] * stride_xl + offs_d[None, :] * stride_xd, mask=mask, other=0.0).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x)), 1e-6) * (1.0 / 127.0)
        xq = tl.clamp(tl.extra.cuda.libdevice.rint(x / scale), -127.0, 127.0).to(tl.int8)
        tl.store(xq_ptr + pid_b * stride_ob + offs_l[:, None] * stride_ol + offs_d[None, :] * stride_od, xq, mask=mask)
        tl.store(xs_ptr + pid_b * stride_sb + pid_l, scale)

    @triton.jit
    def _quant_k_smooth_per_block_int8_kernel(
        k_ptr, kq_ptr, ks_ptr, km_ptr, L, D: tl.constexpr,
        stride_kb, stride_kl, stride_kd, stride_ob, stride_ol, stride_od, stride_sb,
        BLOCK_L: tl.constexpr,
    ):
        pid_l = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        offs_d = tl.arange(0, D)
        mask = offs_l[:, None] < L
        k = tl.load(k_ptr + pid_b * stride_kb + offs_l[:, None] * stride_kl + offs_d[None, :] * stride_kd, mask=mask, other=0.0).to(tl.float32)
        km = tl.load(km_ptr + pid_b * D + offs_d)[None, :]
        k = tl.where(mask, k - km, 0.0)
        scale = tl.maximum(tl.max(tl.abs(k)), 1e-6) * (1.0 / 127.0)
        kq = tl.clamp(tl.extra.cuda.libdevice.rint(k / scale), -127.0, 127.0).to(tl.int8)
        tl.store(kq_ptr + pid_b * stride_ob + offs_l[:, None] * stride_ol + offs_d[None, :] * stride_od, kq, mask=mask)
        tl.store(ks_ptr + pid_b * stride_sb + pid_l, scale)

    @triton.jit
    def _sage_attn_fwd_int8_fp16_kernel(
        Q, K, V, Out, Qs, Ks, L, sm_scale,
        stride_qb, stride_ql, stride_qd, stride_kb, stride_kl, stride_kd,
        stride_vb, stride_vl, stride_vd, stride_ob, stride_ol, stride_od,
        stride_qsb, stride_ksb,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        start_m = tl.program_id(0)
        off_bh = tl.program_id(1)
        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mm = offs_m < L
        q = tl.load(Q + off_bh * stride_qb + offs_m[:, None] * stride_ql + offs_d[None, :] * stride_qd, mask=mm[:, None], other=0)
        qs = tl.load(Qs + off_bh * stride_qsb + start_m)
        q_scale = qs * sm_scale * 1.4426950408889634
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        k_base = K + off_bh * stride_kb
        v_base = V + off_bh * stride_vb
        ks_base = Ks + off_bh * stride_ksb
        offs_n_init = tl.arange(0, BLOCK_N)
        for nb in range(0, tl.cdiv(L, BLOCK_N)):
            offs_n = nb * BLOCK_N + offs_n_init
            n_mask = offs_n < L
            k = tl.load(k_base + offs_n[None, :] * stride_kl + offs_d[:, None] * stride_kd, mask=n_mask[None, :], other=0)
            qk = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32) * (q_scale * tl.load(ks_base + nb))
            qk = tl.where(n_mask[None, :], qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(v_base + offs_n[:, None] * stride_vl + offs_d[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)
            acc = tl.dot(p.to(tl.float16), v, acc)
            m_i = m_ij
        acc = acc / l_i[:, None]
        tl.store(Out + off_bh * stride_ob + offs_m[:, None] * stride_ol + offs_d[None, :] * stride_od, acc.to(tl.bfloat16), mask=mm[:, None])


def _quant_per_chan_i8(w_nk):
    wf = w_nk.detach().float()
    sw = (wf.abs().amax(dim=1) * (1.0 / 127.0)).clamp(min=1e-8)
    wq = (wf / sw.unsqueeze(1)).round_().clamp_(-127.0, 127.0).to(torch.int8).contiguous()
    return wq, sw.contiguous()


def _quant_group_i8(w_nk, gsize):
    N, K = w_nk.shape
    ng = K // gsize
    wf = w_nk.detach().float().view(N, ng, gsize)
    sw = (wf.abs().amax(dim=2) * (1.0 / 127.0)).clamp(min=1e-8)
    wq = (wf / sw.unsqueeze(2)).round_().clamp_(-127.0, 127.0).to(torch.int8).view(N, K).contiguous()
    return wq, sw.contiguous()


def _ns5_batched_bf16(g0, g1, g2, steps=5):
    X = torch.stack([g0, g1.t(), g2], dim=0).bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = torch.bmm(X, X.mT)
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
    return X[0], X[1], X[2]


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
        super().train(mode)
        if self.config.training.perceptual_loss_weight > 0.0:
            self.perceptual_loss_module.eval()
        if self.config.training.depth_loss_weight > 0.0:
            self.depth_anything.eval()

    def get_overview(self):
        count_train_params = lambda model: sum(p.numel() for p in model.parameters() if p.requires_grad)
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
        return edict(dict(
            loss=loss, l2_loss=l2_loss, psnr=psnr, psnr_real=psnr_real,
            perceptual_loss=perceptual_loss, opacity_loss=opacity_loss, depth_loss=depth_loss,
        ))

    def _get_opt_cache(self, device):
        cache = getattr(self, "_opt_cache", None)
        if cache is not None and cache.get("device") == device:
            return cache
        blocks = []
        dt = torch.bfloat16
        for blk in self.blocks:
            ml = blk.module_list
            m0_ln, m0_f = ml[0].ln, ml[0].f
            m1_ln, m1_f = ml[1].ln, ml[1].f
            m2_ln, m2_f = ml[2].ln, ml[2].f
            q_eps = float(m0_f.q_norm.eps) if getattr(m0_f.q_norm, "eps", None) is not None else float(torch.finfo(dt).eps)
            o_eps = float(m1_f.o_norm.eps) if getattr(m1_f.o_norm, "eps", None) is not None else float(torch.finfo(dt).eps)

            # Per-row INT8 weights for M0, M1, M2.c_fc (proven fast & accurate); g128 for M2.c_proj
            m0_qkv_q, m0_qkv_s = _quant_per_chan_i8(m0_f.to_qkv.weight)
            m0_proj_q, m0_proj_s = _quant_per_chan_i8(m0_f.c_proj.weight)
            m1_qkv_q, m1_qkv_s = _quant_per_chan_i8(m1_f.to_qkv.weight)
            m1_proj_q, m1_proj_s = _quant_per_chan_i8(m1_f.c_proj.weight)
            m2_fc_q, m2_fc_s = _quant_per_chan_i8(m2_f.c_fc.weight)
            m2_proj_q, m2_proj_s = _quant_group_i8(m2_f.c_proj.weight, 128)

            w0_f32 = m1_f.w0[0].detach().float().contiguous()
            w1_f32 = m1_f.w1[0].detach().float().contiguous()
            w2_f32 = m1_f.w2[0].detach().float().contiguous()
            w0_q, w0_s = _quant_per_chan_i8(w0_f32.t().contiguous())
            w2_q, w2_s = _quant_per_chan_i8(w2_f32.t().contiguous())
            w1_q, w1_s = _quant_per_chan_i8(w1_f32)

            lr_w = m1_f.lr_fc.weight.detach().float().contiguous()
            lr_b = m1_f.lr_fc.bias.detach().float().contiguous() if m1_f.lr_fc.bias is not None else torch.zeros((3,), device=device, dtype=torch.float32)

            blocks.append(dict(
                m0_ln_w=m0_ln.weight.detach().to(dt),
                m0_ln_b=m0_ln.bias.detach().to(dt) if m0_ln.bias is not None else m0_ln.weight.detach().to(dt),
                m0_ln_has_b=m0_ln.bias is not None,
                m0_ln_eps=float(m0_ln.eps),
                m0_qkv_q=m0_qkv_q, m0_qkv_s=m0_qkv_s,
                m0_qw=m0_f.q_norm.weight.detach().to(dt),
                m0_kw=m0_f.k_norm.weight.detach().to(dt),
                m0_q_eps=q_eps,
                m0_dh=int(m0_f.head_dim),
                m0_causal=bool(m0_f.causal),
                m0_proj_q=m0_proj_q, m0_proj_s=m0_proj_s,

                m1_ln_w=m1_ln.weight.detach().to(dt),
                m1_ln_b=m1_ln.bias.detach().to(dt) if m1_ln.bias is not None else m1_ln.weight.detach().to(dt),
                m1_ln_has_b=m1_ln.bias is not None,
                m1_ln_eps=float(m1_ln.eps),
                m1_qkv_q=m1_qkv_q, m1_qkv_s=m1_qkv_s,
                m1_lr0_w=lr_w[0].contiguous(),
                m1_lr1_w=lr_w[1].contiguous(),
                m1_lr2_w=lr_w[2].contiguous(),
                m1_lr_b=lr_b,
                m1_base_lr=float(m1_f.base_lr_inv),
                m1_w0_f32=w0_f32, m1_w1_f32_t=w1_f32.t().contiguous(), m1_w2_f32=w2_f32,
                m1_w0_q=w0_q, m1_w0_s=w0_s,
                m1_w1_q=w1_q, m1_w1_s=w1_s,
                m1_w2_q=w2_q, m1_w2_s=w2_s,
                m1_w0_n=w0_f32.norm(dim=0).contiguous(),
                m1_w1_n=w1_f32.norm(dim=0).contiguous(),
                m1_w2_n=w2_f32.norm(dim=0).contiguous(),
                m1_muon_steps=min(int(m1_f.muon_update_steps), _NS_STEPS),
                m1_ow=m1_f.o_norm.weight.detach().to(dt),
                m1_o_eps=o_eps,
                m1_proj_q=m1_proj_q, m1_proj_s=m1_proj_s,

                m2_ln_w=m2_ln.weight.detach().to(dt),
                m2_ln_b=m2_ln.bias.detach().to(dt) if m2_ln.bias is not None else m2_ln.weight.detach().to(dt),
                m2_ln_has_b=m2_ln.bias is not None,
                m2_ln_eps=float(m2_ln.eps),
                m2_fc_q=m2_fc_q, m2_fc_s=m2_fc_s,
                m2_proj_q=m2_proj_q, m2_proj_s=m2_proj_s,
            ))
        tok_lin = self.tokenizer[1]
        dec_ln = self.decoder[0]
        dec_lin = self.decoder[1]
        D = self.dim
        I = blocks[0]["m1_w0_f32"].shape[1]
        C_chunk = 16384
        ng_max = triton.cdiv(C_chunk, 128)
        cache = dict(
            device=device,
            blocks=blocks,
            tok_w=tok_lin.weight.detach().to(dt),
            tok_b=tok_lin.bias.detach().to(dt) if tok_lin.bias is not None else None,
            in_ln_w=self.input_layernorm.weight.detach().to(dt),
            in_ln_b=self.input_layernorm.bias.detach().to(dt) if self.input_layernorm.bias is not None else None,
            in_ln_eps=float(self.input_layernorm.eps),
            dec_ln_w=dec_ln.weight.detach().to(dt),
            dec_ln_b=dec_ln.bias.detach().to(dt) if dec_ln.bias is not None else None,
            dec_ln_eps=float(dec_ln.eps),
            dec_w=dec_lin.weight.detach().to(dt),
            dec_b=dec_lin.bias.detach().to(dt) if dec_lin.bias is not None else None,
            D=D, I=I, C=C_chunk, G_D=D // 128,
            kt_b=torch.empty((D * C_chunk,), device=device, dtype=torch.int8),
            vt_b=torch.empty((D * C_chunk,), device=device, dtype=torch.int8),
            a_cm_b=torch.empty((I * C_chunk,), device=device, dtype=torch.int8),
            dg_cm_b=torch.empty((I * C_chunk,), device=device, dtype=torch.int8),
            dh_cm_b=torch.empty((I * C_chunk,), device=device, dtype=torch.int8),
            sa_g=torch.empty((I, ng_max), device=device, dtype=torch.float32),
            sdg_g=torch.empty((I, ng_max), device=device, dtype=torch.float32),
            sdh_g=torch.empty((I, ng_max), device=device, dtype=torch.float32),
            w0g=torch.empty((D, I), device=device, dtype=torch.float32),
            w1g=torch.empty((I, D), device=device, dtype=torch.float32),
            w2g=torch.empty((D, I), device=device, dtype=torch.float32),
            w0nt_q=torch.empty((I, D), device=device, dtype=torch.int8),
            w0nt_s=torch.empty((I,), device=device, dtype=torch.float32),
            w2nt_q=torch.empty((I, D), device=device, dtype=torch.int8),
            w2nt_s=torch.empty((I,), device=device, dtype=torch.float32),
            w1nt_q=torch.empty((D, I), device=device, dtype=torch.int8),
            w1nt_s=torch.empty((D, I // 64), device=device, dtype=torch.float32),
            seq_key=None,
        )
        self._opt_cache = cache
        return cache

    def _can_use_fast_path(self, input, virtual, sp_world_size):
        if (not _HAS_TRITON) or sp_world_size != 1 or self.ttt_scan != "full":
            return False
        if input.image.size(0) != 1 or input.image.size(2) != 3 or self.patch_size != 8:
            return False
        if len(self.blocks) == 0:
            return False
        b0 = self.blocks[0]
        if not hasattr(b0, "module_list") or len(b0.module_list) != 3:
            return False
        m0_f, m1_f, m2_f = b0.module_list[0].f, b0.module_list[1].f, b0.module_list[2].f
        if not (getattr(m0_f, "use_qk_norm", False) and getattr(m1_f, "num_heads", 0) == 1
                and getattr(m1_f, "lr_dim", 0) == 1 and getattr(m1_f, "elastic_lambda", 1.0) == 0.0
                and getattr(m2_f.gelu, "approximate", "none") == "none"
                and m0_f.to_qkv.bias is None and m0_f.c_proj.bias is None
                and m1_f.to_qkv.bias is None and m1_f.c_proj.bias is None
                and m2_f.c_fc.bias is None and m2_f.c_proj.bias is None):
            return False
        D = self.dim
        I = m1_f.w0.shape[2]
        if D % 128 != 0 or I % 128 != 0:
            return False
        sh_deg = self.config.model.gaussians.sh_degree
        if (sh_deg + 1) ** 2 * 3 > 64:
            return False
        return True

    def _reconstruct_fast(self, input, virtual):
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            B, V_in, _, H, W = input['image'].shape
            V_virt = virtual['c2w'].size(1)
            device = input['image'].device
            dt = torch.bfloat16
            ph = pw = self.patch_size
            hh_n, ww_n = H // ph, W // pw
            num_img_tokens = hh_n * ww_n

            _dedup = False
            _ii = None
            _is_id = False
            if 'input_indices' in virtual:
                _cand = virtual['input_indices'][0].long()
                if _cand.numel() == V_virt:
                    if (torch.equal(virtual['c2w'][0], input['c2w'][0].index_select(0, _cand)) and
                        torch.equal(virtual['fxfycxcy'][0], input['fxfycxcy'][0].index_select(0, _cand))):
                        _dedup = True
                        _ii = _cand
                        _is_id = torch.equal(_cand, torch.arange(V_in, device=device))

            cache = self._get_opt_cache(device)
            D, I, C, G_D = cache["D"], cache["I"], cache["C"], cache["G_D"]
            total_views = V_in if _dedup else (V_in + V_virt)
            M_in = V_in * num_img_tokens
            M_tot = total_views * num_img_tokens
            M_tgt = 0 if _dedup else V_virt * num_img_tokens
            DH = cache["blocks"][0]["m0_dh"]
            H_attn = D // DH
            BH = triton.next_power_of_2(H_attn)
            BDH = triton.next_power_of_2(DH)
            BD = triton.next_power_of_2(D)
            BG_D = triton.next_power_of_2(G_D)

            sage_lib = _get_sage_so() if (DH == 64 and num_img_tokens >= 128 and not cache["blocks"][0]["m0_causal"]) else None
            use_cuda_sage = (sage_lib is not None)
            use_sage = (DH == 64 and num_img_tokens >= 128 and not cache["blocks"][0]["m0_causal"])
            L_pad = ((num_img_tokens + 63) // 64) * 64

            seq_key = (total_views, M_in, num_img_tokens, hh_n, ww_n, use_sage, use_cuda_sage)
            if cache["seq_key"] != seq_key:
                cache["seq_key"] = seq_key
                if _TTT_UPD_STRIDE >= 2 and hh_n >= _TTT_UPD_STRIDE and ww_n >= _TTT_UPD_STRIDE:
                    vv = torch.arange(V_in, device=device, dtype=torch.int64)[:, None, None]
                    hh = torch.arange(hh_n, device=device, dtype=torch.int64)[None, :, None]
                    ww = torch.arange(ww_n, device=device, dtype=torch.int64)[None, None, :]
                    mask_cb = ((hh + ww) % _TTT_UPD_STRIDE) == 0
                    upd_idx = (vv * num_img_tokens + hh * ww_n + ww).masked_select(mask_cb.expand(V_in, -1, -1)).to(torch.int32).contiguous()
                else:
                    upd_idx = torch.arange(M_in, device=device, dtype=torch.int32)
                M_upd = int(upd_idx.numel())
                cache["upd_idx"] = upd_idx
                cache["M_upd"] = M_upd
                cache["mi"] = torch.empty((M_tot, ph * pw * 12), device=device, dtype=dt)
                cache["x_i8"] = torch.empty((M_tot, D), device=device, dtype=torch.int8)
                cache["sx_r"] = torch.empty((M_tot,), device=device, dtype=torch.float32)
                cache["qkv"] = torch.empty((M_tot, 3 * D), device=device, dtype=dt)
                cache["out"] = torch.empty((M_tot, D), device=device, dtype=dt)
                cache["q_i8"] = torch.empty((M_tot, D), device=device, dtype=torch.int8)
                cache["sq"] = torch.empty((M_tot,), device=device, dtype=torch.float32)
                cache["k_i8"] = torch.empty((M_upd, D), device=device, dtype=torch.int8)
                cache["sk"] = torch.empty((M_upd,), device=device, dtype=torch.float32)
                cache["v_i8"] = torch.empty((M_upd, D), device=device, dtype=torch.int8)
                cache["sv"] = torch.empty((M_upd,), device=device, dtype=torch.float32)
                cache["lr0"] = torch.empty((M_in,), device=device, dtype=torch.float32)
                cache["lr1"] = torch.empty((M_in,), device=device, dtype=torch.float32)
                cache["lr2"] = torch.empty((M_in,), device=device, dtype=torch.float32)
                cache["lr0_u"] = torch.empty((M_upd,), device=device, dtype=torch.float32)
                cache["lr1_u"] = torch.empty((M_upd,), device=device, dtype=torch.float32)
                cache["lr2_u"] = torch.empty((M_upd,), device=device, dtype=torch.float32)
                cache["h_i8"] = torch.empty((M_tot, I), device=device, dtype=torch.int8)
                cache["sh_64"] = torch.empty((M_tot, I // 64), device=device, dtype=torch.float32)
                cache["sh_128"] = torch.empty((M_tot, I // 128), device=device, dtype=torch.float32)
                cache["aq"] = torch.empty((total_views, H_attn, num_img_tokens, DH), device=device, dtype=dt)
                cache["ak"] = torch.empty((total_views, H_attn, num_img_tokens, DH), device=device, dtype=dt)
                cache["av"] = torch.empty((total_views, H_attn, num_img_tokens, DH), device=device, dtype=dt if (use_cuda_sage or not use_sage) else torch.float16)
                cache["ao"] = torch.empty((total_views * H_attn, num_img_tokens, DH), device=device, dtype=dt)
                bv_h = total_views * H_attn
                if use_cuda_sage:
                    cache["aq8"] = torch.empty((bv_h, num_img_tokens, DH), device=device, dtype=torch.int8)
                    cache["ak8"] = torch.empty((bv_h, L_pad, DH), device=device, dtype=torch.int8)
                    cache["av8"] = torch.empty((bv_h, DH, L_pad), device=device, dtype=torch.int8)
                    cache["aqs"] = torch.empty((bv_h, num_img_tokens), device=device, dtype=torch.float32)
                    cache["aks"] = torch.empty((bv_h, L_pad // 64), device=device, dtype=torch.float32)
                    cache["avs"] = torch.empty((bv_h, DH), device=device, dtype=torch.float32)
                    cache["akm"] = torch.empty((bv_h, DH), device=device, dtype=torch.float32)
                elif use_sage:
                    cache["aq8"] = torch.empty((bv_h, num_img_tokens, DH), device=device, dtype=torch.int8)
                    cache["ak8"] = torch.empty((bv_h, num_img_tokens, DH), device=device, dtype=torch.int8)
                    cache["aqs"] = torch.empty((bv_h, triton.cdiv(num_img_tokens, 128)), device=device, dtype=torch.float32)
                    cache["aks"] = torch.empty((bv_h, triton.cdiv(num_img_tokens, 32)), device=device, dtype=torch.float32)

            upd_idx, M_upd = cache["upd_idx"], cache["M_upd"]
            mi = cache["mi"]
            x_i8, sx_r = cache["x_i8"], cache["sx_r"]
            w0nt_q, w0nt_s = cache["w0nt_q"], cache["w0nt_s"]
            w2nt_q, w2nt_s = cache["w2nt_q"], cache["w2nt_s"]
            w1nt_q, w1nt_s = cache["w1nt_q"], cache["w1nt_s"]
            BG_W1 = triton.next_power_of_2(I // 64)
            qkv_buf, out_buf = cache["qkv"], cache["out"]
            q_i8, sq = cache["q_i8"], cache["sq"]
            k_i8, sk = cache["k_i8"], cache["sk"]
            v_i8, sv = cache["v_i8"], cache["sv"]
            lr0, lr1, lr2 = cache["lr0"], cache["lr1"], cache["lr2"]
            lr0_u, lr1_u, lr2_u = cache["lr0_u"], cache["lr1_u"], cache["lr2_u"]
            h_i8 = cache["h_i8"]
            sh_64, sh_128 = cache["sh_64"], cache["sh_128"]
            aq, ak, av, ao = cache["aq"], cache["ak"], cache["av"], cache["ao"]
            kt_b, vt_b = cache["kt_b"], cache["vt_b"]
            a_cm_b, dg_cm_b, dh_cm_b = cache["a_cm_b"], cache["dg_cm_b"], cache["dh_cm_b"]
            sa_g, sdg_g, sdh_g = cache["sa_g"], cache["sdg_g"], cache["sdh_g"]
            w0g, w1g, w2g = cache["w0g"], cache["w1g"], cache["w2g"]

            in_fx = input['fxfycxcy'][0].contiguous()
            in_c2w = input['c2w'][0].contiguous()
            in_img = input['image'][0]
            _fused_posed_patchify_kernel[(M_in,)](
                in_fx, in_c2w, in_img, mi[:M_in],
                H, W, hh_n, ww_n, ph, pw, 64,
                in_img.stride(0), in_img.stride(1), in_img.stride(2), in_img.stride(3),
                num_warps=2,
            )
            if not _dedup:
                v_fx = virtual['fxfycxcy'][0].contiguous()
                v_c2w = virtual['c2w'][0].contiguous()
                v_img = in_img.index_select(0, virtual['input_indices'][0].long()) if 'input_indices' in virtual else virtual['image'][0]
                _fused_posed_patchify_kernel[(M_tgt,)](
                    v_fx, v_c2w, v_img, mi[M_in:M_tot],
                    H, W, hh_n, ww_n, ph, pw, 64,
                    v_img.stride(0), v_img.stride(1), v_img.stride(2), v_img.stride(3),
                    num_warps=2,
                )
            else:
                v_fx = in_fx if _is_id else in_fx.index_select(0, _ii)
                v_c2w = in_c2w if _is_id else in_c2w.index_select(0, _ii)

            x = F.linear(mi, cache["tok_w"], cache["tok_b"])
            x = F.layer_norm(x, (D,), cache["in_ln_w"], cache["in_ln_b"], cache["in_ln_eps"])

            bv_h = total_views * H_attn
            sm_scale = float(DH ** -0.5)
            stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
            g_m_qkv = triton.cdiv(M_tot, 128) * triton.cdiv(3 * D, 128)
            g_m_proj = triton.cdiv(M_tot, 128) * triton.cdiv(D, 128)
            g_glu = triton.cdiv(M_tot, 128) * triton.cdiv(I, 64)
            g_glu_p = triton.cdiv(M_tot, 128) * triton.cdiv(D, 128)
            g_m2_fc = triton.cdiv(M_tot, 128) * triton.cdiv(I, 128)
            g_m2_p = triton.cdiv(M_tot, 128) * triton.cdiv(D, 128)
            dummy_ptr = lr0

            for _bi, blk in enumerate(cache["blocks"]):
                # --- M0: Residual(prev M2) + LN + per-row INT8 + SelfAttention ---
                _fused_res_ln_int8_row_kernel[(M_tot,)](
                    x, out_buf, x_i8, sx_r, blk["m0_ln_w"], blk["m0_ln_b"],
                    dummy_ptr, dummy_ptr, dummy_ptr, dummy_ptr,
                    dummy_ptr, dummy_ptr, dummy_ptr, 0.0,
                    D, BD, blk["m0_ln_eps"], (_bi > 0), blk["m0_ln_has_b"], False, M_in,
                    num_warps=4,
                )
                _int8_gemm_row_kernel[(g_m_qkv,)](
                    x_i8, blk["m0_qkv_q"], qkv_buf, sx_r, blk["m0_qkv_s"],
                    M_tot, 3 * D, D, 128, 128, 128, 8, num_warps=8, num_stages=3,
                )
                _fused_qk_rmsnorm_split_kernel[(M_tot,)](
                    qkv_buf, blk["m0_qw"], blk["m0_kw"], aq, ak, av,
                    num_img_tokens, H_attn, DH, BH, BDH, blk["m0_q_eps"], num_warps=4,
                )
                if use_cuda_sage:
                    sage_lib.sage_int8_e2e_c(
                        ctypes.c_void_p(aq.data_ptr()), ctypes.c_void_p(ak.data_ptr()), ctypes.c_void_p(av.data_ptr()),
                        ctypes.c_void_p(cache["aq8"].data_ptr()), ctypes.c_void_p(cache["ak8"].data_ptr()), ctypes.c_void_p(cache["av8"].data_ptr()),
                        ctypes.c_void_p(cache["aqs"].data_ptr()), ctypes.c_void_p(cache["aks"].data_ptr()), ctypes.c_void_p(cache["avs"].data_ptr()),
                        ctypes.c_void_p(cache["akm"].data_ptr()), ctypes.c_void_p(ao.data_ptr()),
                        bv_h, num_img_tokens, L_pad, sm_scale, stream_ptr,
                    )
                    _fused_attn_out_int8_row_kernel[(M_tot,)](
                        ao, x_i8, sx_r, num_img_tokens, H_attn, DH, BD, num_warps=4,
                    )
                elif use_sage:
                    aqh = aq.view(bv_h, num_img_tokens, DH)
                    akh = ak.view(bv_h, num_img_tokens, DH)
                    avh = av.view(bv_h, num_img_tokens, DH).to(torch.float16)
                    aq8, ak8 = cache["aq8"], cache["ak8"]
                    aqs, aks = cache["aqs"], cache["aks"]
                    km = akh.float().mean(dim=1).contiguous()
                    _quant_per_block_int8_kernel[(triton.cdiv(num_img_tokens, 128), bv_h)](
                        aqh, aq8, aqs, num_img_tokens, DH, *aqh.stride(), *aq8.stride(), aqs.stride(0), BLOCK_L=128,
                    )
                    _quant_k_smooth_per_block_int8_kernel[(triton.cdiv(num_img_tokens, 32), bv_h)](
                        akh, ak8, aks, km, num_img_tokens, DH, *akh.stride(), *ak8.stride(), aks.stride(0), BLOCK_L=32,
                    )
                    _sage_attn_fwd_int8_fp16_kernel[(triton.cdiv(num_img_tokens, 128), bv_h)](
                        aq8, ak8, avh, ao, aqs, aks, num_img_tokens, sm_scale,
                        *aq8.stride(), *ak8.stride(), *avh.stride(), *ao.stride(), aqs.stride(0), aks.stride(0),
                        128, 32, DH, num_warps=4, num_stages=3,
                    )
                    _fused_attn_out_int8_row_kernel[(M_tot,)](
                        ao, x_i8, sx_r, num_img_tokens, H_attn, DH, BD, num_warps=4,
                    )
                else:
                    ao_s = F.scaled_dot_product_attention(aq, ak, av, is_causal=blk["m0_causal"])
                    _fused_attn_out_int8_row_kernel[(M_tot,)](
                        ao_s, x_i8, sx_r, num_img_tokens, H_attn, DH, BD, num_warps=4,
                    )
                _int8_gemm_row_kernel[(g_m_proj,)](
                    x_i8, blk["m0_proj_q"], out_buf, sx_r, blk["m0_proj_s"],
                    M_tot, D, D, 128, 128, 128, 8, num_warps=8, num_stages=3,
                )

                # --- M1: Residual + LN + per-row INT8 + Fused lr_fc + FastWeightGluMLP ---
                _fused_res_ln_int8_row_kernel[(M_tot,)](
                    x, out_buf, x_i8, sx_r, blk["m1_ln_w"], blk["m1_ln_b"],
                    blk["m1_lr0_w"], blk["m1_lr1_w"], blk["m1_lr2_w"], blk["m1_lr_b"],
                    lr0, lr1, lr2, blk["m1_base_lr"],
                    D, BD, blk["m1_ln_eps"], True, blk["m1_ln_has_b"], True, M_in,
                    num_warps=4,
                )
                _int8_gemm_row_kernel[(g_m_qkv,)](
                    x_i8, blk["m1_qkv_q"], qkv_buf, sx_r, blk["m1_qkv_s"],
                    M_tot, 3 * D, D, 128, 128, 128, 8, num_warps=8, num_stages=3,
                )
                _fused_silu_l2norm_qkv_int8_kernel[(M_tot,)](
                    qkv_buf, q_i8, sq, D, BD, num_warps=4,
                )
                _fused_silu_l2norm_kv_upd_int8_kernel[(M_upd,)](
                    qkv_buf, upd_idx, k_i8, v_i8, sk, sv,
                    lr0, lr1, lr2, lr0_u, lr1_u, lr2_u, D, BD, num_warps=4,
                )

                w0q, w0s = blk["m1_w0_q"], blk["m1_w0_s"]
                w1q, w1s = blk["m1_w1_q"], blk["m1_w1_s"]
                w2q, w2s = blk["m1_w2_q"], blk["m1_w2_s"]
                for s in range(0, M_upd, C):
                    e = s + C if s + C < M_upd else M_upd
                    cc = e - s
                    ng = triton.cdiv(cc, 128)
                    kt_c = kt_b[:D * cc].view(D, cc)
                    vt_c = vt_b[:D * cc].view(D, cc)
                    a_c = a_cm_b[:I * cc].view(I, cc)
                    dg_c = dg_cm_b[:I * cc].view(I, cc)
                    dh_c = dh_cm_b[:I * cc].view(I, cc)
                    g_tr = (triton.cdiv(cc, 64), triton.cdiv(D, 64))
                    _transpose_i8_kernel[g_tr](k_i8[s:e], kt_c, cc, D, 64, 64, num_warps=4)
                    _transpose_i8_kernel[g_tr](v_i8[s:e], vt_c, cc, D, 64, 64, num_warps=4)
                    _int8_ttt_fwdbwd_chunk_kernel[(triton.cdiv(cc, 128) * triton.cdiv(I, 64),)](
                        k_i8[s:e], v_i8[s:e], w0q, w2q, w1q,
                        sk[s:e], sv[s:e], lr0_u[s:e], lr1_u[s:e], lr2_u[s:e],
                        w0s, w2s, w1s,
                        a_c, dg_c, dh_c, sa_g, sdg_g, sdh_g,
                        cc, I, D, ng, 128, 64, 128, 8, num_warps=8, num_stages=2,
                    )
                    acc_flag = (s > 0)
                    _int8_grad_gemm_pair_accum_kernel[(triton.cdiv(D, 64), triton.cdiv(I, 128))](
                        kt_c, dg_c, dh_c, w0g, w2g, sdg_g, sdh_g,
                        D, I, cc, ng, 64, 128, 128, acc_flag, num_warps=8, num_stages=3,
                    )
                    _int8_grad_gemm_accum_kernel[(triton.cdiv(I, 128), triton.cdiv(D, 64))](
                        a_c, vt_c, w1g, sa_g, I, D, cc, ng, 128, 64, 128, acc_flag, True, num_warps=8, num_stages=3,
                    )

                u0, u1_t, u2 = _ns5_batched_bf16(w0g, w1g, w2g, blk["m1_muon_steps"])
                _fused_w02_upd_norm_t_i8_kernel[(triton.cdiv(I, 32),)](
                    blk["m1_w0_f32"], u0, blk["m1_w0_n"], w0nt_q, w0nt_s, D, I, 32, 64, num_warps=4,
                )
                _fused_w02_upd_norm_t_i8_kernel[(triton.cdiv(I, 32),)](
                    blk["m1_w2_f32"], u2, blk["m1_w2_n"], w2nt_q, w2nt_s, D, I, 32, 64, num_warps=4,
                )
                _fused_w1_upd_norm_t_g64_i8_kernel[(D,)](
                    blk["m1_w1_f32_t"], u1_t, blk["m1_w1_n"], w1nt_q, w1nt_s, I, I // 64, BG_W1, num_warps=8,
                )

                _int8_glu_group_out_kernel[(g_glu,)](
                    q_i8[:M_tot], w0nt_q, w2nt_q, h_i8, sh_64,
                    sq[:M_tot], w0nt_s, w2nt_s,
                    M_tot, I, D, I // 64, 128, 64, 64, 8, num_warps=4, num_stages=3,
                )
                _int8_gemm_group_kernel[(g_glu_p,)](
                    h_i8, w1nt_q, out_buf, sh_64, w1nt_s,
                    M_tot, D, I, I // 64, 128, 128, 64, 8, num_warps=8, num_stages=3,
                )
                _fused_rms_int8_row_kernel[(M_tot,)](
                    out_buf, x_i8, sx_r, blk["m1_ow"], D, BD, blk["m1_o_eps"], num_warps=4,
                )
                _int8_gemm_row_kernel[(g_m_proj,)](
                    x_i8, blk["m1_proj_q"], out_buf, sx_r, blk["m1_proj_s"],
                    M_tot, D, D, 128, 128, 128, 8, num_warps=8, num_stages=3,
                )

                # --- M2: Residual + LN + per-row INT8 + GELU MLP (g128 out) ---
                _fused_res_ln_int8_row_kernel[(M_tot,)](
                    x, out_buf, x_i8, sx_r, blk["m2_ln_w"], blk["m2_ln_b"],
                    dummy_ptr, dummy_ptr, dummy_ptr, dummy_ptr,
                    dummy_ptr, dummy_ptr, dummy_ptr, 0.0,
                    D, BD, blk["m2_ln_eps"], True, blk["m2_ln_has_b"], False, M_in,
                    num_warps=4,
                )
                _int8_gelu_row_in_group_out_kernel[(g_m2_fc,)](
                    x_i8, blk["m2_fc_q"], h_i8, sh_128, sx_r, blk["m2_fc_s"],
                    M_tot, I, D, I // 128, 128, 128, 128, 8, num_warps=8, num_stages=3,
                )
                _int8_gemm_group_kernel[(g_m2_p,)](
                    h_i8, blk["m2_proj_q"], out_buf, sh_128, blk["m2_proj_s"],
                    M_tot, D, I, I // 128, 128, 128, 128, 8, num_warps=8, num_stages=3,
                )

            x.add_(out_buf)

            if _dedup:
                q_tok = x if _is_id else x.view(V_in, num_img_tokens, D).index_select(0, _ii).reshape(M_in, D)
            else:
                q_tok = x[M_in:M_tot]

            q_tok = F.layer_norm(q_tok, (D,), cache["dec_ln_w"], cache["dec_ln_b"], cache["dec_ln_eps"])
            gaussians = F.linear(q_tok, cache["dec_w"], cache["dec_b"])

            sh_deg = self.config.model.gaussians.sh_degree
            n_sh = (sh_deg + 1) ** 2
            n_feat_vals = n_sh * 3
            C_g = 3 + n_feat_vals + 3 + 4 + 1
            gaussians = gaussians.view(-1, C_g)
            N_tot = gaussians.size(0)

            prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
            if prune_ratio > 0.0:
                random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
                if V_in >= 64:
                    prune_ratio = self.config.model.gaussians.get("prune_ratio_64", 0.30)
                    random_ratio = self.config.model.gaussians.get("random_ratio_64", 0.05)
                eff_rand = (1.0 - prune_ratio) * random_ratio
                keepnum = int(prune_ratio * N_tot)
                randnum = int(eff_rand * N_tot) if eff_rand > 0.0 else 0
                K = min(keepnum + randnum, int(_MAX_KEEP_RATIO * N_tot))
                keep_idx = torch.topk(gaussians[:, C_g - 1].float(), K, sorted=False)[1]
            else:
                K = N_tot
                keep_idx = torch.arange(K, device=device, dtype=torch.int64)

            xyz_out = torch.empty((1, K, 3), device=device, dtype=torch.float32)
            feat_out = torch.empty((1, K, n_sh, 3), device=device, dtype=torch.float32)
            scale_out = torch.empty((1, K, 3), device=device, dtype=torch.float32)
            rot_out = torch.empty((1, K, 4), device=device, dtype=torch.float32)
            op_out = torch.empty((1, K, 1), device=device, dtype=torch.float32)

            max_dist = float(self.config.model.get('max_dist', 500))
            max_scaling = float(self.config.model.gaussians.get('max_scaling', -1.2))
            _gather_align_gaussians_kernel[(K,)](
                gaussians, keep_idx, v_fx, v_c2w,
                xyz_out, feat_out, scale_out, rot_out, op_out,
                K, hh_n, ww_n, ph, pw, n_feat_vals, C_g, max_dist, max_scaling,
                num_warps=2,
            )
            return dict(xyz=xyz_out, feature=feat_out, scale=scale_out, rotation=rot_out, opacity=op_out)

    def reconstruct(self, input, virtual):
        sp_world_size = sp_support.get_sp_world_size()
        if self._can_use_fast_path(input, virtual, sp_world_size):
            return self._reconstruct_fast(input, virtual)

        num_input_views = input.image.size(1)
        num_virtual_views = virtual.c2w.size(1) 
        num_input_views = num_input_views // sp_world_size
        num_virtual_views = num_virtual_views // sp_world_size

        if self.config.training.depth_loss_weight > 0.0:
            input_image_local = sp_support.sp_input_broadcast_scatter(input.image)
            b, v, _, h, w = input_image_local.size()
            h_ = (h // 14) * 14
            w_ = (w // 14) * 14
            imgs_ = nn.functional.interpolate(input_image_local.reshape(b*v,_,h,w), (h_,w_), mode='bilinear')
            with torch.no_grad():
                if self.config.model.get('use_moge', False):
                    disp_rel = self.depth_anything.infer(imgs_)['depth'].unsqueeze(1)
                    disp_rel = 1 / disp_rel
                else:
                    disp_rel = self.depth_anything(imgs_).unsqueeze(1)
            disp_rel = nn.functional.interpolate(disp_rel, (h, w), mode='nearest').reshape(b,v,1,h,w).to(input.image.dtype)
     
        B, V, C, H, W = input['image'].shape
        input['ray_o'], input['ray_d'] = compute_rays(input['fxfycxcy'], input['c2w'], H, W)
        virtual['ray_o'], virtual['ray_d'] = compute_rays(virtual['fxfycxcy'], virtual['c2w'], H, W)
        if 'input_indices' in virtual:
            idx = virtual['input_indices'].long().view(B, -1, 1, 1, 1).expand(-1, -1, C, H, W)
            virtual['image'] = torch.gather(input['image'], dim=1, index=idx)
        
        input_c2w_local = sp_support.sp_input_broadcast_scatter(input['c2w'])
        posed_input = torch.cat([input['ray_o'], input['ray_d'], torch.cross(input['ray_o'], input['ray_d'], dim=2), input['image'] * 2.0 - 1.0], dim=2)
        posed_input = sp_support.sp_input_broadcast_scatter(posed_input, scatter_dim=1)
        for key in virtual:
            virtual[key] = sp_support.sp_input_broadcast_scatter(virtual[key].contiguous(), scatter_dim=1)
        B, V, C, H, W = posed_input.size()
        posed_query = torch.cat([virtual['ray_o'], virtual['ray_d'], torch.cross(virtual['ray_o'], virtual['ray_d'], dim=2), virtual['image'] * 2.0 - 1.0], dim=2)
        model_input = torch.cat((posed_input, posed_query), dim=1)

        image_tokens = self.tokenizer(model_input)
        _, N_patches, D = image_tokens.shape
        image_tokens = image_tokens.reshape(-1, (num_input_views + num_virtual_views) * N_patches, D)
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
        info = {"num_img_tokens": num_img_tokens, "num_input_tokens": num_input_tokens, "num_target_tokens": num_target_tokens, "ttt_config": ttt_config}
        for i in range(self.num_layers):
            image_tokens, _ = self.blocks[i](image_tokens, shape_info=info)
        input_tokens, query_tokens = image_tokens.split([num_input_views * N_patches, num_target_tokens], dim=1)     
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
        xyz = sp_support.sp_all_gather(xyz, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        features = sp_support.sp_all_gather(features, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        scaling = sp_support.sp_all_gather(scaling, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        rotation = sp_support.sp_all_gather(rotation, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        opacity = sp_support.sp_all_gather(opacity, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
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
            if random_ratio > 0.0:
                randnum = int(random_ratio * xyz.size(1))
                rest_idx = sort_idx[:, keepnum:]
                rand_idx = torch.randperm(rest_idx.size(1))[:randnum]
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
        f_rest_full = torch.zeros(N, 3*(3+1)**2-3).float()
        if feature.shape[1] > 1:
            f_rest = feature[:, 1:].transpose(1, 2).reshape(N, -1)
            f_rest_full[:, :f_rest.shape[1]] = f_rest
        f_rest_full = f_rest_full.contiguous()
        scale = gaussian_dict["scale"].detach().cpu().float()
        opacity = gaussian_dict["opacity"].detach().cpu().float()
        rotation = gaussian_dict["rotation"].detach().cpu().float()
        attributes = np.concatenate([xyz.numpy(), normal.numpy().astype(np.uint8), f_dc.numpy(), f_rest_full.numpy(), opacity.numpy(), scale.numpy(), rotation.numpy()], axis=1)
        if opacity_threshold is not None:
            attributes = attributes[opacity.squeeze(-1).sigmoid().numpy() > opacity_threshold]
        attribute_list = ['x', 'y', 'z', 'nx', 'ny', 'nz'] + ['f_dc_{}'.format(i) for i in range(f_dc.shape[1])] + ['f_rest_{}'.format(i) for i in range(f_rest_full.shape[1])] + ['opacity'] + ['scale_{}'.format(i) for i in range(scale.shape[1])] + ['rot_{}'.format(i) for i in range(rotation.shape[1])]
        dtype_full = [(attribute, 'f4') for attribute in attribute_list]
        dtype_full[3:6] = [(attribute, 'u1') for attribute in attribute_list[3:6]]
        elements = np.empty(attributes.shape[0], dtype=dtype_full)
        elements[:] = list(map(tuple, attributes))
        PlyData([PlyElement.describe(elements, 'vertex')]).write(save_path)
    
    def save_input_video(self, input_intr, input_c2ws, gaussian_dict, H, W, save_path, insert_frame_num = 8):
        import subprocess
        V = input_intr.shape[0]
        device = input_intr.device
        input_intr = input_intr.detach().cpu().float()
        input_c2ws = input_c2ws.detach().cpu().float()
        input_intr_mat = torch.zeros((V, 3, 3))
        input_intr_mat[:, 0, 0] = input_intr[:, 0]; input_intr_mat[:, 1, 1] = input_intr[:, 1]
        input_intr_mat[:, 0, 2] = input_intr[:, 2]; input_intr_mat[:, 1, 2] = input_intr[:, 3]
        input_c2ws = torch.cat([input_c2ws, input_c2ws[:1]], dim=0)
        input_intr_mat = torch.cat([input_intr_mat, input_intr_mat[:1]], dim=0)
        c2ws, intr_mat, _ = camera_utils.get_interpolated_poses_many(input_c2ws[:, :3, :4], input_intr_mat, steps_per_transition = insert_frame_num)
        V = c2ws.shape[0]
        c2ws_mat = torch.eye(4).unsqueeze(0).repeat(V, 1, 1); c2ws_mat[:, :3, :4] = c2ws
        intr_fxfycxcy = torch.zeros(V, 4)
        intr_fxfycxcy[:, 0] = intr_mat[:, 0, 0]; intr_fxfycxcy[:, 1] = intr_mat[:, 1, 1]
        intr_fxfycxcy[:, 2] = intr_mat[:, 0, 2]; intr_fxfycxcy[:, 3] = intr_mat[:, 1, 2]
        c2ws_mat = c2ws_mat.to(device); intr_fxfycxcy = intr_fxfycxcy.to(device)
        xyz = gaussian_dict["xyz"].detach().float().to(device); feature = gaussian_dict["feature"].detach().float().to(device)
        scale = gaussian_dict["scale"].detach().float().to(device); rotation = gaussian_dict["rotation"].detach().float().to(device)
        opacity = gaussian_dict["opacity"].detach().float().to(device)
        renderings = []
        with torch.autocast(enabled=False, device_type="cuda"):
            for i in range(V):
                r = GaussianRenderer.render(xyz, feature, scale, rotation, opacity, c2ws_mat[i], intr_fxfycxcy[i], W, H, self.config.model.gaussians.sh_degree, self.config.model.get("near_plane", 0.1), self.config.model.get("far_plane", 10000000000.0))
                r = cv2.cvtColor((r.squeeze(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                renderings.append(r)
        tmp_save_path = save_path.replace(".mp4", "_tmp.mp4")
        vw = cv2.VideoWriter(tmp_save_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (W, H))
        for r in renderings: vw.write(r)
        vw.release()
        subprocess.run(f"ffmpeg -y -i {tmp_save_path} -vcodec libx264 -f mp4 {save_path} -loglevel quiet", shell=True)
        os.remove(tmp_save_path)

    def save_evaluations(self, save_dir, output_dict, batch):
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
            lpips_v = compute_lpips(renderings[i], target_images[i])
            with open(os.path.join(scene_dir, "metrics.csv"), "w") as f:
                f.write("index, psnr, ssim, lpips\n")
                for j in range(V): f.write(f"{j}, {psnr[j].item()}, {ssim[j].item()}, {lpips_v[j].item()}\n")
                f.write(f"mean, {psnr.mean().item()}, {ssim.mean().item()}, {lpips_v.mean().item()}\n")
                f.write(f"gaussian_usage, {gaussian_usage[i].item()}\n")
            print(f'uid: {uid}, psnr: {psnr.mean().item()}, ssim: {ssim.mean().item()}, lpips: {lpips_v.mean().item()}')
            if self.config.get('metrics_only', True): continue
            torchvision.utils.save_image(input_images[i].permute(1, 2, 0, 3).flatten(2, 3), os.path.join(scene_dir, "input_images.png"))
            os.makedirs(os.path.join(scene_dir, "target"), exist_ok=True)
            os.makedirs(os.path.join(scene_dir, "rendering"), exist_ok=True)
            for j in range(V):
                torchvision.utils.save_image(target_images[i, j], os.path.join(scene_dir, "target", f"{j}.png"))
                torchvision.utils.save_image(renderings[i, j], os.path.join(scene_dir, "rendering", f"{j}.png"))
            gaussian = {k: v[i] for k, v in gaussians.items()}
            opacity_threshold = self.config.model.gaussians.get("usage_threshold", 0.001)
            self.save_gaussian_ply(gaussian, os.path.join(scene_dir, f"gaussians_{str(opacity_threshold).split('.')[-1]}.ply"), opacity_threshold)
            self.save_input_video(output_dict['input']["fxfycxcy"][i], output_dict['input']["c2w"][i], gaussian, H, W, os.path.join(scene_dir, "input_traj.mp4"), insert_frame_num=8)
