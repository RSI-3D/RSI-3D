// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

template<int C_VAL>
__global__ void lpips_norm_diff_lin_fb_k(
    int N_pix,
    const __half* __restrict__ x0,
    const __half* __restrict__ x1,
    const float* __restrict__ lin_w,
    __half* __restrict__ grad_x0,
    float* __restrict__ loss_out,
    float scale, float eps, bool apply_relu_mask, bool compute_loss
) {
    constexpr int V = C_VAL / 32;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;

    float local_loss = 0.f;
    if (warp_global < N_pix) {
        const int base = warp_global * C_VAL;
        float v0[V], v1[V], wv[V];
        float s0 = 0.f, s1 = 0.f;
        #pragma unroll
        for (int i = 0; i < V; ++i) {
            int c = lane + i * 32;
            float a = __half2float(x0[base + c]);
            float b = __half2float(x1[base + c]);
            v0[i] = a; v1[i] = b; wv[i] = lin_w[c];
            s0 += a * a; s1 += b * b;
        }
        for (int off = 16; off > 0; off >>= 1) {
            s0 += __shfl_xor_sync(0xffffffff, s0, off);
            s1 += __shfl_xor_sync(0xffffffff, s1, off);
        }
        float inv0 = 1.0f / (sqrtf(s0) + eps), inv1 = 1.0f / (sqrtf(s1) + eps);
        float dot = 0.f;
        float df0[V];
        #pragma unroll
        for (int i = 0; i < V; ++i) {
            float f0 = v0[i] * inv0, f1 = v1[i] * inv1;
            float d = f0 - f1;
            if (compute_loss) local_loss += wv[i] * d * d;
            float g = (2.f * scale) * wv[i] * d;
            df0[i] = g;
            dot += f0 * g;
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
        #pragma unroll
        for (int i = 0; i < V; ++i) {
            int c = lane + i * 32;
            float f0 = v0[i] * inv0;
            float gx = inv0 * (df0[i] - f0 * dot);
            if (apply_relu_mask && v0[i] <= 0.f) gx = 0.f;
            grad_x0[base + c] = __float2half_rn(gx);
        }
    }
    if (compute_loss) {
        for (int off = 16; off > 0; off >>= 1) local_loss += __shfl_down_sync(0xffffffff, local_loss, off);
        __shared__ float s_loss[8];
        if (lane == 0) s_loss[warp_in_block] = local_loss;
        __syncthreads();
        if (threadIdx.x == 0) {
            float sum = 0.f;
            for (int w = 0; w < warps_per_block; ++w) sum += s_loss[w];
            atomicAdd(loss_out, sum * scale);
        }
    }
}

__global__ void maxpool3x3_s2_fwd_f16_k(
    int H, int W, int Ho, int Wo, int C,
    const __half* __restrict__ inp,
    __half* __restrict__ out,
    uint8_t* __restrict__ argmax
) {
    int total = Ho * Wo * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    int pix = idx / C;
    int ox = pix % Wo, oy = pix / Wo;
    int iy0 = oy * 2, ix0 = ox * 2;
    float best = -1e30f;
    uint8_t best_k = 0;
    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        int iy = iy0 + ky;
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            float v = __half2float(inp[(iy * W + (ix0 + kx)) * C + c]);
            if (v > best) { best = v; best_k = uint8_t(ky * 3 + kx); }
        }
    }
    out[idx] = __float2half_rn(best);
    argmax[idx] = best_k;
}

__global__ void maxpool3x3_s2_bwd_add_relu_f16_k(
    int H, int W, int Ho, int Wo, int C,
    const __half* __restrict__ x0,
    const __half* __restrict__ grad_branch,
    const __half* __restrict__ grad_pool,
    const uint8_t* __restrict__ argmax,
    __half* __restrict__ grad_in
) {
    int total = H * W * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (__half2float(x0[idx]) <= 0.f) {
        grad_in[idx] = __float2half(0.f);
        return;
    }
    int c = idx % C;
    int pix = idx / C;
    int ix = pix % W, iy = pix / W;
    float g = __half2float(grad_branch[idx]);
    int oy_min = (iy >= 2) ? ((iy - 1) >> 1) : 0;
    int oy_max = min(Ho - 1, iy >> 1);
    int ox_min = (ix >= 2) ? ((ix - 1) >> 1) : 0;
    int ox_max = min(Wo - 1, ix >> 1);
    for (int oy = oy_min; oy <= oy_max; ++oy) {
        int ky = iy - 2 * oy;
        for (int ox = ox_min; ox <= ox_max; ++ox) {
            int kx = ix - 2 * ox;
            int oidx = (oy * Wo + ox) * C + c;
            if (argmax[oidx] == uint8_t(ky * 3 + kx)) {
                g += __half2float(grad_pool[oidx]);
            }
        }
    }
    grad_in[idx] = __float2half_rn(g);
}

__global__ void add_relu_mask_f16_k(
    int n, const __half* __restrict__ a, const __half* __restrict__ b,
    const __half* __restrict__ x0, __half* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (__half2float(x0[i]) > 0.f) ? __hadd(a[i], b[i]) : __float2half(0.f);
}

__global__ void bias_relu_f16_k(int n_vec, int c2, __half2* __restrict__ x, const __half2* __restrict__ bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vec) return;
    __half2 z = __float2half2_rn(0.f);
    x[i] = __hmax2(__hadd2(x[i], bias[i % c2]), z);
}

// 4x register-reused conv1 dgrad (K=11, S=4, P=2, Cin=3, Cout=64)!
// Each thread computes 4 adjacent ox output cells for 2 phases -> 4x less L1 weight traffic!
// Tile: TY=4, TX=16 output cells (dy tile = 6 x 18 x 64 = 13.8 KB smem).
// Block = 256 threads (8 warps). Each warp handles 4*16 / 4 = 16 threads?
// Actually: 16 threads = 4 rows * 4 groups-of-4 cols. So 16 threads handle all 64 cells of 1 phase!
// 256 threads = 16 half-warps = ALL 16 PHASES IN ONE PASS (1 phase per half-warp, 100% uniform w)!
__global__ void conv1_dgrad_accum_rgb_k(
    int H, int W, int Ho, int Wo,
    const __half* __restrict__ dy,
    const __half* __restrict__ w_kkck,
    const float* __restrict__ pred_cc,
    float* __restrict__ dL_dpred_cc,
    float sc0, float sc1, float sc2
) {
    constexpr int TY = 4;
    constexpr int TX = 16;
    constexpr int SY = TY + 2; // 6
    constexpr int SX = TX + 2; // 18
    __shared__ uint4 s_dy[SY][SX][8];

    const int ox_tile = blockIdx.x * TX;
    const int oy_tile = blockIdx.y * TY;
    const int tid = threadIdx.x;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);

    for (int idx = tid; idx < SY * SX * 8; idx += 256) {
        int v = idx & 7;
        int cell = idx >> 3;
        int sy = cell / SX;
        int sx = cell - sy * SX;
        int gy = oy_tile + sy - 2;
        int gx = ox_tile + sx - 2;
        if (gy >= 0 && gy < Ho && gx >= 0 && gx < Wo) {
            s_dy[sy][sx][v] = reinterpret_cast<const uint4*>(dy + (gy * Wo + gx) * 64)[v];
        } else {
            s_dy[sy][sx][v] = zero4;
        }
    }
    __syncthreads();

    // 16 phases mapped to 16 half-warps (tid >> 4 = 0..15)
    const int phase = tid >> 4;
    const int lane16 = tid & 15;
    const int py = phase >> 2;
    const int px = phase & 3;
    const int local_oy = lane16 >> 2;        // 0..3
    const int local_ox0 = (lane16 & 3) * 4;  // 0, 4, 8, 12

    const int oy_base = oy_tile + local_oy;
    const int y = oy_base * 4 + py - 2;
    if (y < 0 || y >= H) return;

    const int nj = (py < 3) ? 3 : 2;
    const int ni = (px < 3) ? 3 : 2;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_kkck);

    float g0[4] = {0.f, 0.f, 0.f, 0.f};
    float g1[4] = {0.f, 0.f, 0.f, 0.f};
    float g2[4] = {0.f, 0.f, 0.f, 0.f};

    for (int j = 0; j < nj; ++j) {
        int ky = py + j * 4;
        int sy = local_oy + 2 - j;
        for (int i = 0; i < ni; ++i) {
            int kx = px + i * 4;
            int sx0 = local_ox0 + 2 - i;
            int w_off = (ky * 11 + kx) * (3 * 8);

            __half2 a0[4], a1[4], a2[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                a0[m] = __float2half2_rn(0.f);
                a1[m] = __float2half2_rn(0.f);
                a2[m] = __float2half2_rn(0.f);
            }
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                uint4 wv0 = __ldg(&w4[w_off + 0 * 8 + v]);
                uint4 wv1 = __ldg(&w4[w_off + 1 * 8 + v]);
                uint4 wv2 = __ldg(&w4[w_off + 2 * 8 + v]);
                const __half2* wh0 = reinterpret_cast<const __half2*>(&wv0);
                const __half2* wh1 = reinterpret_cast<const __half2*>(&wv1);
                const __half2* wh2 = reinterpret_cast<const __half2*>(&wv2);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint4 dv = s_dy[sy][sx0 + m][v];
                    const __half2* dh = reinterpret_cast<const __half2*>(&dv);
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        a0[m] = __hfma2(dh[h], wh0[h], a0[m]);
                        a1[m] = __hfma2(dh[h], wh1[h], a1[m]);
                        a2[m] = __hfma2(dh[h], wh2[h], a2[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                float2 f0 = __half22float2(a0[m]);
                float2 f1 = __half22float2(a1[m]);
                float2 f2 = __half22float2(a2[m]);
                g0[m] += f0.x + f0.y;
                g1[m] += f1.x + f1.y;
                g2[m] += f2.x + f2.y;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int x = (ox_tile + local_ox0 + m) * 4 + px - 2;
        if (x >= 0 && x < W) {
            int idx3 = (y * W + x) * 3;
            float p0 = pred_cc[idx3 + 0], p1 = pred_cc[idx3 + 1], p2 = pred_cc[idx3 + 2];
            if (p0 >= 0.f && p0 <= 1.f) dL_dpred_cc[idx3 + 0] += g0[m] * sc0;
            if (p1 >= 0.f && p1 <= 1.f) dL_dpred_cc[idx3 + 1] += g1[m] * sc1;
            if (p2 >= 0.f && p2 <= 1.f) dL_dpred_cc[idx3 + 2] += g2[m] * sc2;
        }
    }
}

// Coalesced deterministic fold from cuBLAS FP16 GEMM output patches (Ho, Wo, 368)
// where each patch row stores (ky*11 + kx)*3 + ch for ky=0..10, kx=0..10, ch=0..2.
// Zero atomics! Reads directly from 72 MB L2 cache!
__global__ void fold_conv1_patches_accum_rgb_k(
    int H, int W, int Ho, int Wo, int patch_stride,
    const __half* __restrict__ patches,
    const float* __restrict__ pred_cc,
    float* __restrict__ dL_dpred_cc,
    float sc0, float sc1, float sc2
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * W;
    if (pix >= total) return;
    int y = pix / W;
    int x = pix - y * W;
    int oy_base = (y + 2) >> 2;
    int ox_base = (x + 2) >> 2;
    int py = (y + 2) & 3;
    int px = (x + 2) & 3;
    int nj = (py < 3) ? 3 : 2;
    int ni = (px < 3) ? 3 : 2;
    float g0 = 0.f, g1 = 0.f, g2 = 0.f;
    for (int j = 0; j < nj; ++j) {
        int oy = oy_base - j;
        if (oy < 0 || oy >= Ho) continue;
        int ky = py + j * 4;
        for (int i = 0; i < ni; ++i) {
            int ox = ox_base - i;
            if (ox < 0 || ox >= Wo) continue;
            int kx = px + i * 4;
            const __half* p = patches + size_t(oy * Wo + ox) * patch_stride + (ky * 11 + kx) * 3;
            g0 += __half2float(p[0]);
            g1 += __half2float(p[1]);
            g2 += __half2float(p[2]);
        }
    }
    int idx3 = pix * 3;
    float p0 = pred_cc[idx3 + 0], p1 = pred_cc[idx3 + 1], p2 = pred_cc[idx3 + 2];
    if (p0 >= 0.f && p0 <= 1.f) dL_dpred_cc[idx3 + 0] += g0 * sc0;
    if (p1 >= 0.f && p1 <= 1.f) dL_dpred_cc[idx3 + 1] += g1 * sc1;
    if (p2 >= 0.f && p2 <= 1.f) dL_dpred_cc[idx3 + 2] += g2 * sc2;
}

// Exact FP32 conv1 forward (K=11, S=4, P=2, Cin=3, Cout=64) fused with:
//   scaling_layer + clamp01(pred_cc) + uint8 gt load + bias + ReLU + FP32 L2 norm + diff^2 + lin + dL/d(o0)!
// Block = 256 threads (8 warps) covering TY=4 x TX=8 = 32 output cells (4 horiz cells/warp).
// Loads, clamps, converts, and scales the 23x39 input patch ONCE into conflict-free SoA shared memory!
__global__ void conv1_fwd_f32_norm_fb_k(
    int H, int W, int H1, int W1,
    const float* __restrict__ pred_cc,
    const uint8_t* __restrict__ gt_u8,
    const float* __restrict__ w_kkck,   // (11, 11, 3, 64) FP32
    const float* __restrict__ bias,     // (64) FP32
    const float* __restrict__ lin_w,    // (64) FP32
    __half* __restrict__ out0_f16,      // (H1, W1, 64) FP16 (post-ReLU)
    __half* __restrict__ out1_f16,      // (H1, W1, 64) FP16 (post-ReLU)
    __half* __restrict__ grad_x0,       // (H1, W1, 64) FP16
    float* __restrict__ loss_out,
    float s0, float s1, float s2,
    float o0, float o1, float o2,
    float loss_scale, bool compute_loss
) {
    constexpr int TY = 4, TX = 8, P_PER_WARP = 4;
    constexpr int IH = TY * 4 + 7; // 23
    constexpr int IW = TX * 4 + 7; // 39
    __shared__ float s_x0[3][IH * IW];
    __shared__ float s_x1[3][IH * IW];

    const int oy_tile = blockIdx.y * TY;
    const int ox_tile = blockIdx.x * TX;
    const int y_base = oy_tile * 4 - 2;
    const int x_base = ox_tile * 4 - 2;
    const int tid = threadIdx.x;
    const float su0 = s0 * (1.0f / 255.0f);
    const float su1 = s1 * (1.0f / 255.0f);
    const float su2 = s2 * (1.0f / 255.0f);

    constexpr int IN_SZ = IH * IW; // 897
    for (int i = tid; i < IN_SZ; i += 256) {
        int iy = i / IW;
        int ix = i - iy * IW;
        int gy = y_base + iy;
        int gx = x_base + ix;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            int idx3 = (gy * W + gx) * 3;
            s_x0[0][i] = fminf(fmaxf(pred_cc[idx3 + 0], 0.f), 1.f) * s0 + o0;
            s_x0[1][i] = fminf(fmaxf(pred_cc[idx3 + 1], 0.f), 1.f) * s1 + o1;
            s_x0[2][i] = fminf(fmaxf(pred_cc[idx3 + 2], 0.f), 1.f) * s2 + o2;
            s_x1[0][i] = float(gt_u8[idx3 + 0]) * su0 + o0;
            s_x1[1][i] = float(gt_u8[idx3 + 1]) * su1 + o1;
            s_x1[2][i] = float(gt_u8[idx3 + 2]) * su2 + o2;
        } else {
            s_x0[0][i] = 0.f; s_x0[1][i] = 0.f; s_x0[2][i] = 0.f;
            s_x1[0][i] = 0.f; s_x1[1][i] = 0.f; s_x1[2][i] = 0.f;
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ly = warp >> 1;                // 0..3
    const int lx0 = (warp & 1) * P_PER_WARP; // 0 or 4
    const int oy = oy_tile + ly;
    const int ox0 = ox_tile + lx0;

    float local_loss = 0.f;
    if (oy < H1 && ox0 < W1) {
        float acc0[P_PER_WARP][2];
        float acc1[P_PER_WARP][2];
        float b0 = __ldg(&bias[lane]), b1 = __ldg(&bias[lane + 32]);
        #pragma unroll
        for (int p = 0; p < P_PER_WARP; ++p) {
            acc0[p][0] = b0; acc0[p][1] = b1;
            acc1[p][0] = b0; acc1[p][1] = b1;
        }
        const int sy0 = ly * 4;
        const int sx0 = lx0 * 4;

        for (int ky = 0; ky < 11; ++ky) {
            int row_off = (sy0 + ky) * IW + sx0;
            #pragma unroll
            for (int kx = 0; kx < 11; ++kx) {
                const float* wk = w_kkck + ((ky * 11 + kx) * 3) * 64;
                float w00 = __ldg(&wk[0 * 64 + lane]);
                float w01 = __ldg(&wk[0 * 64 + lane + 32]);
                float w10 = __ldg(&wk[1 * 64 + lane]);
                float w11 = __ldg(&wk[1 * 64 + lane + 32]);
                float w20 = __ldg(&wk[2 * 64 + lane]);
                float w21 = __ldg(&wk[2 * 64 + lane + 32]);
                #pragma unroll
                for (int p = 0; p < P_PER_WARP; ++p) {
                    int sidx = row_off + p * 4 + kx;
                    float r0 = s_x0[0][sidx], g0 = s_x0[1][sidx], b0p = s_x0[2][sidx];
                    acc0[p][0] = fmaf(r0, w00, fmaf(g0, w10, fmaf(b0p, w20, acc0[p][0])));
                    acc0[p][1] = fmaf(r0, w01, fmaf(g0, w11, fmaf(b0p, w21, acc0[p][1])));

                    float r1 = s_x1[0][sidx], g1 = s_x1[1][sidx], b1p = s_x1[2][sidx];
                    acc1[p][0] = fmaf(r1, w00, fmaf(g1, w10, fmaf(b1p, w20, acc1[p][0])));
                    acc1[p][1] = fmaf(r1, w01, fmaf(g1, w11, fmaf(b1p, w21, acc1[p][1])));
                }
            }
        }

        float lw0 = __ldg(&lin_w[lane]), lw1 = __ldg(&lin_w[lane + 32]);
        constexpr float eps = 1e-10f;
        #pragma unroll
        for (int p = 0; p < P_PER_WARP; ++p) {
            int ox = ox0 + p;
            if (ox >= W1) break;
            float v0a = fmaxf(acc0[p][0], 0.f), v0b = fmaxf(acc0[p][1], 0.f);
            float v1a = fmaxf(acc1[p][0], 0.f), v1b = fmaxf(acc1[p][1], 0.f);
            int base = (oy * W1 + ox) * 64;
            out0_f16[base + lane] = __float2half_rn(v0a);
            out0_f16[base + lane + 32] = __float2half_rn(v0b);
            out1_f16[base + lane] = __float2half_rn(v1a);
            out1_f16[base + lane + 32] = __float2half_rn(v1b);

            float sq0 = v0a * v0a + v0b * v0b;
            float sq1 = v1a * v1a + v1b * v1b;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq0 += __shfl_xor_sync(0xffffffff, sq0, off);
                sq1 += __shfl_xor_sync(0xffffffff, sq1, off);
            }
            float inv0 = 1.0f / (sqrtf(sq0) + eps);
            float inv1 = 1.0f / (sqrtf(sq1) + eps);
            float f0a = v0a * inv0, f0b = v0b * inv0;
            float f1a = v1a * inv1, f1b = v1b * inv1;
            float da = f0a - f1a, db = f0b - f1b;
            if (compute_loss) local_loss += lw0 * da * da + lw1 * db * db;
            float ga = (2.f * loss_scale) * lw0 * da;
            float gb = (2.f * loss_scale) * lw1 * db;
            float dot = f0a * ga + f0b * gb;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffff, dot, off);
            }
            grad_x0[base + lane] = __float2half_rn(inv0 * (ga - f0a * dot));
            grad_x0[base + lane + 32] = __float2half_rn(inv0 * (gb - f0b * dot));
        }
    }

    if (compute_loss) {
        for (int off = 16; off > 0; off >>= 1) local_loss += __shfl_down_sync(0xffffffff, local_loss, off);
        __shared__ float s_loss[8];
        if (lane == 0) s_loss[warp] = local_loss;
        __syncthreads();
        if (tid == 0) {
            float sum = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_loss[w];
            atomicAdd(loss_out, sum * loss_scale);
        }
    }
}

extern "C" {

void launch_lpips_norm_diff_lin_fb(
    cudaStream_t stream, int H, int W, int C,
    const void* x0, const void* x1, const float* lin_w,
    void* grad_x0, float* loss_out,
    float scale, bool apply_relu_mask, bool compute_loss
) {
    int N_pix = H * W;
    int blocks = (N_pix + 7) / 8;
    const __half* p0 = (const __half*)x0;
    const __half* p1 = (const __half*)x1;
    __half* gp = (__half*)grad_x0;
    if (C == 64) lpips_norm_diff_lin_fb_k<64><<<blocks, 256, 0, stream>>>(N_pix, p0, p1, lin_w, gp, loss_out, scale, 1e-10f, apply_relu_mask, compute_loss);
    else if (C == 192) lpips_norm_diff_lin_fb_k<192><<<blocks, 256, 0, stream>>>(N_pix, p0, p1, lin_w, gp, loss_out, scale, 1e-10f, apply_relu_mask, compute_loss);
    else if (C == 256) lpips_norm_diff_lin_fb_k<256><<<blocks, 256, 0, stream>>>(N_pix, p0, p1, lin_w, gp, loss_out, scale, 1e-10f, apply_relu_mask, compute_loss);
    else if (C == 384) lpips_norm_diff_lin_fb_k<384><<<blocks, 256, 0, stream>>>(N_pix, p0, p1, lin_w, gp, loss_out, scale, 1e-10f, apply_relu_mask, compute_loss);
}

void launch_conv1_fwd_f32_norm_fb(
    cudaStream_t stream, int H, int W, int H1, int W1,
    const float* pred_cc, const uint8_t* gt_u8,
    const float* w_kkck, const float* bias, const float* lin_w,
    void* out0_f16, void* out1_f16, void* grad_x0, float* loss_out,
    float s0, float s1, float s2, float o0, float o1, float o2,
    float loss_scale, bool compute_loss
) {
    dim3 grid((W1 + 7) / 8, (H1 + 3) / 4);
    conv1_fwd_f32_norm_fb_k<<<grid, 256, 0, stream>>>(
        H, W, H1, W1, pred_cc, gt_u8, w_kkck, bias, lin_w,
        (__half*)out0_f16, (__half*)out1_f16, (__half*)grad_x0, loss_out,
        s0, s1, s2, o0, o1, o2, loss_scale, compute_loss
    );
}

void launch_maxpool3x3_s2_fwd_f16(
    cudaStream_t stream, int H, int W, int Ho, int Wo, int C,
    const void* inp, void* out, uint8_t* argmax
) {
    int total = Ho * Wo * C;
    maxpool3x3_s2_fwd_f16_k<<<(total + 255) / 256, 256, 0, stream>>>(H, W, Ho, Wo, C, (const __half*)inp, (__half*)out, argmax);
}

void launch_maxpool3x3_s2_bwd_add_relu_f16(
    cudaStream_t stream, int H, int W, int Ho, int Wo, int C,
    const void* x0, const void* gb, const void* gp, const uint8_t* argmax, void* gin
) {
    int total = H * W * C;
    maxpool3x3_s2_bwd_add_relu_f16_k<<<(total + 255) / 256, 256, 0, stream>>>(
        H, W, Ho, Wo, C, (const __half*)x0, (const __half*)gb, (const __half*)gp, argmax, (__half*)gin
    );
}

void launch_add_relu_mask_f16(cudaStream_t stream, int n, const void* a, const void* b, const void* x0, void* out) {
    add_relu_mask_f16_k<<<(n + 255) / 256, 256, 0, stream>>>(n, (const __half*)a, (const __half*)b, (const __half*)x0, (__half*)out);
}

void launch_bias_relu_f16_inplace(cudaStream_t stream, int n_vec, int c2, void* x, const void* bias) {
    bias_relu_f16_k<<<(n_vec + 255) / 256, 256, 0, stream>>>(n_vec, c2, (__half2*)x, (const __half2*)bias);
}

void launch_conv1_dgrad_accum_rgb(
    cudaStream_t stream, int H, int W, int Ho, int Wo,
    const void* dy, const void* w_kkck, const float* pred_cc, float* dL_dpred_cc,
    float sc0, float sc1, float sc2
) {
    int ox_max = (W + 2) / 4 + 1;
    int oy_max = (H + 2) / 4 + 1;
    dim3 grid((ox_max + 15) / 16, (oy_max + 3) / 4);
    conv1_dgrad_accum_rgb_k<<<grid, 256, 0, stream>>>(
        H, W, Ho, Wo, (const __half*)dy, (const __half*)w_kkck, pred_cc, dL_dpred_cc, sc0, sc1, sc2
    );
}

void launch_fold_conv1_patches_accum_rgb(
    cudaStream_t stream, int H, int W, int Ho, int Wo, int patch_stride,
    const void* patches, const float* pred_cc, float* dL_dpred_cc,
    float sc0, float sc1, float sc2
) {
    int total = H * W;
    fold_conv1_patches_accum_rgb_k<<<(total + 255) / 256, 256, 0, stream>>>(
        H, W, Ho, Wo, patch_stride, (const __half*)patches, pred_cc, dL_dpred_cc, sc0, sc1, sc2
    );
}

} // extern "C"
