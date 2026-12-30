// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__constant__ float cGaussLoss[11] = {
    0.001028380123898387f,
    0.0075987582094967365f,
    0.036000773310661316f,
    0.10936068743467331f,
    0.21300552785396576f,
    0.26601171493530273f,
    0.21300552785396576f,
    0.10936068743467331f,
    0.036000773310661316f,
    0.0075987582094967365f,
    0.001028380123898387f
};

#define SSIM_BX 16
#define SSIM_BY 16
#define SSIM_HALO 5
#define SSIM_SX (SSIM_BX + 2 * SSIM_HALO)
#define SSIM_SY (SSIM_BY + 2 * SSIM_HALO)

__device__ __forceinline__ float clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

__global__ void fused_cc_l1_ssim_fwd_k(
    int H, int W,
    const float* __restrict__ pred_in,
    const uint8_t* __restrict__ gt_u8,
    const float* __restrict__ M_eff,
    const float* __restrict__ b_eff,
    bool use_cc, bool write_pred_cc, bool write_lpips, bool compute_loss,
    float* __restrict__ pred_cc_out,
    __half* __restrict__ lpips_x0,
    __half* __restrict__ lpips_x1,
    float* __restrict__ dm_dmu1,
    float* __restrict__ dm_dsigma1_sq,
    float* __restrict__ dm_dsigma12,
    float* __restrict__ loss_out,
    float inv_255, float C1, float C2,
    float s0, float s1, float s2,
    float o0, float o1, float o2
) {
    const int bx = blockIdx.x * SSIM_BX, by = blockIdx.y * SSIM_BY;
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * SSIM_BX + tx;
    const int px = bx + tx, py = by + ty;

    float m00 = 1.f, m01 = 0.f, m02 = 0.f;
    float m10 = 0.f, m11 = 1.f, m12 = 0.f;
    float m20 = 0.f, m21 = 0.f, m22 = 1.f;
    float b0 = 0.f, b1 = 0.f, b2 = 0.f;
    if (use_cc) {
        m00 = M_eff[0]; m01 = M_eff[1]; m02 = M_eff[2];
        m10 = M_eff[3]; m11 = M_eff[4]; m12 = M_eff[5];
        m20 = M_eff[6]; m21 = M_eff[7]; m22 = M_eff[8];
        b0 = b_eff[0]; b1 = b_eff[1]; b2 = b_eff[2];
    }

    __shared__ float sX[3][SSIM_SY][SSIM_SX];
    __shared__ float sY[3][SSIM_SY][SSIM_SX];
    __shared__ float xconv[SSIM_SY][SSIM_BX][5];

    const int tileSize = SSIM_SY * SSIM_SX;
    for (int i = tid; i < tileSize; i += SSIM_BX * SSIM_BY) {
        int ly = i / SSIM_SX, lx = i - ly * SSIM_SX;
        int gy = by + ly - SSIM_HALO, gx = bx + lx - SSIM_HALO;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            int idx3 = (gy * W + gx) * 3;
            float r = pred_in[idx3 + 0], g = pred_in[idx3 + 1], b = pred_in[idx3 + 2];
            if (use_cc) {
                float nr = r * m00 + g * m10 + b * m20 + b0;
                float ng = r * m01 + g * m11 + b * m21 + b1;
                float nb = r * m02 + g * m12 + b * m22 + b2;
                r = nr; g = ng; b = nb;
            }
            sX[0][ly][lx] = r; sX[1][ly][lx] = g; sX[2][ly][lx] = b;
            sY[0][ly][lx] = float(gt_u8[idx3 + 0]) * inv_255;
            sY[1][ly][lx] = float(gt_u8[idx3 + 1]) * inv_255;
            sY[2][ly][lx] = float(gt_u8[idx3 + 2]) * inv_255;
        } else {
            sX[0][ly][lx] = 0.f; sX[1][ly][lx] = 0.f; sX[2][ly][lx] = 0.f;
            sY[0][ly][lx] = 0.f; sY[1][ly][lx] = 0.f; sY[2][ly][lx] = 0.f;
        }
    }
    __syncthreads();

    float local_l1 = 0.f, local_ssim = 0.f;
    const bool inside = (px < W && py < H);
    if (inside) {
        int idx3 = (py * W + px) * 3;
        float r = sX[0][ty + SSIM_HALO][tx + SSIM_HALO];
        float g = sX[1][ty + SSIM_HALO][tx + SSIM_HALO];
        float b = sX[2][ty + SSIM_HALO][tx + SSIM_HALO];
        float yr = sY[0][ty + SSIM_HALO][tx + SSIM_HALO];
        float yg = sY[1][ty + SSIM_HALO][tx + SSIM_HALO];
        float yb = sY[2][ty + SSIM_HALO][tx + SSIM_HALO];
        if (write_pred_cc) {
            pred_cc_out[idx3 + 0] = r;
            pred_cc_out[idx3 + 1] = g;
            pred_cc_out[idx3 + 2] = b;
        }
        if (write_lpips) {
            lpips_x0[idx3 + 0] = __float2half_rn(clamp01(r) * s0 + o0);
            lpips_x0[idx3 + 1] = __float2half_rn(clamp01(g) * s1 + o1);
            lpips_x0[idx3 + 2] = __float2half_rn(clamp01(b) * s2 + o2);
            lpips_x1[idx3 + 0] = __float2half_rn(yr * s0 + o0);
            lpips_x1[idx3 + 1] = __float2half_rn(yg * s1 + o1);
            lpips_x1[idx3 + 2] = __float2half_rn(yb * s2 + o2);
        }
        if (compute_loss) {
            local_l1 = fabsf(r - yr) + fabsf(g - yg) + fabsf(b - yb);
        }
    }

    const bool valid_pix = (px >= SSIM_HALO && px < W - SSIM_HALO && py >= SSIM_HALO && py < H - SSIM_HALO);
    const int base_idx3 = (py * W + px) * 3;
    const int lx = tx + SSIM_HALO;

    for (int c = 0; c < 3; ++c) {
        for (int ly = ty; ly < SSIM_SY; ly += SSIM_BY) {
            float wc = cGaussLoss[SSIM_HALO];
            float cx = sX[c][ly][lx], cy = sY[c][ly][lx];
            float sumX = cx * wc, sumX2 = cx * cx * wc;
            float sumY = cy * wc, sumY2 = cy * cy * wc, sumXY = cx * cy * wc;
            #pragma unroll
            for (int d = 1; d <= SSIM_HALO; ++d) {
                float w = cGaussLoss[SSIM_HALO - d];
                float xl = sX[c][ly][lx - d], yl = sY[c][ly][lx - d];
                float xr = sX[c][ly][lx + d], yr = sY[c][ly][lx + d];
                sumX  += (xl + xr) * w;
                sumX2 += (xl * xl + xr * xr) * w;
                sumY  += (yl + yr) * w;
                sumY2 += (yl * yl + yr * yr) * w;
                sumXY += (xl * yl + xr * yr) * w;
            }
            xconv[ly][tx][0] = sumX;  xconv[ly][tx][1] = sumX2;
            xconv[ly][tx][2] = sumY;  xconv[ly][tx][3] = sumY2;
            xconv[ly][tx][4] = sumXY;
        }
        __syncthreads();

        if (inside) {
            int ly = ty + SSIM_HALO;
            float wc = cGaussLoss[SSIM_HALO];
            float out0 = xconv[ly][tx][0] * wc, out1 = xconv[ly][tx][1] * wc;
            float out2 = xconv[ly][tx][2] * wc, out3 = xconv[ly][tx][3] * wc, out4 = xconv[ly][tx][4] * wc;
            #pragma unroll
            for (int d = 1; d <= SSIM_HALO; ++d) {
                float w = cGaussLoss[SSIM_HALO - d];
                out0 += (xconv[ly - d][tx][0] + xconv[ly + d][tx][0]) * w;
                out1 += (xconv[ly - d][tx][1] + xconv[ly + d][tx][1]) * w;
                out2 += (xconv[ly - d][tx][2] + xconv[ly + d][tx][2]) * w;
                out3 += (xconv[ly - d][tx][3] + xconv[ly + d][tx][3]) * w;
                out4 += (xconv[ly - d][tx][4] + xconv[ly + d][tx][4]) * w;
            }
            float mu1 = out0, mu2 = out2;
            float mu1_sq = mu1 * mu1, mu2_sq = mu2 * mu2;
            float A = mu1_sq + mu2_sq + C1;
            float B = (out1 - mu1_sq) + (out3 - mu2_sq) + C2;
            float C_ = 2.f * mu1 * mu2 + C1;
            float D_ = 2.f * (out4 - mu1 * mu2) + C2;
            float invAB = 1.0f / (A * B);
            if (compute_loss && valid_pix) local_ssim += (C_ * D_) * invAB;
            if (valid_pix) {
                float CD_invAB = (C_ * D_) * invAB;
                dm_dmu1[base_idx3 + c] = (mu2 * 2.f * (D_ - C_)) * invAB + (mu1 * 2.f * CD_invAB) * (1.f / B - 1.f / A);
                dm_dsigma1_sq[base_idx3 + c] = -CD_invAB / B;
                dm_dsigma12[base_idx3 + c] = (2.f * C_) * invAB;
            }
        }
        __syncthreads();
    }

    if (compute_loss) {
        for (int off = 16; off > 0; off >>= 1) {
            local_l1 += __shfl_down_sync(0xffffffff, local_l1, off);
            local_ssim += __shfl_down_sync(0xffffffff, local_ssim, off);
        }
        __shared__ float s_l1[8], s_ssim[8];
        int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) { s_l1[warp] = local_l1; s_ssim[warp] = local_ssim; }
        __syncthreads();
        if (tid == 0) {
            float tl = 0.f, ts = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { tl += s_l1[w]; ts += s_ssim[w]; }
            atomicAdd(&loss_out[0], tl);
            atomicAdd(&loss_out[1], ts);
        }
    }
}

__global__ void fused_l1_ssim_bwd_k(
    int H, int W,
    const float* __restrict__ pred_cc,
    const uint8_t* __restrict__ gt_u8,
    const float* __restrict__ dm_dmu1,
    const float* __restrict__ dm_dsigma1_sq,
    const float* __restrict__ dm_dsigma12,
    float* __restrict__ dL_dpred_cc,
    float l1_coeff, float ssim_coeff, float inv_255
) {
    const int bx = blockIdx.x * SSIM_BX, by = blockIdx.y * SSIM_BY;
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * SSIM_BX + tx;
    const int px = bx + tx, py = by + ty;
    const bool inside = (px < W && py < H);
    const int base_idx3 = (py * W + px) * 3;
    const int lx = tx + SSIM_HALO;

    __shared__ float sData[3][SSIM_SY][SSIM_SX];
    __shared__ float sScratch[SSIM_SY][SSIM_BX][3];
    const int tileSize = SSIM_SY * SSIM_SX;

    for (int c = 0; c < 3; ++c) {
        for (int i = tid; i < tileSize; i += SSIM_BX * SSIM_BY) {
            int ly = i / SSIM_SX, lxc = i - ly * SSIM_SX;
            int gy = by + ly - SSIM_HALO, gx = bx + lxc - SSIM_HALO;
            if (gx >= SSIM_HALO && gx < W - SSIM_HALO && gy >= SSIM_HALO && gy < H - SSIM_HALO) {
                int idx3 = (gy * W + gx) * 3 + c;
                sData[0][ly][lxc] = dm_dmu1[idx3] * ssim_coeff;
                sData[1][ly][lxc] = dm_dsigma1_sq[idx3] * ssim_coeff;
                sData[2][ly][lxc] = dm_dsigma12[idx3] * ssim_coeff;
            } else {
                sData[0][ly][lxc] = 0.f; sData[1][ly][lxc] = 0.f; sData[2][ly][lxc] = 0.f;
            }
        }
        __syncthreads();

        for (int ly = ty; ly < SSIM_SY; ly += SSIM_BY) {
            float wc = cGaussLoss[SSIM_HALO];
            float a0 = sData[0][ly][lx] * wc, a1 = sData[1][ly][lx] * wc, a2 = sData[2][ly][lx] * wc;
            #pragma unroll
            for (int d = 1; d <= SSIM_HALO; ++d) {
                float w = cGaussLoss[SSIM_HALO - d];
                a0 += (sData[0][ly][lx - d] + sData[0][ly][lx + d]) * w;
                a1 += (sData[1][ly][lx - d] + sData[1][ly][lx + d]) * w;
                a2 += (sData[2][ly][lx - d] + sData[2][ly][lx + d]) * w;
            }
            sScratch[ly][tx][0] = a0; sScratch[ly][tx][1] = a1; sScratch[ly][tx][2] = a2;
        }
        __syncthreads();

        if (inside) {
            int ly = ty + SSIM_HALO;
            float wc = cGaussLoss[SSIM_HALO];
            float s0 = sScratch[ly][tx][0] * wc, s1 = sScratch[ly][tx][1] * wc, s2 = sScratch[ly][tx][2] * wc;
            #pragma unroll
            for (int d = 1; d <= SSIM_HALO; ++d) {
                float w = cGaussLoss[SSIM_HALO - d];
                s0 += (sScratch[ly - d][tx][0] + sScratch[ly + d][tx][0]) * w;
                s1 += (sScratch[ly - d][tx][1] + sScratch[ly + d][tx][1]) * w;
                s2 += (sScratch[ly - d][tx][2] + sScratch[ly + d][tx][2]) * w;
            }
            float p1 = pred_cc[base_idx3 + c];
            float p2 = float(gt_u8[base_idx3 + c]) * inv_255;
            float diff = p1 - p2;
            dL_dpred_cc[base_idx3 + c] = (s0 + 2.f * p1 * s1 + p2 * s2)
                                       + (diff > 0.f ? l1_coeff : (diff < 0.f ? -l1_coeff : 0.f));
        }
        __syncthreads();
    }
}

__global__ void cc_bwd_part1_k(
    int N_pix,
    const float* __restrict__ pred_in,
    const float* __restrict__ dL_dpred_cc,
    const float* __restrict__ M_eff,
    float* __restrict__ dL_dpred_out,
    float* __restrict__ partials
) {
    float m00 = M_eff[0], m01 = M_eff[1], m02 = M_eff[2];
    float m10 = M_eff[3], m11 = M_eff[4], m12 = M_eff[5];
    float m20 = M_eff[6], m21 = M_eff[7], m22 = M_eff[8];
    float acc[12] = {0.f};
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N_pix; i += stride) {
        int i3 = i * 3;
        float x0 = pred_in[i3 + 0], x1 = pred_in[i3 + 1], x2 = pred_in[i3 + 2];
        float g0 = dL_dpred_cc[i3 + 0], g1 = dL_dpred_cc[i3 + 1], g2 = dL_dpred_cc[i3 + 2];
        dL_dpred_out[i3 + 0] = g0 * m00 + g1 * m01 + g2 * m02;
        dL_dpred_out[i3 + 1] = g0 * m10 + g1 * m11 + g2 * m12;
        dL_dpred_out[i3 + 2] = g0 * m20 + g1 * m21 + g2 * m22;
        acc[0] += x0 * g0; acc[1] += x0 * g1; acc[2] += x0 * g2;
        acc[3] += x1 * g0; acc[4] += x1 * g1; acc[5] += x1 * g2;
        acc[6] += x2 * g0; acc[7] += x2 * g1; acc[8] += x2 * g2;
        acc[9] += g0; acc[10] += g1; acc[11] += g2;
    }
    __shared__ float sdata[8][12];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        float v = acc[k];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) sdata[warp][k] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < 12) {
        float s = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sdata[w][lane];
        partials[blockIdx.x * 12 + lane] = s;
    }
}

__global__ void cc_bwd_reduce_k(int n_blocks, const float* __restrict__ partials, float* __restrict__ out) {
    int k = threadIdx.x;
    if (k < 12) {
        float s = 0.f;
        for (int i = 0; i < n_blocks; ++i) s += partials[i * 12 + k];
        out[k] = s;
    }
}

extern "C" {

void launch_fused_cc_l1_ssim_fwd(
    cudaStream_t stream, int H, int W,
    const float* pred_in, const uint8_t* gt_u8,
    const float* M_eff, const float* b_eff,
    bool use_cc, bool write_pred_cc, bool write_lpips, bool compute_loss,
    float* pred_cc_out, void* lpips_x0, void* lpips_x1,
    float* dm1, float* dm2, float* dm3, float* loss_out,
    float s0, float s1, float s2, float o0, float o1, float o2
) {
    dim3 block(SSIM_BX, SSIM_BY);
    dim3 grid((W + SSIM_BX - 1) / SSIM_BX, (H + SSIM_BY - 1) / SSIM_BY);
    if (compute_loss) cudaMemsetAsync(loss_out, 0, 2 * sizeof(float), stream);
    fused_cc_l1_ssim_fwd_k<<<grid, block, 0, stream>>>(
        H, W, pred_in, gt_u8, M_eff, b_eff,
        use_cc, write_pred_cc, write_lpips, compute_loss,
        pred_cc_out, (__half*)lpips_x0, (__half*)lpips_x1,
        dm1, dm2, dm3, loss_out,
        1.0f / 255.0f, 0.0001f, 0.0009f, s0, s1, s2, o0, o1, o2
    );
}

void launch_fused_l1_ssim_bwd(
    cudaStream_t stream, int H, int W,
    const float* pred_cc, const uint8_t* gt_u8,
    const float* dm1, const float* dm2, const float* dm3,
    float* dL_dpred_cc, float w_l1, float w_ssim
) {
    dim3 block(SSIM_BX, SSIM_BY);
    dim3 grid((W + SSIM_BX - 1) / SSIM_BX, (H + SSIM_BY - 1) / SSIM_BY);
    fused_l1_ssim_bwd_k<<<grid, block, 0, stream>>>(
        H, W, pred_cc, gt_u8, dm1, dm2, dm3, dL_dpred_cc,
        w_l1 / float(3 * int64_t(H) * W),
        -w_ssim / float(3 * int64_t(H - 10) * (W - 10)),
        1.0f / 255.0f
    );
}

void launch_cc_bwd(
    cudaStream_t stream, int N_pix, int blocks,
    const float* pred_in, const float* dL_dpred_cc, const float* M_eff,
    float* dL_dpred_out, float* partials, float* out_12
) {
    cc_bwd_part1_k<<<blocks, 256, 0, stream>>>(N_pix, pred_in, dL_dpred_cc, M_eff, dL_dpred_out, partials);
    cc_bwd_reduce_k<<<1, 32, 0, stream>>>(blocks, partials, out_12);
}

} // extern "C"
