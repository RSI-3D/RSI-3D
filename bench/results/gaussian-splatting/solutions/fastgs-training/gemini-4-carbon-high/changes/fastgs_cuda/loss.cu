#include "api.h"
#include <cuda_runtime.h>
#include <math.h>

namespace fastgs {

__device__ constexpr float G[11] = {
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

// 32x16 row-coalesced SSIM forward (zero integer div/mod, 100% row-aligned loads, L2-resident 59MB output)
template <bool TRAIN, bool WRITE_MAP>
__global__ void __launch_bounds__(512, 3)
ssimForward32x16CUDA(
    int H, int W,
    float C1, float C2,
    float w_ssim,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    float* __restrict__ ssim_map,
    float* __restrict__ dm_dmu1,
    float* __restrict__ dm_dsigma1_sq,
    float* __restrict__ dm_dsigma12)
{
    __shared__ float s1[26][43];
    __shared__ float s2[26][43];
    __shared__ float hx1[26][33];
    __shared__ float hx1_sq[26][33];
    __shared__ float hx2[26][33];
    __shared__ float hx2_sq[26][33];
    __shared__ float hx12[26][33];

    const int ch = blockIdx.z;
    const int start_x = blockIdx.x * 32;
    const int start_y = blockIdx.y * 16;
    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..15
    const int num_pix = H * W;
    const size_t plane_off = size_t(ch) * num_pix;
    const float* plane1 = img1 + plane_off;
    const float* plane2 = img2 + plane_off;

    for (int ly = ty; ly < 26; ly += 16) {
        int gy = start_y - 5 + ly;
        bool valid_y = (gy >= 0 && gy < H);
        int row_off = gy * W;
        {
            int gx = start_x - 5 + tx;
            float v1 = 0.0f, v2 = 0.0f;
            if (valid_y && gx >= 0 && gx < W) {
                v1 = plane1[row_off + gx];
                v2 = plane2[row_off + gx];
            }
            s1[ly][tx] = v1;
            s2[ly][tx] = v2;
        }
        if (tx < 10) {
            int lx = 32 + tx;
            int gx = start_x - 5 + lx;
            float v1 = 0.0f, v2 = 0.0f;
            if (valid_y && gx >= 0 && gx < W) {
                v1 = plane1[row_off + gx];
                v2 = plane2[row_off + gx];
            }
            s1[ly][lx] = v1;
            s2[ly][lx] = v2;
        }
    }
    __syncthreads();

    for (int ly = ty; ly < 26; ly += 16) {
        float c1 = 0.0f, c1_sq = 0.0f, c2 = 0.0f, c2_sq = 0.0f, c12 = 0.0f;
        #pragma unroll
        for (int m = 0; m < 11; ++m) {
            float w = G[m];
            float a = s1[ly][tx + m];
            float b = s2[ly][tx + m];
            c1 += w * a;
            c1_sq += w * (a * a);
            c2 += w * b;
            c2_sq += w * (b * b);
            c12 += w * (a * b);
        }
        hx1[ly][tx] = c1;
        hx1_sq[ly][tx] = c1_sq;
        hx2[ly][tx] = c2;
        hx2_sq[ly][tx] = c2_sq;
        hx12[ly][tx] = c12;
    }
    __syncthreads();

    const int pix_x = start_x + tx;
    const int pix_y = start_y + ty;
    if (pix_x >= W || pix_y >= H) return;

    float mu1 = 0.0f, s1_sq = 0.0f, mu2 = 0.0f, s2_sq = 0.0f, s12 = 0.0f;
    #pragma unroll
    for (int m = 0; m < 11; ++m) {
        float w = G[m];
        mu1 += w * hx1[ty + m][tx];
        s1_sq += w * hx1_sq[ty + m][tx];
        mu2 += w * hx2[ty + m][tx];
        s2_sq += w * hx2_sq[ty + m][tx];
        s12 += w * hx12[ty + m][tx];
    }

    float mu1_sq = mu1 * mu1;
    float mu2_sq = mu2 * mu2;
    float mu1_mu2 = mu1 * mu2;
    float sigma1_sq = s1_sq - mu1_sq;
    float sigma2_sq = s2_sq - mu2_sq;
    float sigma12 = s12 - mu1_mu2;

    float C = 2.0f * mu1_mu2 + C1;
    float D = 2.0f * sigma12 + C2;
    float A = mu1_sq + mu2_sq + C1;
    float B = sigma1_sq + sigma2_sq + C2;
    float inv_AB = 1.0f / (A * B);

    const size_t global_idx = plane_off + pix_y * W + pix_x;
    if (WRITE_MAP) {
        ssim_map[global_idx] = (C * D) * inv_AB;
    }
    if (TRAIN) {
        float d_mu1 = (
            (mu2 * 2.0f * D) * inv_AB
            - (mu2 * 2.0f * C) * inv_AB
            - (mu1 * 2.0f * C * D) / (A * A * B)
            + (mu1 * 2.0f * C * D) / (A * B * B)
        );
        float d_s1_sq = (-C * D) / (A * B * B);
        float d_s12 = (2.0f * C) * inv_AB;

        dm_dmu1[global_idx] = w_ssim * d_mu1;
        dm_dsigma1_sq[global_idx] = w_ssim * d_s1_sq;
        dm_dsigma12[global_idx] = w_ssim * d_s12;
    }
}

__global__ void __launch_bounds__(512, 3)
ssimBackward32x16FusedL1CUDA(
    int H, int W,
    float w_l1,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    const float* __restrict__ dm_dmu1,
    const float* __restrict__ dm_dsigma1_sq,
    const float* __restrict__ dm_dsigma12,
    float* __restrict__ dL_dimg1)
{
    __shared__ float sm1[26][43];
    __shared__ float sm2[26][43];
    __shared__ float sm12[26][43];
    __shared__ float hx1[26][33];
    __shared__ float hx2[26][33];
    __shared__ float hx12[26][33];

    const int ch = blockIdx.z;
    const int start_x = blockIdx.x * 32;
    const int start_y = blockIdx.y * 16;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int num_pix = H * W;
    const size_t plane_off = size_t(ch) * num_pix;

    for (int ly = ty; ly < 26; ly += 16) {
        int gy = start_y - 5 + ly;
        bool valid_y = (gy >= 0 && gy < H);
        int row_off = gy * W;
        {
            int gx = start_x - 5 + tx;
            float v1 = 0.0f, v2 = 0.0f, v12 = 0.0f;
            if (valid_y && gx >= 0 && gx < W) {
                size_t idx = plane_off + row_off + gx;
                v1 = dm_dmu1[idx];
                v2 = dm_dsigma1_sq[idx];
                v12 = dm_dsigma12[idx];
            }
            sm1[ly][tx] = v1;
            sm2[ly][tx] = v2;
            sm12[ly][tx] = v12;
        }
        if (tx < 10) {
            int lx = 32 + tx;
            int gx = start_x - 5 + lx;
            float v1 = 0.0f, v2 = 0.0f, v12 = 0.0f;
            if (valid_y && gx >= 0 && gx < W) {
                size_t idx = plane_off + row_off + gx;
                v1 = dm_dmu1[idx];
                v2 = dm_dsigma1_sq[idx];
                v12 = dm_dsigma12[idx];
            }
            sm1[ly][lx] = v1;
            sm2[ly][lx] = v2;
            sm12[ly][lx] = v12;
        }
    }
    __syncthreads();

    for (int ly = ty; ly < 26; ly += 16) {
        float c1 = 0.0f, c2 = 0.0f, c12 = 0.0f;
        #pragma unroll
        for (int m = 0; m < 11; ++m) {
            float w = G[m];
            c1 += w * sm1[ly][tx + m];
            c2 += w * sm2[ly][tx + m];
            c12 += w * sm12[ly][tx + m];
        }
        hx1[ly][tx] = c1;
        hx2[ly][tx] = c2;
        hx12[ly][tx] = c12;
    }
    __syncthreads();

    const int pix_x = start_x + tx;
    const int pix_y = start_y + ty;
    if (pix_x >= W || pix_y >= H) return;

    float v1 = 0.0f, v2 = 0.0f, v12 = 0.0f;
    #pragma unroll
    for (int m = 0; m < 11; ++m) {
        float w = G[m];
        v1 += w * hx1[ty + m][tx];
        v2 += w * hx2[ty + m][tx];
        v12 += w * hx12[ty + m][tx];
    }

    const size_t global_idx = plane_off + pix_y * W + pix_x;
    float pix1 = img1[global_idx];
    float pix2 = img2[global_idx];
    float d_ssim = v1 + (2.0f * pix1) * v2 + pix2 * v12;
    float d_l1 = (pix1 > pix2) ? w_l1 : ((pix1 < pix2) ? -w_l1 : 0.0f);
    dL_dimg1[global_idx] = d_ssim + d_l1;
}

void fused_l1_ssim_fwd_bwd(
    int H, int W,
    float lambda_dssim,
    float grad_scale,
    const float* img1,
    const float* img2,
    float* dm_dmu1,
    float* dm_dsigma1_sq,
    float* dm_dsigma12,
    float* dL_dimg1,
    cudaStream_t stream)
{
    constexpr float C1 = 0.01f * 0.01f;
    constexpr float C2 = 0.03f * 0.03f;
    const float inv_N = grad_scale / (3.0f * float(H) * float(W));
    const float w_l1 = (1.0f - lambda_dssim) * inv_N;
    const float w_ssim = -lambda_dssim * inv_N;

    dim3 grid((W + 31) / 32, (H + 15) / 16, 3);
    dim3 block(32, 16, 1);

    ssimForward32x16CUDA<true, false><<<grid, block, 0, stream>>>(
        H, W, C1, C2, w_ssim, img1, img2, nullptr, dm_dmu1, dm_dsigma1_sq, dm_dsigma12);

    ssimBackward32x16FusedL1CUDA<<<grid, block, 0, stream>>>(
        H, W, w_l1, img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12, dL_dimg1);
}

void fused_ssim_infer_map(
    int H, int W,
    const float* img1,
    const float* img2,
    float* ssim_map,
    cudaStream_t stream)
{
    constexpr float C1 = 0.01f * 0.01f;
    constexpr float C2 = 0.03f * 0.03f;
    dim3 grid((W + 31) / 32, (H + 15) / 16, 3);
    dim3 block(32, 16, 1);

    ssimForward32x16CUDA<false, true><<<grid, block, 0, stream>>>(
        H, W, C1, C2, 0.0f, img1, img2, ssim_map, nullptr, nullptr, nullptr);
}

} // namespace fastgs
