#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __constant__ float G[11] = {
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

#define SBX 32
#define SBY 4
#define RPT 4
#define SOY (SBY * RPT)
#define SS_SX (SBX + 10)
#define SS_SY (SOY + 10)

__forceinline__ __device__ float load_pix_zpad(const float* img, int c, int y, int x, int H, int W) {
    if ((unsigned)x >= (unsigned)W || (unsigned)y >= (unsigned)H) return 0.0f;
    return __ldg(img + (size_t(c) * H + y) * W + x);
}

__forceinline__ __device__ __half to_h_clamped(float v) {
    return __float2half_rn(fminf(fmaxf(v, -60000.0f), 60000.0f));
}

__global__ void __launch_bounds__(SBX * SBY)
fusedSsimDmKernel(
    int H, int W, int gt_H, int gt_W, int gy0, int gx0, float C1, float C2,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    __half* __restrict__ dm_dmu1,
    __half* __restrict__ dm_dsigma1_sq,
    __half* __restrict__ dm_dsigma12)
{
    const int c = blockIdx.z;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * SBX + tx;
    const int start_x = blockIdx.x * SBX;
    const int start_y = blockIdx.y * SOY;

    __shared__ float s1[SS_SY][SS_SX];
    __shared__ float s2[SS_SY][SS_SX];
    __shared__ float cx_mu1[SS_SY][SBX];
    __shared__ float cx_mu2[SS_SY][SBX];
    __shared__ float cx_s1[SS_SY][SBX];
    __shared__ float cx_s2[SS_SY][SBX];
    __shared__ float cx_s12[SS_SY][SBX];

    constexpr int TOTAL = SS_SY * SS_SX;
    size_t plane_off = size_t(c) * H * W;
    size_t gt_plane_off = size_t(c) * gt_H * gt_W;
    for (int i = tid; i < TOTAL; i += SBX * SBY) {
        int ly = i / SS_SX;
        int lx = i - ly * SS_SX;
        int gy = start_y + ly - 5;
        int gx = start_x + lx - 5;
        if ((unsigned)gx < (unsigned)W && (unsigned)gy < (unsigned)H) {
            s1[ly][lx] = __ldg(img1 + plane_off + size_t(gy) * W + gx);
            s2[ly][lx] = __ldg(img2 + gt_plane_off + size_t(gy + gy0) * gt_W + (gx + gx0));
        } else {
            s1[ly][lx] = 0.0f;
            s2[ly][lx] = 0.0f;
        }
    }
    __syncthreads();

    for (int ly = ty; ly < SS_SY; ly += SBY) {
        float m1 = 0.f, m2 = 0.f, q1 = 0.f, q2 = 0.f, q12 = 0.f;
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            float w = G[k];
            float a = s1[ly][tx + k];
            float b = s2[ly][tx + k];
            m1 += w * a;
            m2 += w * b;
            q1 += w * (a * a);
            q2 += w * (b * b);
            q12 += w * (a * b);
        }
        cx_mu1[ly][tx] = m1;
        cx_mu2[ly][tx] = m2;
        cx_s1[ly][tx] = q1;
        cx_s2[ly][tx] = q2;
        cx_s12[ly][tx] = q12;
    }
    __syncthreads();

    const int gx = start_x + tx;
    if (gx >= W) return;

    #pragma unroll
    for (int r = 0; r < RPT; ++r) {
        int ly = ty + r * SBY;
        int gy = start_y + ly;
        if (gy >= H) return;

        float mu1 = 0.f, mu2 = 0.f, q1 = 0.f, q2 = 0.f, q12 = 0.f;
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            float w = G[k];
            mu1 += w * cx_mu1[ly + k][tx];
            mu2 += w * cx_mu2[ly + k][tx];
            q1 += w * cx_s1[ly + k][tx];
            q2 += w * cx_s2[ly + k][tx];
            q12 += w * cx_s12[ly + k][tx];
        }

        float mu1_sq = mu1 * mu1;
        float mu2_sq = mu2 * mu2;
        float mu1_mu2 = mu1 * mu2;
        float sigma1_sq = q1 - mu1_sq;
        float sigma2_sq = q2 - mu2_sq;
        float sigma12 = q12 - mu1_mu2;

        float C = 2.0f * mu1_mu2 + C1;
        float D = 2.0f * sigma12 + C2;
        float A = mu1_sq + mu2_sq + C1;
        float B = sigma1_sq + sigma2_sq + C2;
        float inv_A = 1.0f / A;
        float inv_B = 1.0f / B;
        float inv_AB = inv_A * inv_B;
        float m = C * D * inv_AB;

        size_t idx = plane_off + size_t(gy) * W + gx;
        dm_dmu1[idx] = to_h_clamped(2.0f * (mu2 * (D - C) * inv_AB + mu1 * m * (inv_B - inv_A)));
        dm_dsigma1_sq[idx] = to_h_clamped(-m * inv_B);
        dm_dsigma12[idx] = to_h_clamped(2.0f * C * inv_AB);
    }
}

__global__ void __launch_bounds__(SBX * SBY)
fusedL1SsimBwdKernel(
    int H, int W, int gt_H, int gt_W, int gy0, int gx0, float ssim_scale, float l1_scale,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    const __half* __restrict__ dm_dmu1,
    const __half* __restrict__ dm_dsigma1_sq,
    const __half* __restrict__ dm_dsigma12,
    float* __restrict__ dL_dimg1)
{
    const int c = blockIdx.z;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * SBX + tx;
    const int start_x = blockIdx.x * SBX;
    const int start_y = blockIdx.y * SOY;

    __shared__ float sd0[SS_SY][SS_SX];
    __shared__ float sd1[SS_SY][SS_SX];
    __shared__ float sd2[SS_SY][SS_SX];
    __shared__ float cx0[SS_SY][SBX];
    __shared__ float cx1[SS_SY][SBX];
    __shared__ float cx2[SS_SY][SBX];

    constexpr int TOTAL = SS_SY * SS_SX;
    size_t plane_off = size_t(c) * H * W;
    for (int i = tid; i < TOTAL; i += SBX * SBY) {
        int ly = i / SS_SX;
        int lx = i - ly * SS_SX;
        int gy = start_y + ly - 5;
        int gx = start_x + lx - 5;
        if ((unsigned)gx < (unsigned)W && (unsigned)gy < (unsigned)H) {
            size_t idx = plane_off + size_t(gy) * W + gx;
            sd0[ly][lx] = __half2float(__ldg(dm_dmu1 + idx));
            sd1[ly][lx] = __half2float(__ldg(dm_dsigma1_sq + idx));
            sd2[ly][lx] = __half2float(__ldg(dm_dsigma12 + idx));
        } else {
            sd0[ly][lx] = 0.0f;
            sd1[ly][lx] = 0.0f;
            sd2[ly][lx] = 0.0f;
        }
    }
    __syncthreads();

    for (int ly = ty; ly < SS_SY; ly += SBY) {
        float v0 = 0.f, v1 = 0.f, v2 = 0.f;
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            float w = G[k];
            v0 += w * sd0[ly][tx + k];
            v1 += w * sd1[ly][tx + k];
            v2 += w * sd2[ly][tx + k];
        }
        cx0[ly][tx] = v0;
        cx1[ly][tx] = v1;
        cx2[ly][tx] = v2;
    }
    __syncthreads();

    const int gx = start_x + tx;
    if (gx >= W) return;

    #pragma unroll
    for (int r = 0; r < RPT; ++r) {
        int ly = ty + r * SBY;
        int gy = start_y + ly;
        if (gy >= H) return;

        float g0 = 0.f, g1 = 0.f, g2 = 0.f;
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            float w = G[k];
            g0 += w * cx0[ly + k][tx];
            g1 += w * cx1[ly + k][tx];
            g2 += w * cx2[ly + k][tx];
        }

        size_t idx = plane_off + size_t(gy) * W + gx;
        size_t gt_idx = size_t(c) * gt_H * gt_W + size_t(gy + gy0) * gt_W + (gx + gx0);
        float p1 = __ldg(img1 + idx);
        float p2 = __ldg(img2 + gt_idx);
        float d_ssim = ssim_scale * (g0 + 2.0f * p1 * g1 + p2 * g2);
        float diff = p1 - p2;
        float sgn = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
        dL_dimg1[idx] = d_ssim + l1_scale * sgn;
    }
}

__global__ void __launch_bounds__(SBX * SBY)
fusedScoreLossKernel(
    int H, int W, float C1, float C2,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    float* __restrict__ sums_out,
    float* __restrict__ l1_pix_out)
{
    const int c = blockIdx.z;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * SBX + tx;
    const int start_x = blockIdx.x * SBX;
    const int start_y = blockIdx.y * SOY;

    __shared__ float s1[SS_SY][SS_SX];
    __shared__ float s2[SS_SY][SS_SX];
    __shared__ float cx_mu1[SS_SY][SBX];
    __shared__ float cx_mu2[SS_SY][SBX];
    __shared__ float cx_s1[SS_SY][SBX];
    __shared__ float cx_s2[SS_SY][SBX];
    __shared__ float cx_s12[SS_SY][SBX];

    constexpr int TOTAL = SS_SY * SS_SX;
    size_t plane_off = size_t(c) * H * W;
    for (int i = tid; i < TOTAL; i += SBX * SBY) {
        int ly = i / SS_SX;
        int lx = i - ly * SS_SX;
        int gy = start_y + ly - 5;
        int gx = start_x + lx - 5;
        if ((unsigned)gx < (unsigned)W && (unsigned)gy < (unsigned)H) {
            size_t idx = plane_off + size_t(gy) * W + gx;
            s1[ly][lx] = __ldg(img1 + idx);
            s2[ly][lx] = __ldg(img2 + idx);
        } else {
            s1[ly][lx] = 0.0f;
            s2[ly][lx] = 0.0f;
        }
    }
    __syncthreads();

    for (int ly = ty; ly < SS_SY; ly += SBY) {
        float m1 = 0.f, m2 = 0.f, q1 = 0.f, q2 = 0.f, q12 = 0.f;
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            float w = G[k];
            float a = s1[ly][tx + k];
            float b = s2[ly][tx + k];
            m1 += w * a;
            m2 += w * b;
            q1 += w * (a * a);
            q2 += w * (b * b);
            q12 += w * (a * b);
        }
        cx_mu1[ly][tx] = m1;
        cx_mu2[ly][tx] = m2;
        cx_s1[ly][tx] = q1;
        cx_s2[ly][tx] = q2;
        cx_s12[ly][tx] = q12;
    }
    __syncthreads();

    const int gx = start_x + tx;
    float local_l1 = 0.0f;
    float local_ssim = 0.0f;
    if (gx < W) {
        #pragma unroll
        for (int r = 0; r < RPT; ++r) {
            int ly = ty + r * SBY;
            int gy = start_y + ly;
            if (gy < H) {
                float mu1 = 0.f, mu2 = 0.f, q1 = 0.f, q2 = 0.f, q12 = 0.f;
                #pragma unroll
                for (int k = 0; k < 11; ++k) {
                    float w = G[k];
                    mu1 += w * cx_mu1[ly + k][tx];
                    mu2 += w * cx_mu2[ly + k][tx];
                    q1 += w * cx_s1[ly + k][tx];
                    q2 += w * cx_s2[ly + k][tx];
                    q12 += w * cx_s12[ly + k][tx];
                }
                float mu1_sq = mu1 * mu1;
                float mu2_sq = mu2 * mu2;
                float mu1_mu2 = mu1 * mu2;
                float sigma1_sq = q1 - mu1_sq;
                float sigma2_sq = q2 - mu2_sq;
                float sigma12 = q12 - mu1_mu2;
                local_ssim += ((2.0f * mu1_mu2 + C1) * (2.0f * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2));

                float p1 = s1[ly + 5][tx + 5];
                float p2 = s2[ly + 5][tx + 5];
                float al = fabsf(p1 - p2);
                local_l1 += al;
                if (l1_pix_out) {
                    atomicAdd(&l1_pix_out[gy * W + gx], al * (1.0f / 3.0f));
                }
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_l1 += __shfl_down_sync(0xffffffff, local_l1, offset);
        local_ssim += __shfl_down_sync(0xffffffff, local_ssim, offset);
    }
    __shared__ float wl1[4];
    __shared__ float wss[4];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        wl1[warp] = local_l1;
        wss[warp] = local_ssim;
    }
    __syncthreads();
    if (warp == 0) {
        float sl1 = (lane < 4) ? wl1[lane] : 0.f;
        float sss = (lane < 4) ? wss[lane] : 0.f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1) {
            sl1 += __shfl_down_sync(0xffffffff, sl1, offset);
            sss += __shfl_down_sync(0xffffffff, sss, offset);
        }
        if (lane == 0) {
            atomicAdd(&sums_out[0], sl1);
            atomicAdd(&sums_out[1], sss);
        }
    }
}

extern "C" float* get_ssim_workspace(size_t bytes);

extern "C" void fastgs_fused_l1_ssim_grad_crop(
    int H, int W, int gt_H, int gt_W, int gy0, int gx0, float lambda_dssim,
    const float* img1, const float* img2,
    float* grad_out, void* stream_ptr)
{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    size_t plane_elems = size_t(3) * H * W;
    __half* ws = (__half*)get_ssim_workspace(3 * plane_elems * sizeof(__half));
    __half* dm0 = ws;
    __half* dm1 = ws + plane_elems;
    __half* dm2 = ws + 2 * plane_elems;
    dim3 block(SBX, SBY, 1);
    dim3 grid((W + SBX - 1) / SBX, (H + SOY - 1) / SOY, 3);
    const float C1 = 0.01f * 0.01f;
    const float C2 = 0.03f * 0.03f;
    const float inv_n = 1.0f / float(3 * H * W);
    fusedSsimDmKernel<<<grid, block, 0, stream>>>(H, W, gt_H, gt_W, gy0, gx0, C1, C2, img1, img2, dm0, dm1, dm2);
    fusedL1SsimBwdKernel<<<grid, block, 0, stream>>>(
        H, W, gt_H, gt_W, gy0, gx0, -lambda_dssim * inv_n, (1.0f - lambda_dssim) * inv_n,
        img1, img2, dm0, dm1, dm2, grad_out);
}

extern "C" void fastgs_fused_l1_ssim_grad(
    int H, int W, float lambda_dssim,
    const float* img1, const float* img2,
    float* grad_out, void* stream_ptr)
{
    fastgs_fused_l1_ssim_grad_crop(H, W, H, W, 0, 0, lambda_dssim, img1, img2, grad_out, stream_ptr);
}

extern "C" void fastgs_fused_score_loss(
    int H, int W,
    const float* img1, const float* img2,
    float* sums_out, float* l1_pix_out,
    void* stream_ptr)
{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    dim3 block(SBX, SBY, 1);
    dim3 grid((W + SBX - 1) / SBX, (H + SOY - 1) / SOY, 3);
    cudaMemsetAsync(sums_out, 0, 2 * sizeof(float), stream);
    if (l1_pix_out) {
        cudaMemsetAsync(l1_pix_out, 0, size_t(H) * W * sizeof(float), stream);
    }
    fusedScoreLossKernel<<<grid, block, 0, stream>>>(
        H, W, 0.01f * 0.01f, 0.03f * 0.03f, img1, img2, sums_out, l1_pix_out);
}
