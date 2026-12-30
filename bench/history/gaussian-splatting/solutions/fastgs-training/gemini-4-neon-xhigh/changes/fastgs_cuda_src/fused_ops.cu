#include "fastgs_common.cuh"

// 11-tap Gaussian weights (sigma = 1.5), symmetric: G[i] == G[10-i]
#define G0 0.001028380123898387f
#define G1 0.0075987582094967365f
#define G2 0.036000773310661316f
#define G3 0.10936068743467331f
#define G4 0.21300552785396576f
#define G5 0.26601171493530273f

#define SSIM_BX 32
#define SSIM_BY 16
#define SSIM_SX (SSIM_BX + 10)
#define SSIM_SSX 43
#define SSIM_SY (SSIM_BY + 10)
#define SSIM_CSX 33

__device__ __forceinline__ float conv11_row(const float* row, int x) {
    return G0 * (row[x - 5] + row[x + 5])
         + G1 * (row[x - 4] + row[x + 4])
         + G2 * (row[x - 3] + row[x + 3])
         + G3 * (row[x - 2] + row[x + 2])
         + G4 * (row[x - 1] + row[x + 1])
         + G5 *  row[x];
}

__device__ __forceinline__ float conv11_col(const float buf[SSIM_SY][SSIM_CSX], int y, int x) {
    return G0 * (buf[y - 5][x] + buf[y + 5][x])
         + G1 * (buf[y - 4][x] + buf[y + 4][x])
         + G2 * (buf[y - 3][x] + buf[y + 3][x])
         + G3 * (buf[y - 2][x] + buf[y + 2][x])
         + G4 * (buf[y - 1][x] + buf[y + 1][x])
         + G5 *  buf[y][x];
}

__global__ void __launch_bounds__(SSIM_BX * SSIM_BY)
fusedSSIMForwardPartialsCUDA(
    int H, int W,
    int H_full, int W_full,
    int crop_x0, int crop_y0,
    float w_ssim,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    float* __restrict__ dm_dmu1,
    float* __restrict__ dm_dsigma1_sq,
    float* __restrict__ dm_dsigma12)
{
    const int ch = blockIdx.z;
    const int start_x = blockIdx.x * SSIM_BX;
    const int start_y = blockIdx.y * SSIM_BY;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tr = ty * SSIM_BX + tx;
    const size_t plane1 = (size_t)H * W;
    const size_t plane2 = (size_t)H_full * W_full;
    const float* p1 = img1 + ch * plane1;
    const float* p2 = img2 + ch * plane2;

    __shared__ float s1[SSIM_SY][SSIM_SSX];
    __shared__ float s2[SSIM_SY][SSIM_SSX];
    __shared__ float cx1[SSIM_SY][SSIM_CSX];
    __shared__ float cx1sq[SSIM_SY][SSIM_CSX];
    __shared__ float cx2[SSIM_SY][SSIM_CSX];
    __shared__ float cx2sq[SSIM_SY][SSIM_CSX];
    __shared__ float cx12[SSIM_SY][SSIM_CSX];

    const int total_in = SSIM_SY * SSIM_SX;
    for (int tid = tr; tid < total_in; tid += SSIM_BX * SSIM_BY) {
        int ly = tid / SSIM_SX;
        int lx = tid % SSIM_SX;
        int gy = start_y + ly - 5;
        int gx = start_x + lx - 5;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            s1[ly][lx] = p1[gy * W + gx];
            s2[ly][lx] = p2[(gy + crop_y0) * W_full + (gx + crop_x0)];
        } else {
            s1[ly][lx] = 0.0f;
            s2[ly][lx] = 0.0f;
        }
    }
    __syncthreads();

    for (int ly = ty; ly < SSIM_SY; ly += SSIM_BY) {
        const float* r1 = s1[ly];
        const float* r2 = s2[ly];
        const int x = tx + 5;
        float a0 = r1[x-5], b0 = r2[x-5], a10 = r1[x+5], b10 = r2[x+5];
        float a1 = r1[x-4], b1 = r2[x-4], a9  = r1[x+4], b9  = r2[x+4];
        float a2 = r1[x-3], b2 = r2[x-3], a8  = r1[x+3], b8  = r2[x+3];
        float a3 = r1[x-2], b3 = r2[x-2], a7  = r1[x+2], b7  = r2[x+2];
        float a4 = r1[x-1], b4 = r2[x-1], a6  = r1[x+1], b6  = r2[x+1];
        float a5 = r1[x],   b5 = r2[x];

        cx1[ly][tx]   = G0*(a0+a10) + G1*(a1+a9) + G2*(a2+a8) + G3*(a3+a7) + G4*(a4+a6) + G5*a5;
        cx1sq[ly][tx] = G0*(a0*a0+a10*a10) + G1*(a1*a1+a9*a9) + G2*(a2*a2+a8*a8) + G3*(a3*a3+a7*a7) + G4*(a4*a4+a6*a6) + G5*(a5*a5);
        cx2[ly][tx]   = G0*(b0+b10) + G1*(b1+b9) + G2*(b2+b8) + G3*(b3+b7) + G4*(b4+b6) + G5*b5;
        cx2sq[ly][tx] = G0*(b0*b0+b10*b10) + G1*(b1*b1+b9*b9) + G2*(b2*b2+b8*b8) + G3*(b3*b3+b7*b7) + G4*(b4*b4+b6*b6) + G5*(b5*b5);
        cx12[ly][tx]  = G0*(a0*b0+a10*b10) + G1*(a1*b1+a9*b9) + G2*(a2*b2+a8*b8) + G3*(a3*b3+a7*b7) + G4*(a4*b4+a6*b6) + G5*(a5*b5);
    }
    __syncthreads();

    const int gx = start_x + tx;
    const int gy = start_y + ty;
    if (gx < W && gy < H) {
        const int y = ty + 5;
        float mu1 = conv11_col(cx1, y, tx);
        float mu2 = conv11_col(cx2, y, tx);
        float mu1_sq = mu1 * mu1;
        float mu2_sq = mu2 * mu2;
        float mu1_mu2 = mu1 * mu2;
        float sigma1_sq = conv11_col(cx1sq, y, tx) - mu1_sq;
        float sigma2_sq = conv11_col(cx2sq, y, tx) - mu2_sq;
        float sigma12   = conv11_col(cx12,  y, tx) - mu1_mu2;

        const float C1 = 0.0001f;
        const float C2 = 0.0009f;
        float C = 2.0f * mu1_mu2 + C1;
        float D = 2.0f * sigma12 + C2;
        float A = mu1_sq + mu2_sq + C1;
        float B = sigma1_sq + sigma2_sq + C2;
        float invA = 1.0f / A;
        float invB = 1.0f / B;
        float invAB = invA * invB;
        float CD_invAB = C * D * invAB;

        float dmu = w_ssim * (
            (mu2 * 2.0f * (D - C)) * invAB
            + (mu1 * 2.0f * CD_invAB) * (invB - invA)
        );
        float dsig1 = w_ssim * (-CD_invAB * invB);
        float dsig12 = w_ssim * (2.0f * C * invAB);

        size_t gidx = ch * plane1 + (size_t)gy * W + gx;
        dm_dmu1[gidx] = dmu;
        dm_dsigma1_sq[gidx] = dsig1;
        dm_dsigma12[gidx] = dsig12;
    }
}

__global__ void __launch_bounds__(SSIM_BX * SSIM_BY)
fusedL1SSIMBackwardCUDA(
    int H, int W,
    int H_full, int W_full,
    int crop_x0, int crop_y0,
    float w_l1,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    const float* __restrict__ dm_dmu1,
    const float* __restrict__ dm_dsigma1_sq,
    const float* __restrict__ dm_dsigma12,
    float* __restrict__ dL_dimg1)
{
    const int ch = blockIdx.z;
    const int start_x = blockIdx.x * SSIM_BX;
    const int start_y = blockIdx.y * SSIM_BY;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tr = ty * SSIM_BX + tx;
    const size_t plane1 = (size_t)H * W;
    const size_t plane2 = (size_t)H_full * W_full;

    const float* pm0 = dm_dmu1 + ch * plane1;
    const float* pm1 = dm_dsigma1_sq + ch * plane1;
    const float* pm2 = dm_dsigma12 + ch * plane1;

    __shared__ float s0[SSIM_SY][SSIM_SSX];
    __shared__ float s1[SSIM_SY][SSIM_SSX];
    __shared__ float s2[SSIM_SY][SSIM_SSX];
    __shared__ float c0[SSIM_SY][SSIM_CSX];
    __shared__ float c1[SSIM_SY][SSIM_CSX];
    __shared__ float c2[SSIM_SY][SSIM_CSX];

    const int total_in = SSIM_SY * SSIM_SX;
    for (int tid = tr; tid < total_in; tid += SSIM_BX * SSIM_BY) {
        int ly = tid / SSIM_SX;
        int lx = tid % SSIM_SX;
        int gy = start_y + ly - 5;
        int gx = start_x + lx - 5;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            int idx = gy * W + gx;
            s0[ly][lx] = pm0[idx];
            s1[ly][lx] = pm1[idx];
            s2[ly][lx] = pm2[idx];
        } else {
            s0[ly][lx] = 0.0f;
            s1[ly][lx] = 0.0f;
            s2[ly][lx] = 0.0f;
        }
    }
    __syncthreads();

    for (int ly = ty; ly < SSIM_SY; ly += SSIM_BY) {
        const int x = tx + 5;
        c0[ly][tx] = conv11_row(s0[ly], x);
        c1[ly][tx] = conv11_row(s1[ly], x);
        c2[ly][tx] = conv11_row(s2[ly], x);
    }
    __syncthreads();

    const int gx = start_x + tx;
    const int gy = start_y + ty;
    if (gx < W && gy < H) {
        const int y = ty + 5;
        size_t gidx = ch * plane1 + (size_t)gy * W + gx;
        float pix1 = img1[gidx];
        float pix2 = img2[ch * plane2 + (size_t)(gy + crop_y0) * W_full + (gx + crop_x0)];
        float g_ssim = conv11_col(c0, y, tx)
                     + 2.0f * pix1 * conv11_col(c1, y, tx)
                     + pix2 * conv11_col(c2, y, tx);
        float diff = pix1 - pix2;
        float g_l1 = w_l1 * ((diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f));
        dL_dimg1[gidx] = g_l1 + g_ssim;
    }
}

__global__ void __launch_bounds__(SSIM_BX * SSIM_BY)
fastSSIMSumCUDA(
    int H, int W,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    float* __restrict__ ssim_accum)
{
    const int ch = blockIdx.z;
    const int start_x = blockIdx.x * SSIM_BX;
    const int start_y = blockIdx.y * SSIM_BY;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tr = ty * SSIM_BX + tx;
    const size_t plane = (size_t)H * W;
    const float* p1 = img1 + ch * plane;
    const float* p2 = img2 + ch * plane;

    __shared__ float s1[SSIM_SY][SSIM_SSX];
    __shared__ float s2[SSIM_SY][SSIM_SSX];
    __shared__ float cx1[SSIM_SY][SSIM_CSX];
    __shared__ float cx1sq[SSIM_SY][SSIM_CSX];
    __shared__ float cx2[SSIM_SY][SSIM_CSX];
    __shared__ float cx2sq[SSIM_SY][SSIM_CSX];
    __shared__ float cx12[SSIM_SY][SSIM_CSX];

    const int total_in = SSIM_SY * SSIM_SX;
    for (int tid = tr; tid < total_in; tid += SSIM_BX * SSIM_BY) {
        int ly = tid / SSIM_SX;
        int lx = tid % SSIM_SX;
        int gy = start_y + ly - 5;
        int gx = start_x + lx - 5;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            int idx = gy * W + gx;
            s1[ly][lx] = p1[idx];
            s2[ly][lx] = p2[idx];
        } else {
            s1[ly][lx] = 0.0f;
            s2[ly][lx] = 0.0f;
        }
    }
    __syncthreads();

    for (int ly = ty; ly < SSIM_SY; ly += SSIM_BY) {
        const float* r1 = s1[ly];
        const float* r2 = s2[ly];
        const int x = tx + 5;
        float a0 = r1[x-5], b0 = r2[x-5], a10 = r1[x+5], b10 = r2[x+5];
        float a1 = r1[x-4], b1 = r2[x-4], a9  = r1[x+4], b9  = r2[x+4];
        float a2 = r1[x-3], b2 = r2[x-3], a8  = r1[x+3], b8  = r2[x+3];
        float a3 = r1[x-2], b3 = r2[x-2], a7  = r1[x+2], b7  = r2[x+2];
        float a4 = r1[x-1], b4 = r2[x-1], a6  = r1[x+1], b6  = r2[x+1];
        float a5 = r1[x],   b5 = r2[x];

        cx1[ly][tx]   = G0*(a0+a10) + G1*(a1+a9) + G2*(a2+a8) + G3*(a3+a7) + G4*(a4+a6) + G5*a5;
        cx1sq[ly][tx] = G0*(a0*a0+a10*a10) + G1*(a1*a1+a9*a9) + G2*(a2*a2+a8*a8) + G3*(a3*a3+a7*a7) + G4*(a4*a4+a6*a6) + G5*(a5*a5);
        cx2[ly][tx]   = G0*(b0+b10) + G1*(b1+b9) + G2*(b2+b8) + G3*(b3+b7) + G4*(b4+b6) + G5*b5;
        cx2sq[ly][tx] = G0*(b0*b0+b10*b10) + G1*(b1*b1+b9*b9) + G2*(b2*b2+b8*b8) + G3*(b3*b3+b7*b7) + G4*(b4*b4+b6*b6) + G5*(b5*b5);
        cx12[ly][tx]  = G0*(a0*b0+a10*b10) + G1*(a1*b1+a9*b9) + G2*(a2*b2+a8*b8) + G3*(a3*b3+a7*b7) + G4*(a4*b4+a6*b6) + G5*(a5*b5);
    }
    __syncthreads();

    float val = 0.0f;
    const int gx = start_x + tx;
    const int gy = start_y + ty;
    if (gx < W && gy < H) {
        const int y = ty + 5;
        float mu1 = conv11_col(cx1, y, tx);
        float mu2 = conv11_col(cx2, y, tx);
        float sigma1_sq = conv11_col(cx1sq, y, tx) - mu1 * mu1;
        float sigma2_sq = conv11_col(cx2sq, y, tx) - mu2 * mu2;
        float sigma12   = conv11_col(cx12,  y, tx) - mu1 * mu2;
        float C = 2.0f * mu1 * mu2 + 0.0001f;
        float D = 2.0f * sigma12 + 0.0009f;
        float A = mu1 * mu1 + mu2 * mu2 + 0.0001f;
        float B = sigma1_sq + sigma2_sq + 0.0009f;
        val = (C * D) / (A * B);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(0xffffffff, val, off);
    __shared__ float wsum[16];
    if ((tr & 31) == 0) wsum[tr >> 5] = val;
    __syncthreads();
    if (tr < 16) {
        float v = wsum[tr];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffff, v, off);
        if (tr == 0) atomicAdd(ssim_accum, v);
    }
}

__device__ __forceinline__ void atomicMinFloat(float* addr, float val) {
    int* addr_i = (int*)addr;
    int old = *addr_i, assumed;
    while (__int_as_float(old) > val) {
        assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* addr_i = (int*)addr;
    int old = *addr_i, assumed;
    while (__int_as_float(old) < val) {
        assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
}

__global__ void l1PerPixAndStatsCUDA(
    int N,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    float* __restrict__ l1_per_pix,
    float* __restrict__ l1_accum,
    float* __restrict__ minmax_buf)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.0f;
    float vmin = 1e30f;
    float vmax = -1e30f;
    if (idx < N) {
        float d0 = fabsf(img1[idx] - img2[idx]);
        float d1 = fabsf(img1[N + idx] - img2[N + idx]);
        float d2 = fabsf(img1[2 * N + idx] - img2[2 * N + idx]);
        v = (d0 + d1 + d2) * (1.0f / 3.0f);
        l1_per_pix[idx] = v;
        vmin = v;
        vmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
        vmin = fminf(vmin, __shfl_down_sync(0xffffffff, vmin, off));
        vmax = fmaxf(vmax, __shfl_down_sync(0xffffffff, vmax, off));
    }
    __shared__ float sw[8], smin[8], smax[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { sw[wid] = v; smin[wid] = vmin; smax[wid] = vmax; }
    __syncthreads();
    if (threadIdx.x < 8) {
        float bv = sw[threadIdx.x], bmin = smin[threadIdx.x], bmax = smax[threadIdx.x];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bv += __shfl_down_sync(0xff, bv, off);
            bmin = fminf(bmin, __shfl_down_sync(0xff, bmin, off));
            bmax = fmaxf(bmax, __shfl_down_sync(0xff, bmax, off));
        }
        if (threadIdx.x == 0) {
            atomicAdd(l1_accum, bv);
            atomicMinFloat(&minmax_buf[0], bmin);
            atomicMaxFloat(&minmax_buf[1], bmax);
        }
    }
}

__global__ void thresholdMetricMapCUDA(
    int N,
    float loss_thresh,
    const float* __restrict__ l1_per_pix,
    const float* __restrict__ minmax_buf,
    uint8_t* __restrict__ metric_map)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float mn = minmax_buf[0];
    float mx = minmax_buf[1];
    float thresh_val = mn + loss_thresh * (mx - mn);
    metric_map[idx] = (l1_per_pix[idx] > thresh_val) ? 1 : 0;
}

__device__ __forceinline__ void adam_update_scalar(
    float* __restrict__ p, float* __restrict__ g,
    float* __restrict__ m, float* __restrict__ v,
    size_t i, float step_size, float b1, float b2, float inv_sqrt_bc2, float eps)
{
    float grad = g[i];
    if (grad != 0.0f) g[i] = 0.0f;
    float mi = b1 * m[i] + (1.0f - b1) * grad;
    float vi = b2 * v[i] + (1.0f - b2) * grad * grad;
    m[i] = mi;
    v[i] = vi;
    p[i] -= step_size * (mi / (sqrtf(vi) * inv_sqrt_bc2 + eps));
}

__device__ __forceinline__ void adam_update_vec4(
    float* __restrict__ p, float* __restrict__ g,
    float* __restrict__ m, float* __restrict__ v,
    size_t vec_idx, float step_size, float b1, float b2, float inv_sqrt_bc2, float eps)
{
    float4 g4 = reinterpret_cast<float4*>(g)[vec_idx];
    if (g4.x != 0.0f || g4.y != 0.0f || g4.z != 0.0f || g4.w != 0.0f) {
        reinterpret_cast<float4*>(g)[vec_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float4 m4 = reinterpret_cast<float4*>(m)[vec_idx];
    float4 v4 = reinterpret_cast<float4*>(v)[vec_idx];
    float4 p4 = reinterpret_cast<float4*>(p)[vec_idx];
    float omb1 = 1.0f - b1;
    float omb2 = 1.0f - b2;

    m4.x = b1 * m4.x + omb1 * g4.x; v4.x = b2 * v4.x + omb2 * g4.x * g4.x;
    m4.y = b1 * m4.y + omb1 * g4.y; v4.y = b2 * v4.y + omb2 * g4.y * g4.y;
    m4.z = b1 * m4.z + omb1 * g4.z; v4.z = b2 * v4.z + omb2 * g4.z * g4.z;
    m4.w = b1 * m4.w + omb1 * g4.w; v4.w = b2 * v4.w + omb2 * g4.w * g4.w;

    p4.x -= step_size * (m4.x / (sqrtf(v4.x) * inv_sqrt_bc2 + eps));
    p4.y -= step_size * (m4.y / (sqrtf(v4.y) * inv_sqrt_bc2 + eps));
    p4.z -= step_size * (m4.z / (sqrtf(v4.z) * inv_sqrt_bc2 + eps));
    p4.w -= step_size * (m4.w / (sqrtf(v4.w) * inv_sqrt_bc2 + eps));

    reinterpret_cast<float4*>(m)[vec_idx] = m4;
    reinterpret_cast<float4*>(v)[vec_idx] = v4;
    reinterpret_cast<float4*>(p)[vec_idx] = p4;
}

__global__ void fusedAdam5Vec4CUDA(
    int P,
    float* __restrict__ xyz, float* __restrict__ g_xyz, float* __restrict__ m_xyz, float* __restrict__ v_xyz, float lr_xyz,
    float* __restrict__ fdc, float* __restrict__ g_fdc, float* __restrict__ m_fdc, float* __restrict__ v_fdc, float lr_fdc,
    float* __restrict__ opa, float* __restrict__ g_opa, float* __restrict__ m_opa, float* __restrict__ v_opa, float lr_opa,
    float* __restrict__ scl, float* __restrict__ g_scl, float* __restrict__ m_scl, float* __restrict__ v_scl, float lr_scl,
    float* __restrict__ rot, float* __restrict__ g_rot, float* __restrict__ m_rot, float* __restrict__ v_rot, float lr_rot,
    float b1, float b2, float eps,
    float inv_bc1, float inv_sqrt_bc2)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t len3 = (size_t)P * 3;
    size_t len1 = (size_t)P;
    size_t len4 = (size_t)P * 4;
    size_t c3 = (len3 + 3) >> 2;
    size_t c1 = (len1 + 3) >> 2;
    size_t c4 = (len4 + 3) >> 2;

    float *p, *g, *m, *v;
    float lr;
    size_t chunk, len;
    if (tid < c3) {
        p = xyz; g = g_xyz; m = m_xyz; v = v_xyz; lr = lr_xyz; chunk = tid; len = len3;
    } else if (tid < 2 * c3) {
        p = fdc; g = g_fdc; m = m_fdc; v = v_fdc; lr = lr_fdc; chunk = tid - c3; len = len3;
    } else if (tid < 2 * c3 + c1) {
        p = opa; g = g_opa; m = m_opa; v = v_opa; lr = lr_opa; chunk = tid - 2 * c3; len = len1;
    } else if (tid < 3 * c3 + c1) {
        p = scl; g = g_scl; m = m_scl; v = v_scl; lr = lr_scl; chunk = tid - (2 * c3 + c1); len = len3;
    } else if (tid < 3 * c3 + c1 + c4) {
        p = rot; g = g_rot; m = m_rot; v = v_rot; lr = lr_rot; chunk = tid - (3 * c3 + c1); len = len4;
    } else {
        return;
    }

    float step_size = lr * inv_bc1;
    size_t base = chunk << 2;
    if (base + 4 <= len) {
        adam_update_vec4(p, g, m, v, chunk, step_size, b1, b2, inv_sqrt_bc2, eps);
    } else {
        for (size_t i = base; i < len; ++i) {
            adam_update_scalar(p, g, m, v, i, step_size, b1, b2, inv_sqrt_bc2, eps);
        }
    }
}

__global__ void adamSingleTensorVec4CUDA(
    size_t total,
    float* __restrict__ param, float* __restrict__ grad,
    float* __restrict__ m, float* __restrict__ v,
    float step_size, float b1, float b2, float eps, float inv_sqrt_bc2)
{
    size_t chunk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t base = chunk << 2;
    if (base >= total) return;
    if (base + 4 <= total) {
        adam_update_vec4(param, grad, m, v, chunk, step_size, b1, b2, inv_sqrt_bc2, eps);
    } else {
        for (size_t i = base; i < total; ++i) {
            adam_update_scalar(param, grad, m, v, i, step_size, b1, b2, inv_sqrt_bc2, eps);
        }
    }
}

template <bool SPARSE>
__global__ void fusedAdam5CoalescedCUDA(
    int P,
    float* __restrict__ xyz, float* __restrict__ g_xyz, float* __restrict__ m_xyz, float* __restrict__ v_xyz, float lr_xyz,
    float* __restrict__ fdc, float* __restrict__ g_fdc, float* __restrict__ m_fdc, float* __restrict__ v_fdc, float lr_fdc,
    float* __restrict__ opa, float* __restrict__ g_opa, float* __restrict__ m_opa, float* __restrict__ v_opa, float lr_opa,
    float* __restrict__ scl, float* __restrict__ g_scl, float* __restrict__ m_scl, float* __restrict__ v_scl, float lr_scl,
    float* __restrict__ rot, float* __restrict__ g_rot, float* __restrict__ m_rot, float* __restrict__ v_rot, float lr_rot,
    float b1, float b2, float eps,
    float inv_bc1, float inv_sqrt_bc2,
    const int* __restrict__ radii)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int p3 = P * 3;
    int p6 = P * 6;
    int p7 = P * 7;
    int p10 = P * 10;
    int p14 = P * 14;
    if (tid >= p14) return;

    float *p, *g, *m, *v;
    float lr;
    int i;
    int g_idx = 0;
    if (tid < p3) {
        p = xyz; g = g_xyz; m = m_xyz; v = v_xyz; lr = lr_xyz; i = tid;
        if constexpr (SPARSE) g_idx = i / 3;
    } else if (tid < p6) {
        p = fdc; g = g_fdc; m = m_fdc; v = v_fdc; lr = lr_fdc; i = tid - p3;
        if constexpr (SPARSE) g_idx = i / 3;
    } else if (tid < p7) {
        p = opa; g = g_opa; m = m_opa; v = v_opa; lr = lr_opa; i = tid - p6;
        if constexpr (SPARSE) g_idx = i;
    } else if (tid < p10) {
        p = scl; g = g_scl; m = m_scl; v = v_scl; lr = lr_scl; i = tid - p7;
        if constexpr (SPARSE) g_idx = i / 3;
    } else {
        p = rot; g = g_rot; m = m_rot; v = v_rot; lr = lr_rot; i = tid - p10;
        if constexpr (SPARSE) g_idx = i >> 2;
    }

    if constexpr (SPARSE) {
        if (radii[g_idx] <= 0) return;
    }

    float grad = g[i];
    if (grad != 0.0f) g[i] = 0.0f;
    float mi = b1 * m[i] + (1.0f - b1) * grad;
    float vi = b2 * v[i] + (1.0f - b2) * grad * grad;
    m[i] = mi;
    v[i] = vi;
    float step_size = lr * inv_bc1;
    float denom = sqrtf(vi) * inv_sqrt_bc2 + eps;
    p[i] -= step_size * (mi / denom);
}

template <bool SPARSE>
__global__ void adamSingleTensorCUDA(
    int P, int M_dim,
    float* __restrict__ param, float* __restrict__ grad,
    float* __restrict__ m, float* __restrict__ v,
    float lr, float b1, float b2, float eps,
    float inv_bc1, float inv_sqrt_bc2,
    const int* __restrict__ radii)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)P * M_dim;
    if (idx >= total) return;
    if constexpr (SPARSE) {
        // SOA layout (M_dim, P): Gaussian index is idx % P!
        int g_idx = (int)(idx % (size_t)P);
        if (radii[g_idx] <= 0) return;
    }
    float g = grad[idx];
    if (g != 0.0f) grad[idx] = 0.0f;
    float mi = b1 * m[idx] + (1.0f - b1) * g;
    float vi = b2 * v[idx] + (1.0f - b2) * g * g;
    m[idx] = mi;
    v[idx] = vi;
    float step_size = lr * inv_bc1;
    float denom = sqrtf(vi) * inv_sqrt_bc2 + eps;
    param[idx] -= step_size * (mi / denom);
}

namespace fastgs {

static bool s_ssim_carveout_init = false;

void launchFusedL1SSIMGrad(
    int H, int W,
    int H_full, int W_full,
    int crop_x0, int crop_y0,
    float lambda_dssim,
    const float* img1,
    const float* img2,
    float* dL_dimg1,
    float* dm_dmu1,
    float* dm_dsigma1_sq,
    float* dm_dsigma12,
    cudaStream_t stream)
{
    if (!s_ssim_carveout_init) {
        s_ssim_carveout_init = true;
        cudaFuncSetAttribute(fusedSSIMForwardPartialsCUDA, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(fusedL1SSIMBackwardCUDA, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(fastSSIMSumCUDA, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    dim3 grid((W + SSIM_BX - 1) / SSIM_BX, (H + SSIM_BY - 1) / SSIM_BY, 3);
    dim3 block(SSIM_BX, SSIM_BY, 1);
    float inv_n = 1.0f / (float)(3 * H * W);
    float w_ssim = -lambda_dssim * inv_n;
    float w_l1 = (1.0f - lambda_dssim) * inv_n;

    fusedSSIMForwardPartialsCUDA<<<grid, block, 0, stream>>>(
        H, W, H_full, W_full, crop_x0, crop_y0, w_ssim, img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12);
    fusedL1SSIMBackwardCUDA<<<grid, block, 0, stream>>>(
        H, W, H_full, W_full, crop_x0, crop_y0, w_l1, img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12, dL_dimg1);
}

void launchFastMetricAndLoss(
    int H, int W,
    float loss_thresh,
    const float* img1,
    const float* img2,
    float* l1_per_pix,
    float* ssim_accum,
    float* l1_accum,
    float* minmax_buf,
    uint8_t* metric_map,
    cudaStream_t stream)
{
    int N = H * W;
    dim3 grid((W + SSIM_BX - 1) / SSIM_BX, (H + SSIM_BY - 1) / SSIM_BY, 3);
    dim3 block(SSIM_BX, SSIM_BY, 1);
    fastSSIMSumCUDA<<<grid, block, 0, stream>>>(H, W, img1, img2, ssim_accum);
    l1PerPixAndStatsCUDA<<<(N + 255) / 256, 256, 0, stream>>>(
        N, img1, img2, l1_per_pix, l1_accum, minmax_buf);
    thresholdMetricMapCUDA<<<(N + 255) / 256, 256, 0, stream>>>(
        N, loss_thresh, l1_per_pix, minmax_buf, metric_map);
}

void launchFusedAdamStep(
    int P,
    float* xyz, float* g_xyz, float* m_xyz, float* v_xyz, float lr_xyz,
    float* fdc, float* g_fdc, float* m_fdc, float* v_fdc, float lr_fdc,
    float* opa, float* g_opa, float* m_opa, float* v_opa, float lr_opa,
    float* scl, float* g_scl, float* m_scl, float* v_scl, float lr_scl,
    float* rot, float* g_rot, float* m_rot, float* v_rot, float lr_rot,
    float b1, float b2, float eps,
    float inv_bc1, float inv_sqrt_bc2,
    const int* radii_opt,
    cudaStream_t stream)
{
    if (P <= 0) return;
    if (radii_opt == nullptr) {
        size_t c3 = ((size_t)P * 3 + 3) >> 2;
        size_t c1 = ((size_t)P + 3) >> 2;
        size_t c4 = ((size_t)P * 4 + 3) >> 2;
        size_t total_chunks = 3 * c3 + c1 + c4;
        int blocks = (int)((total_chunks + 255) / 256);
        fusedAdam5Vec4CUDA<<<blocks, 256, 0, stream>>>(
            P, xyz, g_xyz, m_xyz, v_xyz, lr_xyz,
            fdc, g_fdc, m_fdc, v_fdc, lr_fdc,
            opa, g_opa, m_opa, v_opa, lr_opa,
            scl, g_scl, m_scl, v_scl, lr_scl,
            rot, g_rot, m_rot, v_rot, lr_rot,
            b1, b2, eps, inv_bc1, inv_sqrt_bc2);
    } else {
        int total = P * 14;
        int blocks = (total + 255) / 256;
        fusedAdam5CoalescedCUDA<true><<<blocks, 256, 0, stream>>>(
            P, xyz, g_xyz, m_xyz, v_xyz, lr_xyz,
            fdc, g_fdc, m_fdc, v_fdc, lr_fdc,
            opa, g_opa, m_opa, v_opa, lr_opa,
            scl, g_scl, m_scl, v_scl, lr_scl,
            rot, g_rot, m_rot, v_rot, lr_rot,
            b1, b2, eps, inv_bc1, inv_sqrt_bc2, radii_opt);
    }
}

void launchAdamSingleTensor(
    int P, int M_dim,
    float* param, float* grad, float* m, float* v,
    float lr, float b1, float b2, float eps,
    float inv_bc1, float inv_sqrt_bc2,
    const int* radii_opt,
    cudaStream_t stream)
{
    size_t total = (size_t)P * M_dim;
    if (total == 0) return;
    if (radii_opt == nullptr) {
        size_t chunks = (total + 3) >> 2;
        int blocks = (int)((chunks + 255) / 256);
        adamSingleTensorVec4CUDA<<<blocks, 256, 0, stream>>>(
            total, param, grad, m, v, lr * inv_bc1, b1, b2, eps, inv_sqrt_bc2);
    } else {
        int blocks = (int)((total + 255) / 256);
        adamSingleTensorCUDA<true><<<blocks, 256, 0, stream>>>(
            P, M_dim, param, grad, m, v, lr, b1, b2, eps, inv_bc1, inv_sqrt_bc2, radii_opt);
    }
}

} // namespace fastgs
