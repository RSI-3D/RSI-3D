#include "fast_render_kernels.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <vector>

#define TILE_X 16
#define TILE_Y 16
#define CLUSTER_SIZE 64
#define RENDER_THREADS 256
#define RENDER_BATCH 128
#define SORT_THREADS 64
#define HEAVY_SORT_THREADS 256
#define SMALL_AREA_THRESH 32

namespace {

__device__ constexpr float LOG2E_F = 1.44269504088896340736f;
__device__ constexpr float T_STOP = 0.004f;
__device__ constexpr float SH_C0 = 0.28209479177387814f;
__device__ constexpr float SH_C1 = 0.4886025119029199f;
__device__ constexpr float SH_C2_0 = 1.0925484305920792f;
__device__ constexpr float SH_C2_1 = -1.0925484305920792f;
__device__ constexpr float SH_C2_2 = 0.31539156525252005f;
__device__ constexpr float SH_C2_3 = -1.0925484305920792f;
__device__ constexpr float SH_C2_4 = 0.5462742152960396f;
__device__ constexpr float SH_C3_0 = -0.5900435899266435f;
__device__ constexpr float SH_C3_1 = 2.890611442640554f;
__device__ constexpr float SH_C3_2 = -0.4570457994644658f;
__device__ constexpr float SH_C3_3 = 0.3731763325901154f;
__device__ constexpr float SH_C3_4 = -0.4570457994644658f;
__device__ constexpr float SH_C3_5 = 1.445305721320277f;
__device__ constexpr float SH_C3_6 = -0.5900435899266435f;

// 32-byte L2-sector-aligned render Gaussian struct
struct __align__(16) RenderGaussian {
    float4 f0; // px, py, ca (-0.5*LOG2E*con_a), cb (-LOG2E*con_b)
    float4 f1; // cc (-0.5*LOG2E*con_c), op, half2(r,g), half2(b,min_p2)
};

__forceinline__ __device__ float fast_exp2f(float x) {
    float res;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(x));
    return res;
}

__forceinline__ __device__ uint32_t expandBits10(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

__global__ void computeMortonKernel(
    int P,
    const float* __restrict__ xyz,
    const float* __restrict__ bbox_min,
    const float* __restrict__ bbox_max,
    uint32_t* __restrict__ morton_codes,
    uint32_t* __restrict__ indices)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    float inv_x = 1023.0f / fmaxf(bbox_max[0] - bbox_min[0], 1e-6f);
    float inv_y = 1023.0f / fmaxf(bbox_max[1] - bbox_min[1], 1e-6f);
    float inv_z = 1023.0f / fmaxf(bbox_max[2] - bbox_min[2], 1e-6f);

    uint32_t qx = (uint32_t)fminf(1023.0f, fmaxf(0.0f, (xyz[3 * idx + 0] - bbox_min[0]) * inv_x));
    uint32_t qy = (uint32_t)fminf(1023.0f, fmaxf(0.0f, (xyz[3 * idx + 1] - bbox_min[1]) * inv_y));
    uint32_t qz = (uint32_t)fminf(1023.0f, fmaxf(0.0f, (xyz[3 * idx + 2] - bbox_min[2]) * inv_z));

    morton_codes[idx] = (expandBits10(qx) << 2) | (expandBits10(qy) << 1) | expandBits10(qz);
    indices[idx] = (uint32_t)idx;
}

__global__ void packSortedModelKernel(
    int P, int M,
    const uint32_t* __restrict__ sorted_idx,
    const float* __restrict__ xyz,
    const float* __restrict__ dc,
    const float* __restrict__ shs,
    const float* __restrict__ raw_opacity,
    const float* __restrict__ raw_scaling,
    const float* __restrict__ raw_rotation,
    float scale_modifier,
    float4* __restrict__ out_xyz_op,
    float4* __restrict__ out_cov3D_t,
    float4* __restrict__ out_dc,
    uint4* __restrict__ out_sh_h16_vec)
{
    int dst = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst >= P) return;
    int src = (int)sorted_idx[dst];

    float op = 1.0f / (1.0f + expf(-raw_opacity[src]));
    float t_base = (op > (1.0f / 255.0f)) ? (2.0f * logf(op * 255.0f)) : -1.0f;

    out_xyz_op[dst] = make_float4(xyz[3 * src + 0], xyz[3 * src + 1], xyz[3 * src + 2], op);
    out_dc[dst] = make_float4(dc[3 * src + 0], dc[3 * src + 1], dc[3 * src + 2], 0.0f);

    float s0 = scale_modifier * expf(raw_scaling[3 * src + 0]);
    float s1 = scale_modifier * expf(raw_scaling[3 * src + 1]);
    float s2 = scale_modifier * expf(raw_scaling[3 * src + 2]);
    float max_s = fmaxf(s0, fmaxf(s1, s2));
    float r3d_base = (t_base > 0.0f) ? (max_s * sqrtf(t_base)) : 0.0f;

    float q0 = raw_rotation[4 * src + 0];
    float q1 = raw_rotation[4 * src + 1];
    float q2 = raw_rotation[4 * src + 2];
    float q3 = raw_rotation[4 * src + 3];
    float inv_norm = rsqrtf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 + 1e-24f);
    float r = q0 * inv_norm;
    float x = q1 * inv_norm;
    float y = q2 * inv_norm;
    float z = q3 * inv_norm;

    float r00 = 1.f - 2.f * (y * y + z * z);
    float r10 = 2.f * (x * y - r * z);
    float r20 = 2.f * (x * z + r * y);

    float r01 = 2.f * (x * y + r * z);
    float r11 = 1.f - 2.f * (x * x + z * z);
    float r21 = 2.f * (y * z - r * x);

    float r02 = 2.f * (x * z - r * y);
    float r12 = 2.f * (y * z + r * x);
    float r22 = 1.f - 2.f * (x * x + y * y);

    float m00 = s0 * r00, m10 = s1 * r10, m20 = s2 * r20;
    float m01 = s0 * r01, m11 = s1 * r11, m21 = s2 * r21;
    float m02 = s0 * r02, m12 = s1 * r12, m22 = s2 * r22;

    float c0 = m00 * m00 + m10 * m10 + m20 * m20;
    float c1 = m00 * m01 + m10 * m11 + m20 * m21;
    float c2 = m00 * m02 + m10 * m12 + m20 * m22;
    float c3 = m01 * m01 + m11 * m11 + m21 * m21;
    float c4 = m01 * m02 + m11 * m12 + m21 * m22;
    float c5 = m02 * m02 + m12 * m12 + m22 * m22;

    out_cov3D_t[2 * dst + 0] = make_float4(c0, c1, c2, c3);
    out_cov3D_t[2 * dst + 1] = make_float4(c4, c5, t_base, r3d_base);

    __half tmp_h[48];
    int n_copy = min(M * 3, 45);
    const float* src_sh = shs + (size_t)src * M * 3;
    for (int k = 0; k < n_copy; ++k) {
        tmp_h[k] = __float2half(src_sh[k]);
    }
    for (int k = n_copy; k < 48; ++k) {
        tmp_h[k] = __float2half(0.0f);
    }

    int warp_group = dst >> 5;
    int lane = dst & 31;
    uint4* dst_base = out_sh_h16_vec + (size_t)warp_group * (6 * 32) + lane;
    const uint4* src_vec = reinterpret_cast<const uint4*>(tmp_h);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        dst_base[k * 32] = src_vec[k];
    }
}

__global__ void buildClusterAABBKernel(
    int P,
    const float4* __restrict__ xyz_op,
    const float4* __restrict__ cov3D_t,
    float4* __restrict__ cluster_aabb)
{
    int cid = blockIdx.x;
    int tid = threadIdx.x;
    int idx = cid * CLUSTER_SIZE + tid;

    float minx = 1e30f, miny = 1e30f, minz = 1e30f;
    float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;
    float maxr = 0.0f;

    if (idx < P) {
        float4 p = xyz_op[idx];
        float r = cov3D_t[2 * idx + 1].w;
        minx = maxx = p.x;
        miny = maxy = p.y;
        minz = maxz = p.z;
        maxr = r;
    }

    __shared__ float sm[7][64];
    sm[0][tid] = minx; sm[1][tid] = miny; sm[2][tid] = minz;
    sm[3][tid] = maxx; sm[4][tid] = maxy; sm[5][tid] = maxz;
    sm[6][tid] = maxr;
    __syncthreads();

    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) {
            sm[0][tid] = fminf(sm[0][tid], sm[0][tid + s]);
            sm[1][tid] = fminf(sm[1][tid], sm[1][tid + s]);
            sm[2][tid] = fminf(sm[2][tid], sm[2][tid + s]);
            sm[3][tid] = fmaxf(sm[3][tid], sm[3][tid + s]);
            sm[4][tid] = fmaxf(sm[4][tid], sm[4][tid + s]);
            sm[5][tid] = fmaxf(sm[5][tid], sm[5][tid + s]);
            sm[6][tid] = fmaxf(sm[6][tid], sm[6][tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        cluster_aabb[2 * cid + 0] = make_float4(sm[0][0], sm[1][0], sm[2][0], 0.0f);
        cluster_aabb[2 * cid + 1] = make_float4(sm[3][0], sm[4][0], sm[5][0], sm[6][0]);
    }
}

__forceinline__ __device__ float ndc2Pix(float v, int S) {
    return ((v + 1.0f) * S - 1.0f) * 0.5f;
}

__forceinline__ __device__ float3 transformPoint4x3(const float3 p, const float* __restrict__ m) {
    return {
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]
    };
}

__forceinline__ __device__ float4 transformPoint4x4(const float3 p, const float* __restrict__ m) {
    return {
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
        m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15]
    };
}

__forceinline__ __device__ bool aabbOutsidePlane(
    float nx, float ny, float nz, float d,
    float bminx, float bminy, float bminz,
    float bmaxx, float bmaxy, float bmaxz)
{
    float px = (nx >= 0.0f) ? bmaxx : bminx;
    float py = (ny >= 0.0f) ? bmaxy : bminy;
    float pz = (nz >= 0.0f) ? bmaxz : bminz;
    return (nx * px + ny * py + nz * pz + d) < 0.0f;
}

__forceinline__ __device__ bool clusterInFrustum(
    float4 cmin, float4 cmax, float sqrt_mult,
    const float* __restrict__ vm, const float* __restrict__ pm)
{
    float pad = cmax.w * sqrt_mult + 1e-3f;
    float bminx = cmin.x - pad, bminy = cmin.y - pad, bminz = cmin.z - pad;
    float bmaxx = cmax.x + pad, bmaxy = cmax.y + pad, bmaxz = cmax.z + pad;

    if (aabbOutsidePlane(vm[2], vm[6], vm[10], vm[14] - 0.2f, bminx, bminy, bminz, bmaxx, bmaxy, bmaxz))
        return false;

    constexpr float k = 1.05f;
    if (aabbOutsidePlane(pm[0] + k * pm[3], pm[4] + k * pm[7], pm[8] + k * pm[11], pm[12] + k * pm[15],
                         bminx, bminy, bminz, bmaxx, bmaxy, bmaxz))
        return false;
    if (aabbOutsidePlane(-pm[0] + k * pm[3], -pm[4] + k * pm[7], -pm[8] + k * pm[11], -pm[12] + k * pm[15],
                         bminx, bminy, bminz, bmaxx, bmaxy, bmaxz))
        return false;
    if (aabbOutsidePlane(pm[1] + k * pm[3], pm[5] + k * pm[7], pm[9] + k * pm[11], pm[13] + k * pm[15],
                         bminx, bminy, bminz, bmaxx, bmaxy, bmaxz))
        return false;
    if (aabbOutsidePlane(-pm[1] + k * pm[3], -pm[5] + k * pm[7], -pm[9] + k * pm[11], -pm[13] + k * pm[15],
                         bminx, bminy, bminz, bmaxx, bmaxy, bmaxz))
        return false;

    return true;
}

__forceinline__ __device__ bool ellipseIntersectsTile(
    float px, float py,
    float con_a, float con_b, float con_c,
    float inv_con_a, float inv_con_c, float t,
    float x0, float y0, float x1, float y1)
{
    if (px >= x0 && px <= x1 && py >= y0 && py <= y1) return true;
    float x_near = fminf(fmaxf(px, x0), x1);
    float y_near = fminf(fmaxf(py, y0), y1);

    float dy1 = y_near - py;
    float x_opt = fminf(fmaxf(px - (con_b * inv_con_a) * dy1, x0), x1);
    float dx1 = x_opt - px;
    float q1 = fmaf(fmaf(con_a, dx1, 2.0f * con_b * dy1), dx1, con_c * dy1 * dy1);
    if (q1 <= t) return true;

    float dx2 = x_near - px;
    float y_opt = fminf(fmaxf(py - (con_b * inv_con_c) * dx2, y0), y1);
    float dy2 = y_opt - py;
    float q2 = fmaf(fmaf(con_a, dx2, 2.0f * con_b * dy2), dx2, con_c * dy2 * dy2);
    return q2 <= t;
}

__forceinline__ __device__ float3 computeColorFromSH_AoSoA32(
    int idx, int deg,
    const float3 pos, const float3 campos,
    const float4* __restrict__ dc_arr,
    const uint4* __restrict__ sh_h16_vec)
{
    float dx = pos.x - campos.x;
    float dy = pos.y - campos.y;
    float dz = pos.z - campos.z;
    float inv_len = rsqrtf(dx * dx + dy * dy + dz * dz);
    float x = dx * inv_len;
    float y = dy * inv_len;
    float z = dz * inv_len;

    float4 dcp = dc_arr[idx];
    float r = SH_C0 * dcp.x;
    float g = SH_C0 * dcp.y;
    float b = SH_C0 * dcp.z;

    if (deg > 0) {
        int warp_group = idx >> 5;
        int lane = idx & 31;
        const uint4* base = sh_h16_vec + (size_t)warp_group * (6 * 32) + lane;
        uint4 v0 = base[0 * 32];
        uint4 v1 = base[1 * 32];
        const __half* h = reinterpret_cast<const __half*>(&v0);
        const __half* h1 = reinterpret_cast<const __half*>(&v1);

        float c1y = -SH_C1 * y;
        float c1z = SH_C1 * z;
        float c1x = -SH_C1 * x;

        r += c1y * __half2float(h[0]) + c1z * __half2float(h[3]) + c1x * __half2float(h[6]);
        g += c1y * __half2float(h[1]) + c1z * __half2float(h[4]) + c1x * __half2float(h[7]);
        b += c1y * __half2float(h[2]) + c1z * __half2float(h[5]) + c1x * __half2float(h1[0]);

        if (deg > 1) {
            uint4 v2 = base[2 * 32];
            const __half* h2 = reinterpret_cast<const __half*>(&v2);

            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            float b3 = SH_C2_0 * xy;
            float b4 = SH_C2_1 * yz;
            float b5 = SH_C2_2 * (2.0f * zz - xx - yy);
            float b6 = SH_C2_3 * xz;
            float b7 = SH_C2_4 * (xx - yy);

            r += b3 * __half2float(h1[1]) + b4 * __half2float(h1[4]) + b5 * __half2float(h1[7]) + b6 * __half2float(h2[2]) + b7 * __half2float(h2[5]);
            g += b3 * __half2float(h1[2]) + b4 * __half2float(h1[5]) + b5 * __half2float(h2[0]) + b6 * __half2float(h2[3]) + b7 * __half2float(h2[6]);
            b += b3 * __half2float(h1[3]) + b4 * __half2float(h1[6]) + b5 * __half2float(h2[1]) + b6 * __half2float(h2[4]) + b7 * __half2float(h2[7]);

            if (deg > 2) {
                uint4 v3 = base[3 * 32];
                uint4 v4 = base[4 * 32];
                uint4 v5 = base[5 * 32];
                const __half* h3 = reinterpret_cast<const __half*>(&v3);
                const __half* h4 = reinterpret_cast<const __half*>(&v4);
                const __half* h5 = reinterpret_cast<const __half*>(&v5);

                float f4z = 4.0f * zz - xx - yy;
                float b8  = SH_C3_0 * y * (3.0f * xx - yy);
                float b9  = SH_C3_1 * xy * z;
                float b10 = SH_C3_2 * y * f4z;
                float b11 = SH_C3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
                float b12 = SH_C3_4 * x * f4z;
                float b13 = SH_C3_5 * z * (xx - yy);
                float b14 = SH_C3_6 * x * (xx - 3.0f * yy);

                r += b8 * __half2float(h3[0]) + b9 * __half2float(h3[3]) + b10 * __half2float(h3[6])
                   + b11 * __half2float(h4[1]) + b12 * __half2float(h4[4]) + b13 * __half2float(h4[7]) + b14 * __half2float(h5[2]);
                g += b8 * __half2float(h3[1]) + b9 * __half2float(h3[4]) + b10 * __half2float(h3[7])
                   + b11 * __half2float(h4[2]) + b12 * __half2float(h4[5]) + b13 * __half2float(h5[0]) + b14 * __half2float(h5[3]);
                b += b8 * __half2float(h3[2]) + b9 * __half2float(h3[5]) + b10 * __half2float(h4[0])
                   + b11 * __half2float(h4[3]) + b12 * __half2float(h4[6]) + b13 * __half2float(h5[1]) + b14 * __half2float(h5[4]);
            }
        }
    }

    return { fmaxf(r + 0.5f, 0.0f), fmaxf(g + 0.5f, 0.0f), fmaxf(b + 0.5f, 0.0f) };
}

__forceinline__ __device__ uint32_t warpAggAtomicAdd(uint32_t* counter, bool pred, uint32_t lane) {
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
    if (!pred) return 0u;
    int leader = __ffs(mask) - 1;
    uint32_t rank = __popc(mask & ((1u << lane) - 1u));
    uint32_t base = 0u;
    if (lane == (uint32_t)leader) {
        base = atomicAdd(counter, (uint32_t)__popc(mask));
    }
    return __shfl_sync(mask, base, leader) + rank;
}

__global__ void __launch_bounds__(CLUSTER_SIZE)
preprocessV7Kernel(
    int P, int D,
    const float4* __restrict__ xyz_op_arr,
    const float4* __restrict__ cov3D_t_arr,
    const float4* __restrict__ dc_arr,
    const uint4* __restrict__ sh_h16_vec,
    const float4* __restrict__ cluster_aabb,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ cam_pos_ptr,
    const float mult, const float sqrt_mult,
    const int W, const int H,
    const float tan_fovx, const float tan_fovy,
    const float focal_x, const float focal_y,
    const dim3 grid,
    uint32_t* __restrict__ tile_counts,
    uint32_t* __restrict__ counters,
    RenderGaussian* __restrict__ render_gaussians,
    uint32_t* __restrict__ vis_orig_idx,
    uint4* __restrict__ small_meta,
    uint4* __restrict__ large_meta,
    float4* __restrict__ large_con_t)
{
    __shared__ int s_cluster_vis;
    int cid = blockIdx.x;
    if (threadIdx.x == 0) {
        s_cluster_vis = clusterInFrustum(
            cluster_aabb[2 * cid + 0], cluster_aabb[2 * cid + 1], sqrt_mult,
            viewmatrix, projmatrix) ? 1 : 0;
    }
    __syncthreads();
    if (!s_cluster_vis) return;

    int idx = cid * CLUSTER_SIZE + threadIdx.x;
    bool visible = false;
    bool is_large = false;
    bool is_one_tile = false;
    uint32_t one_tile = 0u;
    float2 point_image;
    float con_a = 0.0f, con_b = 0.0f, con_c = 0.0f, t = 0.0f, t_base = 0.0f;
    float op = 0.0f, depth = 0.0f;
    float3 p_orig = {0.0f, 0.0f, 0.0f};
    int2 rect_min = {0, 0}, rect_max = {0, 0};
    int x_span = 0;
    uint32_t tile_mask = 0u;

    if (idx < P) {
        float4 xyz_op = xyz_op_arr[idx];
        p_orig = { xyz_op.x, xyz_op.y, xyz_op.z };
        op = xyz_op.w;
        float3 p_view = transformPoint4x3(p_orig, viewmatrix);
        if (p_view.z > 0.2f) {
            float4 c_b = cov3D_t_arr[2 * idx + 1];
            t_base = c_b.z;
            t = mult * t_base;
            if (t > 0.0f) {
                float4 p_hom = transformPoint4x4(p_orig, projmatrix);
                float p_w = 1.0f / (p_hom.w + 0.0000001f);
                point_image = { ndc2Pix(p_hom.x * p_w, W), ndc2Pix(p_hom.y * p_w, H) };

                bool pre_culled = false;
                float r3d = c_b.w * sqrt_mult;
                if (p_view.z > r3d * 1.15f) {
                    float max_r_px = (fmaxf(focal_x, focal_y) * r3d) / (p_view.z - r3d) + 4.0f;
                    if (point_image.x + max_r_px < 0.0f || point_image.x - max_r_px >= (float)W ||
                        point_image.y + max_r_px < 0.0f || point_image.y - max_r_px >= (float)H) {
                        pre_culled = true;
                    }
                }

                if (!pre_culled) {
                    float4 c_a = cov3D_t_arr[2 * idx + 0];
                    float c0 = c_a.x, c1 = c_a.y, c2 = c_a.z, c3v = c_a.w;
                    float c4 = c_b.x, c5 = c_b.y;

                    float tz = p_view.z;
                    float inv_tz = 1.0f / tz;
                    const float limx = 1.3f * tan_fovx;
                    const float limy = 1.3f * tan_fovy;
                    float tx = fminf(limx, fmaxf(-limx, p_view.x * inv_tz)) * tz;
                    float ty = fminf(limy, fmaxf(-limy, p_view.y * inv_tz)) * tz;

                    float j00 = focal_x * inv_tz;
                    float j02 = -(j00 * tx) * inv_tz;
                    float j11 = focal_y * inv_tz;
                    float j12 = -(j11 * ty) * inv_tz;

                    float t00 = viewmatrix[0] * j00 + viewmatrix[2] * j02;
                    float t10 = viewmatrix[4] * j00 + viewmatrix[6] * j02;
                    float t20 = viewmatrix[8] * j00 + viewmatrix[10] * j02;

                    float t01 = viewmatrix[1] * j11 + viewmatrix[2] * j12;
                    float t11 = viewmatrix[5] * j11 + viewmatrix[6] * j12;
                    float t21 = viewmatrix[9] * j11 + viewmatrix[10] * j12;

                    float u0x = c0 * t00 + c1 * t10 + c2 * t20;
                    float u0y = c1 * t00 + c3v * t10 + c4 * t20;
                    float u0z = c2 * t00 + c4 * t10 + c5 * t20;

                    float u1x = c0 * t01 + c1 * t11 + c2 * t21;
                    float u1y = c1 * t01 + c3v * t11 + c4 * t21;
                    float u1z = c2 * t01 + c4 * t11 + c5 * t21;

                    float cov_xx = t00 * u0x + t10 * u0y + t20 * u0z + 0.3f;
                    float cov_xy = t00 * u1x + t10 * u1y + t20 * u1z;
                    float cov_yy = t01 * u1x + t11 * u1y + t21 * u1z + 0.3f;

                    float det = cov_xx * cov_yy - cov_xy * cov_xy;
                    if (det > 0.0f) {
                        float rx = sqrtf(t * cov_xx);
                        float ry = sqrtf(t * cov_yy);

                        rect_min = {
                            max(0, min((int)grid.x, (int)((point_image.x - rx) / TILE_X))),
                            max(0, min((int)grid.y, (int)((point_image.y - ry) / TILE_Y)))
                        };
                        rect_max = {
                            max(0, min((int)grid.x, (int)((point_image.x + rx) / TILE_X + 1))),
                            max(0, min((int)grid.y, (int)((point_image.y + ry) / TILE_Y + 1)))
                        };

                        x_span = rect_max.x - rect_min.x;
                        int y_span = rect_max.y - rect_min.y;
                        int area = x_span * y_span;
                        if (area > 0) {
                            float det_inv = 1.0f / det;
                            con_a = cov_yy * det_inv;
                            con_b = -cov_xy * det_inv;
                            con_c = cov_xx * det_inv;
                            depth = tz;

                            if (area == 1) {
                                tile_mask = 1u;
                                one_tile = (uint32_t)(rect_min.y * (int)grid.x + rect_min.x);
                                is_one_tile = true;
                                visible = true;
                            } else if (area <= SMALL_AREA_THRESH) {
                                if (x_span == 1 || y_span == 1) {
                                    tile_mask = (area == 32) ? 0xFFFFFFFFu : ((1u << area) - 1u);
                                    for (int ty_i = rect_min.y; ty_i < rect_max.y; ++ty_i) {
                                        for (int tx_i = rect_min.x; tx_i < rect_max.x; ++tx_i) {
                                            atomicAdd(&tile_counts[ty_i * grid.x + tx_i], 1u);
                                        }
                                    }
                                    visible = true;
                                } else {
                                    float inv_ca = 1.0f / con_a;
                                    float inv_cc = 1.0f / con_c;
                                    uint32_t bit = 1u;
                                    for (int ty_i = rect_min.y; ty_i < rect_max.y; ++ty_i) {
                                        float y0 = (float)(ty_i * TILE_Y);
                                        float y1 = y0 + (float)TILE_Y;
                                        for (int tx_i = rect_min.x; tx_i < rect_max.x; ++tx_i) {
                                            float x0 = (float)(tx_i * TILE_X);
                                            float x1 = x0 + (float)TILE_X;
                                            if (ellipseIntersectsTile(
                                                    point_image.x, point_image.y,
                                                    con_a, con_b, con_c, inv_ca, inv_cc, t,
                                                    x0, y0, x1, y1))
                                            {
                                                tile_mask |= bit;
                                                atomicAdd(&tile_counts[ty_i * grid.x + tx_i], 1u);
                                            }
                                            bit <<= 1u;
                                        }
                                    }
                                    visible = (tile_mask != 0u);
                                }
                            } else {
                                visible = true;
                                is_large = true;
                            }
                        }
                    }
                }
            }
        }
    }

    uint32_t lane = threadIdx.x & 31u;

    uint32_t one_mask = __ballot_sync(0xFFFFFFFFu, is_one_tile);
    if (is_one_tile) {
        uint32_t peers = __match_any_sync(one_mask, one_tile);
        int leader = __ffs(peers) - 1;
        if ((int)lane == leader) {
            atomicAdd(&tile_counts[one_tile], (uint32_t)__popc(peers));
        }
    }

    uint32_t v = warpAggAtomicAdd(counters + 0, visible, lane);
    uint32_t s_pos = warpAggAtomicAdd(counters + 1, visible && !is_large, lane);
    uint32_t l_pos = warpAggAtomicAdd(counters + 2, visible && is_large, lane);

    if (!visible) return;

    float3 cam_pos = { cam_pos_ptr[0], cam_pos_ptr[1], cam_pos_ptr[2] };
    float3 color = computeColorFromSH_AoSoA32(idx, D, p_orig, cam_pos, dc_arr, sh_h16_vec);

    float min_p2 = -0.5f * LOG2E_F * t_base - 0.01f;
    __half2 rg = __halves2half2(__float2half(color.x), __float2half(color.y));
    __half2 bm = __halves2half2(__float2half(color.z), __float2half(min_p2));
    uint32_t rg_u = *reinterpret_cast<uint32_t*>(&rg);
    uint32_t bm_u = *reinterpret_cast<uint32_t*>(&bm);

    RenderGaussian g;
    g.f0 = make_float4(point_image.x, point_image.y, -0.5f * LOG2E_F * con_a, -LOG2E_F * con_b);
    g.f1 = make_float4(-0.5f * LOG2E_F * con_c, op, __uint_as_float(rg_u), __uint_as_float(bm_u));
    render_gaussians[v] = g;
    vis_orig_idx[v] = (uint32_t)idx;

    uint32_t z_u = __float_as_uint(depth) - 0x3E000000u;
    uint32_t d20 = min(z_u >> 8u, 0xFFFFFu);

    if (!is_large) {
        uint32_t packed_rect = ((uint32_t)rect_min.x) | (((uint32_t)rect_min.y) << 12) | (((uint32_t)x_span) << 24);
        small_meta[s_pos] = make_uint4(v, d20, packed_rect, tile_mask);
    } else {
        large_meta[l_pos] = make_uint4(
            v,
            d20,
            ((uint32_t)rect_min.x) | (((uint32_t)rect_min.y) << 16),
            ((uint32_t)rect_max.x) | (((uint32_t)rect_max.y) << 16));
        large_con_t[l_pos] = make_float4(con_a, con_b, con_c, t);
    }
}

__global__ void countLargeTilesKernel(
    const uint32_t* __restrict__ counters,
    const uint4* __restrict__ large_meta,
    const float4* __restrict__ large_con_t,
    const RenderGaussian* __restrict__ render_gaussians,
    uint32_t* __restrict__ tile_counts,
    const dim3 grid)
{
    uint32_t num_large = counters[2];
    for (uint32_t li = blockIdx.x; li < num_large; li += gridDim.x) {
        uint4 info = large_meta[li];
        uint32_t v = info.x;
        int rmin_x = (int)(info.z & 0xFFFFu);
        int rmin_y = (int)(info.z >> 16);
        int rmax_x = (int)(info.w & 0xFFFFu);
        int rmax_y = (int)(info.w >> 16);
        int x_span = rmax_x - rmin_x;
        int y_span = rmax_y - rmin_y;
        int area = x_span * y_span;
        float inv_x_span = 1.0f / (float)x_span;

        float4 f0 = render_gaussians[v].f0;
        float4 ct = large_con_t[li];
        float inv_ca = 1.0f / ct.x;
        float inv_cc = 1.0f / ct.z;

        for (int k = threadIdx.x; k < area; k += blockDim.x) {
            int dy_t = (int)((float)k * inv_x_span);
            if ((dy_t + 1) * x_span <= k) ++dy_t;
            int dx_t = k - dy_t * x_span;
            int tx = rmin_x + dx_t;
            int ty = rmin_y + dy_t;
            float x0 = (float)(tx * TILE_X);
            float y0 = (float)(ty * TILE_Y);
            if (ellipseIntersectsTile(
                    f0.x, f0.y,
                    ct.x, ct.y, ct.z, inv_ca, inv_cc, ct.w,
                    x0, y0, x0 + (float)TILE_X, y0 + (float)TILE_Y))
            {
                atomicAdd(&tile_counts[ty * grid.x + tx], 1u);
            }
        }
    }
}

__global__ void scatterSmallTilesKernel(
    const uint32_t* __restrict__ counters,
    const uint4* __restrict__ small_meta,
    const uint32_t* __restrict__ tile_offsets,
    uint32_t* __restrict__ tile_cursor,
    uint2* __restrict__ tile_kv,
    const dim3 grid,
    const uint32_t bin_cap)
{
    uint32_t num_small = counters[1];
    uint32_t num_small_warp = (num_small + 31u) & ~31u;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t lane = threadIdx.x & 31u;

    for (uint32_t si = tid; si < num_small_warp; si += stride) {
        bool valid = (si < num_small);
        uint32_t v = 0u, d20 = 0u, mask = 0u;
        int rmin_x = 0, rmin_y = 0, x_span = 1;
        if (valid) {
            uint4 sm = small_meta[si];
            v = sm.x;
            d20 = sm.y;
            rmin_x = (int)(sm.z & 0xFFFu);
            rmin_y = (int)((sm.z >> 12) & 0xFFFu);
            x_span = (int)(sm.z >> 24);
            mask = sm.w;
        }

        bool is_single = valid && (mask == 1u);
        uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_single);
        if (is_single) {
            uint32_t tile = (uint32_t)(rmin_y * (int)grid.x + rmin_x);
            uint32_t peers = __match_any_sync(smask, tile);
            int leader = __ffs(peers) - 1;
            uint32_t rank = __popc(peers & ((1u << lane) - 1u));
            uint32_t base = 0u;
            if ((int)lane == leader) {
                base = atomicAdd(&tile_cursor[tile], (uint32_t)__popc(peers));
            }
            uint32_t pos = tile_offsets[tile] + __shfl_sync(peers, base, leader) + rank;
            if (pos < bin_cap) {
                tile_kv[pos] = make_uint2(d20, v);
            }
        } else if (valid) {
            uint2 kv = make_uint2(d20, v);
            uint32_t row_bits = (x_span == 32) ? 0xFFFFFFFFu : ((1u << x_span) - 1u);
            uint32_t base_tile = (uint32_t)(rmin_y * (int)grid.x + rmin_x);
            while (mask != 0u) {
                uint32_t row = mask & row_bits;
                while (row != 0u) {
                    int dx_t = __ffs(row) - 1;
                    row &= (row - 1u);
                    uint32_t tile = base_tile + (uint32_t)dx_t;
                    uint32_t pos = tile_offsets[tile] + atomicAdd(&tile_cursor[tile], 1u);
                    if (pos < bin_cap) {
                        tile_kv[pos] = kv;
                    }
                }
                mask = (x_span == 32) ? 0u : (mask >> x_span);
                base_tile += grid.x;
            }
        }
    }
}

__global__ void scatterLargeTilesKernel(
    const uint32_t* __restrict__ counters,
    const uint4* __restrict__ large_meta,
    const float4* __restrict__ large_con_t,
    const RenderGaussian* __restrict__ render_gaussians,
    const uint32_t* __restrict__ tile_offsets,
    uint32_t* __restrict__ tile_cursor,
    uint2* __restrict__ tile_kv,
    const dim3 grid,
    const uint32_t bin_cap)
{
    uint32_t num_large = counters[2];
    for (uint32_t li = blockIdx.x; li < num_large; li += gridDim.x) {
        uint4 info = large_meta[li];
        uint32_t v = info.x;
        uint32_t d20 = info.y;
        int rmin_x = (int)(info.z & 0xFFFFu);
        int rmin_y = (int)(info.z >> 16);
        int rmax_x = (int)(info.w & 0xFFFFu);
        int rmax_y = (int)(info.w >> 16);
        int x_span = rmax_x - rmin_x;
        int y_span = rmax_y - rmin_y;
        int area = x_span * y_span;
        float inv_x_span = 1.0f / (float)x_span;

        float4 f0 = render_gaussians[v].f0;
        float4 ct = large_con_t[li];
        float inv_ca = 1.0f / ct.x;
        float inv_cc = 1.0f / ct.z;
        uint2 kv = make_uint2(d20, v);

        for (int k = threadIdx.x; k < area; k += blockDim.x) {
            int dy_t = (int)((float)k * inv_x_span);
            if ((dy_t + 1) * x_span <= k) ++dy_t;
            int dx_t = k - dy_t * x_span;
            int tx = rmin_x + dx_t;
            int ty = rmin_y + dy_t;
            float x0 = (float)(tx * TILE_X);
            float y0 = (float)(ty * TILE_Y);
            if (ellipseIntersectsTile(
                    f0.x, f0.y,
                    ct.x, ct.y, ct.z, inv_ca, inv_cc, ct.w,
                    x0, y0, x0 + (float)TILE_X, y0 + (float)TILE_Y))
            {
                uint32_t tile = (uint32_t)(ty * (int)grid.x + tx);
                uint32_t pos = tile_offsets[tile] + atomicAdd(&tile_cursor[tile], 1u);
                if (pos < bin_cap) {
                    tile_kv[pos] = kv;
                }
            }
        }
    }
}

template<int ITEMS>
__forceinline__ __device__ void finishTileSort(
    uint32_t tid, uint32_t count,
    const uint32_t (&k)[ITEMS], const uint32_t (&v)[ITEMS],
    uint32_t* s_k, uint32_t* s_v,
    const uint32_t* __restrict__ vis_orig_idx,
    uint32_t* __restrict__ out)
{
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        uint32_t pos = tid * ITEMS + i;
        if (pos < count) s_k[pos] = k[i];
    }
    __syncthreads();

    bool local_tie = false;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        uint32_t pos = tid * ITEMS + i;
        if (pos + 1u < count && s_k[pos] == s_k[pos + 1u]) {
            local_tie = true;
        }
    }

    if (!__syncthreads_or(local_tie)) {
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            uint32_t pos = tid * ITEMS + i;
            if (pos < count) out[pos] = v[i];
        }
        return;
    }

    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        uint32_t pos = tid * ITEMS + i;
        if (pos < count) s_v[pos] = v[i];
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        uint32_t pos = tid * ITEMS + i;
        if (pos + 1u < count && s_k[pos] == s_k[pos + 1u] && (pos == 0u || s_k[pos - 1u] != s_k[pos])) {
            uint32_t run_end = pos + 2u;
            uint32_t key_val = s_k[pos];
            while (run_end < count && s_k[run_end] == key_val) ++run_end;
            for (uint32_t a = pos + 1u; a < run_end; ++a) {
                uint32_t cur_v = s_v[a];
                uint32_t cur_orig = vis_orig_idx[cur_v];
                uint32_t b = a;
                while (b > pos && vis_orig_idx[s_v[b - 1u]] > cur_orig) {
                    s_v[b] = s_v[b - 1u];
                    --b;
                }
                s_v[b] = cur_v;
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        uint32_t pos = tid * ITEMS + i;
        if (pos < count) out[pos] = s_v[pos];
    }
}

// Ultra-high-occupancy 64-thread (2-warp) tile sort for count <= 256 (RADIX_BITS=4 => ~2.3KB SMEM, 24 blocks/SM!)
__global__ void __launch_bounds__(SORT_THREADS)
tileSortFastV7Kernel(
    const uint32_t* __restrict__ tile_offsets,
    const uint2* __restrict__ tile_kv,
    const uint32_t* __restrict__ vis_orig_idx,
    uint32_t* __restrict__ sorted_vals,
    uint32_t* __restrict__ counters,
    uint32_t* __restrict__ heavy_tiles,
    uint32_t bin_cap)
{
    uint32_t tile = blockIdx.x;
    uint32_t tid = threadIdx.x;

    uint32_t start = min(tile_offsets[tile], bin_cap);
    uint32_t end = min(tile_offsets[tile + 1], bin_cap);
    uint32_t count = end - start;
    if (count == 0u) return;

    const uint2* arr = tile_kv + start;
    uint32_t* out = sorted_vals + start;

    if (count == 1u) {
        if (tid == 0u) out[0] = arr[0].y;
        return;
    }

    if (count <= 32u) {
        if (tid < 32u) {
            uint32_t k = (tid < count) ? arr[tid].x : 0xFFFFFFFFu;
            uint32_t v = (tid < count) ? arr[tid].y : 0u;
            uint32_t o = (tid < count) ? vis_orig_idx[v] : 0xFFFFFFFFu;
            #pragma unroll
            for (uint32_t size = 2u; size <= 32u; size <<= 1u) {
                bool dir = ((tid & size) == 0u);
                #pragma unroll
                for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
                    uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, k, stride);
                    uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
                    uint32_t oo = __shfl_xor_sync(0xFFFFFFFFu, o, stride);
                    bool is_lo = ((tid & stride) == 0u);
                    bool gt = (k > ok) || (k == ok && o > oo);
                    bool swap_it = (is_lo == dir) ? gt : !gt;
                    if (swap_it && (k != ok || o != oo)) {
                        k = ok; v = ov; o = oo;
                    }
                }
            }
            if (tid < count) out[tid] = v;
        }
        return;
    }

    if (count > 256u) {
        if (tid == 0u) {
            uint32_t hpos = atomicAdd(&counters[3], 1u);
            heavy_tiles[hpos] = tile;
        }
        return;
    }

    typedef cub::BlockRadixSort<uint32_t, SORT_THREADS, 1, uint32_t, 4> Sort1;
    typedef cub::BlockRadixSort<uint32_t, SORT_THREADS, 2, uint32_t, 4> Sort2;
    typedef cub::BlockRadixSort<uint32_t, SORT_THREADS, 4, uint32_t, 4> Sort4;

    __shared__ union {
        typename Sort1::TempStorage s1;
        typename Sort2::TempStorage s2;
        typename Sort4::TempStorage s4;
        struct {
            uint32_t k[256];
            uint32_t v[256];
        } tie;
    } smem;

    if (count <= 64u) {
        uint32_t k[1], v[1];
        if (tid < count) {
            uint2 kv = arr[tid];
            k[0] = kv.x; v[0] = kv.y;
        } else {
            k[0] = 0xFFFFFFFFu; v[0] = 0u;
        }
        Sort1(smem.s1).Sort(k, v, 0, 20);
        __syncthreads();
        finishTileSort<1>(tid, count, k, v, smem.tie.k, smem.tie.v, vis_orig_idx, out);
    } else if (count <= 128u) {
        uint32_t k[2], v[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t pos = tid * 2u + i;
            if (pos < count) {
                uint2 kv = arr[pos];
                k[i] = kv.x; v[i] = kv.y;
            } else {
                k[i] = 0xFFFFFFFFu; v[i] = 0u;
            }
        }
        Sort2(smem.s2).Sort(k, v, 0, 20);
        __syncthreads();
        finishTileSort<2>(tid, count, k, v, smem.tie.k, smem.tie.v, vis_orig_idx, out);
    } else {
        uint32_t k[4], v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t pos = tid * 4u + i;
            if (pos < count) {
                uint2 kv = arr[pos];
                k[i] = kv.x; v[i] = kv.y;
            } else {
                k[i] = 0xFFFFFFFFu; v[i] = 0u;
            }
        }
        Sort4(smem.s4).Sort(k, v, 0, 20);
        __syncthreads();
        finishTileSort<4>(tid, count, k, v, smem.tie.k, smem.tie.v, vis_orig_idx, out);
    }
}

__global__ void __launch_bounds__(HEAVY_SORT_THREADS)
tileSortHeavyV7Kernel(
    const uint32_t* __restrict__ counters,
    const uint32_t* __restrict__ heavy_tiles,
    const uint32_t* __restrict__ tile_offsets,
    uint2* __restrict__ tile_kv,
    const uint32_t* __restrict__ vis_orig_idx,
    uint32_t* __restrict__ sorted_vals,
    uint32_t bin_cap)
{
    uint32_t num_heavy = counters[3];
    if (num_heavy == 0u) return;

    typedef cub::BlockRadixSort<uint32_t, HEAVY_SORT_THREADS, 2, uint32_t, 5> Sort2H;
    typedef cub::BlockRadixSort<uint32_t, HEAVY_SORT_THREADS, 4, uint32_t, 5> Sort4H;
    typedef cub::BlockRadixSort<uint32_t, HEAVY_SORT_THREADS, 8, uint32_t, 5> Sort8H;

    __shared__ union {
        typename Sort2H::TempStorage s2;
        typename Sort4H::TempStorage s4;
        typename Sort8H::TempStorage s8;
        struct {
            uint32_t k[2048];
            uint32_t v[2048];
        } tie;
    } smem;

    uint32_t tid = threadIdx.x;

    for (uint32_t hi = blockIdx.x; hi < num_heavy; hi += gridDim.x) {
        uint32_t tile = heavy_tiles[hi];
        uint32_t start = min(tile_offsets[tile], bin_cap);
        uint32_t end = min(tile_offsets[tile + 1], bin_cap);
        uint32_t count = end - start;
        uint2* arr = tile_kv + start;
        uint32_t* out = sorted_vals + start;

        if (count <= 512u) {
            uint32_t k[2], v[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint32_t pos = tid * 2u + i;
                if (pos < count) {
                    uint2 kv = arr[pos];
                    k[i] = kv.x; v[i] = kv.y;
                } else {
                    k[i] = 0xFFFFFFFFu; v[i] = 0u;
                }
            }
            Sort2H(smem.s2).Sort(k, v, 0, 20);
            __syncthreads();
            finishTileSort<2>(tid, count, k, v, smem.tie.k, smem.tie.v, vis_orig_idx, out);
            __syncthreads();
        } else if (count <= 1024u) {
            uint32_t k[4], v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t pos = tid * 4u + i;
                if (pos < count) {
                    uint2 kv = arr[pos];
                    k[i] = kv.x; v[i] = kv.y;
                } else {
                    k[i] = 0xFFFFFFFFu; v[i] = 0u;
                }
            }
            Sort4H(smem.s4).Sort(k, v, 0, 20);
            __syncthreads();
            finishTileSort<4>(tid, count, k, v, smem.tie.k, smem.tie.v, vis_orig_idx, out);
            __syncthreads();
        } else if (count <= 2048u) {
            uint32_t k[8], v[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t pos = tid * 8u + i;
                if (pos < count) {
                    uint2 kv = arr[pos];
                    k[i] = kv.x; v[i] = kv.y;
                } else {
                    k[i] = 0xFFFFFFFFu; v[i] = 0u;
                }
            }
            Sort8H(smem.s8).Sort(k, v, 0, 20);
            __syncthreads();
            finishTileSort<8>(tid, count, k, v, smem.tie.k, smem.tie.v, vis_orig_idx, out);
            __syncthreads();
        } else {
            uint32_t N = 1u;
            while (N < count) N <<= 1u;
            for (uint32_t p = 1u; p < N; p <<= 1u) {
                uint32_t mask_2p = ~(2u * p - 1u);
                for (uint32_t k = p; k >= 1u; k >>= 1u) {
                    uint32_t k_shift = __ffs(k) - 1u;
                    uint32_t k_mask = k - 1u;
                    uint32_t offset_j = (k == p) ? 0u : k;
                    uint32_t num_pairs = (N >> 1u);
                    for (uint32_t t = tid; t < num_pairs; t += HEAVY_SORT_THREADS) {
                        uint32_t a = ((t >> k_shift) << (k_shift + 1u)) + offset_j + (t & k_mask);
                        uint32_t b = a + k;
                        if (b < count && ((a & mask_2p) == (b & mask_2p))) {
                            uint2 va = arr[a];
                            uint2 vb = arr[b];
                            bool swap_it = (va.x > vb.x) || (va.x == vb.x && vis_orig_idx[va.y] > vis_orig_idx[vb.y]);
                            if (swap_it) {
                                arr[a] = vb;
                                arr[b] = va;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            for (uint32_t i = tid; i < count; i += HEAVY_SORT_THREADS) {
                out[i] = arr[i].y;
            }
            __syncthreads();
        }
    }
}

// 16x16 tile, 1x1 pixel/thread (256 threads = 8 warps of 8x4 subtiles), BATCH=128 (5KB SMEM, 6 blocks/SM = 100% occupancy!)
__global__ void __launch_bounds__(RENDER_THREADS)
renderFastV7CUDA(
    const uint32_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ sorted_vals,
    uint32_t bin_cap,
    int W, int H,
    const RenderGaussian* __restrict__ render_gaussians,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color)
{
    const uint32_t horizontal_blocks = (W + TILE_X - 1) / TILE_X;
    const uint32_t tid = threadIdx.x; // 0..255

    // 8 warps covering 16x16 tile as 2x4 grid of 8x4 subtiles
    const uint32_t warp_id = tid >> 5u;         // 0..7
    const uint32_t lane_id = tid & 31u;         // 0..31
    const uint32_t local_x = (warp_id & 1u) * 8u + (lane_id & 7u);
    const uint32_t local_y = (warp_id >> 1u) * 4u + (lane_id >> 3u);

    const uint32_t pix_x = blockIdx.x * TILE_X + local_x;
    const uint32_t pix_y = blockIdx.y * TILE_Y + local_y;
    const bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);
    bool done = !inside;

    const float px = (float)pix_x;
    const float py = (float)pix_y;

    const uint32_t tile_id = blockIdx.y * horizontal_blocks + blockIdx.x;
    const uint32_t start = min(tile_offsets[tile_id], bin_cap);
    const uint32_t end = min(tile_offsets[tile_id + 1], bin_cap);
    const int total = (int)(end - start);
    const int rounds = (total + RENDER_BATCH - 1) / RENDER_BATCH;
    int toDo = total;

    __shared__ float4 s_xy_ab[RENDER_BATCH]; // px, py, ca, cb
    __shared__ float4 s_copmr[RENDER_BATCH]; // cc, op, min_p2, r
    __shared__ float2 s_gb[RENDER_BATCH];    // g, b

    float T = 1.0f;
    float Cr = 0.0f, Cg = 0.0f, Cb = 0.0f;

    for (int i = 0; i < rounds; ++i, toDo -= RENDER_BATCH) {
        if (__syncthreads_count(done) == RENDER_THREADS)
            break;

        if (tid < RENDER_BATCH) {
            int progress = i * RENDER_BATCH + (int)tid;
            if (progress < total) {
                uint32_t vid = sorted_vals[start + progress];
                RenderGaussian g = render_gaussians[vid];
                uint32_t rg_u = __float_as_uint(g.f1.z);
                uint32_t bm_u = __float_as_uint(g.f1.w);
                __half2 rg = *reinterpret_cast<__half2*>(&rg_u);
                __half2 bm = *reinterpret_cast<__half2*>(&bm_u);

                s_xy_ab[tid] = g.f0;
                s_copmr[tid] = make_float4(g.f1.x, g.f1.y, __half2float(__high2half(bm)), __half2float(__low2half(rg)));
                s_gb[tid] = make_float2(__half2float(__high2half(rg)), __half2float(__low2half(bm)));
            }
        }
        __syncthreads();

        int batch = min(RENDER_BATCH, toDo);
        if (!done) {
            for (int j = 0; j < batch; ++j) {
                float4 f0 = s_xy_ab[j];
                float dx = f0.x - px;
                float dy = f0.y - py;
                float4 copmr = s_copmr[j];
                float p = fmaf(fmaf(f0.z, dx, f0.w * dy), dx, copmr.x * dy * dy);
                if (p > 0.0f || p < copmr.z) continue;

                float a = fminf(0.99f, copmr.y * fast_exp2f(p));
                if (a < (1.0f / 255.0f)) continue;

                float test_T = T * (1.0f - a);
                if (test_T < 0.0001f) {
                    done = true;
                    break;
                }

                float w = a * T;
                float2 gb = s_gb[j];
                Cr = fmaf(copmr.w, w, Cr);
                Cg = fmaf(gb.x, w, Cg);
                Cb = fmaf(gb.y, w, Cb);
                T = test_T;
                if (T < T_STOP) {
                    done = true;
                    break;
                }
            }
        }
    }

    if (inside) {
        const uint32_t HW = (uint32_t)W * (uint32_t)H;
        const uint32_t pix_id = (uint32_t)W * pix_y + pix_x;
        out_color[pix_id] = Cr + T * bg_color[0];
        out_color[HW + pix_id] = Cg + T * bg_color[1];
        out_color[2 * HW + pix_id] = Cb + T * bg_color[2];
    }
}

struct PersistentBuffers {
    size_t geom_cap = 0;
    RenderGaussian* render_gaussians = nullptr;
    uint32_t* vis_orig_idx = nullptr;
    uint4* small_meta = nullptr;
    uint4* large_meta = nullptr;
    float4* large_con_t = nullptr;

    size_t morton_cap = 0;
    size_t morton_sort_cap = 0;
    uint32_t* morton_keys_in = nullptr;
    uint32_t* morton_keys_out = nullptr;
    uint32_t* morton_vals_in = nullptr;
    uint32_t* morton_vals_out = nullptr;
    void* morton_sort_temp = nullptr;

    size_t tiles_cap = 0;
    size_t tile_scan_cap = 0;
    uint32_t* zero_region = nullptr;
    uint32_t* tile_offsets = nullptr;
    uint32_t* heavy_tiles = nullptr;
    void* tile_scan_temp = nullptr;

    size_t bin_cap = 0;
    uint2* tile_kv = nullptr;
    uint32_t* sorted_vals = nullptr;

    void ensure_morton(int P) {
        size_t need = (size_t)P;
        if (need <= morton_cap) return;
        size_t new_cap = std::max(need, morton_cap * 2);
        cudaFree(morton_keys_in);
        cudaFree(morton_keys_out);
        cudaFree(morton_vals_in);
        cudaFree(morton_vals_out);
        cudaMalloc(&morton_keys_in, new_cap * sizeof(uint32_t));
        cudaMalloc(&morton_keys_out, new_cap * sizeof(uint32_t));
        cudaMalloc(&morton_vals_in, new_cap * sizeof(uint32_t));
        cudaMalloc(&morton_vals_out, new_cap * sizeof(uint32_t));
        morton_cap = new_cap;

        size_t req = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, req,
            morton_keys_in, morton_keys_out,
            morton_vals_in, morton_vals_out, (int)new_cap);
        if (req > morton_sort_cap) {
            cudaFree(morton_sort_temp);
            cudaMalloc(&morton_sort_temp, req);
            morton_sort_cap = req;
        }
    }

    void free_morton_scratch() {
        cudaFree(morton_keys_in); morton_keys_in = nullptr;
        cudaFree(morton_keys_out); morton_keys_out = nullptr;
        cudaFree(morton_vals_in); morton_vals_in = nullptr;
        cudaFree(morton_vals_out); morton_vals_out = nullptr;
        cudaFree(morton_sort_temp); morton_sort_temp = nullptr;
        morton_cap = 0;
        morton_sort_cap = 0;
    }

    void ensure_geom(int P) {
        size_t need = (size_t)P;
        if (need <= geom_cap) return;
        size_t new_cap = std::max(need, geom_cap * 2);
        cudaFree(render_gaussians);
        cudaFree(vis_orig_idx);
        cudaFree(small_meta);
        cudaFree(large_meta);
        cudaFree(large_con_t);
        cudaMalloc(&render_gaussians, new_cap * sizeof(RenderGaussian));
        cudaMalloc(&vis_orig_idx, new_cap * sizeof(uint32_t));
        cudaMalloc(&small_meta, new_cap * sizeof(uint4));
        cudaMalloc(&large_meta, new_cap * sizeof(uint4));
        cudaMalloc(&large_con_t, new_cap * sizeof(float4));
        geom_cap = new_cap;
    }

    void ensure_tiles(size_t num_tiles) {
        if (num_tiles <= tiles_cap) return;
        size_t new_cap = std::max(num_tiles, std::max((size_t)16384, tiles_cap * 2));
        cudaFree(zero_region);
        cudaFree(tile_offsets);
        cudaFree(heavy_tiles);
        cudaMalloc(&zero_region, (2 * new_cap + 8) * sizeof(uint32_t));
        cudaMalloc(&tile_offsets, (new_cap + 1) * sizeof(uint32_t));
        cudaMalloc(&heavy_tiles, new_cap * sizeof(uint32_t));
        tiles_cap = new_cap;

        size_t req = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, req, zero_region, tile_offsets, (int)(new_cap + 1));
        if (req > tile_scan_cap) {
            cudaFree(tile_scan_temp);
            cudaMalloc(&tile_scan_temp, req);
            tile_scan_cap = req;
        }
    }

    void ensure_bin(size_t L) {
        if (L <= bin_cap) return;
        cudaFree(tile_kv);
        cudaFree(sorted_vals);
        cudaMalloc(&tile_kv, L * sizeof(uint2));
        cudaMalloc(&sorted_vals, L * sizeof(uint32_t));
        bin_cap = L;
    }
};

PersistentBuffers g_buf;

} // namespace

void fast_prepare_model(
    int P, int M,
    const float* xyz,
    const float* dc,
    const float* shs,
    const float* raw_opacity,
    const float* raw_scaling,
    const float* raw_rotation,
    const float* bbox_min,
    const float* bbox_max,
    float scale_modifier,
    float* out_xyz_op,
    float* out_cov3D_t,
    float* out_dc,
    uint16_t* out_sh_h16,
    float* out_cluster_aabb,
    cudaStream_t stream)
{
    g_buf.ensure_geom(std::max(P, 1));
    g_buf.ensure_tiles(16384);
    size_t target_bin = std::min((size_t)20 * 1024 * 1024, std::max((size_t)P * 14, (size_t)8 * 1024 * 1024));
    g_buf.ensure_bin(target_bin);

    if (P > 0) {
        g_buf.ensure_morton(P);
        computeMortonKernel<<<(P + 255) / 256, 256, 0, stream>>>(
            P, xyz, bbox_min, bbox_max,
            g_buf.morton_keys_in, g_buf.morton_vals_in);

        size_t sort_bytes = g_buf.morton_sort_cap;
        cub::DeviceRadixSort::SortPairs(
            g_buf.morton_sort_temp, sort_bytes,
            g_buf.morton_keys_in, g_buf.morton_keys_out,
            g_buf.morton_vals_in, g_buf.morton_vals_out,
            P, 0, 30, stream);

        packSortedModelKernel<<<(P + 255) / 256, 256, 0, stream>>>(
            P, M,
            g_buf.morton_vals_out,
            xyz, dc, shs, raw_opacity, raw_scaling, raw_rotation,
            scale_modifier,
            reinterpret_cast<float4*>(out_xyz_op),
            reinterpret_cast<float4*>(out_cov3D_t),
            reinterpret_cast<float4*>(out_dc),
            reinterpret_cast<uint4*>(out_sh_h16));

        int num_clusters = (P + CLUSTER_SIZE - 1) / CLUSTER_SIZE;
        buildClusterAABBKernel<<<num_clusters, CLUSTER_SIZE, 0, stream>>>(
            P,
            reinterpret_cast<const float4*>(out_xyz_op),
            reinterpret_cast<const float4*>(out_cov3D_t),
            reinterpret_cast<float4*>(out_cluster_aabb));

        cudaStreamSynchronize(stream);
        g_buf.free_morton_scratch();
    }
}

void fast_render_forward(
    int P, int sh_degree,
    const float* xyz_op,
    const float* cov3D_t,
    const float* dc,
    const uint16_t* sh_h16,
    const float* cluster_aabb,
    const float* bg_color,
    const float* viewmatrix,
    const float* projmatrix,
    const float* campos,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float mult,
    float* out_color,
    bool profile,
    cudaStream_t stream)
{
    dim3 tile_grid((W + TILE_X - 1) / TILE_X, (H + TILE_Y - 1) / TILE_Y, 1);
    size_t num_tiles = (size_t)tile_grid.x * tile_grid.y;

    g_buf.ensure_geom(std::max(P, 1));
    g_buf.ensure_tiles(num_tiles);

    uint32_t* tile_counts = g_buf.zero_region;
    uint32_t* tile_cursor = g_buf.zero_region + (num_tiles + 1);
    uint32_t* counters = tile_cursor + num_tiles;

    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    const float sqrt_mult = sqrtf(fmaxf(mult, 0.0f));
    const uint32_t bin_cap = (uint32_t)g_buf.bin_cap;

    cudaEvent_t ev[9];
    if (profile) {
        for (int i = 0; i < 9; ++i) cudaEventCreate(&ev[i]);
        cudaEventRecord(ev[0], stream);
    }

    cudaMemsetAsync(g_buf.zero_region, 0, (2 * num_tiles + 5) * sizeof(uint32_t), stream);

    if (P > 0) {
        int num_clusters = (P + CLUSTER_SIZE - 1) / CLUSTER_SIZE;
        preprocessV7Kernel<<<num_clusters, CLUSTER_SIZE, 0, stream>>>(
            P, sh_degree,
            reinterpret_cast<const float4*>(xyz_op),
            reinterpret_cast<const float4*>(cov3D_t),
            reinterpret_cast<const float4*>(dc),
            reinterpret_cast<const uint4*>(sh_h16),
            reinterpret_cast<const float4*>(cluster_aabb),
            viewmatrix, projmatrix, campos,
            mult, sqrt_mult, W, H, tan_fovx, tan_fovy, focal_x, focal_y,
            tile_grid,
            tile_counts,
            counters,
            g_buf.render_gaussians,
            g_buf.vis_orig_idx,
            g_buf.small_meta,
            g_buf.large_meta,
            g_buf.large_con_t);
        if (profile) cudaEventRecord(ev[1], stream);

        countLargeTilesKernel<<<512, 64, 0, stream>>>(
            counters,
            g_buf.large_meta,
            g_buf.large_con_t,
            g_buf.render_gaussians,
            tile_counts,
            tile_grid);
    } else if (profile) {
        cudaEventRecord(ev[1], stream);
    }
    if (profile) cudaEventRecord(ev[2], stream);

    size_t scan_bytes = g_buf.tile_scan_cap;
    cub::DeviceScan::ExclusiveSum(
        g_buf.tile_scan_temp, scan_bytes,
        tile_counts, g_buf.tile_offsets, (int)(num_tiles + 1), stream);
    if (profile) cudaEventRecord(ev[3], stream);

    if (P > 0) {
        int small_blocks = std::min((P + 255) / 256, 512);
        scatterSmallTilesKernel<<<small_blocks, 256, 0, stream>>>(
            counters,
            g_buf.small_meta,
            g_buf.tile_offsets,
            tile_cursor,
            g_buf.tile_kv,
            tile_grid,
            bin_cap);
        if (profile) cudaEventRecord(ev[4], stream);

        scatterLargeTilesKernel<<<512, 64, 0, stream>>>(
            counters,
            g_buf.large_meta,
            g_buf.large_con_t,
            g_buf.render_gaussians,
            g_buf.tile_offsets,
            tile_cursor,
            g_buf.tile_kv,
            tile_grid,
            bin_cap);
    } else if (profile) {
        cudaEventRecord(ev[4], stream);
    }
    if (profile) cudaEventRecord(ev[5], stream);

    tileSortFastV7Kernel<<<(unsigned int)num_tiles, SORT_THREADS, 0, stream>>>(
        g_buf.tile_offsets,
        g_buf.tile_kv,
        g_buf.vis_orig_idx,
        g_buf.sorted_vals,
        counters,
        g_buf.heavy_tiles,
        bin_cap);
    if (profile) cudaEventRecord(ev[6], stream);

    tileSortHeavyV7Kernel<<<128, HEAVY_SORT_THREADS, 0, stream>>>(
        counters,
        g_buf.heavy_tiles,
        g_buf.tile_offsets,
        g_buf.tile_kv,
        g_buf.vis_orig_idx,
        g_buf.sorted_vals,
        bin_cap);
    if (profile) cudaEventRecord(ev[7], stream);

    renderFastV7CUDA<<<tile_grid, RENDER_THREADS, 0, stream>>>(
        g_buf.tile_offsets,
        g_buf.sorted_vals,
        bin_cap,
        W, H,
        g_buf.render_gaussians,
        bg_color, out_color);

    if (profile) {
        cudaEventRecord(ev[8], stream);
        cudaEventSynchronize(ev[8]);
        uint32_t h_nr = 0, h_cnt[4] = {0, 0, 0, 0};
        cudaMemcpy(&h_nr, g_buf.tile_offsets + num_tiles, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_cnt, counters, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        float t_prep=0, t_cntL=0, t_scan=0, t_scS=0, t_scL=0, t_sF=0, t_sH=0, t_ren=0, t_tot=0;
        cudaEventElapsedTime(&t_prep, ev[0], ev[1]);
        cudaEventElapsedTime(&t_cntL, ev[1], ev[2]);
        cudaEventElapsedTime(&t_scan, ev[2], ev[3]);
        cudaEventElapsedTime(&t_scS,  ev[3], ev[4]);
        cudaEventElapsedTime(&t_scL,  ev[4], ev[5]);
        cudaEventElapsedTime(&t_sF,   ev[5], ev[6]);
        cudaEventElapsedTime(&t_sH,   ev[6], ev[7]);
        cudaEventElapsedTime(&t_ren,  ev[7], ev[8]);
        cudaEventElapsedTime(&t_tot,  ev[0], ev[8]);
        printf("[PROFILE V7] P=%d V=%u (S=%u L=%u H=%u) nr=%u | prep=%.3f cntL=%.3f scan=%.3f scS=%.3f scL=%.3f sF=%.3f sH=%.3f ren=%.3f gpu_tot=%.3f ms\n",
               P, h_cnt[0], h_cnt[1], h_cnt[2], h_cnt[3], h_nr,
               t_prep, t_cntL, t_scan, t_scS, t_scL, t_sF, t_sH, t_ren, t_tot);
        fflush(stdout);
        for (int i = 0; i < 9; ++i) cudaEventDestroy(ev[i]);
    }
}
