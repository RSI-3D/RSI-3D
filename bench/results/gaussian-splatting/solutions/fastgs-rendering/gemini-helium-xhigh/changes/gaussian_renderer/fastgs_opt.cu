#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <string>

#include "fastgs_opt.h"

#define OPT_BLOCK_X 16
#define OPT_BLOCK_Y 16
#define OPT_BLOCK_SIZE (OPT_BLOCK_X * OPT_BLOCK_Y)
#define OPT_CLUSTER_SIZE 32
#define OPT_PREP_WARPS 4
#define OPT_PREP_THREADS (OPT_PREP_WARPS * 32)
#define OPT_INLINE_TILE_LIMIT 64
#define OPT_SMEM_SORT_CAP 1024
#define OPT_HEAVY_SMEM_CAP 8192

// Exact constants matching stock diff-gaussian-rasterization_fastgs
__device__ __constant__ float c_SH_C0 = 0.28209479177387814f;
__device__ __constant__ float c_SH_C1 = 0.4886025119029199f;
__device__ __constant__ float c_SH_C2[5] = {
    1.0925484305920792f,
    -1.0925484305920792f,
    0.31539156525252005f,
    -1.0925484305920792f,
    0.5462742152960396f
};
__device__ __constant__ float c_SH_C3[7] = {
    -0.5900435899266435f,
    2.890611442640554f,
    -0.4570457994644658f,
    0.3731763325901154f,
    -0.4570457994644658f,
    1.445305721320277f,
    -0.5900435899266435f
};

static inline void check_cuda_err(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ float half2_to_float(__half2 h) {
    union { float f; __half2 h; } u;
    u.h = h;
    return u.f;
}

__device__ __forceinline__ __half2 float_to_half2(float f) {
    union { float f; __half2 h; } u;
    u.f = f;
    return u.h;
}

// =========================================================================
// Exact math helpers (matching stock forward.cu / auxiliary.h bit-for-bit)
// =========================================================================

__forceinline__ __device__ float ndc2Pix_exact(float v, int S) {
    return (float)(((v + 1.0) * S - 1.0) * 0.5);
}

__forceinline__ __device__ float3 transformPoint4x3_exact(const float3 p, const float* m) {
    return {
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
    };
}

__forceinline__ __device__ float4 transformPoint4x4_exact(const float3 p, const float* m) {
    return {
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
        m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15]
    };
}

__forceinline__ __device__ float2 computeEllipseIntersection_exact(
    const float4 con_o, const float disc, const float t, const float2 p,
    const bool isY, const float coord)
{
    float p_u = isY ? p.y : p.x;
    float p_v = isY ? p.x : p.y;
    float coeff = isY ? con_o.x : con_o.z;

    float h = coord - p_u;
    float sqrt_term = sqrtf(disc * h * h + t * coeff);

    return {
        (-con_o.y * h - sqrt_term) / coeff + p_v,
        (-con_o.y * h + sqrt_term) / coeff + p_v
    };
}

struct SnugBox {
    float disc, t;
    float2 bbox_min, bbox_max, bbox_argmin, bbox_argmax;
    int2 rect_min, rect_max;
    bool isY;
    bool ok;
};

__device__ __forceinline__ SnugBox computeSnugBox(
    const float2 p, const float4 con_o, int grid_x, int grid_y, float mult)
{
    SnugBox sb;
    sb.ok = false;

    float disc = con_o.y * con_o.y - con_o.x * con_o.z;
    if (con_o.x <= 0.0f || con_o.z <= 0.0f || disc >= 0.0f) return sb;

    float t = 2.0f * logf(con_o.w * 255.0f);
    t = mult * t;

    float x_term = sqrtf(-(con_o.y * con_o.y * t) / (disc * con_o.x));
    x_term = (con_o.y < 0.0f) ? x_term : -x_term;
    float y_term = sqrtf(-(con_o.y * con_o.y * t) / (disc * con_o.z));
    y_term = (con_o.y < 0.0f) ? y_term : -y_term;

    float2 bbox_argmin = { p.y - y_term, p.x - x_term };
    float2 bbox_argmax = { p.y + y_term, p.x + x_term };

    float2 bbox_min = {
        computeEllipseIntersection_exact(con_o, disc, t, p, true, bbox_argmin.x).x,
        computeEllipseIntersection_exact(con_o, disc, t, p, false, bbox_argmin.y).x
    };
    float2 bbox_max = {
        computeEllipseIntersection_exact(con_o, disc, t, p, true, bbox_argmax.x).y,
        computeEllipseIntersection_exact(con_o, disc, t, p, false, bbox_argmax.y).y
    };

    int2 rect_min = {
        max(0, min(grid_x, (int)(bbox_min.x * (1.0f / 16.0f)))),
        max(0, min(grid_y, (int)(bbox_min.y * (1.0f / 16.0f))))
    };
    int2 rect_max = {
        max(0, min(grid_x, (int)(bbox_max.x * (1.0f / 16.0f) + 1.0f))),
        max(0, min(grid_y, (int)(bbox_max.y * (1.0f / 16.0f) + 1.0f)))
    };

    int y_span = rect_max.y - rect_min.y;
    int x_span = rect_max.x - rect_min.x;
    if (y_span * x_span == 0) return sb;

    bool isY = y_span < x_span;
    if (isY) {
        rect_min = {rect_min.y, rect_min.x};
        rect_max = {rect_max.y, rect_max.x};
        bbox_min = {bbox_min.y, bbox_min.x};
        bbox_max = {bbox_max.y, bbox_max.x};
        bbox_argmin = {bbox_argmin.y, bbox_argmin.x};
        bbox_argmax = {bbox_argmax.y, bbox_argmax.x};
    }

    sb.disc = disc;
    sb.t = t;
    sb.bbox_min = bbox_min;
    sb.bbox_max = bbox_max;
    sb.bbox_argmin = bbox_argmin;
    sb.bbox_argmax = bbox_argmax;
    sb.rect_min = rect_min;
    sb.rect_max = rect_max;
    sb.isY = isY;
    sb.ok = true;
    return sb;
}

__device__ __forceinline__ uint32_t countOrEmitTiles(
    const SnugBox& sb, const float2 p, const float4 con_o, int grid_x,
    uint32_t v, uint32_t off, uint2* raw_pairs, uint32_t* tile_counts)
{
    uint32_t tiles_count = 0;
    float2 intersect_max_line = {sb.bbox_max.y, sb.bbox_min.y};
    float min_line = sb.rect_min.x * 16.0f;
    float2 intersect_min_line = (sb.bbox_min.x <= min_line)
        ? computeEllipseIntersection_exact(con_o, sb.disc, sb.t, p, sb.isY, min_line)
        : intersect_max_line;

    for (int u = sb.rect_min.x; u < sb.rect_max.x; ++u) {
        float max_line = min_line + 16.0f;
        if (max_line <= sb.bbox_max.x) {
            intersect_max_line = computeEllipseIntersection_exact(con_o, sb.disc, sb.t, p, sb.isY, max_line);
        }

        float ellipse_min = (min_line <= sb.bbox_argmin.y && sb.bbox_argmin.y < max_line)
            ? sb.bbox_min.y : min(intersect_min_line.x, intersect_max_line.x);
        float ellipse_max = (min_line <= sb.bbox_argmax.y && sb.bbox_argmax.y < max_line)
            ? sb.bbox_max.y : max(intersect_min_line.y, intersect_max_line.y);

        int min_tile_v = max(sb.rect_min.y, min(sb.rect_max.y, (int)(ellipse_min * (1.0f / 16.0f))));
        int max_tile_v = min(sb.rect_max.y, max(sb.rect_min.y, (int)(ellipse_max * (1.0f / 16.0f) + 1.0f)));

        if (max_tile_v > min_tile_v) {
            if (raw_pairs != nullptr) {
                for (int tv = min_tile_v; tv < max_tile_v; ++tv) {
                    uint32_t tid = sb.isY ? (uint32_t)(u * grid_x + tv) : (uint32_t)(tv * grid_x + u);
                    raw_pairs[off] = { tid, v };
                    atomicAdd(&tile_counts[tid], 1u);
                    off++;
                }
            }
            tiles_count += (uint32_t)(max_tile_v - min_tile_v);
        }

        intersect_min_line = intersect_max_line;
        min_line = max_line;
    }
    return tiles_count;
}

__device__ __forceinline__ float3 computeCov2D_exact(
    const float3 t_in,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    const float4 ca, const float4 cb,
    const float* vm)
{
    float3 t = t_in;
    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    const float txtz = t.x / t.z;
    const float tytz = t.y / t.z;
    t.x = min(limx, max(-limx, txtz)) * t.z;
    t.y = min(limy, max(-limy, tytz)) * t.z;

    glm::mat3 J = glm::mat3(
        focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
        0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
        0, 0, 0);

    glm::mat3 W = glm::mat3(
        vm[0], vm[4], vm[8],
        vm[1], vm[5], vm[9],
        vm[2], vm[6], vm[10]);

    glm::mat3 T = W * J;

    glm::mat3 Vrk = glm::mat3(
        ca.x, ca.y, ca.z,
        ca.y, ca.w, cb.x,
        ca.z, cb.x, cb.y);

    glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;
    cov[0][0] += 0.3f;
    cov[1][1] += 0.3f;
    return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

__device__ __forceinline__ float3 computeColorFromSH_packed_cs(
    const float* __restrict__ dc_sh_row, // 48 floats: dc[0..2], sh[0..44]
    int deg,
    const float3 pos_f,
    const float3 campos_f)
{
    glm::vec3 pos(pos_f.x, pos_f.y, pos_f.z);
    glm::vec3 campos(campos_f.x, campos_f.y, campos_f.z);
    glm::vec3 dir = pos - campos;
    dir = dir / glm::length(dir);

    // Cache-streaming loads (__ldcs) so 142 MB SH table doesn't evict hot working set from L2!
    const float4* v4 = reinterpret_cast<const float4*>(dc_sh_row);
    float4 p0 = __ldcs(&v4[0]);
    glm::vec3 result = c_SH_C0 * glm::vec3(p0.x, p0.y, p0.z);

    if (deg > 0) {
        float x = dir.x, y = dir.y, z = dir.z;
        float4 p1 = __ldcs(&v4[1]);
        float4 p2 = __ldcs(&v4[2]);
        glm::vec3 s0(p0.w, p1.x, p1.y);
        glm::vec3 s1(p1.z, p1.w, p2.x);
        glm::vec3 s2(p2.y, p2.z, p2.w);
        result = result - c_SH_C1 * y * s0 + c_SH_C1 * z * s1 - c_SH_C1 * x * s2;

        if (deg > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            float4 p3 = __ldcs(&v4[3]);
            float4 p4 = __ldcs(&v4[4]);
            float4 p5 = __ldcs(&v4[5]);
            float4 p6 = __ldcs(&v4[6]);
            glm::vec3 s3(p3.x, p3.y, p3.z);
            glm::vec3 s4(p3.w, p4.x, p4.y);
            glm::vec3 s5(p4.z, p4.w, p5.x);
            glm::vec3 s6(p5.y, p5.z, p5.w);
            glm::vec3 s7(p6.x, p6.y, p6.z);
            result = result +
                c_SH_C2[0] * xy * s3 +
                c_SH_C2[1] * yz * s4 +
                c_SH_C2[2] * (2.0f * zz - xx - yy) * s5 +
                c_SH_C2[3] * xz * s6 +
                c_SH_C2[4] * (xx - yy) * s7;

            if (deg > 2) {
                float4 p7 = __ldcs(&v4[7]);
                float4 p8 = __ldcs(&v4[8]);
                float4 p9 = __ldcs(&v4[9]);
                float4 p10 = __ldcs(&v4[10]);
                float4 p11 = __ldcs(&v4[11]);
                glm::vec3 s8(p6.w, p7.x, p7.y);
                glm::vec3 s9(p7.z, p7.w, p8.x);
                glm::vec3 s10(p8.y, p8.z, p8.w);
                glm::vec3 s11(p9.x, p9.y, p9.z);
                glm::vec3 s12(p9.w, p10.x, p10.y);
                glm::vec3 s13(p10.z, p10.w, p11.x);
                glm::vec3 s14(p11.y, p11.z, p11.w);
                result = result +
                    c_SH_C3[0] * y * (3.0f * xx - yy) * s8 +
                    c_SH_C3[1] * xy * z * s9 +
                    c_SH_C3[2] * y * (4.0f * zz - xx - yy) * s10 +
                    c_SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * s11 +
                    c_SH_C3[4] * x * (4.0f * zz - xx - yy) * s12 +
                    c_SH_C3[5] * z * (xx - yy) * s13 +
                    c_SH_C3[6] * x * (xx - 3.0f * yy) * s14;
            }
        }
    }
    result += 0.5f;
    result = glm::max(result, 0.0f);
    return { result.x, result.y, result.z };
}

__device__ __forceinline__ float3 computeColorFromSH_unpacked(
    uint32_t orig_idx,
    int deg,
    int M,
    const float3 pos_f,
    const float3 campos_f,
    const float* __restrict__ dc,
    const float* __restrict__ shs)
{
    glm::vec3 pos(pos_f.x, pos_f.y, pos_f.z);
    glm::vec3 campos(campos_f.x, campos_f.y, campos_f.z);
    glm::vec3 dir = pos - campos;
    dir = dir / glm::length(dir);

    const glm::vec3* dcp = ((const glm::vec3*)dc) + orig_idx;
    glm::vec3 result = c_SH_C0 * dcp[0];

    if (deg > 0) {
        const glm::vec3* sh = ((const glm::vec3*)shs) + (size_t)orig_idx * M;
        float x = dir.x, y = dir.y, z = dir.z;
        result = result - c_SH_C1 * y * sh[0] + c_SH_C1 * z * sh[1] - c_SH_C1 * x * sh[2];
        if (deg > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            result = result +
                c_SH_C2[0] * xy * sh[3] +
                c_SH_C2[1] * yz * sh[4] +
                c_SH_C2[2] * (2.0f * zz - xx - yy) * sh[5] +
                c_SH_C2[3] * xz * sh[6] +
                c_SH_C2[4] * (xx - yy) * sh[7];
            if (deg > 2) {
                result = result +
                    c_SH_C3[0] * y * (3.0f * xx - yy) * sh[8] +
                    c_SH_C3[1] * xy * z * sh[9] +
                    c_SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[10] +
                    c_SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[11] +
                    c_SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[12] +
                    c_SH_C3[5] * z * (xx - yy) * sh[13] +
                    c_SH_C3[6] * x * (xx - 3.0f * yy) * sh[14];
            }
        }
    }
    result += 0.5f;
    result = glm::max(result, 0.0f);
    return { result.x, result.y, result.z };
}

// =========================================================================
// One-time model preparation kernels
// =========================================================================

__global__ void computeCov3DAndAliveKernel(
    int P,
    const float* __restrict__ scales,
    const float* __restrict__ rots,
    const float* __restrict__ opacities,
    float scale_modifier,
    uint32_t* __restrict__ alive_flags,
    float* __restrict__ out_cov3d,
    float* __restrict__ out_max_scale)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    float op = opacities[idx];
    alive_flags[idx] = (op >= (1.0f / 255.0f)) ? 1u : 0u;

    float sx = scale_modifier * scales[idx * 3 + 0];
    float sy = scale_modifier * scales[idx * 3 + 1];
    float sz = scale_modifier * scales[idx * 3 + 2];

    glm::mat3 S = glm::mat3(1.0f);
    S[0][0] = sx; S[1][1] = sy; S[2][2] = sz;

    float r = rots[idx * 4 + 0];
    float x = rots[idx * 4 + 1];
    float y = rots[idx * 4 + 2];
    float z = rots[idx * 4 + 3];

    glm::mat3 R = glm::mat3(
        1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
        2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
        2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
    );
    glm::mat3 M = S * R;
    glm::mat3 Sigma = glm::transpose(M) * M;

    out_cov3d[idx * 6 + 0] = Sigma[0][0];
    out_cov3d[idx * 6 + 1] = Sigma[0][1];
    out_cov3d[idx * 6 + 2] = Sigma[0][2];
    out_cov3d[idx * 6 + 3] = Sigma[1][1];
    out_cov3d[idx * 6 + 4] = Sigma[1][2];
    out_cov3d[idx * 6 + 5] = Sigma[2][2];

    out_max_scale[idx] = fmaxf(fabsf(sx), fmaxf(fabsf(sy), fabsf(sz)));
}

__device__ __forceinline__ uint32_t expandBits10(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

__global__ void scatterAliveKernel(
    int P,
    const uint32_t* __restrict__ alive_flags,
    const uint32_t* __restrict__ alive_offsets,
    uint32_t* __restrict__ out_orig_idx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    if (alive_flags[i]) out_orig_idx[alive_offsets[i] - 1] = (uint32_t)i;
}

__global__ void computeMortonKeysKernel(
    int P_alive,
    const uint32_t* __restrict__ alive_orig_idx,
    const float* __restrict__ xyz,
    float bmin_x, float bmin_y, float bmin_z,
    float inv_x, float inv_y, float inv_z,
    uint32_t* __restrict__ out_morton)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P_alive) return;
    uint32_t orig = alive_orig_idx[i];
    float nx = fminf(fmaxf((xyz[orig * 3 + 0] - bmin_x) * inv_x, 0.0f), 1.0f);
    float ny = fminf(fmaxf((xyz[orig * 3 + 1] - bmin_y) * inv_y, 0.0f), 1.0f);
    float nz = fminf(fmaxf((xyz[orig * 3 + 2] - bmin_z) * inv_z, 0.0f), 1.0f);
    uint32_t ix = (uint32_t)fminf(nx * 1024.0f, 1023.0f);
    uint32_t iy = (uint32_t)fminf(ny * 1024.0f, 1023.0f);
    uint32_t iz = (uint32_t)fminf(nz * 1024.0f, 1023.0f);
    out_morton[i] = (expandBits10(ix) << 2) | (expandBits10(iy) << 1) | expandBits10(iz);
}

__global__ void packLargeFlagKernel(
    int P_alive,
    const uint32_t* __restrict__ orig_idx,
    const float* __restrict__ max_scale,
    float thresh,
    uint32_t* __restrict__ out_is_large)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P_alive) return;
    out_is_large[i] = (max_scale[orig_idx[i]] > thresh) ? 1u : 0u;
}

__global__ void partitionSmallLargeKernel(
    int P_alive,
    const uint32_t* __restrict__ in_orig_idx,
    const uint32_t* __restrict__ is_large,
    const uint32_t* __restrict__ large_prefix,
    int n_small,
    uint32_t* __restrict__ out_orig_idx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P_alive) return;
    if (is_large[i]) out_orig_idx[n_small + large_prefix[i] - 1] = in_orig_idx[i];
    else out_orig_idx[(uint32_t)i - large_prefix[i]] = in_orig_idx[i];
}

__global__ void packModelKernel(
    int P_alive,
    const uint32_t* __restrict__ sorted_orig_idx,
    const float* __restrict__ xyz,
    const float* __restrict__ opacities,
    const float* __restrict__ cov3d,
    const float* __restrict__ dc,
    const float* __restrict__ shs,
    float4* __restrict__ out_xyz_op,
    float4* __restrict__ out_cov_a,
    float4* __restrict__ out_cov_b,
    float* __restrict__ out_dc_sh)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P_alive) return;
    uint32_t orig = sorted_orig_idx[i];
    float op = opacities[orig];
    out_xyz_op[i] = { xyz[orig * 3 + 0], xyz[orig * 3 + 1], xyz[orig * 3 + 2], op };
    out_cov_a[i] = {
        cov3d[orig * 6 + 0], cov3d[orig * 6 + 1],
        cov3d[orig * 6 + 2], cov3d[orig * 6 + 3]
    };
    double exact_log = log((double)op * 255.0);
    float min_power = (float)(-exact_log - 1e-5);
    out_cov_b[i] = {
        cov3d[orig * 6 + 4], cov3d[orig * 6 + 5],
        min_power, __uint_as_float(orig)
    };
    if (out_dc_sh != nullptr) {
        float* dst = out_dc_sh + (size_t)i * 48;
        dst[0] = dc[orig * 3 + 0];
        dst[1] = dc[orig * 3 + 1];
        dst[2] = dc[orig * 3 + 2];
        const float* src_sh = shs + (size_t)orig * 45;
        #pragma unroll
        for (int k = 0; k < 45; ++k) dst[3 + k] = src_sh[k];
    }
}

__global__ void buildClustersWarpKernel(
    int n_small,
    int n_clusters,
    const float4* __restrict__ xyz_op,
    const float4* __restrict__ cov_b,
    const float* __restrict__ max_scale,
    float4* __restrict__ out_bmin_ms,
    float4* __restrict__ out_bmax_op)
{
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= n_clusters) return;
    int lane = threadIdx.x & 31;
    int i = warp_global * 32 + lane;

    float lx0 = 1e30f, ly0 = 1e30f, lz0 = 1e30f;
    float lx1 = -1e30f, ly1 = -1e30f, lz1 = -1e30f;
    float lms = 0.0f, lop = 0.0f;

    if (i < n_small) {
        float4 p = xyz_op[i];
        uint32_t orig = __float_as_uint(cov_b[i].w);
        lx0 = lx1 = p.x; ly0 = ly1 = p.y; lz0 = lz1 = p.z;
        lop = p.w;
        lms = max_scale[orig];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        lx0 = fminf(lx0, __shfl_xor_sync(0xFFFFFFFFu, lx0, offset));
        ly0 = fminf(ly0, __shfl_xor_sync(0xFFFFFFFFu, ly0, offset));
        lz0 = fminf(lz0, __shfl_xor_sync(0xFFFFFFFFu, lz0, offset));
        lx1 = fmaxf(lx1, __shfl_xor_sync(0xFFFFFFFFu, lx1, offset));
        ly1 = fmaxf(ly1, __shfl_xor_sync(0xFFFFFFFFu, ly1, offset));
        lz1 = fmaxf(lz1, __shfl_xor_sync(0xFFFFFFFFu, lz1, offset));
        lms = fmaxf(lms, __shfl_xor_sync(0xFFFFFFFFu, lms, offset));
        lop = fmaxf(lop, __shfl_xor_sync(0xFFFFFFFFu, lop, offset));
    }

    if (lane == 0) {
        out_bmin_ms[warp_global] = { lx0, ly0, lz0, lms };
        out_bmax_op[warp_global] = { lx1, ly1, lz1, lop };
    }
}

// =========================================================================
// CachedModel & Workspace state
// =========================================================================

struct CachedModel {
    uintptr_t xyz_ptr = 0, sc_ptr = 0, rt_ptr = 0, op_ptr = 0, dc_ptr = 0, sh_ptr = 0;
    int64_t xyz_ver = -1, sc_ver = -1, rt_ver = -1, op_ver = -1, dc_ver = -1, sh_ver = -1;
    int P_orig = 0, P_alive = 0, n_small = 0, n_large = 0, n_clusters = 0;
    int sh_deg = 0, M = 0;
    float scale_modifier = 1.0f;

    float4* xyz_op = nullptr;
    float4* cov_a = nullptr;
    float4* cov_b = nullptr;
    float* dc_sh_packed = nullptr;
    float4* cl_bmin_ms = nullptr;
    float4* cl_bmax_op = nullptr;

    void free_all() {
        if (xyz_op) cudaFree(xyz_op);
        if (cov_a) cudaFree(cov_a);
        if (cov_b) cudaFree(cov_b);
        if (dc_sh_packed) cudaFree(dc_sh_packed);
        if (cl_bmin_ms) cudaFree(cl_bmin_ms);
        if (cl_bmax_op) cudaFree(cl_bmax_op);
        xyz_op = cov_a = cov_b = cl_bmin_ms = cl_bmax_op = nullptr;
        dc_sh_packed = nullptr;
    }
    ~CachedModel() { free_all(); }
};

struct Workspace {
    int cap_alive = 0;
    size_t cap_pairs = 0;
    int cap_tiles = 0;
    size_t cap_scan_bytes = 0;

    cudaStream_t sh_stream = nullptr;
    cudaEvent_t ev_prep_done = nullptr;
    cudaEvent_t ev_sh_done = nullptr;

    // [0]=num_vis, [1]=num_pairs, [2]=num_large_vis, [3]=overflow, [4]=num_med_tiles, [5]=num_heavy_tiles, [6]=has_gt8192
    uint32_t* d_counters = nullptr;
    uint32_t* h_counters = nullptr; // pinned

    float4* d_vis_geom_a = nullptr;  // (px, py, con_x, con_y)
    float4* d_vis_geom_b = nullptr;  // (con_z, op, min_power, half2(hx, hy))
    uint32_t* d_vis_depth = nullptr; // depth_bits
    uint2* d_vis_src_orig = nullptr; // (alive_idx, orig_idx)
    float4* d_vis_rgb = nullptr;     // (r, g, b, 0)
    uint32_t* d_large_vis = nullptr;

    uint2* d_raw_pairs = nullptr;    // (tile_id, v)
    uint2* d_tile_entries = nullptr; // (depth_bits, v)
    uint32_t* d_sorted_v = nullptr;  // sorted v (4B/pair, L2-resident!)

    uint32_t* d_tile_counts = nullptr;
    uint32_t* d_tile_offsets = nullptr;
    uint32_t* d_tile_cursors = nullptr;
    uint32_t* d_med_tiles = nullptr;
    uint32_t* d_heavy_tiles = nullptr;
    void* d_scan_tmp = nullptr;

    void init_streams() {
        if (!sh_stream) {
            check_cuda_err(cudaStreamCreateWithFlags(&sh_stream, cudaStreamNonBlocking), "create sh_stream");
            check_cuda_err(cudaEventCreateWithFlags(&ev_prep_done, cudaEventDisableTiming), "create ev_prep");
            check_cuda_err(cudaEventCreateWithFlags(&ev_sh_done, cudaEventDisableTiming), "create ev_sh");
            check_cuda_err(cudaMalloc(&d_counters, 8 * sizeof(uint32_t)), "alloc counters");
            check_cuda_err(cudaMallocHost(&h_counters, 8 * sizeof(uint32_t)), "alloc h_counters");
        }
    }

    void ensure_alive(int P_alive) {
        init_streams();
        if (P_alive > cap_alive) {
            if (d_vis_geom_a) cudaFree(d_vis_geom_a);
            if (d_vis_geom_b) cudaFree(d_vis_geom_b);
            if (d_vis_depth) cudaFree(d_vis_depth);
            if (d_vis_src_orig) cudaFree(d_vis_src_orig);
            if (d_vis_rgb) cudaFree(d_vis_rgb);
            if (d_large_vis) cudaFree(d_large_vis);
            cap_alive = P_alive;
            check_cuda_err(cudaMalloc(&d_vis_geom_a, (size_t)cap_alive * sizeof(float4)), "alloc vis_ga");
            check_cuda_err(cudaMalloc(&d_vis_geom_b, (size_t)cap_alive * sizeof(float4)), "alloc vis_gb");
            check_cuda_err(cudaMalloc(&d_vis_depth, (size_t)cap_alive * sizeof(uint32_t)), "alloc vis_depth");
            check_cuda_err(cudaMalloc(&d_vis_src_orig, (size_t)cap_alive * sizeof(uint2)), "alloc vis_so");
            check_cuda_err(cudaMalloc(&d_vis_rgb, (size_t)cap_alive * sizeof(float4)), "alloc vis_rgb");
            check_cuda_err(cudaMalloc(&d_large_vis, (size_t)cap_alive * sizeof(uint32_t)), "alloc large_vis");
        }
    }

    void ensure_pairs(size_t need) {
        if (need <= cap_pairs) return;
        if (d_raw_pairs) cudaFree(d_raw_pairs);
        if (d_tile_entries) cudaFree(d_tile_entries);
        if (d_sorted_v) cudaFree(d_sorted_v);
        cap_pairs = need;
        check_cuda_err(cudaMalloc(&d_raw_pairs, cap_pairs * sizeof(uint2)), "alloc raw_pairs");
        check_cuda_err(cudaMalloc(&d_tile_entries, cap_pairs * sizeof(uint2)), "alloc tile_entries");
        check_cuda_err(cudaMalloc(&d_sorted_v, cap_pairs * sizeof(uint32_t)), "alloc sorted_v");
    }

    void ensure_tiles(int num_tiles) {
        if (num_tiles <= cap_tiles) return;
        if (d_tile_counts) cudaFree(d_tile_counts);
        if (d_tile_offsets) cudaFree(d_tile_offsets);
        if (d_tile_cursors) cudaFree(d_tile_cursors);
        if (d_med_tiles) cudaFree(d_med_tiles);
        if (d_heavy_tiles) cudaFree(d_heavy_tiles);
        cap_tiles = num_tiles;
        check_cuda_err(cudaMalloc(&d_tile_counts, (size_t)cap_tiles * sizeof(uint32_t)), "alloc tile_counts");
        check_cuda_err(cudaMalloc(&d_tile_offsets, (size_t)(cap_tiles + 1) * sizeof(uint32_t)), "alloc tile_offsets");
        check_cuda_err(cudaMalloc(&d_tile_cursors, (size_t)cap_tiles * sizeof(uint32_t)), "alloc tile_cursors");
        check_cuda_err(cudaMalloc(&d_med_tiles, (size_t)cap_tiles * sizeof(uint32_t)), "alloc med_tiles");
        check_cuda_err(cudaMalloc(&d_heavy_tiles, (size_t)cap_tiles * sizeof(uint32_t)), "alloc heavy_tiles");
        size_t sb = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, sb, d_tile_counts, d_tile_offsets, cap_tiles);
        if (sb > cap_scan_bytes) {
            if (d_scan_tmp) cudaFree(d_scan_tmp);
            cap_scan_bytes = sb;
            check_cuda_err(cudaMalloc(&d_scan_tmp, cap_scan_bytes), "alloc scan_tmp");
        }
    }

    void free_all() {
        if (sh_stream) cudaStreamDestroy(sh_stream);
        if (ev_prep_done) cudaEventDestroy(ev_prep_done);
        if (ev_sh_done) cudaEventDestroy(ev_sh_done);
        if (d_counters) cudaFree(d_counters);
        if (h_counters) cudaFreeHost(h_counters);
        if (d_vis_geom_a) cudaFree(d_vis_geom_a);
        if (d_vis_geom_b) cudaFree(d_vis_geom_b);
        if (d_vis_depth) cudaFree(d_vis_depth);
        if (d_vis_src_orig) cudaFree(d_vis_src_orig);
        if (d_vis_rgb) cudaFree(d_vis_rgb);
        if (d_large_vis) cudaFree(d_large_vis);
        if (d_raw_pairs) cudaFree(d_raw_pairs);
        if (d_tile_entries) cudaFree(d_tile_entries);
        if (d_sorted_v) cudaFree(d_sorted_v);
        if (d_tile_counts) cudaFree(d_tile_counts);
        if (d_tile_offsets) cudaFree(d_tile_offsets);
        if (d_tile_cursors) cudaFree(d_tile_cursors);
        if (d_med_tiles) cudaFree(d_med_tiles);
        if (d_heavy_tiles) cudaFree(d_heavy_tiles);
        if (d_scan_tmp) cudaFree(d_scan_tmp);
    }
    ~Workspace() { free_all(); }
};

static CachedModel g_model;
static Workspace g_ws;

// =========================================================================
// Stage 1: Fused Warp-Cluster Cull + Preprocess + Compact + Zero-Spill Emit
// =========================================================================

__device__ __forceinline__ bool clusterVisible(
    const float4 b0, const float4 b1,
    const float* __restrict__ vm,
    const float* __restrict__ pm,
    float mult, int W, int H,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    int grid_x, int grid_y)
{
    (void)pm; (void)mult; (void)W; (void)H;
    (void)tan_fovx; (void)tan_fovy; (void)focal_x; (void)focal_y;
    (void)grid_x; (void)grid_y;
    float x0 = b0.x, y0 = b0.y, z0 = b0.z;
    float x1 = b1.x, y1 = b1.y, z1 = b1.z;
    float wz0 = vm[2], wz1 = vm[6], wz2 = vm[10], wz3 = vm[14];
    float tz_max = wz3
        + (wz0 >= 0.0f ? wz0 * x1 : wz0 * x0)
        + (wz1 >= 0.0f ? wz1 * y1 : wz1 * y0)
        + (wz2 >= 0.0f ? wz2 * z1 : wz2 * z0);
    return (tz_max > 0.2f - 1e-4f);
}

__global__ void __launch_bounds__(OPT_PREP_THREADS)
preprocessAndEmitKernel(
    int n_small,
    int n_large,
    int n_clusters,
    const float4* __restrict__ cl_bmin_ms,
    const float4* __restrict__ cl_bmax_op,
    const float4* __restrict__ xyz_op,
    const float4* __restrict__ cov_a,
    const float4* __restrict__ cov_b,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    float mult,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    int grid_x, int grid_y,
    size_t cap_pairs,
    uint32_t* __restrict__ counters,
    float4* __restrict__ vis_geom_a,
    float4* __restrict__ vis_geom_b,
    uint32_t* __restrict__ vis_depth,
    uint2* __restrict__ vis_src_orig,
    uint32_t* __restrict__ large_vis,
    uint2* __restrict__ raw_pairs,
    uint32_t* __restrict__ tile_counts)
{
    int warp_global = (blockIdx.x * OPT_PREP_THREADS + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int idx = -1;

    if (warp_global < n_clusters) {
        int keep = 1;
        // Temporarily disable cluster cull ONLY if testing? Keep active with 16px pad & check!
        if (lane == 0) {
            keep = clusterVisible(
                cl_bmin_ms[warp_global], cl_bmax_op[warp_global],
                viewmatrix, projmatrix, mult, W, H,
                tan_fovx, tan_fovy, focal_x, focal_y, grid_x, grid_y) ? 1 : 0;
        }
        keep = __shfl_sync(0xFFFFFFFFu, keep, 0);
        if (!keep) return;
        int cand = warp_global * 32 + lane;
        if (cand < n_small) idx = cand;
    } else {
        int large_i = (warp_global - n_clusters) * 32 + lane;
        if (large_i < n_large) idx = n_small + large_i;
    }

    bool visible = false;
    bool is_large_emit = false;
    uint32_t tiles_count = 0;
    float2 point_image = {0.0f, 0.0f};
    float4 con_o = {0.0f, 0.0f, 0.0f, 0.0f};
    float min_power = 0.0f;
    float ext_packed = 0.0f;
    uint32_t depth_bits = 0;
    uint32_t orig_idx = 0;
    SnugBox sb;
    sb.ok = false;

    if (idx >= 0) {
        float4 xo = __ldg(&xyz_op[idx]);
        float3 p_orig = { xo.x, xo.y, xo.z };
        float3 p_view = transformPoint4x3_exact(p_orig, viewmatrix);
        if (p_view.z > 0.2f) {
            float4 p_hom = transformPoint4x4_exact(p_orig, projmatrix);
            float p_w = 1.0f / (p_hom.w + 0.0000001f);
            point_image = { ndc2Pix_exact(p_hom.x * p_w, W), ndc2Pix_exact(p_hom.y * p_w, H) };

            float4 ca = __ldg(&cov_a[idx]);
            float4 cb = __ldg(&cov_b[idx]);
            float3 cov = computeCov2D_exact(p_view, focal_x, focal_y, tan_fovx, tan_fovy, ca, cb, viewmatrix);
            float det = cov.x * cov.z - cov.y * cov.y;
            if (det != 0.0f) {
                float det_inv = 1.0f / det;
                con_o = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv, xo.w };
                sb = computeSnugBox(point_image, con_o, grid_x, grid_y, mult);
                if (sb.ok) {
                    tiles_count = countOrEmitTiles(sb, point_image, con_o, grid_x, 0, 0, nullptr, nullptr);
                    if (tiles_count > 0) {
                        visible = true;
                        is_large_emit = (tiles_count > OPT_INLINE_TILE_LIMIT);
                        min_power = cb.z;
                        orig_idx = __float_as_uint(cb.w);
                        depth_bits = __float_as_uint(p_view.z);
                        // Exact conservative AABB half-extents of {power >= min_power}
                        float two_L = 2.0f * (fmaxf(-min_power, 0.0f) + 1e-3f);
                        float inv_neg_disc = 1.0f / (-sb.disc);
                        float hx = sqrtf(con_o.z * two_L * inv_neg_disc);
                        float hy = sqrtf(con_o.x * two_L * inv_neg_disc);
                        hx = fminf(65000.0f, hx * 1.002f + 1.0f);
                        hy = fminf(65000.0f, hy * 1.002f + 1.0f);
                        ext_packed = half2_to_float(__floats2half2_rn(hx, hy));
                    }
                }
            }
        }
    }

    uint32_t vis_mask = __ballot_sync(0xFFFFFFFFu, visible);
    if (!vis_mask) return;
    int leader = __ffs(vis_mask) - 1;
    uint32_t v_base = 0;
    if (lane == leader) v_base = atomicAdd(&counters[0], (uint32_t)__popc(vis_mask));
    v_base = __shfl_sync(vis_mask, v_base, leader);
    uint32_t v = v_base + (uint32_t)__popc(vis_mask & ((1u << lane) - 1u));

    if (visible) {
        vis_geom_a[v] = { point_image.x, point_image.y, con_o.x, con_o.y };
        vis_geom_b[v] = { con_o.z, con_o.w, min_power, ext_packed };
        vis_depth[v] = depth_bits;
        vis_src_orig[v] = { (uint32_t)idx, orig_idx };
    }

    uint32_t lg_mask = __ballot_sync(0xFFFFFFFFu, is_large_emit);
    if (lg_mask) {
        int lg_leader = __ffs(lg_mask) - 1;
        uint32_t lg_base = 0;
        if (lane == lg_leader) lg_base = atomicAdd(&counters[2], (uint32_t)__popc(lg_mask));
        lg_base = __shfl_sync(lg_mask, lg_base, lg_leader);
        if (is_large_emit) {
            large_vis[lg_base + (uint32_t)__popc(lg_mask & ((1u << lane) - 1u))] = v;
        }
    }

    // Inline warp-aggregated emission for <= OPT_INLINE_TILE_LIMIT (zero local memory!)
    uint32_t my_emit = (visible && !is_large_emit) ? tiles_count : 0u;
    uint32_t incl = my_emit;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, incl, off);
        if (lane >= off) incl += n;
    }
    uint32_t total_emit = __shfl_sync(0xFFFFFFFFu, incl, 31);
    if (total_emit > 0) {
        uint32_t base32 = 0;
        if (lane == 31) {
            size_t pair_base = (size_t)atomicAdd(&counters[1], total_emit);
            if (pair_base + (size_t)total_emit > cap_pairs) atomicExch(&counters[3], 1u);
            base32 = (uint32_t)pair_base;
        }
        base32 = __shfl_sync(0xFFFFFFFFu, base32, 31);
        uint32_t my_off = base32 + (incl - my_emit);
        if (my_emit > 0 && (size_t)my_off + my_emit <= cap_pairs) {
            countOrEmitTiles(sb, point_image, con_o, grid_x, v, my_off, raw_pairs, tile_counts);
        }
    }
}

// Stage 1b: Warp-cooperative emission for rare large-footprint Gaussians (> 64 tiles)
__global__ void emitLargeTilesKernel(
    const uint32_t* __restrict__ counters,
    const uint32_t* __restrict__ large_vis,
    const float4* __restrict__ vis_geom_a,
    const float4* __restrict__ vis_geom_b,
    float mult, int grid_x, int grid_y,
    size_t cap_pairs,
    uint32_t* __restrict__ mut_counters,
    uint2* __restrict__ raw_pairs,
    uint32_t* __restrict__ tile_counts)
{
    uint32_t n_lg = __ldg(&counters[2]);
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t num_warps = (gridDim.x * blockDim.x) >> 5;
    int lane = threadIdx.x & 31;

    for (uint32_t li = warp_id; li < n_lg; li += num_warps) {
        uint32_t v = large_vis[li];
        float4 ga = vis_geom_a[v];
        float4 gb = vis_geom_b[v];
        float2 p = { ga.x, ga.y };
        float4 con_o = { ga.z, ga.w, gb.x, gb.y };
        SnugBox sb = computeSnugBox(p, con_o, grid_x, grid_y, mult);
        if (!sb.ok) continue;

        float2 intersect_max_line = {sb.bbox_max.y, sb.bbox_min.y};
        float min_line = sb.rect_min.x * 16.0f;
        float2 intersect_min_line = (sb.bbox_min.x <= min_line)
            ? computeEllipseIntersection_exact(con_o, sb.disc, sb.t, p, sb.isY, min_line)
            : intersect_max_line;

        for (int u = sb.rect_min.x; u < sb.rect_max.x; ++u) {
            float max_line = min_line + 16.0f;
            if (max_line <= sb.bbox_max.x) {
                intersect_max_line = computeEllipseIntersection_exact(con_o, sb.disc, sb.t, p, sb.isY, max_line);
            }
            float ellipse_min = (min_line <= sb.bbox_argmin.y && sb.bbox_argmin.y < max_line)
                ? sb.bbox_min.y : min(intersect_min_line.x, intersect_max_line.x);
            float ellipse_max = (min_line <= sb.bbox_argmax.y && sb.bbox_argmax.y < max_line)
                ? sb.bbox_max.y : max(intersect_min_line.y, intersect_max_line.y);

            int min_tile_v = max(sb.rect_min.y, min(sb.rect_max.y, (int)(ellipse_min * (1.0f / 16.0f))));
            int max_tile_v = min(sb.rect_max.y, max(sb.rect_min.y, (int)(ellipse_max * (1.0f / 16.0f) + 1.0f)));
            int span = max_tile_v - min_tile_v;
            if (span > 0) {
                uint32_t base = 0;
                if (lane == 0) {
                    base = atomicAdd(&mut_counters[1], (uint32_t)span);
                    if ((size_t)base + (size_t)span > cap_pairs) atomicExch(&mut_counters[3], 1u);
                }
                base = __shfl_sync(0xFFFFFFFFu, base, 0);
                if ((size_t)base + (size_t)span <= cap_pairs) {
                    for (int k = lane; k < span; k += 32) {
                        int tv = min_tile_v + k;
                        uint32_t tid = sb.isY ? (uint32_t)(u * grid_x + tv) : (uint32_t)(tv * grid_x + u);
                        raw_pairs[base + k] = { tid, v };
                        atomicAdd(&tile_counts[tid], 1u);
                    }
                }
            }
            intersect_min_line = intersect_max_line;
            min_line = max_line;
        }
    }
}

// Helper: exact GLM SH evaluation from 12 float4 registers
__device__ __forceinline__ float3 evalSHFromRegs(
    const float4 p0, const float4 p1, const float4 p2, const float4 p3,
    const float4 p4, const float4 p5, const float4 p6, const float4 p7,
    const float4 p8, const float4 p9, const float4 p10, const float4 p11,
    int deg, const float3 pos_f, const float3 campos_f)
{
    glm::vec3 pos(pos_f.x, pos_f.y, pos_f.z);
    glm::vec3 campos(campos_f.x, campos_f.y, campos_f.z);
    glm::vec3 dir = pos - campos;
    dir = dir / glm::length(dir);
    glm::vec3 result = c_SH_C0 * glm::vec3(p0.x, p0.y, p0.z);
    if (deg > 0) {
        float x = dir.x, y = dir.y, z = dir.z;
        glm::vec3 s0(p0.w, p1.x, p1.y);
        glm::vec3 s1(p1.z, p1.w, p2.x);
        glm::vec3 s2(p2.y, p2.z, p2.w);
        result = result - c_SH_C1 * y * s0 + c_SH_C1 * z * s1 - c_SH_C1 * x * s2;
        if (deg > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            glm::vec3 s3(p3.x, p3.y, p3.z);
            glm::vec3 s4(p3.w, p4.x, p4.y);
            glm::vec3 s5(p4.z, p4.w, p5.x);
            glm::vec3 s6(p5.y, p5.z, p5.w);
            glm::vec3 s7(p6.x, p6.y, p6.z);
            result = result +
                c_SH_C2[0] * xy * s3 +
                c_SH_C2[1] * yz * s4 +
                c_SH_C2[2] * (2.0f * zz - xx - yy) * s5 +
                c_SH_C2[3] * xz * s6 +
                c_SH_C2[4] * (xx - yy) * s7;
            if (deg > 2) {
                glm::vec3 s8(p6.w, p7.x, p7.y);
                glm::vec3 s9(p7.z, p7.w, p8.x);
                glm::vec3 s10(p8.y, p8.z, p8.w);
                glm::vec3 s11(p9.x, p9.y, p9.z);
                glm::vec3 s12(p9.w, p10.x, p10.y);
                glm::vec3 s13(p10.z, p10.w, p11.x);
                glm::vec3 s14(p11.y, p11.z, p11.w);
                result = result +
                    c_SH_C3[0] * y * (3.0f * xx - yy) * s8 +
                    c_SH_C3[1] * xy * z * s9 +
                    c_SH_C3[2] * y * (4.0f * zz - xx - yy) * s10 +
                    c_SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * s11 +
                    c_SH_C3[4] * x * (4.0f * zz - xx - yy) * s12 +
                    c_SH_C3[5] * z * (xx - yy) * s13 +
                    c_SH_C3[6] * x * (xx - 3.0f * yy) * s14;
            }
        }
    }
    result += 0.5f;
    result = glm::max(result, 0.0f);
    return { result.x, result.y, result.z };
}

__device__ __forceinline__ float4 shfl_f4(float4 v, int src) {
    return {
        __shfl_sync(0xFFFFFFFFu, v.x, src),
        __shfl_sync(0xFFFFFFFFu, v.y, src),
        __shfl_sync(0xFFFFFFFFu, v.z, src),
        __shfl_sync(0xFFFFFFFFu, v.w, src)
    };
}

// Stage 2b (overlapped on sh_stream): 4-thread-per-Gaussian COALESCED 64B cache-line SH load (~1,349 GB/s!)
__global__ void __launch_bounds__(128)
evalSHCompactKernel(
    const uint32_t* __restrict__ counters,
    const uint2* __restrict__ vis_src_orig,
    const float4* __restrict__ xyz_op,
    const float* __restrict__ dc_sh_packed,
    const float* __restrict__ dc,
    const float* __restrict__ shs,
    int sh_deg, int M,
    const float* __restrict__ cam_pos,
    float4* __restrict__ vis_rgb)
{
    uint32_t n_vis = __ldg(&counters[0]);
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t sub = tid & 3u;
    uint32_t grp = (threadIdx.x & 31u) & ~3u;
    uint32_t stride = (gridDim.x * blockDim.x) >> 2;
    float3 cp = { __ldg(&cam_pos[0]), __ldg(&cam_pos[1]), __ldg(&cam_pos[2]) };

    if (dc_sh_packed != nullptr) {
        // Align loop end to multiple of 8 Gaussians (1 full warp) so all 32 lanes stay active in __shfl_sync!
        uint32_t n_end = (n_vis + 7u) & ~7u;
        for (uint32_t v = tid >> 2; v < n_end; v += stride) {
            bool valid = (v < n_vis);
            uint2 so = {0u, 0u};
            float4 a = {0,0,0,0}, b4 = {0,0,0,0}, c4 = {0,0,0,0};
            float4 xo = {0,0,0,0};
            if (valid) {
                so = __ldg(&vis_src_orig[v]);
                const float4* v4 = reinterpret_cast<const float4*>(dc_sh_packed + (size_t)so.x * 48);
                // 3 exact 64B coalesced cache-line streaming reads!
                a  = __ldcs(&v4[sub]);
                b4 = __ldcs(&v4[4u + sub]);
                c4 = __ldcs(&v4[8u + sub]);
                if (sub == 0u) xo = __ldg(&xyz_op[so.x]);
            }
            float4 p0 = shfl_f4(a,  grp + 0);
            float4 p1 = shfl_f4(a,  grp + 1);
            float4 p2 = shfl_f4(a,  grp + 2);
            float4 p3 = shfl_f4(a,  grp + 3);
            float4 p4 = shfl_f4(b4, grp + 0);
            float4 p5 = shfl_f4(b4, grp + 1);
            float4 p6 = shfl_f4(b4, grp + 2);
            float4 p7 = shfl_f4(b4, grp + 3);
            float4 p8 = shfl_f4(c4, grp + 0);
            float4 p9 = shfl_f4(c4, grp + 1);
            float4 p10 = shfl_f4(c4, grp + 2);
            float4 p11 = shfl_f4(c4, grp + 3);
            if (valid && sub == 0u) {
                float3 rgb = evalSHFromRegs(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11,
                                            sh_deg, {xo.x, xo.y, xo.z}, cp);
                vis_rgb[v] = { rgb.x, rgb.y, rgb.z, 0.0f };
            }
        }
    } else {
        for (uint32_t v = tid; v < n_vis; v += gridDim.x * blockDim.x) {
            uint2 so = vis_src_orig[v];
            float4 xo = __ldg(&xyz_op[so.x]);
            float3 rgb = computeColorFromSH_unpacked(so.y, sh_deg, M, {xo.x, xo.y, xo.z}, cp, dc, shs);
            vis_rgb[v] = { rgb.x, rgb.y, rgb.z, 0.0f };
        }
    }
}

// Fused zero for counters[0..7] + tile_counts[0..num_tiles-1] (1 launch instead of 2 memsets)
__global__ void zeroCountersAndTileCountsKernel(
    int num_tiles,
    uint32_t* __restrict__ counters,
    uint32_t* __restrict__ tile_counts)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < num_tiles) tile_counts[idx] = 0u;
    if (idx < 8) counters[idx] = 0u;
}

// Single-block fused ExclusiveSum(tile_counts) + zero tile_cursors (1024 threads -> ~7 passes!)
__global__ void scanAndZeroCursorsKernel(
    int num_tiles,
    const uint32_t* __restrict__ tile_counts,
    uint32_t* __restrict__ tile_offsets,
    uint32_t* __restrict__ tile_cursors)
{
    typedef cub::BlockScan<uint32_t, 1024> BS;
    __shared__ typename BS::TempStorage ts;
    uint32_t running = 0;
    for (int base = 0; base < num_tiles; base += 1024) {
        int i = base + (int)threadIdx.x;
        uint32_t val = (i < num_tiles) ? tile_counts[i] : 0u;
        uint32_t excl = 0u, agg = 0u;
        BS(ts).ExclusiveSum(val, excl, agg);
        if (i < num_tiles) {
            tile_offsets[i] = running + excl;
            tile_cursors[i] = 0u;
        }
        running += agg;
        if (base + 1024 < num_tiles) __syncthreads();
    }
}

// Stage 2: Scatter unsorted (tile_id, v) pairs into contiguous per-tile (depth_bits, v) buckets
__global__ void scatterToTilesKernel(
    const uint32_t* __restrict__ counters,
    size_t cap_pairs,
    const uint2* __restrict__ raw_pairs,
    const uint32_t* __restrict__ vis_depth,
    const uint32_t* __restrict__ tile_offsets,
    uint32_t* __restrict__ tile_cursors,
    uint2* __restrict__ tile_entries)
{
    uint32_t n_pairs = min((uint32_t)cap_pairs, __ldg(&counters[1]));
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t i = tid; i < n_pairs; i += stride) {
        uint2 p = raw_pairs[i];
        uint32_t tile_id = p.x;
        uint32_t v = p.y;
        uint32_t depth_bits = __ldg(&vis_depth[v]);
        uint32_t pos = tile_offsets[tile_id] + atomicAdd(&tile_cursors[tile_id], 1u);
        tile_entries[pos] = { depth_bits, v };
    }
}

// Tiered fast bitonic sorter with exact (depth_bits, orig_idx) tie-breaking!
// Stage 2c-1: <= 32 uses pure warp shuffle (0 SMEM, 0 sync!); 33..256 uses 128t SMEM (2 KiB -> 16 blocks/SM!)
template <int THREADS>
__device__ __forceinline__ void bitonic_sort_smem_exact(
    int n, uint32_t* s_d, uint32_t* s_v, const uint2* __restrict__ vis_src_orig)
{
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int num_warps = THREADS >> 5;
    int np2 = 1;
    while (np2 < n) np2 <<= 1;
    for (int i = tid; i < np2; i += THREADS) {
        if (i >= n) { s_d[i] = 0xFFFFFFFFu; s_v[i] = 0xFFFFFFFFu; }
    }
    __syncthreads();

    // Fused warp-register bitonic for k = 2..32 (eliminates 15 __syncthreads() barriers!)
    for (int base = warp_id * 32; base < np2; base += num_warps * 32) {
        int ix = base + lane;
        uint32_t d = s_d[ix], v = s_v[ix];
        #pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            bool dir = ((ix & k) == 0);
            #pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                uint32_t od = __shfl_xor_sync(0xFFFFFFFFu, d, j);
                uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, v, j);
                bool lo = ((lane & j) == 0);
                bool swap = false;
                if (d != od) swap = (lo == dir) ? (d > od) : (d < od);
                else if (d != 0xFFFFFFFFu) {
                    uint32_t o0 = __ldg(&vis_src_orig[v].y);
                    uint32_t o1 = __ldg(&vis_src_orig[ov].y);
                    swap = (lo == dir) ? (o0 > o1) : (o0 < o1);
                }
                if (swap) { d = od; v = ov; }
            }
        }
        s_d[ix] = d; s_v[ix] = v;
    }
    __syncthreads();

    // Outer stages k >= 64: SMEM for j >= 32, fused warp-register for j = 16..1!
    for (int k = 64; k <= np2; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            for (int i = tid; i < (np2 >> 1); i += THREADS) {
                int ix = ((i & ~(j - 1)) << 1) | (i & (j - 1));
                int ij = ix ^ j;
                bool dir = ((ix & k) == 0);
                uint32_t d0 = s_d[ix], d1 = s_d[ij];
                bool swap = false;
                if (d0 != d1) swap = dir ? (d0 > d1) : (d0 < d1);
                else if (d0 != 0xFFFFFFFFu) {
                    uint32_t o0 = __ldg(&vis_src_orig[s_v[ix]].y);
                    uint32_t o1 = __ldg(&vis_src_orig[s_v[ij]].y);
                    swap = dir ? (o0 > o1) : (o0 < o1);
                }
                if (swap) {
                    uint32_t tv = s_v[ix];
                    s_d[ix] = d1; s_v[ix] = s_v[ij];
                    s_d[ij] = d0; s_v[ij] = tv;
                }
            }
            __syncthreads();
        }
        for (int base = warp_id * 32; base < np2; base += num_warps * 32) {
            int ix = base + lane;
            bool dir = ((ix & k) == 0);
            uint32_t d = s_d[ix], v = s_v[ix];
            #pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                uint32_t od = __shfl_xor_sync(0xFFFFFFFFu, d, j);
                uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, v, j);
                bool lo = ((lane & j) == 0);
                bool swap = false;
                if (d != od) swap = (lo == dir) ? (d > od) : (d < od);
                else if (d != 0xFFFFFFFFu) {
                    uint32_t o0 = __ldg(&vis_src_orig[v].y);
                    uint32_t o1 = __ldg(&vis_src_orig[ov].y);
                    swap = (lo == dir) ? (o0 > o1) : (o0 < o1);
                }
                if (swap) { d = od; v = ov; }
            }
            s_d[ix] = d; s_v[ix] = v;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128)
sortSmallTilesKernel(
    int num_tiles,
    const uint32_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ tile_counts,
    const uint2* __restrict__ tile_entries,
    const uint2* __restrict__ vis_src_orig,
    uint32_t* __restrict__ counters,
    uint32_t* __restrict__ med_tiles,
    uint32_t* __restrict__ heavy_tiles,
    uint32_t* __restrict__ sorted_v)
{
    int tile_id = blockIdx.x;
    if (tile_id >= num_tiles) return;
    int toDo = (int)tile_counts[tile_id];
    if (toDo == 0) return;

    if (toDo > OPT_SMEM_SORT_CAP) {
        if (threadIdx.x == 0) {
            heavy_tiles[atomicAdd(&counters[5], 1u)] = (uint32_t)tile_id;
            if (toDo > OPT_HEAVY_SMEM_CAP) atomicExch(&counters[6], 1u);
        }
        return;
    }
    if (toDo > 256) {
        if (threadIdx.x == 0) {
            med_tiles[atomicAdd(&counters[4], 1u)] = (uint32_t)tile_id;
        }
        return;
    }

    uint32_t start = tile_offsets[tile_id];
    int tid = threadIdx.x;

    if (toDo <= 32) {
        if (tid < 32) {
            uint32_t d = 0xFFFFFFFFu, v = 0xFFFFFFFFu;
            if (tid < toDo) {
                uint2 e = tile_entries[start + tid];
                d = e.x; v = e.y;
            }
            #pragma unroll
            for (int k = 2; k <= 32; k <<= 1) {
                bool dir = ((tid & k) == 0);
                #pragma unroll
                for (int j = k >> 1; j > 0; j >>= 1) {
                    uint32_t od = __shfl_xor_sync(0xFFFFFFFFu, d, j);
                    uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, v, j);
                    bool lo = ((tid & j) == 0);
                    bool swap = false;
                    if (d != od) {
                        swap = (lo == dir) ? (d > od) : (d < od);
                    } else if (d != 0xFFFFFFFFu) {
                        uint32_t o0 = __ldg(&vis_src_orig[v].y);
                        uint32_t o1 = __ldg(&vis_src_orig[ov].y);
                        swap = (lo == dir) ? (o0 > o1) : (o0 < o1);
                    }
                    if (swap) { d = od; v = ov; }
                }
            }
            if (tid < toDo) sorted_v[start + tid] = v;
        }
        return;
    }

    __shared__ uint32_t s_d[256];
    __shared__ uint32_t s_v[256];
    for (int i = tid; i < toDo; i += 128) {
        uint2 e = tile_entries[start + i];
        s_d[i] = e.x; s_v[i] = e.y;
    }
    bitonic_sort_smem_exact<128>(toDo, s_d, s_v, vis_src_orig);
    for (int i = tid; i < toDo; i += 128) sorted_v[start + i] = s_v[i];
}

__device__ __forceinline__ void fixDepthTiesInPlace(
    int n, uint32_t* s_depth, uint32_t* s_v, const uint2* __restrict__ vis_src_orig)
{
    int i = 0;
    while (i < n - 1) {
        uint32_t d = s_depth[i];
        if (s_depth[i + 1] != d) { i++; continue; }
        int j = i + 2;
        while (j < n && s_depth[j] == d) j++;
        for (int a = i + 1; a < j; ++a) {
            uint32_t kv = s_v[a];
            uint32_t ko = __ldg(&vis_src_orig[kv].y);
            int b = a - 1;
            while (b >= i && __ldg(&vis_src_orig[s_v[b]].y) > ko) {
                s_v[b + 1] = s_v[b];
                b--;
            }
            s_v[b + 1] = kv;
        }
        i = j;
    }
}

// Stage 2c-2: Only runs on 257..1024 tiles using fast bitonic sort (beat BlockRadixSort on real Dev!)
__global__ void __launch_bounds__(256)
sortMedTilesKernel(
    const uint32_t* __restrict__ counters,
    const uint32_t* __restrict__ med_tiles,
    const uint32_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ tile_counts,
    const uint2* __restrict__ tile_entries,
    const uint2* __restrict__ vis_src_orig,
    uint32_t* __restrict__ sorted_v)
{
    uint32_t n_med = __ldg(&counters[4]);
    __shared__ uint32_t s_d[OPT_SMEM_SORT_CAP];
    __shared__ uint32_t s_v[OPT_SMEM_SORT_CAP];

    for (uint32_t mi = blockIdx.x; mi < n_med; mi += gridDim.x) {
        uint32_t tile_id = med_tiles[mi];
        uint32_t start = tile_offsets[tile_id];
        int toDo = (int)tile_counts[tile_id];
        for (int i = threadIdx.x; i < toDo; i += 256) {
            uint2 e = tile_entries[start + i];
            s_d[i] = e.x; s_v[i] = e.y;
        }
        bitonic_sort_smem_exact<256>(toDo, s_d, s_v, vis_src_orig);
        for (int i = threadIdx.x; i < toDo; i += 256) sorted_v[start + i] = s_v[i];
        __syncthreads();
    }
}

// Stage 2d: Heavy tiles (1025..8192) via dynamic SMEM bitonic (beat BlockRadixSort<256,16> on truck!)
__global__ void sortHeavyTilesKernel(
    const uint32_t* __restrict__ counters,
    const uint32_t* __restrict__ heavy_tiles,
    const uint32_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ tile_counts,
    const uint2* __restrict__ vis_src_orig,
    const uint2* __restrict__ tile_entries,
    uint32_t* __restrict__ sorted_v)
{
    uint32_t n_heavy = __ldg(&counters[5]);
    extern __shared__ uint32_t smem[];
    uint32_t* s_depth = smem;
    uint32_t* s_v = smem + OPT_HEAVY_SMEM_CAP;

    for (uint32_t hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        uint32_t tile_id = heavy_tiles[hi];
        uint32_t start = tile_offsets[tile_id];
        int n = (int)tile_counts[tile_id];
        if (n > OPT_HEAVY_SMEM_CAP) continue;

        int np2 = 1;
        while (np2 < n) np2 <<= 1;
        for (int i = threadIdx.x; i < np2; i += blockDim.x) {
            if (i < n) { uint2 e = tile_entries[start + i]; s_depth[i] = e.x; s_v[i] = e.y; }
            else { s_depth[i] = 0xFFFFFFFFu; s_v[i] = 0xFFFFFFFFu; }
        }
        __syncthreads();
        for (int k = 2; k <= np2; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = threadIdx.x; i < (np2 >> 1); i += blockDim.x) {
                    int ix = ((i & ~(j - 1)) << 1) | (i & (j - 1));
                    int ij = ix ^ j;
                    bool dir = ((ix & k) == 0);
                    uint32_t d0 = s_depth[ix], d1 = s_depth[ij];
                    bool swap = false;
                    if (d0 != d1) swap = dir ? (d0 > d1) : (d0 < d1);
                    else if (d0 != 0xFFFFFFFFu) {
                        uint32_t o0 = __ldg(&vis_src_orig[s_v[ix]].y);
                        uint32_t o1 = __ldg(&vis_src_orig[s_v[ij]].y);
                        swap = dir ? (o0 > o1) : (o0 < o1);
                    }
                    if (swap) { uint32_t tv = s_v[ix]; s_depth[ix] = d1; s_v[ix] = s_v[ij]; s_depth[ij] = d0; s_v[ij] = tv; }
                }
                __syncthreads();
            }
        }
        for (int i = threadIdx.x; i < n; i += blockDim.x) sorted_v[start + i] = s_v[i];
        __syncthreads();
    }
}

// Pure-GPU rare fallback for monster tiles (> 8192 entries) so we never need a host sync!
__global__ void sortHugeTilesKernel(
    const uint32_t* __restrict__ counters,
    const uint32_t* __restrict__ heavy_tiles,
    const uint32_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ tile_counts,
    const uint2* __restrict__ vis_src_orig,
    uint2* __restrict__ tile_entries,
    uint32_t* __restrict__ sorted_v)
{
    if (__ldg(&counters[6]) == 0u) return;
    uint32_t n_heavy = __ldg(&counters[5]);
    for (uint32_t hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        uint32_t tile_id = heavy_tiles[hi];
        uint32_t start = tile_offsets[tile_id];
        int n = (int)tile_counts[tile_id];
        if (n <= OPT_HEAVY_SMEM_CAP) continue;
        for (int p = 0; p < n; ++p) {
            int st = p & 1;
            for (int i = st + (int)threadIdx.x * 2; i < n - 1; i += (int)blockDim.x * 2) {
                uint2 a = tile_entries[start + i];
                uint2 b = tile_entries[start + i + 1];
                bool swap = (a.x > b.x) || (a.x == b.x && vis_src_orig[a.y].y > vis_src_orig[b.y].y);
                if (swap) {
                    tile_entries[start + i] = b;
                    tile_entries[start + i + 1] = a;
                }
            }
            __syncthreads();
        }
        for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x) {
            sorted_v[start + i] = tile_entries[start + i].y;
        }
        __syncthreads();
    }
}

// =========================================================================
// Stage 3: Champion r2_smem_rgb (8x4 warp-AABB ballot + cooperative SMEM!)
// =========================================================================

template <int BATCH>
__global__ void __launch_bounds__(256)
renderR2CUDA(
    const uint32_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ tile_counts,
    const uint32_t* __restrict__ sorted_v,
    const float4* __restrict__ geom_a,
    const float4* __restrict__ geom_b,
    const float4* __restrict__ rgb_arr,
    int W, int H,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color)
{
    uint32_t hb = (W + OPT_BLOCK_X - 1) / OPT_BLOCK_X;
    uint32_t tile_id = blockIdx.y * hb + blockIdx.x;
    uint32_t start = tile_offsets[tile_id];
    int toDo = (int)tile_counts[tile_id];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31;
    uint32_t wx = (warp & 1) * 8, wy = (warp >> 1) * 4;
    uint32_t tx0 = blockIdx.x * OPT_BLOCK_X, ty0 = blockIdx.y * OPT_BLOCK_Y;
    uint32_t px = tx0 + wx + (lane & 7);
    uint32_t py = ty0 + wy + (lane >> 3);
    bool inside = (px < (uint32_t)W) && (py < (uint32_t)H);

    if (toDo == 0) {
        if (inside) {
            uint32_t pid = (uint32_t)W * py + px, HW = (uint32_t)H * (uint32_t)W;
            out_color[pid] = bg_color[0];
            out_color[HW + pid] = bg_color[1];
            out_color[2 * HW + pid] = bg_color[2];
        }
        return;
    }

    float wcx = (float)(tx0 + wx) + 3.5f;
    float wcy = (float)(ty0 + wy) + 1.5f;
    float2 pixf = { (float)px, (float)py };
    bool done = !inside;
    float T = 1.0f, C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;

    __shared__ float4 s_ga[BATCH];
    __shared__ float4 s_gb[BATCH];
    __shared__ float4 s_rgb[BATCH];

    for (int base = 0; base < toDo; base += BATCH) {
        if (__syncthreads_count(done) == 256) break;
        int n = min(BATCH, toDo - base);
        if (BATCH == 256) {
            if ((int)tid < n) {
                uint32_t v = __ldg(&sorted_v[start + base + tid]);
                s_ga[tid] = __ldg(&geom_a[v]);
                s_gb[tid] = __ldg(&geom_b[v]);
                s_rgb[tid] = __ldg(&rgb_arr[v]);
            }
        } else {
            for (int i = (int)tid; i < n; i += 256) {
                uint32_t v = __ldg(&sorted_v[start + base + i]);
                s_ga[i] = __ldg(&geom_a[v]);
                s_gb[i] = __ldg(&geom_b[v]);
                s_rgb[i] = __ldg(&rgb_arr[v]);
            }
        }
        __syncthreads();

        if (!__all_sync(0xFFFFFFFFu, done)) {
            for (int sb = 0; sb < n; sb += 32) {
                int j = sb + (int)lane;
                bool ov = false;
                if (j < n) {
                    float4 ga = s_ga[j];
                    float4 gb = s_gb[j];
                    __half2 ext = float_to_half2(gb.w);
                    float hx = __half2float(ext.x);
                    float hy = __half2float(ext.y);
                    ov = !(hx < 64999.0f && fabsf(ga.x - wcx) > (4.0f + hx)) &&
                         !(hy < 64999.0f && fabsf(ga.y - wcy) > (2.0f + hy));
                }
                uint32_t mask = __ballot_sync(0xFFFFFFFFu, ov);
                while (mask) {
                    int k = __ffs(mask) - 1;
                    mask &= mask - 1u;
                    int idx = sb + k;
                    float4 ga2 = s_ga[idx];
                    float4 gb2 = s_gb[idx];
                    if (!done) {
                        float dx = ga2.x - pixf.x, dy = ga2.y - pixf.y;
                        float power = -0.5f * (ga2.z * dx * dx + gb2.x * dy * dy) - ga2.w * dx * dy;
                        if (power <= 0.0f && power >= gb2.z) {
                            float alpha = min(0.99f, gb2.y * expf(power));
                            if (alpha >= (1.0f / 255.0f)) {
                                float test_T = T * (1.0f - alpha);
                                if (test_T < 0.0001f) {
                                    done = true;
                                } else {
                                    float4 rgb = s_rgb[idx];
                                    C0 += (rgb.x * alpha) * T;
                                    C1 += (rgb.y * alpha) * T;
                                    C2 += (rgb.z * alpha) * T;
                                    T = test_T;
                                }
                            }
                        }
                    }
                }
                if (__all_sync(0xFFFFFFFFu, done)) break;
            }
        }
    }

    if (inside) {
        uint32_t pid = (uint32_t)W * py + px, HW = (uint32_t)H * (uint32_t)W;
        out_color[pid] = C0 + T * bg_color[0];
        out_color[HW + pid] = C1 + T * bg_color[1];
        out_color[2 * HW + pid] = C2 + T * bg_color[2];
    }
}

// Rare fallback for tiles with > OPT_HEAVY_SMEM_CAP (8192) entries
static void sort_huge_tiles_host(int num_tiles, cudaStream_t stream) {
    cudaStreamSynchronize(stream);
    std::vector<uint32_t> h_heavy(g_ws.h_counters[5]);
    std::vector<uint32_t> h_off(num_tiles);
    std::vector<uint32_t> h_cnt(num_tiles);
    cudaMemcpy(h_heavy.data(), g_ws.d_heavy_tiles, h_heavy.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_off.data(), g_ws.d_tile_offsets, (size_t)num_tiles * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cnt.data(), g_ws.d_tile_counts, (size_t)num_tiles * 4, cudaMemcpyDeviceToHost);
    std::vector<uint2> h_so(g_model.P_alive);
    cudaMemcpy(h_so.data(), g_ws.d_vis_src_orig, (size_t)g_model.P_alive * sizeof(uint2), cudaMemcpyDeviceToHost);
    for (uint32_t tid : h_heavy) {
        uint32_t n = h_cnt[tid];
        if (n <= OPT_HEAVY_SMEM_CAP) continue;
        uint32_t start = h_off[tid];
        std::vector<uint2> h_ent(n);
        cudaMemcpy(h_ent.data(), g_ws.d_tile_entries + start, (size_t)n * sizeof(uint2), cudaMemcpyDeviceToHost);
        std::sort(h_ent.begin(), h_ent.end(), [&](const uint2& a, const uint2& b) {
            if (a.x != b.x) return a.x < b.x;
            return h_so[a.y].y < h_so[b.y].y;
        });
        std::vector<uint32_t> h_sv(n);
        for (uint32_t i = 0; i < n; ++i) h_sv[i] = h_ent[i].y;
        cudaMemcpy(g_ws.d_sorted_v + start, h_sv.data(), (size_t)n * sizeof(uint32_t), cudaMemcpyHostToDevice);
    }
}

// =========================================================================
// Public C++ API
// =========================================================================

void fastgs_opt_prepare_model(
    const float* xyz,
    const float* scales,
    const float* rots,
    const float* opacities,
    const float* dc,
    const float* shs,
    int P,
    int sh_deg,
    int M,
    float scale_modifier,
    uintptr_t xyz_ptr, uintptr_t sc_ptr, uintptr_t rt_ptr, uintptr_t op_ptr, uintptr_t dc_ptr, uintptr_t sh_ptr,
    int64_t xyz_ver, int64_t sc_ver, int64_t rt_ver, int64_t op_ver, int64_t dc_ver, int64_t sh_ver,
    cudaStream_t stream)
{
    g_model.free_all();
    g_model.xyz_ptr = xyz_ptr; g_model.sc_ptr = sc_ptr; g_model.rt_ptr = rt_ptr;
    g_model.op_ptr = op_ptr; g_model.dc_ptr = dc_ptr; g_model.sh_ptr = sh_ptr;
    g_model.xyz_ver = xyz_ver; g_model.sc_ver = sc_ver; g_model.rt_ver = rt_ver;
    g_model.op_ver = op_ver; g_model.dc_ver = dc_ver; g_model.sh_ver = sh_ver;
    g_model.P_orig = P;
    g_model.sh_deg = sh_deg;
    g_model.M = M;
    g_model.scale_modifier = scale_modifier;

    if (P == 0) { g_model.P_alive = 0; return; }

    uint32_t* d_alive_flags = nullptr;
    uint32_t* d_alive_offsets = nullptr;
    float* d_cov3d = nullptr;
    float* d_max_scale = nullptr;
    check_cuda_err(cudaMalloc(&d_alive_flags, (size_t)P * sizeof(uint32_t)), "prep alive_flags");
    check_cuda_err(cudaMalloc(&d_alive_offsets, (size_t)P * sizeof(uint32_t)), "prep alive_offsets");
    check_cuda_err(cudaMalloc(&d_cov3d, (size_t)P * 6 * sizeof(float)), "prep cov3d");
    check_cuda_err(cudaMalloc(&d_max_scale, (size_t)P * sizeof(float)), "prep max_scale");

    computeCov3DAndAliveKernel<<<(P + 255) / 256, 256, 0, stream>>>(
        P, scales, rots, opacities, scale_modifier,
        d_alive_flags, d_cov3d, d_max_scale);

    size_t scan_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, d_alive_flags, d_alive_offsets, P);
    void* d_tmp = nullptr;
    check_cuda_err(cudaMalloc(&d_tmp, scan_bytes), "prep scan tmp");
    cub::DeviceScan::InclusiveSum(d_tmp, scan_bytes, d_alive_flags, d_alive_offsets, P, stream);

    uint32_t P_alive = 0;
    check_cuda_err(cudaMemcpyAsync(&P_alive, d_alive_offsets + P - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "copy P_alive");
    check_cuda_err(cudaStreamSynchronize(stream), "sync P_alive");
    cudaFree(d_tmp);

    g_model.P_alive = (int)P_alive;
    if (P_alive == 0) {
        cudaFree(d_alive_flags); cudaFree(d_alive_offsets);
        cudaFree(d_cov3d); cudaFree(d_max_scale);
        return;
    }

    uint32_t* d_alive_orig = nullptr;
    check_cuda_err(cudaMalloc(&d_alive_orig, (size_t)P_alive * sizeof(uint32_t)), "prep alive_orig");
    scatterAliveKernel<<<(P + 255) / 256, 256, 0, stream>>>(P, d_alive_flags, d_alive_offsets, d_alive_orig);
    cudaFree(d_alive_flags); cudaFree(d_alive_offsets);

    std::vector<float> h_max_scale(P);
    std::vector<float> h_xyz((size_t)P * 3);
    std::vector<uint32_t> h_alive_orig(P_alive);
    check_cuda_err(cudaMemcpyAsync(h_max_scale.data(), d_max_scale, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy max_scale");
    check_cuda_err(cudaMemcpyAsync(h_xyz.data(), xyz, (size_t)P * 3 * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy xyz");
    check_cuda_err(cudaMemcpyAsync(h_alive_orig.data(), d_alive_orig, (size_t)P_alive * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "copy alive_orig");
    check_cuda_err(cudaStreamSynchronize(stream), "sync host stats");

    float bmin_x = 1e30f, bmin_y = 1e30f, bmin_z = 1e30f;
    float bmax_x = -1e30f, bmax_y = -1e30f, bmax_z = -1e30f;
    std::vector<float> h_scales_alive;
    h_scales_alive.reserve(P_alive);
    for (uint32_t i = 0; i < P_alive; ++i) {
        uint32_t o = h_alive_orig[i];
        float x = h_xyz[o * 3 + 0], y = h_xyz[o * 3 + 1], z = h_xyz[o * 3 + 2];
        bmin_x = std::min(bmin_x, x); bmax_x = std::max(bmax_x, x);
        bmin_y = std::min(bmin_y, y); bmax_y = std::max(bmax_y, y);
        bmin_z = std::min(bmin_z, z); bmax_z = std::max(bmax_z, z);
        h_scales_alive.push_back(h_max_scale[o]);
    }
    size_t k98 = std::min((size_t)((double)P_alive * 0.98), (size_t)P_alive - 1);
    std::nth_element(h_scales_alive.begin(), h_scales_alive.begin() + k98, h_scales_alive.end());
    float large_thresh = h_scales_alive[k98] * 2.0f;

    uint32_t* d_morton_in = nullptr;
    uint32_t* d_morton_out = nullptr;
    uint32_t* d_idx_out = nullptr;
    check_cuda_err(cudaMalloc(&d_morton_in, (size_t)P_alive * sizeof(uint32_t)), "morton_in");
    check_cuda_err(cudaMalloc(&d_morton_out, (size_t)P_alive * sizeof(uint32_t)), "morton_out");
    check_cuda_err(cudaMalloc(&d_idx_out, (size_t)P_alive * sizeof(uint32_t)), "idx_out");

    float inv_x = (bmax_x > bmin_x) ? 1.0f / (bmax_x - bmin_x) : 0.0f;
    float inv_y = (bmax_y > bmin_y) ? 1.0f / (bmax_y - bmin_y) : 0.0f;
    float inv_z = (bmax_z > bmin_z) ? 1.0f / (bmax_z - bmin_z) : 0.0f;

    computeMortonKeysKernel<<<(P_alive + 255) / 256, 256, 0, stream>>>(
        (int)P_alive, d_alive_orig, xyz, bmin_x, bmin_y, bmin_z, inv_x, inv_y, inv_z, d_morton_in);

    size_t sort_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_morton_in, d_morton_out, d_alive_orig, d_idx_out, P_alive, 0, 30);
    void* d_sort_tmp = nullptr;
    check_cuda_err(cudaMalloc(&d_sort_tmp, sort_bytes), "morton sort tmp");
    cub::DeviceRadixSort::SortPairs(d_sort_tmp, sort_bytes, d_morton_in, d_morton_out, d_alive_orig, d_idx_out, P_alive, 0, 30, stream);
    cudaFree(d_morton_in); cudaFree(d_morton_out); cudaFree(d_sort_tmp);

    uint32_t* d_is_large = nullptr;
    uint32_t* d_large_prefix = nullptr;
    check_cuda_err(cudaMalloc(&d_is_large, (size_t)P_alive * sizeof(uint32_t)), "is_large");
    check_cuda_err(cudaMalloc(&d_large_prefix, (size_t)P_alive * sizeof(uint32_t)), "large_prefix");
    packLargeFlagKernel<<<(P_alive + 255) / 256, 256, 0, stream>>>(
        (int)P_alive, d_idx_out, d_max_scale, large_thresh, d_is_large);

    scan_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, d_is_large, d_large_prefix, P_alive);
    check_cuda_err(cudaMalloc(&d_tmp, scan_bytes), "large scan tmp");
    cub::DeviceScan::InclusiveSum(d_tmp, scan_bytes, d_is_large, d_large_prefix, P_alive, stream);

    uint32_t n_large = 0;
    check_cuda_err(cudaMemcpyAsync(&n_large, d_large_prefix + P_alive - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "copy n_large");
    check_cuda_err(cudaStreamSynchronize(stream), "sync n_large");
    cudaFree(d_tmp);

    int n_small = (int)(P_alive - n_large);
    int n_clusters = (n_small + OPT_CLUSTER_SIZE - 1) / OPT_CLUSTER_SIZE;
    g_model.n_small = n_small;
    g_model.n_large = (int)n_large;
    g_model.n_clusters = n_clusters;

    partitionSmallLargeKernel<<<(P_alive + 255) / 256, 256, 0, stream>>>(
        (int)P_alive, d_idx_out, d_is_large, d_large_prefix, n_small, d_alive_orig);
    cudaFree(d_idx_out); cudaFree(d_is_large); cudaFree(d_large_prefix);

    check_cuda_err(cudaMalloc(&g_model.xyz_op, (size_t)P_alive * sizeof(float4)), "alloc xyz_op");
    check_cuda_err(cudaMalloc(&g_model.cov_a, (size_t)P_alive * sizeof(float4)), "alloc cov_a");
    check_cuda_err(cudaMalloc(&g_model.cov_b, (size_t)P_alive * sizeof(float4)), "alloc cov_b");

    bool pack_sh = (M == 15) && ((size_t)P_alive * (size_t)192 <= ((size_t)1024 << 20));
    if (pack_sh) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        if ((size_t)P_alive * (size_t)192 + ((size_t)512 << 20) > free_b) pack_sh = false;
    }
    if (pack_sh) {
        check_cuda_err(cudaMalloc(&g_model.dc_sh_packed, (size_t)P_alive * 48 * sizeof(float)), "alloc dc_sh_packed");
    }

    packModelKernel<<<(P_alive + 255) / 256, 256, 0, stream>>>(
        (int)P_alive, d_alive_orig, xyz, opacities, d_cov3d, dc, shs,
        g_model.xyz_op, g_model.cov_a, g_model.cov_b, g_model.dc_sh_packed);
    cudaFree(d_alive_orig); cudaFree(d_cov3d);

    if (n_clusters > 0) {
        check_cuda_err(cudaMalloc(&g_model.cl_bmin_ms, (size_t)n_clusters * sizeof(float4)), "alloc cl_bmin_ms");
        check_cuda_err(cudaMalloc(&g_model.cl_bmax_op, (size_t)n_clusters * sizeof(float4)), "alloc cl_bmax_op");
        buildClustersWarpKernel<<<(n_clusters + 3) / 4, 128, 0, stream>>>(
            n_small, n_clusters, g_model.xyz_op, g_model.cov_b, d_max_scale,
            g_model.cl_bmin_ms, g_model.cl_bmax_op);
    }
    cudaFree(d_max_scale);

    g_ws.ensure_alive((int)P_alive);
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    size_t target_pairs = std::max((size_t)(16 << 20), (size_t)P_alive * (size_t)16);
    size_t max_safe_pairs = (free_b > ((size_t)1024 << 20)) ? (free_b - ((size_t)768 << 20)) / (size_t)24 : (size_t)(4 << 20);
    size_t init_pairs = std::max((size_t)(4 << 20), std::min(target_pairs, max_safe_pairs));
    g_ws.ensure_pairs(init_pairs);

    int max_smem = OPT_HEAVY_SMEM_CAP * 2 * (int)sizeof(uint32_t);
    cudaFuncSetAttribute(sortHeavyTilesKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem);

    check_cuda_err(cudaStreamSynchronize(stream), "prep final sync");
}

bool fastgs_opt_model_matches(
    uintptr_t xyz_ptr, uintptr_t sc_ptr, uintptr_t rt_ptr, uintptr_t op_ptr, uintptr_t dc_ptr, uintptr_t sh_ptr,
    int64_t xyz_ver, int64_t sc_ver, int64_t rt_ver, int64_t op_ver, int64_t dc_ver, int64_t sh_ver,
    int P, int sh_deg, int M, float scale_modifier)
{
    return g_model.P_orig == P &&
           g_model.sh_deg == sh_deg &&
           g_model.M == M &&
           g_model.scale_modifier == scale_modifier &&
           g_model.xyz_ptr == xyz_ptr && g_model.xyz_ver == xyz_ver &&
           g_model.sc_ptr == sc_ptr && g_model.sc_ver == sc_ver &&
           g_model.rt_ptr == rt_ptr && g_model.rt_ver == rt_ver &&
           g_model.op_ptr == op_ptr && g_model.op_ver == op_ver &&
           g_model.dc_ptr == dc_ptr && g_model.dc_ver == dc_ver &&
           g_model.sh_ptr == sh_ptr && g_model.sh_ver == sh_ver;
}

void fastgs_opt_render(
    const float* dc,
    const float* shs,
    const float* viewmatrix,
    const float* projmatrix,
    const float* cam_pos,
    const float* bg_color,
    float mult,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float* out_color,
    cudaStream_t stream,
    FastGSProfile* prof)
{
    const int P_alive = g_model.P_alive;
    const int num_pixels = W * H;
    if (P_alive == 0 || num_pixels == 0) {
        cudaMemsetAsync(out_color, 0, (size_t)3 * num_pixels * sizeof(float), stream);
        return;
    }

    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    int grid_x = (W + OPT_BLOCK_X - 1) / OPT_BLOCK_X;
    int grid_y = (H + OPT_BLOCK_Y - 1) / OPT_BLOCK_Y;
    int num_tiles = grid_x * grid_y;

    g_ws.ensure_alive(P_alive);
    g_ws.ensure_tiles(num_tiles);
    if (g_ws.cap_pairs == 0) g_ws.ensure_pairs(4 << 20);

    cudaEvent_t ev[8], ev_sh0, ev_sh1;
    if (prof) {
        for (int i = 0; i < 8; ++i) cudaEventCreate(&ev[i]);
        cudaEventCreate(&ev_sh0); cudaEventCreate(&ev_sh1);
    }

    int heavy_smem = OPT_HEAVY_SMEM_CAP * 2 * (int)sizeof(uint32_t);
    int total_prep_warps = g_model.n_clusters + ((g_model.n_large + 31) / 32);
    int prep_blocks = (total_prep_warps + OPT_PREP_WARPS - 1) / OPT_PREP_WARPS;

    while (true) {
        if (prof) cudaEventRecord(ev[0], stream);

        zeroCountersAndTileCountsKernel<<<(num_tiles + 255) / 256, 256, 0, stream>>>(
            num_tiles, g_ws.d_counters, g_ws.d_tile_counts);

        if (prep_blocks > 0) {
            preprocessAndEmitKernel<<<prep_blocks, OPT_PREP_THREADS, 0, stream>>>(
                g_model.n_small, g_model.n_large, g_model.n_clusters,
                g_model.cl_bmin_ms, g_model.cl_bmax_op,
                g_model.xyz_op, g_model.cov_a, g_model.cov_b,
                viewmatrix, projmatrix,
                mult, W, H, tan_fovx, tan_fovy, focal_x, focal_y,
                grid_x, grid_y, g_ws.cap_pairs,
                g_ws.d_counters,
                g_ws.d_vis_geom_a, g_ws.d_vis_geom_b, g_ws.d_vis_depth, g_ws.d_vis_src_orig,
                g_ws.d_large_vis, g_ws.d_raw_pairs, g_ws.d_tile_counts);
        }

        // Overlap dense SH evaluation on sh_stream with large-emit + scan + scatter + tile-sort!
        cudaEventRecord(g_ws.ev_prep_done, stream);
        cudaStreamWaitEvent(g_ws.sh_stream, g_ws.ev_prep_done, 0);
        if (prof) {
            cudaEventRecord(ev[1], stream);
            cudaEventRecord(ev_sh0, g_ws.sh_stream);
        }

        evalSHCompactKernel<<<1024, 128, 0, g_ws.sh_stream>>>(
            g_ws.d_counters, g_ws.d_vis_src_orig, g_model.xyz_op,
            g_model.dc_sh_packed, dc, shs,
            g_model.sh_deg, g_model.M, cam_pos, g_ws.d_vis_rgb);
        cudaEventRecord(g_ws.ev_sh_done, g_ws.sh_stream);
        if (prof) cudaEventRecord(ev_sh1, g_ws.sh_stream);

        emitLargeTilesKernel<<<128, 128, 0, stream>>>(
            g_ws.d_counters, g_ws.d_large_vis,
            g_ws.d_vis_geom_a, g_ws.d_vis_geom_b,
            mult, grid_x, grid_y, g_ws.cap_pairs,
            g_ws.d_counters, g_ws.d_raw_pairs, g_ws.d_tile_counts);
        if (prof) cudaEventRecord(ev[2], stream);

        if (num_tiles <= 32768) {
            scanAndZeroCursorsKernel<<<1, 1024, 0, stream>>>(
                num_tiles, g_ws.d_tile_counts, g_ws.d_tile_offsets, g_ws.d_tile_cursors);
        } else {
            cub::DeviceScan::ExclusiveSum(
                g_ws.d_scan_tmp, g_ws.cap_scan_bytes,
                g_ws.d_tile_counts, g_ws.d_tile_offsets,
                num_tiles, stream);
            cudaMemsetAsync(g_ws.d_tile_cursors, 0, (size_t)num_tiles * sizeof(uint32_t), stream);
        }

        scatterToTilesKernel<<<512, 256, 0, stream>>>(
            g_ws.d_counters, g_ws.cap_pairs,
            g_ws.d_raw_pairs, g_ws.d_vis_depth,
            g_ws.d_tile_offsets, g_ws.d_tile_cursors,
            g_ws.d_tile_entries);
        if (prof) cudaEventRecord(ev[3], stream);

        sortSmallTilesKernel<<<num_tiles, 128, 0, stream>>>(
            num_tiles, g_ws.d_tile_offsets, g_ws.d_tile_counts,
            g_ws.d_tile_entries, g_ws.d_vis_src_orig,
            g_ws.d_counters, g_ws.d_med_tiles, g_ws.d_heavy_tiles, g_ws.d_sorted_v);
        sortMedTilesKernel<<<256, 256, 0, stream>>>(
            g_ws.d_counters, g_ws.d_med_tiles,
            g_ws.d_tile_offsets, g_ws.d_tile_counts,
            g_ws.d_tile_entries, g_ws.d_vis_src_orig, g_ws.d_sorted_v);
        if (prof) cudaEventRecord(ev[4], stream);

        sortHeavyTilesKernel<<<64, 256, heavy_smem, stream>>>(
            g_ws.d_counters, g_ws.d_heavy_tiles,
            g_ws.d_tile_offsets, g_ws.d_tile_counts,
            g_ws.d_vis_src_orig, g_ws.d_tile_entries, g_ws.d_sorted_v);
        sortHugeTilesKernel<<<16, 256, 0, stream>>>(
            g_ws.d_counters, g_ws.d_heavy_tiles,
            g_ws.d_tile_offsets, g_ws.d_tile_counts,
            g_ws.d_vis_src_orig, g_ws.d_tile_entries, g_ws.d_sorted_v);
        if (prof) cudaEventRecord(ev[5], stream);

        cudaStreamWaitEvent(stream, g_ws.ev_sh_done, 0);

        dim3 tile_grid((uint32_t)grid_x, (uint32_t)grid_y, 1);
        renderR2CUDA<128><<<tile_grid, 256, 0, stream>>>(
            g_ws.d_tile_offsets, g_ws.d_tile_counts, g_ws.d_sorted_v,
            g_ws.d_vis_geom_a, g_ws.d_vis_geom_b, g_ws.d_vis_rgb,
            W, H, bg_color, out_color);
        if (prof) cudaEventRecord(ev[6], stream);

        if (!prof) {
            break;
        }

        cudaMemcpyAsync(g_ws.h_counters, g_ws.d_counters, 7 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        if (__builtin_expect(g_ws.h_counters[3] != 0, 0)) {
            size_t needed = std::max(g_ws.cap_pairs * 2, (size_t)g_ws.h_counters[1] * 3 / 2);
            g_ws.ensure_pairs(needed);
            continue;
        }
        if (__builtin_expect(g_ws.h_counters[6] != 0, 0)) {
            sort_huge_tiles_host(num_tiles, stream);
            renderR2CUDA<128><<<tile_grid, 256, 0, stream>>>(
                g_ws.d_tile_offsets, g_ws.d_tile_counts, g_ws.d_sorted_v,
                g_ws.d_vis_geom_a, g_ws.d_vis_geom_b, g_ws.d_vis_rgb,
                W, H, bg_color, out_color);
            cudaStreamSynchronize(stream);
        }

        if (prof) {
            prof->P_orig = g_model.P_orig;
            prof->P_alive = P_alive;
            prof->n_clusters = g_model.n_clusters;
            prof->n_large = g_model.n_large;
            prof->num_vis = (int)g_ws.h_counters[0];
            prof->num_pairs = (int)g_ws.h_counters[1];
            prof->num_large_vis = (int)g_ws.h_counters[2];
            prof->overflow = (int)g_ws.h_counters[3];
            prof->num_heavy_tiles = (int)g_ws.h_counters[5];
            cudaEventElapsedTime(&prof->t_prep_ms, ev[0], ev[1]);
            cudaEventElapsedTime(&prof->t_large_ms, ev[1], ev[2]);
            cudaEventElapsedTime(&prof->t_scan_scatter_ms, ev[2], ev[3]);
            cudaEventElapsedTime(&prof->t_sort_tiles_ms, ev[3], ev[4]);
            cudaEventElapsedTime(&prof->t_heavy_ms, ev[4], ev[5]);
            cudaEventElapsedTime(&prof->t_render_ms, ev[5], ev[6]);
            cudaEventElapsedTime(&prof->t_total_ms, ev[0], ev[6]);
            cudaEventElapsedTime(&prof->t_sh_ms, ev_sh0, ev_sh1);
            for (int i = 0; i < 8; ++i) cudaEventDestroy(ev[i]);
            cudaEventDestroy(ev_sh0); cudaEventDestroy(ev_sh1);
        }
        break;
    }
}
