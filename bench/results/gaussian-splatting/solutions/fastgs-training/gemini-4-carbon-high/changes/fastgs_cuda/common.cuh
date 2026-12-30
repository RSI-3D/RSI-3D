#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace fastgs {

constexpr int NUM_CHANNELS = 3;
constexpr int BLOCK_X = 16;
constexpr int BLOCK_Y = 16;
constexpr int BLOCK_SIZE = BLOCK_X * BLOCK_Y;

__device__ constexpr float SH_C0 = 0.28209479177387814f;
__device__ constexpr float SH_C1 = 0.4886025119029199f;
__device__ constexpr float SH_C2[5] = {
    1.0925484305920792f,
    -1.0925484305920792f,
    0.31539156525252005f,
    -1.0925484305920792f,
    0.5462742152960396f
};
__device__ constexpr float SH_C3[7] = {
    -0.5900435899266435f,
    2.890611442640554f,
    -0.4570457994644658f,
    0.3731763325901154f,
    -0.4570457994644658f,
    1.445305721320277f,
    -0.5900435899266435f
};

template <typename T>
static inline void obtain(char*& chunk, T*& ptr, size_t count, size_t alignment) {
    size_t offset = (reinterpret_cast<size_t>(chunk) + alignment - 1) & ~(alignment - 1);
    ptr = reinterpret_cast<T*>(offset);
    chunk = reinterpret_cast<char*>(ptr + count);
}

struct GeometryState {
    size_t scan_size;
    float* depths;
    char* scanning_space;
    bool* clamped;
    float2* extent2D;
    float2* means2D;
    float* cov3D;
    float4* conic_opacity;
    float* rgb;
    uint32_t* point_offsets;
    uint32_t* tiles_touched;

    static GeometryState fromChunk(char*& chunk, size_t P, size_t scan_sz);
};

struct ImageState {
    size_t bucket_count_scan_size;
    uint2* ranges;
    uint32_t* n_contrib;       // tile-linear: num_tiles * 256
    float4* tile_final;        // tile-linear: num_tiles * 256 (T_final, C0, C1, C2)
    uint32_t* bucket_count;
    uint32_t* bucket_offsets;
    char* bucket_count_scanning_space;

    static ImageState fromChunk(char*& chunk, size_t N_tiles_256, size_t num_tiles, size_t bucket_scan_sz);
};

struct SampleState {
    float4* Tar; // (T, ar0, ar1, ar2) interleaved per bucket*256

    static SampleState fromChunk(char*& chunk, size_t B);
};

struct BinningState {
    size_t sorting_size;
    uint64_t* point_list_keys_unsorted;
    uint64_t* point_list_keys;
    uint32_t* point_list_unsorted;
    uint32_t* point_list;
    char* list_sorting_space;

    static BinningState fromChunk(char*& chunk, size_t R, size_t sort_sz);
};

__forceinline__ __device__ float ndc2Pix(float v, int S) {
    return ((v + 1.0f) * S - 1.0f) * 0.5f;
}

__forceinline__ __device__ float3 transformPoint4x3(const float3& p, const float* matrix) {
    return {
        matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
        matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
        matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
    };
}

__forceinline__ __device__ float4 transformPoint4x4(const float3& p, const float* matrix) {
    return {
        matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
        matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
        matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
        matrix[3] * p.x + matrix[7] * p.y + matrix[11] * p.z + matrix[15]
    };
}

__forceinline__ __device__ float3 transformVec4x3Transpose(const float3& p, const float* matrix) {
    return {
        matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z,
        matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z,
        matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z,
    };
}

__forceinline__ __device__ float3 dnormvdv(float3 v, float3 dv) {
    float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
    float invsum32 = 1.0f / sqrtf(sum2 * sum2 * sum2);
    float3 res;
    res.x = ((+sum2 - v.x * v.x) * dv.x - v.y * v.x * dv.y - v.z * v.x * dv.z) * invsum32;
    res.y = (-v.x * v.y * dv.x + (sum2 - v.y * v.y) * dv.y - v.z * v.y * dv.z) * invsum32;
    res.z = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
    return res;
}

__forceinline__ __device__ bool in_frustum(
    const float3& p_orig,
    const float* viewmatrix,
    float3& p_view)
{
    p_view = transformPoint4x3(p_orig, viewmatrix);
    return (p_view.z > 0.2f);
}

__device__ inline float2 computeEllipseIntersection(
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

__device__ inline uint32_t processTiles(
    const float4 con_o, const float disc, const float t, const float2 p,
    float2 bbox_min, float2 bbox_max,
    float2 bbox_argmin, float2 bbox_argmax,
    int2 rect_min, int2 rect_max,
    const dim3 grid, const bool isY,
    uint32_t idx, uint32_t off, float depth,
    uint64_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted)
{
    float BLOCK_U = isY ? BLOCK_Y : BLOCK_X;
    float BLOCK_V = isY ? BLOCK_X : BLOCK_Y;

    if (isY) {
        rect_min = {rect_min.y, rect_min.x};
        rect_max = {rect_max.y, rect_max.x};
        bbox_min = {bbox_min.y, bbox_min.x};
        bbox_max = {bbox_max.y, bbox_max.x};
        bbox_argmin = {bbox_argmin.y, bbox_argmin.x};
        bbox_argmax = {bbox_argmax.y, bbox_argmax.x};
    }

    uint32_t tiles_count = 0;
    float2 intersect_min_line;
    float2 intersect_max_line = {bbox_max.y, bbox_min.y};
    float min_line = rect_min.x * BLOCK_U;

    if (bbox_min.x <= min_line) {
        intersect_min_line = computeEllipseIntersection(con_o, disc, t, p, isY, min_line);
    } else {
        intersect_min_line = intersect_max_line;
    }

    for (int u = rect_min.x; u < rect_max.x; ++u) {
        float max_line = min_line + BLOCK_U;
        if (max_line <= bbox_max.x) {
            intersect_max_line = computeEllipseIntersection(con_o, disc, t, p, isY, max_line);
        }

        float ellipse_min = (min_line <= bbox_argmin.y && bbox_argmin.y < max_line)
            ? bbox_min.y : fminf(intersect_min_line.x, intersect_max_line.x);
        float ellipse_max = (min_line <= bbox_argmax.y && bbox_argmax.y < max_line)
            ? bbox_max.y : fmaxf(intersect_min_line.y, intersect_max_line.y);

        int min_tile_v = max(rect_min.y, min(rect_max.y, (int)(ellipse_min / BLOCK_V)));
        int max_tile_v = min(rect_max.y, max(rect_min.y, (int)(ellipse_max / BLOCK_V + 1)));

        if (max_tile_v > min_tile_v) {
            tiles_count += max_tile_v - min_tile_v;
            if (gaussian_keys_unsorted != nullptr) {
                uint32_t depth_bits = __float_as_uint(depth);
                for (int v = min_tile_v; v < max_tile_v; v++) {
                    uint64_t tile_idx = isY ? (u * grid.x + v) : (v * grid.x + u);
                    gaussian_keys_unsorted[off] = (tile_idx << 32) | uint64_t(depth_bits);
                    gaussian_values_unsorted[off] = idx;
                    off++;
                }
            }
        }
        intersect_min_line = intersect_max_line;
        min_line = max_line;
    }
    return tiles_count;
}

__device__ inline uint32_t duplicateToTilesTouched(
    const float2 p, const float4 con_o, const dim3 grid, const float mult,
    uint32_t idx, uint32_t off, float depth,
    uint64_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted)
{
    float disc = con_o.y * con_o.y - con_o.x * con_o.z;
    if (con_o.x <= 0.0f || con_o.z <= 0.0f || disc >= 0.0f || con_o.w < (1.0f / 255.0f)) {
        return 0;
    }

    float t = mult * (2.0f * logf(con_o.w * 255.0f));

    float x_term = sqrtf(-(con_o.y * con_o.y * t) / (disc * con_o.x));
    x_term = (con_o.y < 0.0f) ? x_term : -x_term;
    float y_term = sqrtf(-(con_o.y * con_o.y * t) / (disc * con_o.z));
    y_term = (con_o.y < 0.0f) ? y_term : -y_term;

    float2 bbox_argmin = { p.y - y_term, p.x - x_term };
    float2 bbox_argmax = { p.y + y_term, p.x + x_term };

    float2 bbox_min = {
        computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmin.x).x,
        computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmin.y).x
    };
    float2 bbox_max = {
        computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmax.x).y,
        computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmax.y).y
    };

    int2 rect_min = {
        max(0, min((int)grid.x, (int)(bbox_min.x / BLOCK_X))),
        max(0, min((int)grid.y, (int)(bbox_min.y / BLOCK_Y)))
    };
    int2 rect_max = {
        max(0, min((int)grid.x, (int)(bbox_max.x / BLOCK_X + 1))),
        max(0, min((int)grid.y, (int)(bbox_max.y / BLOCK_Y + 1)))
    };

    int y_span = rect_max.y - rect_min.y;
    int x_span = rect_max.x - rect_min.x;
    if (y_span * x_span == 0) {
        return 0;
    }

    bool isY = y_span < x_span;
    return processTiles(
        con_o, disc, t, p,
        bbox_min, bbox_max,
        bbox_argmin, bbox_argmax,
        rect_min, rect_max,
        grid, isY,
        idx, off, depth,
        gaussian_keys_unsorted,
        gaussian_values_unsorted);
}

} // namespace fastgs
