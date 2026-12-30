#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_X 16
#define BLOCK_Y 16
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#define RASTER_CHANNELS 3

__device__ __constant__ float SH_C0 = 0.28209479177387814f;
__device__ __constant__ float SH_C1 = 0.4886025119029199f;
__device__ __constant__ float SH_C2[5] = {
    1.0925484305920792f,
    -1.0925484305920792f,
    0.31539156525252005f,
    -1.0925484305920792f,
    0.5462742152960396f
};
__device__ __constant__ float SH_C3[7] = {
    -0.5900435899266435f,
    2.890611442640554f,
    -0.4570457994644658f,
    0.3731763325901154f,
    -0.4570457994644658f,
    1.445305721320277f,
    -0.5900435899266435f
};

__forceinline__ __device__ float ndc2Pix(float v, int S) {
    return ((v + 1.0f) * S - 1.0f) * 0.5f;
}

__forceinline__ __device__ float3 transformPoint4x3(const float3& p, const float* m) {
    return {
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
    };
}

__forceinline__ __device__ float4 transformPoint4x4(const float3& p, const float* m) {
    return {
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
        m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15]
    };
}

__forceinline__ __device__ float3 transformVec4x3Transpose(const float3& p, const float* m) {
    return {
        m[0] * p.x + m[1] * p.y + m[2] * p.z,
        m[4] * p.x + m[5] * p.y + m[6] * p.z,
        m[8] * p.x + m[9] * p.y + m[10] * p.z,
    };
}

__forceinline__ __device__ float3 dnormvdv3(float3 v, float3 dv) {
    float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
    float inv_len = rsqrtf(sum2);
    float invsum32 = inv_len * inv_len * inv_len;
    float vd = v.x * dv.x + v.y * dv.y + v.z * dv.z;
    return {
        (sum2 * dv.x - v.x * vd) * invsum32,
        (sum2 * dv.y - v.y * vd) * invsum32,
        (sum2 * dv.z - v.z * vd) * invsum32
    };
}

__forceinline__ __device__ uint32_t encodeDepthBits(float depth, int depth_bits) {
    uint32_t db = __float_as_uint(depth);
    db = min(max(db, 0x3E000000u), 0x4DFFFFFFu) - 0x3E000000u;
    return db >> (28 - depth_bits);
}

__forceinline__ __device__ float2 computeEllipseIntersection(
    const float4 con_o, const float disc, const float t, const float2 p,
    const bool isY, const float coord)
{
    float p_u = isY ? p.y : p.x;
    float p_v = isY ? p.x : p.y;
    float coeff = isY ? con_o.x : con_o.z;
    float h = coord - p_u;
    float sqrt_term = sqrtf(fmaxf(0.0f, disc * h * h + t * coeff));
    float inv_coeff = 1.0f / coeff;
    return {
        (-con_o.y * h - sqrt_term) * inv_coeff + p_v,
        (-con_o.y * h + sqrt_term) * inv_coeff + p_v
    };
}

template<typename KeyT, bool USE_U32>
__forceinline__ __device__ uint32_t processTilesT(
    const float4 con_o, const float disc, const float t, const float2 p,
    float2 bbox_min, float2 bbox_max,
    float2 bbox_argmin, float2 bbox_argmax,
    int2 rect_min, int2 rect_max,
    const dim3 grid, const bool isY,
    uint32_t idx, uint32_t off, float depth, int depth_bits,
    KeyT* keys_out, uint32_t* vals_out)
{
    float BLOCK_U = isY ? (float)BLOCK_Y : (float)BLOCK_X;
    float BLOCK_V = isY ? (float)BLOCK_X : (float)BLOCK_Y;

    if (isY) {
        rect_min = {rect_min.y, rect_min.x};
        rect_max = {rect_max.y, rect_max.x};
        bbox_min = {bbox_min.y, bbox_min.x};
        bbox_max = {bbox_max.y, bbox_max.x};
        bbox_argmin = {bbox_argmin.y, bbox_argmin.x};
        bbox_argmax = {bbox_argmax.y, bbox_argmax.x};
    }

    uint32_t tiles_count = 0;
    float2 intersect_max_line = {bbox_max.y, bbox_min.y};
    float min_line = rect_min.x * BLOCK_U;
    float2 intersect_min_line = (bbox_min.x <= min_line)
        ? computeEllipseIntersection(con_o, disc, t, p, isY, min_line)
        : intersect_max_line;

    uint32_t dkey = USE_U32 ? encodeDepthBits(depth, depth_bits) : __float_as_uint(depth);

    for (int u = rect_min.x; u < rect_max.x; ++u) {
        float max_line = min_line + BLOCK_U;
        if (max_line <= bbox_max.x) {
            intersect_max_line = computeEllipseIntersection(con_o, disc, t, p, isY, max_line);
        }
        float ellipse_min = (min_line <= bbox_argmin.y && bbox_argmin.y < max_line)
            ? bbox_min.y
            : fminf(intersect_min_line.x, intersect_max_line.x);
        float ellipse_max = (min_line <= bbox_argmax.y && bbox_argmax.y < max_line)
            ? bbox_max.y
            : fmaxf(intersect_min_line.y, intersect_max_line.y);

        int min_tile_v = max(rect_min.y, min(rect_max.y, (int)(ellipse_min / BLOCK_V)));
        int max_tile_v = min(rect_max.y, max(rect_min.y, (int)(ellipse_max / BLOCK_V + 1)));
        if (max_tile_v <= min_tile_v) {
            intersect_min_line = intersect_max_line;
            min_line = max_line;
            continue;
        }
        tiles_count += (uint32_t)(max_tile_v - min_tile_v);
        if (keys_out != nullptr) {
            for (int v = min_tile_v; v < max_tile_v; ++v) {
                uint32_t tile_id = isY ? (uint32_t)(u * (int)grid.x + v) : (uint32_t)(v * (int)grid.x + u);
                if constexpr (USE_U32) {
                    keys_out[off] = (tile_id << depth_bits) | dkey;
                } else {
                    keys_out[off] = (uint64_t(tile_id) << 32) | uint64_t(dkey);
                }
                vals_out[off] = idx;
                ++off;
            }
        }
        intersect_min_line = intersect_max_line;
        min_line = max_line;
    }
    return tiles_count;
}

template<typename KeyT, bool USE_U32>
__forceinline__ __device__ uint32_t duplicateToTilesTouchedT(
    const float2 p, const float4 con_o, const dim3 grid, const float mult,
    uint32_t idx, uint32_t off, float depth, int depth_bits,
    KeyT* keys_out, uint32_t* vals_out)
{
    float disc = con_o.y * con_o.y - con_o.x * con_o.z;
    if (con_o.x <= 0.0f || con_o.z <= 0.0f || disc >= 0.0f) {
        return 0;
    }
    float t = 2.0f * logf(con_o.w * 255.0f) * mult;
    if (t <= 0.0f) {
        return 0;
    }
    float oy2t = -(con_o.y * con_o.y * t) / disc;
    float x_term = sqrtf(fmaxf(0.0f, oy2t / con_o.x));
    float y_term = sqrtf(fmaxf(0.0f, oy2t / con_o.z));
    if (con_o.y >= 0.0f) {
        x_term = -x_term;
        y_term = -y_term;
    }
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
    if (y_span <= 0 || x_span <= 0) {
        return 0;
    }
    bool isY = y_span < x_span;
    return processTilesT<KeyT, USE_U32>(
        con_o, disc, t, p, bbox_min, bbox_max, bbox_argmin, bbox_argmax,
        rect_min, rect_max, grid, isY, idx, off, depth, depth_bits, keys_out, vals_out);
}
