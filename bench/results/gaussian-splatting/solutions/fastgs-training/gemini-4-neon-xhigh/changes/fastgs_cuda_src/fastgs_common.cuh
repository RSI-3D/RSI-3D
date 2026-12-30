#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#define FASTGS_CHANNELS 3
#define BLOCK_X 16
#define BLOCK_Y 16
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)

// SH constants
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

__forceinline__ __device__ float3 f3_add(float3 a, float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__forceinline__ __device__ float3 f3_sub(float3 a, float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__forceinline__ __device__ float3 f3_mul(float3 a, float s)  { return {a.x * s, a.y * s, a.z * s}; }
__forceinline__ __device__ float  f3_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

__forceinline__ __device__ float ndc2Pix(float v, int S) {
    return ((v + 1.0f) * S - 1.0f) * 0.5f;
}

__forceinline__ __device__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__forceinline__ __device__ uint2 pack_tar_half4(float T, float c0, float c1, float c2) {
    __half2 h0 = __float22half2_rn(make_float2(T, c0));
    __half2 h1 = __float22half2_rn(make_float2(c1, c2));
    uint2 out;
    out.x = *reinterpret_cast<uint32_t*>(&h0);
    out.y = *reinterpret_cast<uint32_t*>(&h1);
    return out;
}

__forceinline__ __device__ float4 unpack_tar_half4(uint2 v) {
    __half2 h0 = *reinterpret_cast<__half2*>(&v.x);
    __half2 h1 = *reinterpret_cast<__half2*>(&v.y);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__forceinline__ __device__ float3 transformPoint4x3(const float3& p, const float* m) {
    return {
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]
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
        m[8] * p.x + m[9] * p.y + m[10] * p.z
    };
}

__forceinline__ __device__ float3 dnormvdv3(float3 v, float3 dv) {
    float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
    float invsum = rsqrtf(sum2);
    float invsum32 = invsum * invsum * invsum;
    float vdv = v.x * dv.x + v.y * dv.y + v.z * dv.z;
    return {
        (sum2 * dv.x - v.x * vdv) * invsum32,
        (sum2 * dv.y - v.y * vdv) * invsum32,
        (sum2 * dv.z - v.z * vdv) * invsum32
    };
}

__forceinline__ __device__ float4 dnormvdv4(float4 v, float4 dv) {
    float sum2 = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    float invsum = rsqrtf(fmaxf(sum2, 1e-24f));
    float invsum32 = invsum * invsum * invsum;
    float vdv = v.x * dv.x + v.y * dv.y + v.z * dv.z + v.w * dv.w;
    return {
        (sum2 * dv.x - v.x * vdv) * invsum32,
        (sum2 * dv.y - v.y * vdv) * invsum32,
        (sum2 * dv.z - v.z * vdv) * invsum32,
        (sum2 * dv.w - v.w * vdv) * invsum32
    };
}

// SNUGBOX + AccuTile helpers (exact match to FastGS / Speedy-Splat)
__device__ __forceinline__ float2 computeEllipseIntersection(
    const float4 con_o, const float disc, const float t, const float2 p,
    const bool isY, const float coord)
{
    float p_u = isY ? p.y : p.x;
    float p_v = isY ? p.x : p.y;
    float coeff = isY ? con_o.x : con_o.z;

    float h = coord - p_u;
    float sqrt_term = sqrtf(fmaxf(0.0f, disc * h * h + t * coeff));
    float inv_coeff = 1.0f / coeff;
    float center = -con_o.y * h * inv_coeff + p_v;
    float delta = sqrt_term * inv_coeff;
    return { center - delta, center + delta };
}

__device__ __forceinline__ uint32_t processTiles(
    const float4 con_o, const float disc, const float t, const float2 p,
    float2 bbox_min, float2 bbox_max,
    float2 bbox_argmin, float2 bbox_argmax,
    int2 rect_min, int2 rect_max,
    const dim3 grid, const bool isY,
    uint32_t idx, uint32_t off, float depth,
    uint64_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted)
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
    float2 intersect_min_line;
    if (bbox_min.x <= min_line) {
        intersect_min_line = computeEllipseIntersection(con_o, disc, t, p, isY, min_line);
    } else {
        intersect_min_line = intersect_max_line;
    }

    uint32_t depth_bits = __float_as_uint(depth);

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

        if (max_tile_v <= min_tile_v) {
            intersect_min_line = intersect_max_line;
            min_line = max_line;
            continue;
        }
        tiles_count += max_tile_v - min_tile_v;
        if (gaussian_keys_unsorted != nullptr) {
            for (int v = min_tile_v; v < max_tile_v; v++) {
                uint64_t key = isY ? ((uint64_t)(u * grid.x + v)) : ((uint64_t)(v * grid.x + u));
                key = (key << 32) | depth_bits;
                gaussian_keys_unsorted[off] = key;
                gaussian_values_unsorted[off] = idx;
                off++;
            }
        }
        intersect_min_line = intersect_max_line;
        min_line = max_line;
    }
    return tiles_count;
}

__device__ __forceinline__ uint32_t duplicateToTilesTouched(
    const float2 p, const float4 con_o, const dim3 grid, const float mult,
    uint32_t idx, uint32_t off, float depth,
    uint64_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted,
    uint64_t* out_rect_pack = nullptr)
{
    float disc = con_o.y * con_o.y - con_o.x * con_o.z;
    if (con_o.x <= 0.0f || con_o.z <= 0.0f || disc >= 0.0f) {
        return 0;
    }
    float op255 = con_o.w * 255.0f;
    if (op255 <= 1.0f) {
        return 0;
    }
    float t = 2.0f * __logf(op255) * mult;
    if (t <= 0.0f) {
        return 0;
    }

    float y2t = -(con_o.y * con_o.y * t) / disc;
    float x_term = sqrtf(fmaxf(0.0f, y2t / con_o.x));
    x_term = (con_o.y < 0.0f) ? x_term : -x_term;
    float y_term = sqrtf(fmaxf(0.0f, y2t / con_o.z));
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
    if (y_span <= 0 || x_span <= 0) {
        return 0;
    }

    if (out_rect_pack != nullptr) {
        *out_rect_pack = ((uint64_t)(uint16_t)rect_min.x)
                       | ((uint64_t)(uint16_t)rect_min.y << 16)
                       | ((uint64_t)(uint16_t)rect_max.x << 32)
                       | ((uint64_t)(uint16_t)rect_max.y << 48);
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
        gaussian_values_unsorted
    );
}

// Host-side buffer layout helpers
template <typename T>
static inline void obtain(char*& chunk, T*& ptr, size_t count, size_t alignment = 128) {
    size_t offset = (reinterpret_cast<uintptr_t>(chunk) + alignment - 1) & ~(alignment - 1);
    ptr = reinterpret_cast<T*>(offset);
    chunk = reinterpret_cast<char*>(ptr + count);
}

struct GeometryState {
    float* depths;
    uint8_t* clamped;   // 1 byte per Gaussian (3 bits!) instead of 3 bools
    float2* means2D;
    float* cov3D;
    float4* conic_opacity;
    float* rgb;
    uint32_t* tiles_touched;
    uint64_t* tile_rects; // packed uint16x4 (rmin_x, rmin_y, rmax_x, rmax_y) for fast rectangular key emit
    uint32_t* point_offsets;
    char* scanning_space;
    size_t scan_size;
};

struct ImageState {
    float* accum_alpha;      // W*H (only needed when bg_nonzero)
    uint32_t* n_contrib;     // W*H
    float* pixel_colors;     // 3*W*H (only needed when bg_nonzero)
    uint2* ranges;           // num_tiles
    uint32_t* max_contrib;   // num_tiles
    uint32_t* bucket_count;  // num_tiles
    uint32_t* bucket_offsets;// num_tiles
    char* bucket_scan_space;
    size_t bucket_scan_size;
};

struct BinningState {
    uint64_t* keys_unsorted;
    uint64_t* keys_sorted;
    uint32_t* vals_unsorted;
    uint32_t* vals_sorted;
    char* sort_space;
    size_t sort_size;
};

struct SampleState {
    uint32_t* bucket_to_tile; // B
    float4* sampled_tar;      // B * BLOCK_SIZE coalesced 128-bit FP32 (T, C0, C1, C2)
};

// Host API declared across .cu translation units
namespace fastgs {

void launchPreprocessForward(
    int P, int D, int M,
    const float* means3D,
    const float* scales_raw,
    const float scale_modifier,
    const float* rotations_raw,
    const float* opacities_raw,
    const float* dc,
    const float* shs,          // SOA layout: (3*M, P)
    const float* viewmatrix,
    const float* projmatrix,
    const float* cam_pos,
    const float mult,
    int W_full, int H_full,
    int crop_x0, int crop_y0,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    int* radii,
    float2* means2D,
    float* depths,
    float* cov3Ds,
    float* rgb,
    float4* conic_opacity,
    uint8_t* clamped,
    dim3 grid,
    uint32_t* tiles_touched,
    uint64_t* tile_rects,
    cudaStream_t stream);

void launchDuplicateWithKeys(
    int P, float mult,
    const float2* means2D,
    const float* depths,
    const uint32_t* offsets,
    uint64_t* keys_unsorted,
    uint32_t* vals_unsorted,
    const float4* conic_opacity,
    const uint32_t* tiles_touched,
    const uint64_t* tile_rects,
    dim3 grid,
    cudaStream_t stream);

void launchIdentifyTileRanges(
    int L, const uint64_t* keys_sorted, uint2* ranges, cudaStream_t stream);

void launchPerTileBucketCount(
    int num_tiles, const uint2* ranges, uint32_t* bucket_count, cudaStream_t stream);

void launchRenderForward(
    dim3 tile_grid, dim3 block,
    const uint2* ranges,
    const uint32_t* point_list,
    const uint32_t* bucket_offsets,
    uint32_t* bucket_to_tile,
    float4* sampled_tar,
    int W, int H,
    const float2* means2D,
    const float* rgb,
    const float4* conic_opacity,
    float* final_T,
    uint32_t* n_contrib,
    uint32_t* max_contrib,
    float* pixel_colors,
    const float* bg_color,
    float* out_color,
    bool save_for_backward,
    bool bg_nonzero,
    cudaStream_t stream);

void launchCountMetric(
    dim3 tile_grid, dim3 block,
    const uint2* ranges,
    const uint32_t* point_list,
    int W, int H,
    const float2* means2D,
    const float4* conic_opacity,
    const uint32_t* max_contrib,
    const uint8_t* metric_map,
    int* metric_count,
    cudaStream_t stream);

void launchRenderBackward(
    int W, int H, int W_full, int H_full, int B,
    const uint2* ranges,
    const uint32_t* point_list,
    const uint32_t* bucket_offsets,
    const uint32_t* bucket_to_tile,
    const float4* sampled_tar,
    const float* bg_color,
    const float2* means2D,
    const float4* conic_opacity,
    const float* rgb,
    const float* final_T,
    const uint32_t* n_contrib,
    const uint32_t* max_contrib,
    const float* pixel_colors,
    const float* dL_dpix,
    float4* dL_dmean2D,
    float4* dL_dconic,
    float* dL_dopacity,
    float* dL_dcolor,
    bool need_abs_grad,
    bool bg_nonzero,
    cudaStream_t stream);

void launchFusedBackwardPreprocess(
    int P, int D, int M,
    const float* means3D,
    const int* radii,
    const float* dc,
    const float* shs,          // SOA layout: (3*M, P)
    const uint8_t* clamped,
    const float* scales_raw,
    const float* rotations_raw,
    float scale_modifier,
    const float* cov3Ds,
    const float4* conic_opacity,
    const float* viewmatrix,
    const float* projmatrix,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    const float* campos,
    const float4* dL_dmean2D,
    const float4* dL_dconic,
    const float* dL_dopacity,
    const float* dL_dcolor,
    float* grad_xyz,
    float* grad_dc,
    float* grad_sh,            // SOA layout: (3*M, P)
    float* grad_scales_raw,
    float* grad_rotations_raw,
    float* grad_opacity_raw,
    bool record_stats,
    float stat_scale,
    float sh_grad_scale,
    bool skip_sh_pos_grad,
    float* max_radii2D,
    float* xyz_grad_accum,
    float* xyz_grad_accum_abs,
    float* denom,
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

void launchAdamSingleTensor(
    int P, int M_dim,
    float* param, float* grad, float* m, float* v,
    float lr, float b1, float b2, float eps,
    float inv_bc1, float inv_sqrt_bc2,
    const int* radii_opt,
    cudaStream_t stream);

struct ForwardResult {
    int num_rendered;
    int num_tiles;
};

ForwardResult runForward(
    int P, int D, int M,
    const float* bg,
    int W, int H,
    int W_full, int H_full,
    int crop_x0, int crop_y0,
    const float* means3D,
    const float* dc,
    const float* shs,
    const float* opacities_raw,
    const float* scales_raw,
    float scale_modifier,
    const float* rotations_raw,
    const float* viewmatrix,
    const float* projmatrix,
    const float* campos,
    float mult,
    float tan_fovx, float tan_fovy,
    float* out_color,
    int* radii,
    bool save_for_backward,
    bool bg_nonzero,
    cudaStream_t stream);

void runBackward(
    int P, int D, int M,
    const float* bg,
    int W, int H,
    int W_full, int H_full,
    const float* means3D,
    const float* dc,
    const float* shs,
    const float* scales_raw,
    float scale_modifier,
    const float* rotations_raw,
    const float* viewmatrix,
    const float* projmatrix,
    const float* campos,
    float tan_fovx, float tan_fovy,
    const int* radii,
    const float* out_color,
    const float* dL_dpix,
    float* grad_xyz,
    float* grad_dc,
    float* grad_sh,
    float* grad_scales_raw,
    float* grad_rotations_raw,
    float* grad_opacity_raw,
    bool record_stats,
    bool bg_nonzero,
    float sh_grad_scale,
    bool skip_sh_pos_grad,
    float* max_radii2D,
    float* xyz_grad_accum,
    float* xyz_grad_accum_abs,
    float* denom,
    cudaStream_t stream);

float runSinglePassMetricScore(
    int P, int D, int M,
    const float* bg,
    int W, int H,
    const float* means3D,
    const float* dc,
    const float* shs,
    const float* opacities_raw,
    const float* scales_raw,
    float scale_modifier,
    const float* rotations_raw,
    const float* viewmatrix,
    const float* projmatrix,
    const float* campos,
    float mult,
    float tan_fovx, float tan_fovy,
    const float* gt_image,
    float loss_thresh,
    int* metric_count,
    bool bg_nonzero,
    cudaStream_t stream);

void runFusedL1SSIMBackward(
    int H, int W,
    int H_full, int W_full,
    int crop_x0, int crop_y0,
    float lambda_dssim,
    const float* img1,
    const float* img2,
    float* dL_dimg1,
    cudaStream_t stream);

} // namespace fastgs
