// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#ifndef FTGS_RASTER_COMMON_CUH
#define FTGS_RASTER_COMMON_CUH

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#define FTGS_BX 16
#define FTGS_BY 16
#define FTGS_BLOCK_SIZE (FTGS_BX * FTGS_BY)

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
    return make_float3(
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]
    );
}

__forceinline__ __device__ float4 transformPoint4x4(const float3& p, const float* m) {
    return make_float4(
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
        m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15]
    );
}

__forceinline__ __device__ float3 transformVec4x3Transpose(const float3& p, const float* m) {
    return make_float3(
        m[0] * p.x + m[1] * p.y + m[2] * p.z,
        m[4] * p.x + m[5] * p.y + m[6] * p.z,
        m[8] * p.x + m[9] * p.y + m[10] * p.z
    );
}

// Column-major 3x3 matching glm::mat3 indexing: m[col][row]
struct Mat3 {
    float c[3][3];
    __device__ __forceinline__ static Mat3 zero() {
        Mat3 r;
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            #pragma unroll
            for (int j = 0; j < 3; ++j) r.c[i][j] = 0.f;
        return r;
    }
    __device__ __forceinline__ Mat3 transpose() const {
        Mat3 r;
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            #pragma unroll
            for (int j = 0; j < 3; ++j) r.c[i][j] = c[j][i];
        return r;
    }
};

__device__ __forceinline__ Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 r;
    #pragma unroll
    for (int col = 0; col < 3; ++col) {
        #pragma unroll
        for (int row = 0; row < 3; ++row) {
            r.c[col][row] = a.c[0][row] * b.c[col][0]
                          + a.c[1][row] * b.c[col][1]
                          + a.c[2][row] * b.c[col][2];
        }
    }
    return r;
}

__device__ __forceinline__ void computeCov3D_f(float3 scale, float4 q, float* cov3D) {
    Mat3 S = Mat3::zero();
    S.c[0][0] = scale.x;
    S.c[1][1] = scale.y;
    S.c[2][2] = scale.z;

    float r = q.x, x = q.y, y = q.z, z = q.w;
    Mat3 R;
    R.c[0][0] = 1.f - 2.f * (y * y + z * z); R.c[0][1] = 2.f * (x * y - r * z);       R.c[0][2] = 2.f * (x * z + r * y);
    R.c[1][0] = 2.f * (x * y + r * z);       R.c[1][1] = 1.f - 2.f * (x * x + z * z); R.c[1][2] = 2.f * (y * z - r * x);
    R.c[2][0] = 2.f * (x * z - r * y);       R.c[2][1] = 2.f * (y * z + r * x);       R.c[2][2] = 1.f - 2.f * (x * x + y * y);

    Mat3 M = mul(S, R);
    Mat3 Sigma = mul(M.transpose(), M);
    cov3D[0] = Sigma.c[0][0];
    cov3D[1] = Sigma.c[0][1];
    cov3D[2] = Sigma.c[0][2];
    cov3D[3] = Sigma.c[1][1];
    cov3D[4] = Sigma.c[1][2];
    cov3D[5] = Sigma.c[2][2];
}

__device__ __forceinline__ float3 computeCov2D_f(
    const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy,
    const float* cov3D, const float* vm
) {
    float3 t = transformPoint4x3(mean, vm);
    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    t.x = fminf(limx, fmaxf(-limx, t.x / t.z)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, t.y / t.z)) * t.z;

    Mat3 J = Mat3::zero();
    float inv_tz = 1.0f / t.z;
    float inv_tz2 = inv_tz * inv_tz;
    J.c[0][0] = focal_x * inv_tz; J.c[0][2] = -(focal_x * t.x) * inv_tz2;
    J.c[1][1] = focal_y * inv_tz; J.c[1][2] = -(focal_y * t.y) * inv_tz2;

    Mat3 W;
    W.c[0][0] = vm[0]; W.c[0][1] = vm[4]; W.c[0][2] = vm[8];
    W.c[1][0] = vm[1]; W.c[1][1] = vm[5]; W.c[1][2] = vm[9];
    W.c[2][0] = vm[2]; W.c[2][1] = vm[6]; W.c[2][2] = vm[10];

    Mat3 T = mul(W, J);
    Mat3 Vrk;
    Vrk.c[0][0] = cov3D[0]; Vrk.c[0][1] = cov3D[1]; Vrk.c[0][2] = cov3D[2];
    Vrk.c[1][0] = cov3D[1]; Vrk.c[1][1] = cov3D[3]; Vrk.c[1][2] = cov3D[4];
    Vrk.c[2][0] = cov3D[2]; Vrk.c[2][1] = cov3D[4]; Vrk.c[2][2] = cov3D[5];

    Mat3 cov = mul(mul(T.transpose(), Vrk.transpose()), T);
    return make_float3(cov.c[0][0] + 0.3f, cov.c[0][1], cov.c[1][1] + 0.3f);
}

__device__ __forceinline__ float2 computeEllipseIntersection(
    const float4 con_o, const float disc, const float t, const float2 p,
    const bool isY, const float coord
) {
    float p_u = isY ? p.y : p.x;
    float p_v = isY ? p.x : p.y;
    float coeff = isY ? con_o.x : con_o.z;
    float h = coord - p_u;
    float sqrt_term = sqrtf(fmaxf(0.f, disc * h * h + t * coeff));
    float inv_c = 1.0f / coeff;
    return make_float2(
        (-con_o.y * h - sqrt_term) * inv_c + p_v,
        (-con_o.y * h + sqrt_term) * inv_c + p_v
    );
}

__device__ __forceinline__ uint32_t processTiles(
    const float4 con_o, const float disc, const float t, const float2 p,
    float2 bbox_min, float2 bbox_max,
    float2 bbox_argmin, float2 bbox_argmax,
    int2 rect_min, int2 rect_max,
    const dim3 grid, const bool isY,
    uint32_t idx, uint32_t off, float depth,
    uint64_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted
) {
    float BLOCK_U = isY ? FTGS_BY : FTGS_BX;
    float BLOCK_V = isY ? FTGS_BX : FTGS_BY;
    if (isY) {
        rect_min = make_int2(rect_min.y, rect_min.x);
        rect_max = make_int2(rect_max.y, rect_max.x);
        bbox_min = make_float2(bbox_min.y, bbox_min.x);
        bbox_max = make_float2(bbox_max.y, bbox_max.x);
        bbox_argmin = make_float2(bbox_argmin.y, bbox_argmin.x);
        bbox_argmax = make_float2(bbox_argmax.y, bbox_argmax.x);
    }

    uint32_t tiles_count = 0;
    float2 intersect_max_line = make_float2(bbox_max.y, bbox_min.y);
    float min_line = rect_min.x * BLOCK_U;
    float2 intersect_min_line = (bbox_min.x <= min_line)
        ? computeEllipseIntersection(con_o, disc, t, p, isY, min_line)
        : intersect_max_line;

    uint32_t depth_bits = __float_as_uint(depth);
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

        if (max_tile_v > min_tile_v) {
            tiles_count += (uint32_t)(max_tile_v - min_tile_v);
            if (gaussian_keys_unsorted != nullptr) {
                for (int v = min_tile_v; v < max_tile_v; ++v) {
                    uint64_t tile_id = isY ? (uint64_t)(u * grid.x + v) : (uint64_t)(v * grid.x + u);
                    gaussian_keys_unsorted[off] = (tile_id << 32) | depth_bits;
                    gaussian_values_unsorted[off] = idx;
                    ++off;
                }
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
    uint32_t* gaussian_values_unsorted
) {
    if (con_o.w < (1.0f / 255.0f)) return 0;
    float disc = con_o.y * con_o.y - con_o.x * con_o.z;
    if (con_o.x <= 0.f || con_o.z <= 0.f || disc >= 0.f) return 0;

    float t = 2.0f * logf(con_o.w * 255.0f) * mult;
    if (t <= 0.f) return 0;

    float inv_neg_disc = -1.0f / disc;
    float x_term = sqrtf(con_o.y * con_o.y * t * inv_neg_disc / con_o.x);
    x_term = (con_o.y < 0.f) ? x_term : -x_term;
    float y_term = sqrtf(con_o.y * con_o.y * t * inv_neg_disc / con_o.z);
    y_term = (con_o.y < 0.f) ? y_term : -y_term;

    float2 bbox_argmin = make_float2(p.y - y_term, p.x - x_term);
    float2 bbox_argmax = make_float2(p.y + y_term, p.x + x_term);

    float2 bbox_min = make_float2(
        computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmin.x).x,
        computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmin.y).x
    );
    float2 bbox_max = make_float2(
        computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmax.x).y,
        computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmax.y).y
    );

    int2 rect_min = make_int2(
        max(0, min((int)grid.x, (int)(bbox_min.x / FTGS_BX))),
        max(0, min((int)grid.y, (int)(bbox_min.y / FTGS_BY)))
    );
    int2 rect_max = make_int2(
        max(0, min((int)grid.x, (int)(bbox_max.x / FTGS_BX + 1))),
        max(0, min((int)grid.y, (int)(bbox_max.y / FTGS_BY + 1)))
    );

    int y_span = rect_max.y - rect_min.y;
    int x_span = rect_max.x - rect_min.x;
    if (y_span <= 0 || x_span <= 0) return 0;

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

#endif
