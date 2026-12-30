#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <vector>

#ifndef SF_BLOCK_X
#define SF_BLOCK_X 16
#endif
#ifndef SF_BLOCK_Y
#define SF_BLOCK_Y 16
#endif
#define SF_BLOCK_SIZE (SF_BLOCK_X * SF_BLOCK_Y)

static constexpr int F_DIM = 32;
static constexpr int H_DIM = 32;
static constexpr int IN_DIM = 35;
static constexpr int IN_PAD = 36;
static constexpr int K_OFF = 10;
static constexpr int N_OP_PAD = 48;
static constexpr int N_COL_PAD = 48;
static constexpr int N_COV_PAD = 72;
static constexpr int N_H_ALL = 96;
static constexpr float OP_THRESH = 1.0f / 255.0f;
static constexpr size_t LT_WS_BYTES = 32 * 1024 * 1024;
static constexpr int NUM_M_BUCKETS = 4; // [<=64K, <=128K, <=256K, >256K]

struct CamParams {
    const float* vm;
    const float* pm;
    const float* cc;
    int W, H;
    int grid_x, grid_y;
    float tan_fovx, tan_fovy;
    float focal_x, focal_y;
    float scale_modifier;
    const float* bg;
};

struct LtAlgoCache {
    cublasLtMatmulAlgo_t w1;
    cublasLtMatmulAlgo_t op;
    cublasLtMatmulAlgo_t col;
    cublasLtMatmulAlgo_t cov;
    bool valid;
};

struct ModelState {
    int N;
    int feat_dim;
    int k_off;
    int hidden_dim;

    // Raw/precomputed model tensors
    const float* anchor_xyz;
    const float* anchor_feat;
    const float* anchor_offset;
    float* anchor_scaling;         // [N, 6] = exp(_scaling)
    float* anchor_cov3D;           // [N, 6] precomputed cov3D for prefilter

    // cuBLASLt state and padded weights
    cublasLtHandle_t lt;
    void* lt_ws;
    float* d_w1_all;               // [96, 36]
    float* d_b1_all;               // [96]
    float* d_w2_op;                // [48, 32]
    float* d_b2_op;                // [48]
    float* d_w2_col;               // [48, 32]
    float* d_b2_col;               // [48]
    float* d_w2_cov;               // [72, 32]
    float* d_b2_cov;               // [72]
    LtAlgoCache algos[NUM_M_BUCKETS];

    // Persistent scratch buffers for prefilter
    int cap_N;
    uint8_t* vis_mask;
    int* vis_indices;
    int* d_num_vis;
    void* select_temp;
    size_t select_temp_bytes;

    // Per-frame MLP activation buffers sized to cap_M
    int cap_M;
    float* x36;                    // [cap_M, 36]
    float* h_all;                  // [cap_M, 96]
    float* op_raw;                 // [cap_M, 48]
    float* col_raw;                // [cap_M, 48]
    float* cov_raw;                // [cap_M, 72]

    // Per-frame Gaussian state sized to cap_G
    int cap_G;
    float2* means2D;
    float* depths;
    float4* conic_opacity;
    float* colors;
    uint32_t* tiles_touched;
    uint32_t* point_offsets;
    uint16_t* rect_bounds;
    float* log_thresh;
    void* scan_temp;
    size_t scan_temp_bytes;

    // Binning state sized to cap_R
    int cap_R;
    uint64_t* keys_unsorted;
    uint64_t* keys_sorted;
    uint32_t* vals_unsorted;
    uint32_t* vals_sorted;
    void* sort_temp;
    size_t sort_temp_bytes;

    // Tile ranges sized to cap_T
    int cap_T;
    uint2* ranges;

    // Pinned host integers
    int* h_num_vis_pinned;
    int* h_num_rendered_pinned;

    // Reuse compacted vis_indices within the exact same camera call
    uint64_t last_vis_mask_ptr;
    int last_num_vis;
    bool has_last_vis;
};

__forceinline__ __device__ float3 xform4x3(const float3 p, const float* __restrict__ m) {
    return make_float3(
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]);
}

__forceinline__ __device__ float4 xform4x4(const float3 p, const float* __restrict__ m) {
    return make_float4(
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
        m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15]);
}

__forceinline__ __device__ float ndc2pix(float v, int S) {
    return ((v + 1.0f) * (float)S - 1.0f) * 0.5f;
}

__forceinline__ __device__ void get_rect_box(const float2 p, int max_radius, uint2& rmin, uint2& rmax, int gx, int gy) {
    rmin.x = (uint32_t)min(gx, max(0, (int)((p.x - max_radius) / SF_BLOCK_X)));
    rmin.y = (uint32_t)min(gy, max(0, (int)((p.y - max_radius) / SF_BLOCK_Y)));
    rmax.x = (uint32_t)min(gx, max(0, (int)((p.x + max_radius + SF_BLOCK_X - 1) / SF_BLOCK_X)));
    rmax.y = (uint32_t)min(gy, max(0, (int)((p.y + max_radius + SF_BLOCK_Y - 1) / SF_BLOCK_Y)));
}

__forceinline__ __device__ void get_rect_xy(
    const float2 p, float rx, float ry, int max_radius,
    uint2& rmin, uint2& rmax, int gx, int gy)
{
    float ex = fminf(rx, (float)max_radius) + 1e-2f;
    float ey = fminf(ry, (float)max_radius) + 1e-2f;
    rmin.x = (uint32_t)min(gx, max(0, (int)floorf((p.x - ex) / SF_BLOCK_X)));
    rmin.y = (uint32_t)min(gy, max(0, (int)floorf((p.y - ey) / SF_BLOCK_Y)));
    rmax.x = (uint32_t)min(gx, max(0, (int)floorf((p.x + ex + SF_BLOCK_X - 1.0f) / SF_BLOCK_X) + 1));
    rmax.y = (uint32_t)min(gy, max(0, (int)floorf((p.y + ey + SF_BLOCK_Y - 1.0f) / SF_BLOCK_Y) + 1));
    uint2 omin, omax;
    get_rect_box(p, max_radius, omin, omax, gx, gy);
    rmin.x = max(rmin.x, omin.x);
    rmin.y = max(rmin.y, omin.y);
    rmax.x = min(rmax.x, omax.x);
    rmax.y = min(rmax.y, omax.y);
}

__noinline__ __device__ bool ellipse_intersects_box(
    float a, float b, float c, float T, float x0, float x1, float y0, float y1)
{
    if (x0 <= 0.0f && 0.0f <= x1 && y0 <= 0.0f && 0.0f <= y1) return true;
    float inv_a = __fdiv_rn(1.0f, a);
    float inv_c = __fdiv_rn(1.0f, c);
    float t_eps = __fadd_rn(T, 1e-3f);

    float y_at_x0 = fminf(y1, fmaxf(y0, __fmul_rn(__fmul_rn(-b, x0), inv_c)));
    float q0 = __fadd_rn(__fmul_rn(0.5f, __fadd_rn(__fmul_rn(a, __fmul_rn(x0, x0)), __fmul_rn(c, __fmul_rn(y_at_x0, y_at_x0)))), __fmul_rn(__fmul_rn(b, x0), y_at_x0));
    if (q0 <= t_eps) return true;

    float y_at_x1 = fminf(y1, fmaxf(y0, __fmul_rn(__fmul_rn(-b, x1), inv_c)));
    float q1 = __fadd_rn(__fmul_rn(0.5f, __fadd_rn(__fmul_rn(a, __fmul_rn(x1, x1)), __fmul_rn(c, __fmul_rn(y_at_x1, y_at_x1)))), __fmul_rn(__fmul_rn(b, x1), y_at_x1));
    if (q1 <= t_eps) return true;

    float x_at_y0 = fminf(x1, fmaxf(x0, __fmul_rn(__fmul_rn(-b, y0), inv_a)));
    float q2 = __fadd_rn(__fmul_rn(0.5f, __fadd_rn(__fmul_rn(a, __fmul_rn(x_at_y0, x_at_y0)), __fmul_rn(c, __fmul_rn(y0, y0)))), __fmul_rn(__fmul_rn(b, x_at_y0), y0));
    if (q2 <= t_eps) return true;

    float x_at_y1 = fminf(x1, fmaxf(x0, __fmul_rn(__fmul_rn(-b, y1), inv_a)));
    float q3 = __fadd_rn(__fmul_rn(0.5f, __fadd_rn(__fmul_rn(a, __fmul_rn(x_at_y1, x_at_y1)), __fmul_rn(c, __fmul_rn(y1, y1)))), __fmul_rn(__fmul_rn(b, x_at_y1), y1));
    if (q3 <= t_eps) return true;

    return false;
}

__forceinline__ __device__ float3 compute_cov2d_inline(
    const float3 t_in, float fx, float fy, float tan_fovx, float tan_fovy,
    const float* __restrict__ cov3D, const float* __restrict__ vm)
{
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    float inv_tz = 1.0f / t_in.z;
    float txtz = t_in.x * inv_tz;
    float tytz = t_in.y * inv_tz;
    float tx = fminf(limx, fmaxf(-limx, txtz)) * t_in.z;
    float ty = fminf(limy, fmaxf(-limy, tytz)) * t_in.z;
    float inv_tz2 = inv_tz * inv_tz;

    float j00 = fx * inv_tz;
    float j20 = -(fx * tx) * inv_tz2;
    float j11 = fy * inv_tz;
    float j21 = -(fy * ty) * inv_tz2;

    float t00 = j00 * vm[0] + j20 * vm[2];
    float t01 = j00 * vm[4] + j20 * vm[6];
    float t02 = j00 * vm[8] + j20 * vm[10];

    float t10 = j11 * vm[1] + j21 * vm[2];
    float t11 = j11 * vm[5] + j21 * vm[6];
    float t12 = j11 * vm[9] + j21 * vm[10];

    float c00 = cov3D[0], c01 = cov3D[1], c02 = cov3D[2];
    float c11 = cov3D[3], c12 = cov3D[4], c22 = cov3D[5];

    float v00 = c00 * t00 + c01 * t01 + c02 * t02;
    float v01 = c01 * t00 + c11 * t01 + c12 * t02;
    float v02 = c02 * t00 + c12 * t01 + c22 * t02;

    float v10 = c00 * t10 + c01 * t11 + c02 * t12;
    float v11 = c01 * t10 + c11 * t11 + c12 * t12;
    float v12 = c02 * t10 + c12 * t11 + c22 * t12;

    float cov_xx = t00 * v00 + t01 * v01 + t02 * v02 + 0.3f;
    float cov_xy = t00 * v10 + t01 * v11 + t02 * v12;
    float cov_yy = t10 * v10 + t11 * v11 + t12 * v12 + 0.3f;
    return make_float3(cov_xx, cov_xy, cov_yy);
}

__forceinline__ __device__ void compute_cov3d_vals(
    float sx, float sy, float sz, float mod, float r, float x, float y, float z, float out[6])
{
    float s0 = mod * sx;
    float s1 = mod * sy;
    float s2 = mod * sz;
    float s0_2 = s0 * s0;
    float s1_2 = s1 * s1;
    float s2_2 = s2 * s2;

    float r00 = 1.0f - 2.0f * (y * y + z * z);
    float r01 = 2.0f * (x * y - r * z);
    float r02 = 2.0f * (x * z + r * y);

    float r10 = 2.0f * (x * y + r * z);
    float r11 = 1.0f - 2.0f * (x * x + z * z);
    float r12 = 2.0f * (y * z - r * x);

    float r20 = 2.0f * (x * z - r * y);
    float r21 = 2.0f * (y * z + r * x);
    float r22 = 1.0f - 2.0f * (x * x + y * y);

    out[0] = s0_2 * r00 * r00 + s1_2 * r01 * r01 + s2_2 * r02 * r02;
    out[1] = s0_2 * r00 * r10 + s1_2 * r01 * r11 + s2_2 * r02 * r12;
    out[2] = s0_2 * r00 * r20 + s1_2 * r01 * r21 + s2_2 * r02 * r22;
    out[3] = s0_2 * r10 * r10 + s1_2 * r11 * r11 + s2_2 * r12 * r12;
    out[4] = s0_2 * r10 * r20 + s1_2 * r11 * r21 + s2_2 * r12 * r22;
    out[5] = s0_2 * r20 * r20 + s1_2 * r21 * r21 + s2_2 * r22 * r22;
}

__global__ void precompute_anchor_kernel(
    int N,
    const float* __restrict__ raw_scaling,
    const float* __restrict__ raw_rot,
    float* __restrict__ out_scaling,
    float* __restrict__ out_cov3D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float s[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        s[i] = expf(raw_scaling[idx * 6 + i]);
        out_scaling[idx * 6 + i] = s[i];
    }
    float r = raw_rot[idx * 4 + 0];
    float x = raw_rot[idx * 4 + 1];
    float y = raw_rot[idx * 4 + 2];
    float z = raw_rot[idx * 4 + 3];
    float inv_n = 1.0f / fmaxf(sqrtf(r * r + x * x + y * y + z * z), 1e-12f);
    r *= inv_n; x *= inv_n; y *= inv_n; z *= inv_n;

    float cov[6];
    compute_cov3d_vals(s[0], s[1], s[2], 1.0f, r, x, y, z, cov);
    #pragma unroll
    for (int i = 0; i < 6; ++i) out_cov3D[idx * 6 + i] = cov[i];
}

__global__ void prefilter_voxel_kernel(
    int N,
    const float* __restrict__ anchor_xyz,
    const float* __restrict__ anchor_cov3D,
    CamParams cam,
    uint8_t* __restrict__ out_vis)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float3 p = make_float3(anchor_xyz[idx * 3 + 0], anchor_xyz[idx * 3 + 1], anchor_xyz[idx * 3 + 2]);
    float3 p_view = xform4x3(p, cam.vm);
    if (p_view.z <= 0.2f) {
        out_vis[idx] = 0;
        return;
    }
    const float* cov3D = anchor_cov3D + idx * 6;
    float3 cov = compute_cov2d_inline(p_view, cam.focal_x, cam.focal_y, cam.tan_fovx, cam.tan_fovy, cov3D, cam.vm);
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) {
        out_vis[idx] = 0;
        return;
    }
    float4 p_hom = xform4x4(p, cam.pm);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float2 p_image = make_float2(ndc2pix(p_hom.x * p_w, cam.W), ndc2pix(p_hom.y * p_w, cam.H));
    float mid = 0.5f * (cov.x + cov.z);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(mid + disc, mid - disc)));
    uint2 rmin, rmax;
    get_rect_box(p_image, my_radius, rmin, rmax, cam.grid_x, cam.grid_y);
    out_vis[idx] = ((rmax.x - rmin.x) * (rmax.y - rmin.y) > 0) ? 1 : 0;
}

__global__ void prefilter_voxel_scaled_kernel(
    int N,
    const float* __restrict__ anchor_xyz,
    const float* __restrict__ anchor_cov3D,
    CamParams cam,
    float mod2,
    uint8_t* __restrict__ out_vis)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float3 p = make_float3(anchor_xyz[idx * 3 + 0], anchor_xyz[idx * 3 + 1], anchor_xyz[idx * 3 + 2]);
    float3 p_view = xform4x3(p, cam.vm);
    if (p_view.z <= 0.2f) {
        out_vis[idx] = 0;
        return;
    }
    float cov3D[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) cov3D[i] = anchor_cov3D[idx * 6 + i] * mod2;
    float3 cov = compute_cov2d_inline(p_view, cam.focal_x, cam.focal_y, cam.tan_fovx, cam.tan_fovy, cov3D, cam.vm);
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) {
        out_vis[idx] = 0;
        return;
    }
    float4 p_hom = xform4x4(p, cam.pm);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float2 p_image = make_float2(ndc2pix(p_hom.x * p_w, cam.W), ndc2pix(p_hom.y * p_w, cam.H));
    float mid = 0.5f * (cov.x + cov.z);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(mid + disc, mid - disc)));
    uint2 rmin, rmax;
    get_rect_box(p_image, my_radius, rmin, rmax, cam.grid_x, cam.grid_y);
    out_vis[idx] = ((rmax.x - rmin.x) * (rmax.y - rmin.y) > 0) ? 1 : 0;
}

// Build aligned [num_vis, 36] input matrix for cuBLASLt W1:
// columns 0..31 = anchor_feat, 32..34 = normalized (anchor - cc), 35 = 0.0f
// 1 warp (32 lanes) per anchor for coalesced float4/32-lane load/store of feat!
__global__ void build_input_x36_kernel(
    int num_vis,
    const int* __restrict__ vis_indices,
    const float* __restrict__ anchor_xyz,
    const float* __restrict__ anchor_feat,
    const float* __restrict__ cc,
    float* __restrict__ out_x36)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= num_vis) return;

    int a_idx = vis_indices[warp_id];
    float* dst = out_x36 + (size_t)warp_id * IN_PAD;
    dst[lane] = anchor_feat[(size_t)a_idx * F_DIM + lane];

    if (lane == 0) {
        float vx = anchor_xyz[(size_t)a_idx * 3 + 0] - cc[0];
        float vy = anchor_xyz[(size_t)a_idx * 3 + 1] - cc[1];
        float vz = anchor_xyz[(size_t)a_idx * 3 + 2] - cc[2];
        float d = sqrtf(vx * vx + vy * vy + vz * vz);
        dst[32] = vx / d;
        dst[33] = vy / d;
        dst[34] = vz / d;
        dst[35] = 0.0f;
    }
}

// 1 thread per candidate Gaussian slot (num_vis * K_OFF).
// Zero shared mem, zero shfl, instant early exit on op < 1/255!
__global__ void postproc_preprocess_kernel(
    int P,
    const int* __restrict__ vis_indices,
    const float* __restrict__ anchor_xyz,
    const float* __restrict__ anchor_offset,
    const float* __restrict__ anchor_scaling,
    const float* __restrict__ op_raw,
    const float* __restrict__ cov_raw,
    const float* __restrict__ col_raw,
    CamParams cam,
    float2* __restrict__ out_means2D,
    float* __restrict__ out_depths,
    float4* __restrict__ out_conic_opacity,
    float* __restrict__ out_colors,
    uint32_t* __restrict__ out_tiles_touched,
    uint16_t* __restrict__ out_rect_bounds,
    float* __restrict__ out_log_thresh)
{
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= P) return;

    int vis_pos = slot / K_OFF;
    int o = slot - vis_pos * K_OFF;

    float op_val = tanhf(op_raw[(size_t)vis_pos * N_OP_PAD + o]);
    if (op_val < OP_THRESH) {
        out_tiles_touched[slot] = 0u;
        return;
    }

    int a_idx = vis_indices[vis_pos];
    const float* sc_ptr = anchor_scaling + (size_t)a_idx * 6;
    const float* off_ptr = anchor_offset + ((size_t)a_idx * K_OFF + o) * 3;
    const float* a_ptr = anchor_xyz + (size_t)a_idx * 3;
    float3 p = make_float3(
        a_ptr[0] + off_ptr[0] * sc_ptr[0],
        a_ptr[1] + off_ptr[1] * sc_ptr[1],
        a_ptr[2] + off_ptr[2] * sc_ptr[2]);

    float3 p_view = xform4x3(p, cam.vm);
    if (p_view.z <= 0.2f) {
        out_tiles_touched[slot] = 0u;
        return;
    }

    const float* cv = cov_raw + (size_t)vis_pos * N_COV_PAD + o * 7;
    float sc0 = sc_ptr[3] * (1.0f / (1.0f + expf(-cv[0])));
    float sc1 = sc_ptr[4] * (1.0f / (1.0f + expf(-cv[1])));
    float sc2 = sc_ptr[5] * (1.0f / (1.0f + expf(-cv[2])));
    float q0 = cv[3], q1 = cv[4], q2 = cv[5], q3 = cv[6];
    float qn = fmaxf(sqrtf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3), 1e-12f);
    q0 /= qn; q1 /= qn; q2 /= qn; q3 /= qn;

    float cov3D[6];
    compute_cov3d_vals(sc0, sc1, sc2, cam.scale_modifier, q0, q1, q2, q3, cov3D);
    float3 cov = compute_cov2d_inline(p_view, cam.focal_x, cam.focal_y, cam.tan_fovx, cam.tan_fovy, cov3D, cam.vm);
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det <= 0.0f) {
        out_tiles_touched[slot] = 0u;
        return;
    }

    float inv_det = 1.0f / det;
    float con_x = cov.z * inv_det;
    float con_y = -cov.y * inv_det;
    float con_z = cov.x * inv_det;

    float mid = 0.5f * (cov.x + cov.z);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(mid + disc, mid - disc)));

    float4 p_hom = xform4x4(p, cam.pm);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float2 p_img = make_float2(ndc2pix(p_hom.x * p_w, cam.W), ndc2pix(p_hom.y * p_w, cam.H));

    float log_t = logf(255.0f * op_val);
    float T_pow = 2.0f * log_t;
    float rx = sqrtf(fmaxf(0.0f, T_pow * cov.x));
    float ry = sqrtf(fmaxf(0.0f, T_pow * cov.z));

    uint2 rmin, rmax;
    get_rect_xy(p_img, rx, ry, my_radius, rmin, rmax, cam.grid_x, cam.grid_y);
    uint32_t nt = 0u;
    if (rmax.x > rmin.x && rmax.y > rmin.y) {
        int rw = (int)(rmax.x - rmin.x);
        int rh = (int)(rmax.y - rmin.y);
        if (rw * rh == 1) {
            float x0 = (float)(rmin.x * SF_BLOCK_X) - p_img.x;
            float x1 = (float)(min((int)((rmin.x + 1) * SF_BLOCK_X - 1), cam.W - 1)) - p_img.x;
            float y0 = (float)(rmin.y * SF_BLOCK_Y) - p_img.y;
            float y1 = (float)(min((int)((rmin.y + 1) * SF_BLOCK_Y - 1), cam.H - 1)) - p_img.y;
            if (ellipse_intersects_box(con_x, con_y, con_z, log_t, x0, x1, y0, y1)) nt = 1u;
        } else if (rw * rh > 256) {
            nt = (uint32_t)(rw * rh);
        } else {
            uint32_t tx_lo = rmax.x, ty_lo = rmax.y, tx_hi = rmin.x, ty_hi = rmin.y;
            for (uint32_t ty = rmin.y; ty < rmax.y; ++ty) {
                float y0 = (float)(ty * SF_BLOCK_Y) - p_img.y;
                float y1 = (float)(min((int)((ty + 1) * SF_BLOCK_Y - 1), cam.H - 1)) - p_img.y;
                for (uint32_t tx = rmin.x; tx < rmax.x; ++tx) {
                    float x0 = (float)(tx * SF_BLOCK_X) - p_img.x;
                    float x1 = (float)(min((int)((tx + 1) * SF_BLOCK_X - 1), cam.W - 1)) - p_img.x;
                    if (ellipse_intersects_box(con_x, con_y, con_z, log_t, x0, x1, y0, y1)) {
                        nt++;
                        if (tx < tx_lo) tx_lo = tx;
                        if (ty < ty_lo) ty_lo = ty;
                        if (tx + 1 > tx_hi) tx_hi = tx + 1;
                        if (ty + 1 > ty_hi) ty_hi = ty + 1;
                    }
                }
            }
            if (nt > 0u) {
                rmin.x = tx_lo; rmin.y = ty_lo;
                rmax.x = tx_hi; rmax.y = ty_hi;
            }
        }
    }

    out_tiles_touched[slot] = nt;
    if (nt == 0u) return;

    const float* cl = col_raw + (size_t)vis_pos * N_COL_PAD + o * 3;
    out_colors[(size_t)slot * 3 + 0] = 1.0f / (1.0f + expf(-cl[0]));
    out_colors[(size_t)slot * 3 + 1] = 1.0f / (1.0f + expf(-cl[1]));
    out_colors[(size_t)slot * 3 + 2] = 1.0f / (1.0f + expf(-cl[2]));
    out_means2D[slot] = p_img;
    out_depths[slot] = p_view.z;
    out_conic_opacity[slot] = make_float4(con_x, con_y, con_z, op_val);
    out_rect_bounds[(size_t)slot * 4 + 0] = (uint16_t)rmin.x;
    out_rect_bounds[(size_t)slot * 4 + 1] = (uint16_t)rmin.y;
    out_rect_bounds[(size_t)slot * 4 + 2] = (uint16_t)rmax.x;
    out_rect_bounds[(size_t)slot * 4 + 3] = (uint16_t)rmax.y;
    out_log_thresh[slot] = log_t;
}

__global__ void duplicate_with_keys_tight_kernel(
    int P,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const float4* __restrict__ conic_opacity,
    const uint32_t* __restrict__ tiles_touched,
    const uint32_t* __restrict__ offsets,
    const uint16_t* __restrict__ rect_bounds,
    const float* __restrict__ log_thresh,
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ vals_unsorted,
    int W, int H, int grid_x)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    uint32_t nt = tiles_touched[idx];
    if (nt == 0u) return;

    uint32_t off = (idx == 0) ? 0u : offsets[idx - 1];
    uint32_t end_off = offsets[idx];
    uint32_t rmin_x = rect_bounds[(size_t)idx * 4 + 0];
    uint32_t rmin_y = rect_bounds[(size_t)idx * 4 + 1];
    uint32_t rmax_x = rect_bounds[(size_t)idx * 4 + 2];
    uint32_t rmax_y = rect_bounds[(size_t)idx * 4 + 3];
    uint32_t depth_bits = __float_as_uint(depths[idx]);

    int rw = (int)(rmax_x - rmin_x);
    int rh = (int)(rmax_y - rmin_y);
    const bool use_exact = (rw * rh <= 256);
    if (!use_exact || rw * rh == (int)nt) {
        for (uint32_t ty = rmin_y; ty < rmax_y; ++ty) {
            uint64_t row_base = (uint64_t)(ty * grid_x);
            for (uint32_t tx = rmin_x; tx < rmax_x; ++tx) {
                keys_unsorted[off] = ((row_base + tx) << 32) | depth_bits;
                vals_unsorted[off] = (uint32_t)idx;
                off++;
            }
        }
    } else {
        float2 p = points_xy[idx];
        float4 co = conic_opacity[idx];
        float log_t = log_thresh[idx];
        for (uint32_t ty = rmin_y; ty < rmax_y; ++ty) {
            float y0 = (float)(ty * SF_BLOCK_Y) - p.y;
            float y1 = (float)(min((int)((ty + 1) * SF_BLOCK_Y - 1), H - 1)) - p.y;
            uint64_t row_base = (uint64_t)(ty * grid_x);
            for (uint32_t tx = rmin_x; tx < rmax_x; ++tx) {
                float x0 = (float)(tx * SF_BLOCK_X) - p.x;
                float x1 = (float)(min((int)((tx + 1) * SF_BLOCK_X - 1), W - 1)) - p.x;
                if (ellipse_intersects_box(co.x, co.y, co.z, log_t, x0, x1, y0, y1)) {
                    if (off < end_off) {
                        keys_unsorted[off] = ((row_base + tx) << 32) | depth_bits;
                        vals_unsorted[off] = (uint32_t)idx;
                    }
                    off++;
                }
            }
        }
    }
}

__global__ void identify_tile_ranges_kernel(
    int L,
    const uint64_t* __restrict__ sorted_keys,
    uint2* __restrict__ ranges)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    uint32_t currtile = (uint32_t)(sorted_keys[idx] >> 32);
    if (idx == 0) {
        ranges[currtile].x = 0u;
    } else {
        uint32_t prevtile = (uint32_t)(sorted_keys[idx - 1] >> 32);
        if (currtile != prevtile) {
            ranges[prevtile].y = (uint32_t)idx;
            ranges[currtile].x = (uint32_t)idx;
        }
    }
    if (idx == L - 1) {
        ranges[currtile].y = (uint32_t)L;
    }
}

__global__ void __launch_bounds__(SF_BLOCK_SIZE)
render_fast_kernel(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int grid_x,
    const float2* __restrict__ points_xy,
    const float* __restrict__ colors,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color)
{
    int tid = threadIdx.y * SF_BLOCK_X + threadIdx.x;
    uint32_t px = blockIdx.x * SF_BLOCK_X + threadIdx.x;
    uint32_t py = blockIdx.y * SF_BLOCK_Y + threadIdx.y;
    bool inside = (px < (uint32_t)W) && (py < (uint32_t)H);
    bool done = !inside;

    uint2 range = ranges[blockIdx.y * grid_x + blockIdx.x];
    int total = (int)(range.y - range.x);

    float bg_r = bg_color[0], bg_g = bg_color[1], bg_b = bg_color[2];
    if (total == 0) {
        if (inside) {
            size_t pix_id = (size_t)py * W + px;
            size_t plane = (size_t)H * W;
            out_color[pix_id] = bg_r;
            out_color[plane + pix_id] = bg_g;
            out_color[2 * plane + pix_id] = bg_b;
        }
        return;
    }

    float px_f = (float)px;
    float py_f = (float)py;
    int rounds = (total + SF_BLOCK_SIZE - 1) / SF_BLOCK_SIZE;
    int toDo = total;

    __shared__ float2 s_xy[SF_BLOCK_SIZE];
    __shared__ float4 s_co[SF_BLOCK_SIZE];
    __shared__ float  s_r[SF_BLOCK_SIZE];
    __shared__ float  s_g[SF_BLOCK_SIZE];
    __shared__ float  s_b[SF_BLOCK_SIZE];

    float T = 1.0f;
    float cr = 0.0f, cg = 0.0f, cb = 0.0f;

    for (int i = 0; i < rounds; ++i, toDo -= SF_BLOCK_SIZE) {
        if (__syncthreads_count(done) == SF_BLOCK_SIZE) break;

        int progress = i * SF_BLOCK_SIZE + tid;
        if (progress < total) {
            uint32_t cid = point_list[range.x + progress];
            s_xy[tid] = points_xy[cid];
            s_co[tid] = conic_opacity[cid];
            s_r[tid] = colors[(size_t)cid * 3 + 0];
            s_g[tid] = colors[(size_t)cid * 3 + 1];
            s_b[tid] = colors[(size_t)cid * 3 + 2];
        }
        __syncthreads();

        int lim = min(SF_BLOCK_SIZE, toDo);
        if (!done) {
            for (int j = 0; j < lim; ++j) {
                float2 xy = s_xy[j];
                float dx = xy.x - px_f;
                float dy = xy.y - py_f;
                float4 co = s_co[j];
                float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
                if (power > 0.0f) continue;

                float alpha = fminf(0.99f, co.w * expf(power));
                if (alpha < (1.0f / 255.0f)) continue;

                float test_T = T * (1.0f - alpha);
                if (test_T < 0.0001f) {
                    done = true;
                    break;
                }

                float w = alpha * T;
                cr = fmaf(s_r[j], w, cr);
                cg = fmaf(s_g[j], w, cg);
                cb = fmaf(s_b[j], w, cb);
                T = test_T;
            }
        }
    }

    if (inside) {
        size_t pix_id = (size_t)py * W + px;
        size_t plane = (size_t)H * W;
        out_color[pix_id] = fmaf(T, bg_r, cr);
        out_color[plane + pix_id] = fmaf(T, bg_g, cg);
        out_color[2 * plane + pix_id] = fmaf(T, bg_b, cb);
    }
}

static uint32_t get_higher_msb(uint32_t n) {
    uint32_t msb = 16;
    uint32_t step = msb;
    while (step > 1) {
        step /= 2;
        if (n >> msb) msb += step;
        else msb -= step;
    }
    if (n >> msb) msb++;
    return msb;
}

static int get_m_bucket(int M) {
    if (M <= 65536) return 0;
    if (M <= 131072) return 1;
    if (M <= 262144) return 2;
    return 3;
}

static bool algo_eq(const cublasLtMatmulAlgo_t& a, const cublasLtMatmulAlgo_t& b) {
    for (int i = 0; i < 8; ++i) if (a.data[i] != b.data[i]) return false;
    return true;
}

static bool pick_best_lt_algo(
    cublasLtHandle_t lt, int M, int K, int N, int lda_b, int ldc, bool relu,
    const float* A, const float* B, const float* bias, float* C,
    void* ws, size_t ws_bytes, cudaStream_t stream, cublasLtMatmulAlgo_t* out_algo)
{
    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtEpilogue_t epi = relu ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));

    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, K, M, lda_b);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, N, M, ldc);

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

    // Union heuristic candidates across multiple M shapes (including non-divisible M)
    // because cuBLASLt hides fast small-N kernels for power-of-2-aligned M values!
    std::vector<cublasLtMatmulAlgo_t> cands;
    int probe_Ms[5] = {M, M + 1, M + 931, 99235, 276661};
    for (int pm : probe_Ms) {
        cublasLtMatrixLayout_t plb, plc;
        cublasLtMatrixLayoutCreate(&plb, CUDA_R_32F, K, pm, lda_b);
        cublasLtMatrixLayoutCreate(&plc, CUDA_R_32F, N, pm, ldc);
        cublasLtMatmulHeuristicResult_t res[32];
        int nres = 0;
        cublasLtMatmulAlgoGetHeuristic(lt, desc, la, plb, plc, plc, pref, 32, res, &nres);
        for (int i = 0; i < nres; ++i) {
            bool dup = false;
            for (const auto& c : cands) if (algo_eq(c, res[i].algo)) { dup = true; break; }
            if (!dup) cands.push_back(res[i].algo);
        }
        cublasLtMatrixLayoutDestroy(plb);
        cublasLtMatrixLayoutDestroy(plc);
    }
    cublasLtMatmulPreferenceDestroy(pref);

    bool ok = false;
    if (!cands.empty()) {
        float alpha = 1.0f, beta = 0.0f;
        float best_ms = 1e30f;
        int best_i = 0;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (size_t i = 0; i < cands.size(); ++i) {
            cublasLtMatmulHeuristicResult_t check_res = {};
            if (cublasLtMatmulAlgoCheck(lt, desc, la, lb, lc, lc, &cands[i], &check_res) != CUBLAS_STATUS_SUCCESS) continue;
            if (check_res.workspaceSize > ws_bytes) continue;
            cublasStatus_t st = cublasLtMatmul(lt, desc, &alpha, B, la, A, lb, &beta, C, lc, C, lc, &cands[i], ws, ws_bytes, stream);
            if (st != CUBLAS_STATUS_SUCCESS) continue;
            cublasLtMatmul(lt, desc, &alpha, B, la, A, lb, &beta, C, lc, C, lc, &cands[i], ws, ws_bytes, stream);
            cudaStreamSynchronize(stream);
            cudaEventRecord(e0, stream);
            for (int r = 0; r < 6; ++r) {
                cublasLtMatmul(lt, desc, &alpha, B, la, A, lb, &beta, C, lc, C, lc, &cands[i], ws, ws_bytes, stream);
            }
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best_ms) { best_ms = ms; best_i = (int)i; ok = true; }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        if (ok) *out_algo = cands[best_i];
    }

    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(desc);
    return ok;
}

static cublasStatus_t run_lt_gemm(
    cublasLtHandle_t lt, int M, int K, int N, int lda_b, int ldc, bool relu,
    const float* A, const float* B, const float* bias, float* C,
    const cublasLtMatmulAlgo_t* algo, void* ws, size_t ws_bytes, cudaStream_t stream)
{
    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtEpilogue_t epi = relu ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));

    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, K, M, lda_b);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, N, M, ldc);

    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(lt, desc, &alpha, B, la, A, lb, &beta, C, lc, C, lc, algo, ws, ws_bytes, stream);

    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(desc);
    return st;
}

static int ensure_cap_N(ModelState* st, int N, cudaStream_t stream) {
    if (N <= st->cap_N) return 0;
    int new_cap = std::max(N, st->cap_N * 2);
    if (st->vis_mask) cudaFree(st->vis_mask);
    if (st->vis_indices) cudaFree(st->vis_indices);
    if (st->select_temp) cudaFree(st->select_temp);
    if (cudaMalloc(&st->vis_mask, (size_t)new_cap * sizeof(uint8_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&st->vis_indices, (size_t)new_cap * sizeof(int)) != cudaSuccess) return -2;
    size_t tmp_bytes = 0;
    cub::DeviceSelect::Flagged(nullptr, tmp_bytes,
        cub::CountingInputIterator<int>(0), st->vis_mask, st->vis_indices, st->d_num_vis, new_cap, stream);
    if (tmp_bytes < 256) tmp_bytes = 256;
    if (cudaMalloc(&st->select_temp, tmp_bytes) != cudaSuccess) return -3;
    st->select_temp_bytes = tmp_bytes;
    st->cap_N = new_cap;
    return 0;
}

static int ensure_cap_M(ModelState* st, int M) {
    if (M <= st->cap_M) return 0;
    int new_cap = std::max(M, std::max(65536, st->cap_M * 2));
    if (st->x36) cudaFree(st->x36);
    if (st->h_all) cudaFree(st->h_all);
    if (st->op_raw) cudaFree(st->op_raw);
    if (st->col_raw) cudaFree(st->col_raw);
    if (st->cov_raw) cudaFree(st->cov_raw);
    if (cudaMalloc(&st->x36, (size_t)new_cap * IN_PAD * sizeof(float)) != cudaSuccess) return -1;
    if (cudaMalloc(&st->h_all, (size_t)new_cap * N_H_ALL * sizeof(float)) != cudaSuccess) return -2;
    if (cudaMalloc(&st->op_raw, (size_t)new_cap * N_OP_PAD * sizeof(float)) != cudaSuccess) return -3;
    if (cudaMalloc(&st->col_raw, (size_t)new_cap * N_COL_PAD * sizeof(float)) != cudaSuccess) return -4;
    if (cudaMalloc(&st->cov_raw, (size_t)new_cap * N_COV_PAD * sizeof(float)) != cudaSuccess) return -5;
    st->cap_M = new_cap;
    return 0;
}

static int ensure_cap_G(ModelState* st, int G, cudaStream_t stream) {
    if (G <= st->cap_G) return 0;
    int new_cap = std::max(G, st->cap_G * 2);
    if (st->means2D) cudaFree(st->means2D);
    if (st->depths) cudaFree(st->depths);
    if (st->conic_opacity) cudaFree(st->conic_opacity);
    if (st->colors) cudaFree(st->colors);
    if (st->tiles_touched) cudaFree(st->tiles_touched);
    if (st->point_offsets) cudaFree(st->point_offsets);
    if (st->rect_bounds) cudaFree(st->rect_bounds);
    if (st->log_thresh) cudaFree(st->log_thresh);
    if (st->scan_temp) cudaFree(st->scan_temp);

    if (cudaMalloc(&st->means2D, (size_t)new_cap * sizeof(float2)) != cudaSuccess) return -1;
    if (cudaMalloc(&st->depths, (size_t)new_cap * sizeof(float)) != cudaSuccess) return -2;
    if (cudaMalloc(&st->conic_opacity, (size_t)new_cap * sizeof(float4)) != cudaSuccess) return -3;
    if (cudaMalloc(&st->colors, (size_t)new_cap * 3 * sizeof(float)) != cudaSuccess) return -4;
    if (cudaMalloc(&st->tiles_touched, (size_t)new_cap * sizeof(uint32_t)) != cudaSuccess) return -5;
    if (cudaMalloc(&st->point_offsets, (size_t)new_cap * sizeof(uint32_t)) != cudaSuccess) return -6;
    if (cudaMalloc(&st->rect_bounds, (size_t)new_cap * 4 * sizeof(uint16_t)) != cudaSuccess) return -7;
    if (cudaMalloc(&st->log_thresh, (size_t)new_cap * sizeof(float)) != cudaSuccess) return -8;

    size_t tmp_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, tmp_bytes, st->tiles_touched, st->point_offsets, new_cap, stream);
    if (tmp_bytes < 256) tmp_bytes = 256;
    if (cudaMalloc(&st->scan_temp, tmp_bytes) != cudaSuccess) return -9;
    st->scan_temp_bytes = tmp_bytes;
    st->cap_G = new_cap;
    return 0;
}

static int ensure_cap_R(ModelState* st, int R, cudaStream_t stream) {
    if (R <= st->cap_R) return 0;
    int new_cap = std::max(R, std::max(1024 * 1024, (int)(st->cap_R * 1.5)));
    if (st->keys_unsorted) cudaFree(st->keys_unsorted);
    if (st->keys_sorted) cudaFree(st->keys_sorted);
    if (st->vals_unsorted) cudaFree(st->vals_unsorted);
    if (st->vals_sorted) cudaFree(st->vals_sorted);
    if (st->sort_temp) cudaFree(st->sort_temp);

    if (cudaMalloc(&st->keys_unsorted, (size_t)new_cap * sizeof(uint64_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&st->keys_sorted, (size_t)new_cap * sizeof(uint64_t)) != cudaSuccess) return -2;
    if (cudaMalloc(&st->vals_unsorted, (size_t)new_cap * sizeof(uint32_t)) != cudaSuccess) return -3;
    if (cudaMalloc(&st->vals_sorted, (size_t)new_cap * sizeof(uint32_t)) != cudaSuccess) return -4;

    size_t tmp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, tmp_bytes,
        st->keys_unsorted, st->keys_sorted, st->vals_unsorted, st->vals_sorted, new_cap, 0, 64, stream);
    if (tmp_bytes < 256) tmp_bytes = 256;
    if (cudaMalloc(&st->sort_temp, tmp_bytes) != cudaSuccess) return -5;
    st->sort_temp_bytes = tmp_bytes;
    st->cap_R = new_cap;
    return 0;
}

static int ensure_cap_T(ModelState* st, int T) {
    if (T <= st->cap_T) return 0;
    int new_cap = std::max(T, st->cap_T * 2);
    if (st->ranges) cudaFree(st->ranges);
    if (cudaMalloc(&st->ranges, (size_t)new_cap * sizeof(uint2)) != cudaSuccess) return -1;
    st->cap_T = new_cap;
    return 0;
}

static void tune_bucket(ModelState* st, int b, int M, cudaStream_t stream) {
    if (M <= 0 || st->algos[b].valid) return;
    if (ensure_cap_M(st, M) != 0) return;
    bool ok = true;
    ok &= pick_best_lt_algo(st->lt, M, IN_PAD, N_H_ALL, IN_PAD, N_H_ALL, true,
        st->x36, st->d_w1_all, st->d_b1_all, st->h_all, st->lt_ws, LT_WS_BYTES, stream, &st->algos[b].w1);
    ok &= pick_best_lt_algo(st->lt, M, H_DIM, N_OP_PAD, N_H_ALL, N_OP_PAD, false,
        st->h_all, st->d_w2_op, st->d_b2_op, st->op_raw, st->lt_ws, LT_WS_BYTES, stream, &st->algos[b].op);
    ok &= pick_best_lt_algo(st->lt, M, H_DIM, N_COV_PAD, N_H_ALL, N_COV_PAD, false,
        st->h_all + 32, st->d_w2_cov, st->d_b2_cov, st->cov_raw, st->lt_ws, LT_WS_BYTES, stream, &st->algos[b].cov);
    ok &= pick_best_lt_algo(st->lt, M, H_DIM, N_COL_PAD, N_H_ALL, N_COL_PAD, false,
        st->h_all + 64, st->d_w2_col, st->d_b2_col, st->col_raw, st->lt_ws, LT_WS_BYTES, stream, &st->algos[b].col);
    st->algos[b].valid = ok;
}

extern "C" {

void* sf_create_model(
    int N, int feat_dim, int k_off, int hidden_dim,
    const float* anchor_xyz,
    const float* anchor_feat,
    const float* anchor_offset,
    const float* raw_scaling,
    const float* raw_rot,
    const float* h_op_w1, const float* h_op_b1, const float* h_op_w2, const float* h_op_b2,
    const float* h_cov_w1, const float* h_cov_b1, const float* h_cov_w2, const float* h_cov_b2,
    const float* h_col_w1, const float* h_col_b1, const float* h_col_w2, const float* h_col_b2,
    void* stream_ptr)
{
    if (feat_dim != F_DIM || hidden_dim != H_DIM || k_off != K_OFF) return nullptr;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    ModelState* st = new ModelState();
    *st = {};
    st->N = N;
    st->feat_dim = feat_dim;
    st->k_off = k_off;
    st->hidden_dim = hidden_dim;
    st->anchor_xyz = anchor_xyz;
    st->anchor_feat = anchor_feat;
    st->anchor_offset = anchor_offset;

    if (cublasLtCreate(&st->lt) != CUBLAS_STATUS_SUCCESS) { delete st; return nullptr; }
    if (cudaMalloc(&st->lt_ws, LT_WS_BYTES) != cudaSuccess) { delete st; return nullptr; }
    if (cudaMalloc(&st->anchor_scaling, (size_t)N * 6 * sizeof(float)) != cudaSuccess) { delete st; return nullptr; }
    if (cudaMalloc(&st->anchor_cov3D, (size_t)N * 6 * sizeof(float)) != cudaSuccess) { delete st; return nullptr; }
    if (cudaMalloc(&st->d_num_vis, sizeof(int)) != cudaSuccess) { delete st; return nullptr; }
    if (cudaMallocHost(&st->h_num_vis_pinned, sizeof(int)) != cudaSuccess) { delete st; return nullptr; }
    if (cudaMallocHost(&st->h_num_rendered_pinned, sizeof(int)) != cudaSuccess) { delete st; return nullptr; }

    precompute_anchor_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
        N, raw_scaling, raw_rot, st->anchor_scaling, st->anchor_cov3D);

    // Pack zero-padded weights: w1_all [96, 36] = [op(32); cov(32); col(32)]
    std::vector<float> w1_all(N_H_ALL * IN_PAD, 0.0f);
    std::vector<float> b1_all(N_H_ALL, 0.0f);
    for (int r = 0; r < H_DIM; ++r) {
        for (int c = 0; c < IN_DIM; ++c) {
            w1_all[(r + 0) * IN_PAD + c] = h_op_w1[r * IN_DIM + c];
            w1_all[(r + 32) * IN_PAD + c] = h_cov_w1[r * IN_DIM + c];
            w1_all[(r + 64) * IN_PAD + c] = h_col_w1[r * IN_DIM + c];
        }
        b1_all[r + 0] = h_op_b1[r];
        b1_all[r + 32] = h_cov_b1[r];
        b1_all[r + 64] = h_col_b1[r];
    }
    std::vector<float> w2_op(N_OP_PAD * H_DIM, 0.0f), b2_op(N_OP_PAD, 0.0f);
    for (int r = 0; r < K_OFF; ++r) {
        for (int c = 0; c < H_DIM; ++c) w2_op[r * H_DIM + c] = h_op_w2[r * H_DIM + c];
        b2_op[r] = h_op_b2[r];
    }
    std::vector<float> w2_col(N_COL_PAD * H_DIM, 0.0f), b2_col(N_COL_PAD, 0.0f);
    for (int r = 0; r < K_OFF * 3; ++r) {
        for (int c = 0; c < H_DIM; ++c) w2_col[r * H_DIM + c] = h_col_w2[r * H_DIM + c];
        b2_col[r] = h_col_b2[r];
    }
    std::vector<float> w2_cov(N_COV_PAD * H_DIM, 0.0f), b2_cov(N_COV_PAD, 0.0f);
    for (int r = 0; r < K_OFF * 7; ++r) {
        for (int c = 0; c < H_DIM; ++c) w2_cov[r * H_DIM + c] = h_cov_w2[r * H_DIM + c];
        b2_cov[r] = h_cov_b2[r];
    }

    auto alloc_upload = [&](float** ptr, const std::vector<float>& v) {
        size_t bytes = v.size() * sizeof(float);
        if (cudaMalloc(ptr, bytes) != cudaSuccess) return false;
        return cudaMemcpyAsync(*ptr, v.data(), bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
    };
    if (!alloc_upload(&st->d_w1_all, w1_all) || !alloc_upload(&st->d_b1_all, b1_all) ||
        !alloc_upload(&st->d_w2_op, w2_op) || !alloc_upload(&st->d_b2_op, b2_op) ||
        !alloc_upload(&st->d_w2_col, w2_col) || !alloc_upload(&st->d_b2_col, b2_col) ||
        !alloc_upload(&st->d_w2_cov, w2_cov) || !alloc_upload(&st->d_b2_cov, b2_cov)) {
        delete st; return nullptr;
    }

    if (ensure_cap_N(st, N, stream) != 0) { delete st; return nullptr; }
    int init_m = std::min(N, 262144);
    if (ensure_cap_M(st, init_m) != 0) { delete st; return nullptr; }
    cudaMemsetAsync(st->x36, 0, (size_t)st->cap_M * IN_PAD * sizeof(float), stream);
    cudaStreamSynchronize(stream);

    // Pre-tune cuBLASLt algorithms across M buckets during setup (zero overhead during timed sweep!)
    int reps[NUM_M_BUCKETS] = {49153, 98305, 196609, 327681};
    for (int b = 0; b < NUM_M_BUCKETS; ++b) {
        if (b > 0 && reps[b - 1] >= N) break;
        tune_bucket(st, b, std::min(N, reps[b]), stream);
    }
    cudaStreamSynchronize(stream);
    return (void*)st;
}

void sf_destroy_model(void* handle) {
    if (!handle) return;
    ModelState* st = (ModelState*)handle;
    if (st->lt) cublasLtDestroy(st->lt);
    if (st->lt_ws) cudaFree(st->lt_ws);
    if (st->anchor_scaling) cudaFree(st->anchor_scaling);
    if (st->anchor_cov3D) cudaFree(st->anchor_cov3D);
    if (st->d_w1_all) cudaFree(st->d_w1_all);
    if (st->d_b1_all) cudaFree(st->d_b1_all);
    if (st->d_w2_op) cudaFree(st->d_w2_op);
    if (st->d_b2_op) cudaFree(st->d_b2_op);
    if (st->d_w2_col) cudaFree(st->d_w2_col);
    if (st->d_b2_col) cudaFree(st->d_b2_col);
    if (st->d_w2_cov) cudaFree(st->d_w2_cov);
    if (st->d_b2_cov) cudaFree(st->d_b2_cov);
    if (st->vis_mask) cudaFree(st->vis_mask);
    if (st->vis_indices) cudaFree(st->vis_indices);
    if (st->d_num_vis) cudaFree(st->d_num_vis);
    if (st->select_temp) cudaFree(st->select_temp);
    if (st->x36) cudaFree(st->x36);
    if (st->h_all) cudaFree(st->h_all);
    if (st->op_raw) cudaFree(st->op_raw);
    if (st->col_raw) cudaFree(st->col_raw);
    if (st->cov_raw) cudaFree(st->cov_raw);
    if (st->means2D) cudaFree(st->means2D);
    if (st->depths) cudaFree(st->depths);
    if (st->conic_opacity) cudaFree(st->conic_opacity);
    if (st->colors) cudaFree(st->colors);
    if (st->tiles_touched) cudaFree(st->tiles_touched);
    if (st->point_offsets) cudaFree(st->point_offsets);
    if (st->rect_bounds) cudaFree(st->rect_bounds);
    if (st->log_thresh) cudaFree(st->log_thresh);
    if (st->scan_temp) cudaFree(st->scan_temp);
    if (st->keys_unsorted) cudaFree(st->keys_unsorted);
    if (st->keys_sorted) cudaFree(st->keys_sorted);
    if (st->vals_unsorted) cudaFree(st->vals_unsorted);
    if (st->vals_sorted) cudaFree(st->vals_sorted);
    if (st->sort_temp) cudaFree(st->sort_temp);
    if (st->ranges) cudaFree(st->ranges);
    if (st->h_num_vis_pinned) cudaFreeHost(st->h_num_vis_pinned);
    if (st->h_num_rendered_pinned) cudaFreeHost(st->h_num_rendered_pinned);
    delete st;
}

int sf_prefilter_voxel(
    void* handle,
    const float* d_vm, const float* d_pm,
    int W, int H, float tan_fovx, float tan_fovy, float scale_modifier,
    uint8_t* out_vis_mask,
    void* stream_ptr)
{
    ModelState* st = (ModelState*)handle;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    CamParams cam = {};
    cam.vm = d_vm; cam.pm = d_pm;
    cam.W = W; cam.H = H;
    cam.grid_x = (W + SF_BLOCK_X - 1) / SF_BLOCK_X;
    cam.grid_y = (H + SF_BLOCK_Y - 1) / SF_BLOCK_Y;
    cam.tan_fovx = tan_fovx; cam.tan_fovy = tan_fovy;
    cam.focal_x = W / (2.0f * tan_fovx);
    cam.focal_y = H / (2.0f * tan_fovy);
    cam.scale_modifier = scale_modifier;

    int blocks = (st->N + 255) / 256;
    if (scale_modifier == 1.0f) {
        prefilter_voxel_kernel<<<blocks, 256, 0, stream>>>(
            st->N, st->anchor_xyz, st->anchor_cov3D, cam, out_vis_mask);
    } else {
        prefilter_voxel_scaled_kernel<<<blocks, 256, 0, stream>>>(
            st->N, st->anchor_xyz, st->anchor_cov3D, cam, scale_modifier * scale_modifier, out_vis_mask);
    }

    cub::DeviceSelect::Flagged(st->select_temp, st->select_temp_bytes,
        cub::CountingInputIterator<int>(0), out_vis_mask, st->vis_indices, st->d_num_vis, st->N, stream);
    cudaMemcpyAsync(st->h_num_vis_pinned, st->d_num_vis, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    st->last_vis_mask_ptr = (uint64_t)(uintptr_t)out_vis_mask;
    st->last_num_vis = *st->h_num_vis_pinned;
    st->has_last_vis = true;
    return st->last_num_vis;
}

int sf_render(
    void* handle,
    const float* d_vm, const float* d_pm, const float* d_cc,
    const float* d_bg,
    int W, int H, float tan_fovx, float tan_fovy, float scale_modifier,
    const uint8_t* vis_mask_ptr,
    int reuse_last_vis,
    float* out_color,
    void* stream_ptr)
{
    ModelState* st = (ModelState*)handle;
    cudaStream_t stream = (cudaStream_t)stream_ptr;

    int num_vis = 0;
    if (reuse_last_vis && vis_mask_ptr != nullptr && st->has_last_vis &&
        st->last_vis_mask_ptr == (uint64_t)(uintptr_t)vis_mask_ptr) {
        num_vis = st->last_num_vis;
        st->has_last_vis = false;
    } else if (vis_mask_ptr != nullptr) {
        st->has_last_vis = false;
        cub::DeviceSelect::Flagged(st->select_temp, st->select_temp_bytes,
            cub::CountingInputIterator<int>(0), vis_mask_ptr, st->vis_indices, st->d_num_vis, st->N, stream);
        cudaMemcpyAsync(st->h_num_vis_pinned, st->d_num_vis, sizeof(int), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        num_vis = *st->h_num_vis_pinned;
    } else {
        st->has_last_vis = false;
        if (cudaMemsetAsync(st->vis_mask, 1, (size_t)st->N, stream) != cudaSuccess) return -1;
        cub::DeviceSelect::Flagged(st->select_temp, st->select_temp_bytes,
            cub::CountingInputIterator<int>(0), st->vis_mask, st->vis_indices, st->d_num_vis, st->N, stream);
        cudaMemcpyAsync(st->h_num_vis_pinned, st->d_num_vis, sizeof(int), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        num_vis = *st->h_num_vis_pinned;
    }

    int grid_x = (W + SF_BLOCK_X - 1) / SF_BLOCK_X;
    int grid_y = (H + SF_BLOCK_Y - 1) / SF_BLOCK_Y;
    int num_tiles = grid_x * grid_y;
    if (ensure_cap_T(st, num_tiles) != 0) return -10;

    if (num_vis <= 0) {
        cudaMemsetAsync(st->ranges, 0, (size_t)num_tiles * sizeof(uint2), stream);
        dim3 grid(grid_x, grid_y, 1);
        dim3 block(SF_BLOCK_X, SF_BLOCK_Y, 1);
        render_fast_kernel<<<grid, block, 0, stream>>>(
            st->ranges, st->vals_sorted, W, H, grid_x,
            st->means2D, st->colors, st->conic_opacity, d_bg, out_color);
        return 0;
    }

    int P = num_vis * K_OFF;
    if (ensure_cap_M(st, num_vis) != 0) return -13;
    if (ensure_cap_G(st, P, stream) != 0) return -11;

    // 1. Gather visible anchor features + view dir into aligned x36
    int xblocks = (num_vis + 7) / 8;
    build_input_x36_kernel<<<xblocks, 256, 0, stream>>>(
        num_vis, st->vis_indices, st->anchor_xyz, st->anchor_feat, d_cc, st->x36);

    // 2. Bit-exact cuBLASLt FP32 MLPs with fused BIAS+RELU epilogue
    int b = get_m_bucket(num_vis);
    while (b > 0 && !st->algos[b].valid) b--;
    if (!st->algos[b].valid) tune_bucket(st, b, num_vis, stream);
    const LtAlgoCache& al = st->algos[b];

    if (run_lt_gemm(st->lt, num_vis, IN_PAD, N_H_ALL, IN_PAD, N_H_ALL, true,
            st->x36, st->d_w1_all, st->d_b1_all, st->h_all, &al.w1, st->lt_ws, LT_WS_BYTES, stream) != CUBLAS_STATUS_SUCCESS) return -20;
    if (run_lt_gemm(st->lt, num_vis, H_DIM, N_OP_PAD, N_H_ALL, N_OP_PAD, false,
            st->h_all, st->d_w2_op, st->d_b2_op, st->op_raw, &al.op, st->lt_ws, LT_WS_BYTES, stream) != CUBLAS_STATUS_SUCCESS) return -21;
    if (run_lt_gemm(st->lt, num_vis, H_DIM, N_COV_PAD, N_H_ALL, N_COV_PAD, false,
            st->h_all + 32, st->d_w2_cov, st->d_b2_cov, st->cov_raw, &al.cov, st->lt_ws, LT_WS_BYTES, stream) != CUBLAS_STATUS_SUCCESS) return -22;
    if (run_lt_gemm(st->lt, num_vis, H_DIM, N_COL_PAD, N_H_ALL, N_COL_PAD, false,
            st->h_all + 64, st->d_w2_col, st->d_b2_col, st->col_raw, &al.col, st->lt_ws, LT_WS_BYTES, stream) != CUBLAS_STATUS_SUCCESS) return -23;

    // 3. Clean 1-thread-per-offset post-process + preprocess + tight ellipse-tile test
    CamParams cam = {};
    cam.vm = d_vm; cam.pm = d_pm; cam.cc = d_cc; cam.bg = d_bg;
    cam.W = W; cam.H = H;
    cam.grid_x = grid_x; cam.grid_y = grid_y;
    cam.tan_fovx = tan_fovx; cam.tan_fovy = tan_fovy;
    cam.focal_x = W / (2.0f * tan_fovx);
    cam.focal_y = H / (2.0f * tan_fovy);
    cam.scale_modifier = scale_modifier;

    postproc_preprocess_kernel<<<(P + 255) / 256, 256, 0, stream>>>(
        P, st->vis_indices, st->anchor_xyz, st->anchor_offset, st->anchor_scaling,
        st->op_raw, st->cov_raw, st->col_raw, cam,
        st->means2D, st->depths, st->conic_opacity, st->colors,
        st->tiles_touched, st->rect_bounds, st->log_thresh);

    // 4. Prefix sum of tiles_touched
    cub::DeviceScan::InclusiveSum(
        st->scan_temp, st->scan_temp_bytes,
        st->tiles_touched, st->point_offsets, P, stream);

    cudaMemcpyAsync(st->h_num_rendered_pinned, st->point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    int num_rendered = *st->h_num_rendered_pinned;

    cudaMemsetAsync(st->ranges, 0, (size_t)num_tiles * sizeof(uint2), stream);

    if (num_rendered > 0) {
        if (ensure_cap_R(st, num_rendered, stream) != 0) return -12;

        duplicate_with_keys_tight_kernel<<<(P + 255) / 256, 256, 0, stream>>>(
            P, st->means2D, st->depths, st->conic_opacity,
            st->tiles_touched, st->point_offsets, st->rect_bounds, st->log_thresh,
            st->keys_unsorted, st->vals_unsorted, W, H, grid_x);

        uint32_t tile_bits = get_higher_msb((uint32_t)num_tiles);
        cub::DeviceRadixSort::SortPairs(
            st->sort_temp, st->sort_temp_bytes,
            st->keys_unsorted, st->keys_sorted,
            st->vals_unsorted, st->vals_sorted,
            num_rendered, 0, 32 + (int)tile_bits, stream);

        identify_tile_ranges_kernel<<<(num_rendered + 255) / 256, 256, 0, stream>>>(
            num_rendered, st->keys_sorted, st->ranges);
    }

    dim3 grid(grid_x, grid_y, 1);
    dim3 block(SF_BLOCK_X, SF_BLOCK_Y, 1);
    render_fast_kernel<<<grid, block, 0, stream>>>(
        st->ranges, st->vals_sorted, W, H, grid_x,
        st->means2D, st->colors, st->conic_opacity, d_bg, out_color);

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? num_rendered : -(int)err;
}

} // extern "C"
