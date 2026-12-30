#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>

namespace {

constexpr int PREFILTER_BX = 16;
constexpr int PREFILTER_BY = 16;
#ifndef FAST_TILE_X
#define FAST_TILE_X 16
#endif
#ifndef FAST_TILE_Y
#define FAST_TILE_Y 16
#endif
constexpr int BLOCK_X = FAST_TILE_X;
constexpr int BLOCK_Y = FAST_TILE_Y;
constexpr int BLOCK_SIZE = BLOCK_X * BLOCK_Y;
constexpr int CHUNK_ANCHORS = 32;

struct __align__(32) PackedGauss {
    float xy_x;
    float xy_y;
    float cx;
    float cy;
    float cz;
    float opa;
    uint16_t r16;
    uint16_t g16;
    uint16_t b16;
    uint8_t rx8;
    uint8_t ry8;
};
static_assert(sizeof(PackedGauss) == 32, "PackedGauss must be 32 bytes");

struct RunningPrefixCallback {
    uint32_t running_total;
    __device__ RunningPrefixCallback(uint32_t init) : running_total(init) {}
    __device__ uint32_t operator()(uint32_t block_aggregate) {
        uint32_t old = running_total;
        running_total += block_aggregate;
        return old;
    }
};

__forceinline__ __device__ float fast_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__forceinline__ __device__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__forceinline__ __device__ float fast_tanh(float x) {
    float c = fminf(10.0f, fmaxf(-10.0f, x));
    float e2 = __expf(2.0f * c);
    return (e2 - 1.0f) / (e2 + 1.0f);
}

__forceinline__ __device__ float ndc2Pix(float v, int S) {
    return ((v + 1.0f) * (float)S - 1.0f) * 0.5f;
}

__forceinline__ __device__ void getRectPrefilter(const float2 p, int max_radius, int& xmin, int& ymin, int& xmax, int& ymax, int grid_x, int grid_y) {
    xmin = min(grid_x, max(0, (int)((p.x - max_radius) / PREFILTER_BX)));
    ymin = min(grid_y, max(0, (int)((p.y - max_radius) / PREFILTER_BY)));
    xmax = min(grid_x, max(0, (int)((p.x + max_radius + PREFILTER_BX - 1) / PREFILTER_BX)));
    ymax = min(grid_y, max(0, (int)((p.y + max_radius + PREFILTER_BY - 1) / PREFILTER_BY)));
}

__forceinline__ __device__ void getRectBase(const float2 p, int max_radius, int& xmin, int& ymin, int& xmax, int& ymax, int grid_x, int grid_y) {
    xmin = min(grid_x, max(0, (int)((p.x - max_radius) / BLOCK_X)));
    ymin = min(grid_y, max(0, (int)((p.y - max_radius) / BLOCK_Y)));
    xmax = min(grid_x, max(0, (int)((p.x + max_radius + BLOCK_X - 1) / BLOCK_X)));
    ymax = min(grid_y, max(0, (int)((p.y + max_radius + BLOCK_Y - 1) / BLOCK_Y)));
}

__forceinline__ __device__ void computeCov3DScalar(
    float sx, float sy, float sz,
    float r, float x, float y, float z,
    float* cov3D)
{
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float rx = r * x, ry = r * y, rz = r * z;

    float m00 = sx * (1.0f - 2.0f * (yy + zz));
    float m01 = sy * (2.0f * (xy - rz));
    float m02 = sz * (2.0f * (xz + ry));

    float m10 = sx * (2.0f * (xy + rz));
    float m11 = sy * (1.0f - 2.0f * (xx + zz));
    float m12 = sz * (2.0f * (yz - rx));

    float m20 = sx * (2.0f * (xz - ry));
    float m21 = sy * (2.0f * (yz + rx));
    float m22 = sz * (1.0f - 2.0f * (xx + yy));

    cov3D[0] = m00 * m00 + m01 * m01 + m02 * m02;
    cov3D[1] = m00 * m10 + m01 * m11 + m02 * m12;
    cov3D[2] = m00 * m20 + m01 * m21 + m02 * m22;
    cov3D[3] = m10 * m10 + m11 * m11 + m12 * m12;
    cov3D[4] = m10 * m20 + m11 * m21 + m12 * m22;
    cov3D[5] = m20 * m20 + m21 * m21 + m22 * m22;
}

__forceinline__ __device__ float3 computeCov2DScalar(
    float tx_orig, float ty_orig, float tz,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    const float* __restrict__ cov3D,
    const float* __restrict__ view)
{
    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    const float inv_tz = 1.0f / tz;
    const float txtz = tx_orig * inv_tz;
    const float tytz = ty_orig * inv_tz;
    const float tx = fminf(limx, fmaxf(-limx, txtz)) * tz;
    const float ty = fminf(limy, fmaxf(-limy, tytz)) * tz;

    const float inv_tz2 = inv_tz * inv_tz;
    const float j00 = focal_x * inv_tz;
    const float j02 = -(focal_x * tx) * inv_tz2;
    const float j11 = focal_y * inv_tz;
    const float j12 = -(focal_y * ty) * inv_tz2;

    const float t0x = j00 * view[0] + j02 * view[2];
    const float t0y = j00 * view[4] + j02 * view[6];
    const float t0z = j00 * view[8] + j02 * view[10];

    const float t1x = j11 * view[1] + j12 * view[2];
    const float t1y = j11 * view[5] + j12 * view[6];
    const float t1z = j11 * view[9] + j12 * view[10];

    const float c0 = cov3D[0], c1 = cov3D[1], c2 = cov3D[2];
    const float c3 = cov3D[3], c4 = cov3D[4], c5 = cov3D[5];

    const float vt0x = c0 * t0x + c1 * t0y + c2 * t0z;
    const float vt0y = c1 * t0x + c3 * t0y + c4 * t0z;
    const float vt0z = c2 * t0x + c4 * t0y + c5 * t0z;

    const float vt1x = c0 * t1x + c1 * t1y + c2 * t1z;
    const float vt1y = c1 * t1x + c3 * t1y + c4 * t1z;
    const float vt1z = c2 * t1x + c4 * t1y + c5 * t1z;

    const float cov_xx = (t0x * vt0x + t0y * vt0y + t0z * vt0z) + 0.3f;
    const float cov_xy = (t1x * vt0x + t1y * vt0y + t1z * vt0z);
    const float cov_yy = (t1x * vt1x + t1y * vt1y + t1z * vt1z) + 0.3f;
    return make_float3(cov_xx, cov_xy, cov_yy);
}

__forceinline__ __device__ bool tileIntersectsEllipse(
    int tx, int ty, int W, int H,
    float2 xy, float3 conic, float max_q)
{
    float px_min = (float)(tx * BLOCK_X);
    float px_max = (float)min(W - 1, tx * BLOCK_X + BLOCK_X - 1);
    float py_min = (float)(ty * BLOCK_Y);
    float py_max = (float)min(H - 1, ty * BLOCK_Y + BLOCK_Y - 1);

    float dx0 = xy.x - px_max;
    float dx1 = xy.x - px_min;
    float dy0 = xy.y - py_max;
    float dy1 = xy.y - py_min;

    bool in_x = (dx0 <= 0.0f && 0.0f <= dx1);
    bool in_y = (dy0 <= 0.0f && 0.0f <= dy1);
    if (in_x && in_y) return true;

    float cx = conic.x, cy = conic.y, cz = conic.z;
    if (in_x) {
        float by = (dy0 > 0.0f) ? dy0 : dy1;
        float dx_opt = fminf(dx1, fmaxf(dx0, -(cy / cx) * by));
        float q = cx * dx_opt * dx_opt + 2.0f * cy * dx_opt * by + cz * by * by;
        return q <= max_q;
    }
    if (in_y) {
        float bx = (dx0 > 0.0f) ? dx0 : dx1;
        float dy_opt = fminf(dy1, fmaxf(dy0, -(cy / cz) * bx));
        float q = cx * bx * bx + 2.0f * cy * bx * dy_opt + cz * dy_opt * dy_opt;
        return q <= max_q;
    }
    float bx = (dx0 > 0.0f) ? dx0 : dx1;
    float by = (dy0 > 0.0f) ? dy0 : dy1;
    float dy_opt = fminf(dy1, fmaxf(dy0, -(cy / cz) * bx));
    float q1 = cx * bx * bx + 2.0f * cy * bx * dy_opt + cz * dy_opt * dy_opt;
    if (q1 <= max_q) return true;
    float dx_opt = fminf(dx1, fmaxf(dx0, -(cy / cx) * by));
    float q2 = cx * dx_opt * dx_opt + 2.0f * cy * dx_opt * by + cz * by * by;
    return q2 <= max_q;
}

// ============================================================================
// 0. Scene Warmup Precomputation Kernel
// ============================================================================
__global__ void k_precompute_scene(
    int N, int K,
    const float* __restrict__ anchor,
    const float* __restrict__ raw_scaling,
    const float* __restrict__ raw_rot,
    const float* __restrict__ offsets,
    float* __restrict__ out_cov3d,
    float* __restrict__ out_scale3,
    float* __restrict__ out_all_xyz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float ax = anchor[3 * idx + 0];
    float ay = anchor[3 * idx + 1];
    float az = anchor[3 * idx + 2];

    float s0 = expf(raw_scaling[6 * idx + 0]);
    float s1 = expf(raw_scaling[6 * idx + 1]);
    float s2 = expf(raw_scaling[6 * idx + 2]);
    float s3 = expf(raw_scaling[6 * idx + 3]);
    float s4 = expf(raw_scaling[6 * idx + 4]);
    float s5 = expf(raw_scaling[6 * idx + 5]);

    out_scale3[3 * idx + 0] = s3;
    out_scale3[3 * idx + 1] = s4;
    out_scale3[3 * idx + 2] = s5;

    float q0 = raw_rot[4 * idx + 0];
    float q1 = raw_rot[4 * idx + 1];
    float q2 = raw_rot[4 * idx + 2];
    float q3 = raw_rot[4 * idx + 3];
    float nsq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
    float inv_n = (nsq > 1e-24f) ? rsqrtf(nsq) : 1.0f;
    q0 *= inv_n; q1 *= inv_n; q2 *= inv_n; q3 *= inv_n;

    computeCov3DScalar(s0, s1, s2, q0, q1, q2, q3, out_cov3d + 6 * idx);

    const float* off_in = offsets + (size_t)idx * K * 3;
    float* xyz_out = out_all_xyz + (size_t)idx * K * 3;
    for (int k = 0; k < K; k++) {
        xyz_out[3 * k + 0] = ax + off_in[3 * k + 0] * s0;
        xyz_out[3 * k + 1] = ay + off_in[3 * k + 1] * s1;
        xyz_out[3 * k + 2] = az + off_in[3 * k + 2] * s2;
    }
}

// ============================================================================
// 1. Deterministic Anchor Prefilter + Compaction
// ============================================================================
__global__ void k_prefilter_count(
    int N,
    const float* __restrict__ anchor_pos,
    const float* __restrict__ anchor_cov3d,
    float scale_mod_sq,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    int W, int H,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    int grid_x, int grid_y,
    uint8_t* __restrict__ vis_mask,
    uint32_t* __restrict__ block_counts)
{
    __shared__ float s_view[16];
    __shared__ float s_proj[16];
    __shared__ uint32_t s_warp_counts[8];

    if (threadIdx.x < 16) {
        s_view[threadIdx.x] = viewmatrix[threadIdx.x];
        s_proj[threadIdx.x] = projmatrix[threadIdx.x];
    }
    __syncthreads();

    int idx = blockIdx.x * 256 + threadIdx.x;
    bool vis = false;
    if (idx < N) {
        float px = anchor_pos[3 * idx + 0];
        float py = anchor_pos[3 * idx + 1];
        float pz = anchor_pos[3 * idx + 2];

        float tz = s_view[2] * px + s_view[6] * py + s_view[10] * pz + s_view[14];
        if (tz > 0.2f) {
            float tx = s_view[0] * px + s_view[4] * py + s_view[8] * pz + s_view[12];
            float ty = s_view[1] * px + s_view[5] * py + s_view[9] * pz + s_view[13];

            float c3d[6];
            const float* src_c = anchor_cov3d + 6 * idx;
            #pragma unroll
            for (int i = 0; i < 6; i++) c3d[i] = src_c[i] * scale_mod_sq;

            float3 cov = computeCov2DScalar(tx, ty, tz, focal_x, focal_y, tan_fovx, tan_fovy, c3d, s_view);
            float det = cov.x * cov.z - cov.y * cov.y;
            if (det != 0.0f) {
                float mid = 0.5f * (cov.x + cov.z);
                float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
                int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(mid + disc, mid - disc)));
                if (my_radius > 0) {
                    float hom_x = s_proj[0] * px + s_proj[4] * py + s_proj[8] * pz + s_proj[12];
                    float hom_y = s_proj[1] * px + s_proj[5] * py + s_proj[9] * pz + s_proj[13];
                    float hom_w = s_proj[3] * px + s_proj[7] * py + s_proj[11] * pz + s_proj[15];
                    float inv_w = 1.0f / (hom_w + 0.0000001f);
                    float2 pt = make_float2(ndc2Pix(hom_x * inv_w, W), ndc2Pix(hom_y * inv_w, H));
                    int xmin, ymin, xmax, ymax;
                    getRectPrefilter(pt, my_radius, xmin, ymin, xmax, ymax, grid_x, grid_y);
                    if ((xmax - xmin) * (ymax - ymin) > 0) {
                        vis = true;
                    }
                }
            }
        }
        vis_mask[idx] = vis ? 1 : 0;
    }

    uint32_t ballot = __ballot_sync(0xffffffff, vis);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp_counts[warp] = __popc(ballot);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; w++) sum += s_warp_counts[w];
        block_counts[blockIdx.x] = sum;
    }
}

__global__ void k_count_external_mask(
    int N,
    const uint8_t* __restrict__ vis_mask,
    uint32_t* __restrict__ block_counts)
{
    __shared__ uint32_t s_warp_counts[8];
    int idx = blockIdx.x * 256 + threadIdx.x;
    bool vis = (idx < N) ? (vis_mask[idx] != 0) : false;
    uint32_t ballot = __ballot_sync(0xffffffff, vis);
    if ((threadIdx.x & 31) == 0) s_warp_counts[threadIdx.x >> 5] = __popc(ballot);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; w++) sum += s_warp_counts[w];
        block_counts[blockIdx.x] = sum;
    }
}

__global__ void k_scan_exclusive_single(
    int num_blocks,
    const uint32_t* __restrict__ block_counts,
    uint32_t* __restrict__ block_offsets,
    uint32_t* __restrict__ out_total)
{
    typedef cub::BlockScan<uint32_t, 1024> BlockScan;
    __shared__ typename BlockScan::TempStorage temp_storage;
    RunningPrefixCallback prefix_op(0);

    for (int base = 0; base < num_blocks; base += 1024) {
        int i = base + threadIdx.x;
        uint32_t val = (i < num_blocks) ? block_counts[i] : 0;
        uint32_t excl = 0;
        BlockScan(temp_storage).ExclusiveSum(val, excl, prefix_op);
        __syncthreads();
        if (i < num_blocks) {
            block_offsets[i] = excl;
        }
    }
    if (threadIdx.x == 0) {
        *out_total = prefix_op.running_total;
    }
}

__global__ void k_compact_mask_deterministic(
    int N,
    const uint8_t* __restrict__ vis_mask,
    const uint32_t* __restrict__ block_offsets,
    uint32_t* __restrict__ vis_indices)
{
    __shared__ uint32_t s_warp_offsets[8];
    int idx = blockIdx.x * 256 + threadIdx.x;
    bool vis = (idx < N) ? (vis_mask[idx] != 0) : false;

    uint32_t ballot = __ballot_sync(0xffffffff, vis);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp_offsets[warp] = __popc(ballot);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t acc = block_offsets[blockIdx.x];
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            uint32_t c = s_warp_offsets[w];
            s_warp_offsets[w] = acc;
            acc += c;
        }
    }
    __syncthreads();

    if (vis) {
        uint32_t lane_prefix = __popc(ballot & ((1u << lane) - 1u));
        vis_indices[s_warp_offsets[warp] + lane_prefix] = (uint32_t)idx;
    }
}

// ============================================================================
// 2. Bank-Conflict-Free Register-Tiled Fused MLP + Projection Kernel
// ============================================================================
// New transposed/padded parameter layout:
//   W0_opa_T [36 * 32], b0_opa [32]
//   W1_opa_P [10 * 33], b1_opa [10]
//   W0_cov_T [36 * 32], b0_cov [32]
//   W1_cov_P [70 * 33], b1_cov [70]
//   W0_col_T [36 * 32], b0_col [32]
//   W1_col_P [30 * 33], b1_col [30]
//   (Optional FB: W0_fb [32 * 4], b0_fb [32], W1_fb [3 * 32], b1_fb [3])
struct FusedMlpOffsetsV2 {
    static constexpr int W0_OPA_T = 0;
    static constexpr int B0_OPA = W0_OPA_T + 36 * 32;
    static constexpr int W1_OPA_P = B0_OPA + 32;
    static constexpr int B1_OPA = W1_OPA_P + 10 * 33;

    static constexpr int W0_COV_T = B1_OPA + 10;
    static constexpr int B0_COV = W0_COV_T + 36 * 32;
    static constexpr int W1_COV_P = B0_COV + 32;
    static constexpr int B1_COV = W1_COV_P + 70 * 33;

    static constexpr int W0_COL_T = B1_COV + 70;
    static constexpr int B0_COL = W0_COL_T + 36 * 32;
    static constexpr int W1_COL_P = B0_COL + 32;
    static constexpr int B1_COL = W1_COL_P + 30 * 33;
    static constexpr int BASE_TOTAL = B1_COL + 30; // 7292 floats

    static constexpr int W0_FB = BASE_TOTAL;
    static constexpr int B0_FB = W0_FB + 32 * 4;
    static constexpr int W1_FB = B0_FB + 32;
    static constexpr int B1_FB = W1_FB + 3 * 32;
    static constexpr int FB_TOTAL = B1_FB + 3; // 7551 floats
};

// Helper: Zero-bank-conflict register-tiled Layer-0 GEMM [32 anchors, in_dim] x [in_dim, 32] + ReLU
// Warp w (0..3) computes anchors [8*w .. 8*w + 7] across all 32 hidden units (lane = h = 0..31)!
__forceinline__ __device__ void evalLayer0Tiled(
    int warp, int lane, int count, int in_dim,
    uint32_t active_mask,
    const float (* __restrict__ s_in_T)[32],
    const float* __restrict__ W0_T,
    const float* __restrict__ b0,
    float (* __restrict__ s_h)[33])
{
    const int a_base = warp << 3;
    if (a_base >= count) return;
    if (((active_mask >> a_base) & 0xFFu) == 0u) return;

    const float bias = b0[lane];
    float acc0 = bias, acc1 = bias, acc2 = bias, acc3 = bias;
    float acc4 = bias, acc5 = bias, acc6 = bias, acc7 = bias;

    #pragma unroll
    for (int c = 0; c < 35; c++) {
        float w = W0_T[c * 32 + lane];
        const float4* in4 = reinterpret_cast<const float4*>(&s_in_T[c][a_base]);
        float4 x03 = in4[0];
        float4 x47 = in4[1];
        acc0 += w * x03.x;
        acc1 += w * x03.y;
        acc2 += w * x03.z;
        acc3 += w * x03.w;
        acc4 += w * x47.x;
        acc5 += w * x47.y;
        acc6 += w * x47.z;
        acc7 += w * x47.w;
    }
    if (in_dim == 36) {
        float w = W0_T[35 * 32 + lane];
        const float4* in4 = reinterpret_cast<const float4*>(&s_in_T[35][a_base]);
        float4 x03 = in4[0];
        float4 x47 = in4[1];
        acc0 += w * x03.x;
        acc1 += w * x03.y;
        acc2 += w * x03.z;
        acc3 += w * x03.w;
        acc4 += w * x47.x;
        acc5 += w * x47.y;
        acc6 += w * x47.z;
        acc7 += w * x47.w;
    }

    s_h[a_base + 0][lane] = fmaxf(0.0f, acc0);
    s_h[a_base + 1][lane] = fmaxf(0.0f, acc1);
    s_h[a_base + 2][lane] = fmaxf(0.0f, acc2);
    s_h[a_base + 3][lane] = fmaxf(0.0f, acc3);
    s_h[a_base + 4][lane] = fmaxf(0.0f, acc4);
    s_h[a_base + 5][lane] = fmaxf(0.0f, acc5);
    s_h[a_base + 6][lane] = fmaxf(0.0f, acc6);
    s_h[a_base + 7][lane] = fmaxf(0.0f, acc7);
}

template <bool USE_FEAT_BANK>
__global__ void __launch_bounds__(128, 2)
k_fused_mlp_project_32_10(
    const uint32_t* __restrict__ d_num_vis,
    const uint32_t* __restrict__ vis_indices,
    const float* __restrict__ anchor_pos,
    const float* __restrict__ anchor_feat,
    const float* __restrict__ anchor_scale3,
    const float* __restrict__ all_xyz,
    const float* __restrict__ mlp_params,
    const float* __restrict__ app_bias_shift,
    int in_dim_opa, int in_dim_cov, int in_dim_col,
    float scale_modifier,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ campos,
    int W, int H,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    int grid_x, int grid_y,
    PackedGauss* __restrict__ out_packed_gauss,
    float* __restrict__ out_depths,
    ushort4* __restrict__ out_rects,
    uint64_t* __restrict__ out_tile_masks,
    uint32_t* __restrict__ out_local_tile_offs,
    uint32_t* __restrict__ out_chunk_tiles,
    uint32_t* __restrict__ out_chunk_scount)
{
    constexpr int PARAM_COUNT = USE_FEAT_BANK ? FusedMlpOffsetsV2::FB_TOTAL : FusedMlpOffsetsV2::BASE_TOTAL;
    __shared__ __align__(16) float s_in_T[36][32];
    __shared__ float s_params[PARAM_COUNT];
    __shared__ float s_view[16];
    __shared__ float s_proj[16];
    __shared__ float s_cam[3];

    __shared__ uint32_t s_aid[32];
    __shared__ float s_h[32][33];

    __shared__ uint8_t s_cand_a[320];
    __shared__ uint8_t s_cand_k[320];
    __shared__ float s_cand_opa[320];
    __shared__ uint32_t s_anchor_opa_active;
    __shared__ uint32_t s_anchor_col_active;
    __shared__ int s_num_cand;
    __shared__ int s_num_surv;

    __shared__ uint8_t s_surv_a[320];
    __shared__ uint8_t s_surv_k[320];
    __shared__ uint16_t s_surv_rxy[320];
    __shared__ uint32_t s_surv_tiles[320];
    __shared__ uint32_t s_warp_scan[4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < PARAM_COUNT; i += 128) {
        s_params[i] = mlp_params[i];
    }
    if (tid < 16) {
        s_view[tid] = viewmatrix[tid];
        s_proj[tid] = projmatrix[tid];
    }
    if (tid < 3) {
        s_cam[tid] = campos[tid];
    }
    __syncthreads();
    if (app_bias_shift != nullptr && tid < 32) {
        s_params[FusedMlpOffsetsV2::B0_COL + tid] += app_bias_shift[tid];
    }
    __syncthreads();

    const int num_vis = (int)(*d_num_vis);
    const int num_chunks = (num_vis + CHUNK_ANCHORS - 1) / CHUNK_ANCHORS;

    const float* W0_opa_T = s_params + FusedMlpOffsetsV2::W0_OPA_T;
    const float* b0_opa   = s_params + FusedMlpOffsetsV2::B0_OPA;
    const float* W1_opa_P = s_params + FusedMlpOffsetsV2::W1_OPA_P;
    const float* b1_opa   = s_params + FusedMlpOffsetsV2::B1_OPA;

    const float* W0_cov_T = s_params + FusedMlpOffsetsV2::W0_COV_T;
    const float* b0_cov   = s_params + FusedMlpOffsetsV2::B0_COV;
    const float* W1_cov_P = s_params + FusedMlpOffsetsV2::W1_COV_P;
    const float* b1_cov   = s_params + FusedMlpOffsetsV2::B1_COV;

    const float* W0_col_T = s_params + FusedMlpOffsetsV2::W0_COL_T;
    const float* b0_col   = s_params + FusedMlpOffsetsV2::B0_COL;
    const float* W1_col_P = s_params + FusedMlpOffsetsV2::W1_COL_P;
    const float* b1_col   = s_params + FusedMlpOffsetsV2::B1_COL;

    for (int chunk_id = blockIdx.x; chunk_id < num_chunks; chunk_id += gridDim.x) {
        const int base_v = chunk_id * CHUNK_ANCHORS;
        const int count = min(CHUNK_ANCHORS, num_vis - base_v);

        if (tid < 32) {
            uint32_t aid = (tid < count) ? vis_indices[base_v + tid] : 0u;
            s_aid[tid] = aid;
            if (tid < count) {
                float ax = anchor_pos[3 * aid + 0];
                float ay = anchor_pos[3 * aid + 1];
                float az = anchor_pos[3 * aid + 2];
                float dx = ax - s_cam[0];
                float dy = ay - s_cam[1];
                float dz = az - s_cam[2];
                float dist = sqrtf(dx * dx + dy * dy + dz * dz);
                float inv_d = 1.0f / fmaxf(dist, 1e-12f);
                s_in_T[32][tid] = dx * inv_d;
                s_in_T[33][tid] = dy * inv_d;
                s_in_T[34][tid] = dz * inv_d;
                s_in_T[35][tid] = dist;
            } else {
                s_in_T[32][tid] = 0.0f;
                s_in_T[33][tid] = 0.0f;
                s_in_T[34][tid] = 0.0f;
                s_in_T[35][tid] = 0.0f;
            }
        }
        if (tid == 0) {
            s_anchor_opa_active = 0u;
            s_anchor_col_active = 0u;
            s_num_cand = 0;
            s_num_surv = 0;
        }
        __syncthreads();

        // Coalesced float4 load of anchor_feat [count, 32] into transposed s_in_T[36][32]
        for (int idx4 = tid; idx4 < count * 8; idx4 += 128) {
            int a = idx4 >> 3;
            int f4 = idx4 & 7;
            const float4* fptr = reinterpret_cast<const float4*>(anchor_feat + (size_t)s_aid[a] * 32);
            float4 v = fptr[f4];
            s_in_T[f4 * 4 + 0][a] = v.x;
            s_in_T[f4 * 4 + 1][a] = v.y;
            s_in_T[f4 * 4 + 2][a] = v.z;
            s_in_T[f4 * 4 + 3][a] = v.w;
        }
        __syncthreads();

        if constexpr (USE_FEAT_BANK) {
            const float* W0_fb = s_params + FusedMlpOffsetsV2::W0_FB;
            const float* b0_fb = s_params + FusedMlpOffsetsV2::B0_FB;
            const float* W1_fb = s_params + FusedMlpOffsetsV2::W1_FB;
            const float* b1_fb = s_params + FusedMlpOffsetsV2::B1_FB;
            if (tid < count) {
                int a = tid;
                float vx = s_in_T[32][a], vy = s_in_T[33][a], vz = s_in_T[34][a], vd = s_in_T[35][a];
                float hfb[32];
                for (int j = 0; j < 32; j++) {
                    const float* w = W0_fb + j * 4;
                    hfb[j] = fmaxf(0.0f, w[0] * vx + w[1] * vy + w[2] * vz + w[3] * vd + b0_fb[j]);
                }
                float l0 = b1_fb[0], l1 = b1_fb[1], l2 = b1_fb[2];
                for (int j = 0; j < 32; j++) {
                    l0 += W1_fb[0 * 32 + j] * hfb[j];
                    l1 += W1_fb[1 * 32 + j] * hfb[j];
                    l2 += W1_fb[2 * 32 + j] * hfb[j];
                }
                float m = fmaxf(l0, fmaxf(l1, l2));
                float e0 = expf(l0 - m), e1 = expf(l1 - m), e2 = expf(l2 - m);
                float inv_s = 1.0f / (e0 + e1 + e2);
                float bw0 = e0 * inv_s, bw1 = e1 * inv_s, bw2 = e2 * inv_s;
                float orig[32];
                #pragma unroll
                for (int c = 0; c < 32; c++) orig[c] = s_in_T[c][a];
                #pragma unroll
                for (int c = 0; c < 32; c++) {
                    s_in_T[c][a] = orig[(c & 7) * 4] * bw0 + orig[(c & 15) * 2] * bw1 + orig[c] * bw2;
                }
            }
            __syncthreads();
        }

        // ---- Step 2A: Tiled Zero-Bank-Conflict Opacity MLP Layer 0 ----
        evalLayer0Tiled(warp, lane, count, in_dim_opa, 0xFFFFFFFFu, s_in_T, W0_opa_T, b0_opa, s_h);
        __syncthreads();

        // ---- Step 2B: Register-Tiled Zero-Bank-Conflict Opacity Layer 1 + Near-Plane Cull + Compaction ----
        // Reuse s_cand_opa[320] temporarily to store all 32*10 opacities in [a * 10 + k] deterministic order!
        {
            const int k_start = (warp == 0) ? 0 : ((warp == 1) ? 3 : ((warp == 2) ? 6 : 8));
            const int k_cnt   = (warp < 2) ? 3 : 2;
            if (lane < count) {
                float acc0 = b1_opa[k_start + 0];
                float acc1 = b1_opa[k_start + 1];
                float acc2 = (k_cnt == 3) ? b1_opa[k_start + 2] : 0.0f;
                const float* w0 = W1_opa_P + (k_start + 0) * 33;
                const float* w1 = W1_opa_P + (k_start + 1) * 33;
                const float* w2 = (k_cnt == 3) ? (W1_opa_P + (k_start + 2) * 33) : w0;
                #pragma unroll
                for (int j = 0; j < 32; j++) {
                    float hv = s_h[lane][j];
                    acc0 += w0[j] * hv;
                    acc1 += w1[j] * hv;
                    if (k_cnt == 3) acc2 += w2[j] * hv;
                }
                s_cand_opa[lane * 10 + k_start + 0] = fast_tanh(acc0);
                s_cand_opa[lane * 10 + k_start + 1] = fast_tanh(acc1);
                if (k_cnt == 3) s_cand_opa[lane * 10 + k_start + 2] = fast_tanh(acc2);
            }
        }
        __syncthreads();

        const int total_pairs = count * 10;
        // Read s_cand_opa before compacting in-place (each step base_p..base_p+127 writes pos <= base_p+tid!)
        for (int base_p = 0; base_p < total_pairs; base_p += 128) {
            int p = base_p + tid;
            bool keep = false;
            int a = 0, k = 0;
            float opa = 0.0f;
            if (p < total_pairs) {
                opa = s_cand_opa[p];
                if (opa >= (1.0f / 255.0f)) {
                    a = p / 10;
                    k = p - a * 10;
                    const float* xyz = all_xyz + ((size_t)s_aid[a] * 10 + k) * 3;
                    float tz = s_view[2] * xyz[0] + s_view[6] * xyz[1] + s_view[10] * xyz[2] + s_view[14];
                    if (tz > 0.2f) {
                        keep = true;
                        atomicOr(&s_anchor_opa_active, (1u << a));
                    }
                }
            }
            uint32_t ballot = __ballot_sync(0xffffffff, keep);
            if (lane == 0) s_warp_scan[warp] = __popc(ballot);
            __syncthreads();

            int base_cand = s_num_cand;
            if (tid == 0) {
                uint32_t acc = (uint32_t)base_cand;
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    uint32_t c = s_warp_scan[w];
                    s_warp_scan[w] = acc;
                    acc += c;
                }
                s_num_cand = (int)acc;
            }
            __syncthreads();

            if (keep) {
                uint32_t pos = s_warp_scan[warp] + __popc(ballot & ((1u << lane) - 1u));
                s_cand_a[pos] = (uint8_t)a;
                s_cand_k[pos] = (uint8_t)k;
                s_cand_opa[pos] = opa;
            }
            __syncthreads();
        }

        const int num_cand = s_num_cand;
        if (num_cand == 0) {
            if (tid == 0) {
                out_chunk_tiles[chunk_id] = 0;
                out_chunk_scount[chunk_id] = 0;
            }
            __syncthreads();
            continue;
        }

        // ---- Step 2C: Tiled Zero-Bank-Conflict Cov MLP Layer 0 ----
        evalLayer0Tiled(warp, lane, count, in_dim_cov, s_anchor_opa_active, s_in_T, W0_cov_T, b0_cov, s_h);
        __syncthreads();

        // ---- Step 2D: Cov MLP Layer 1 (stride 33!) + Projection + Tight Conic Culling ----
        const size_t chunk_out_base = (size_t)chunk_id * (CHUNK_ANCHORS * 10);
        for (int base_c = 0; base_c < num_cand; base_c += 128) {
            int ci = base_c + tid;
            bool surv = false;
            int a = 0, k = 0;
            float opa = 0.0f;
            float2 pt_img = make_float2(0.0f, 0.0f);
            float tz = 0.0f;
            float3 conic = make_float3(0.0f, 0.0f, 0.0f);
            ushort4 rect_u16 = make_ushort4(0, 0, 0, 0);
            uint64_t tmask = 0ULL;
            uint32_t tiles = 0;
            uint8_t rx8 = 255, ry8 = 255;

            if (ci < num_cand) {
                a = s_cand_a[ci];
                k = s_cand_k[ci];
                opa = s_cand_opa[ci];
                uint32_t aid = s_aid[a];

                const float* hvec = s_h[a];
                float sr[7];
                const int row_base = k * 7;
                #pragma unroll
                for (int r = 0; r < 7; r++) {
                    const float* w = W1_cov_P + (row_base + r) * 33;
                    float sum = b1_cov[row_base + r];
                    #pragma unroll
                    for (int j = 0; j < 32; j++) sum += w[j] * hvec[j];
                    sr[r] = sum;
                }

                float sx = scale_modifier * anchor_scale3[3 * aid + 0] * fast_sigmoid(sr[0]);
                float sy = scale_modifier * anchor_scale3[3 * aid + 1] * fast_sigmoid(sr[1]);
                float sz = scale_modifier * anchor_scale3[3 * aid + 2] * fast_sigmoid(sr[2]);

                float q0 = sr[3], q1 = sr[4], q2 = sr[5], q3 = sr[6];
                float nsq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
                float inv_n = (nsq > 1e-24f) ? rsqrtf(nsq) : (1.0f / 1e-12f);
                q0 *= inv_n; q1 *= inv_n; q2 *= inv_n; q3 *= inv_n;

                float c3d[6];
                computeCov3DScalar(sx, sy, sz, q0, q1, q2, q3, c3d);

                const float* xyz = all_xyz + ((size_t)aid * 10 + k) * 3;
                float px = xyz[0], py = xyz[1], pz = xyz[2];
                float tx = s_view[0] * px + s_view[4] * py + s_view[8] * pz + s_view[12];
                float ty = s_view[1] * px + s_view[5] * py + s_view[9] * pz + s_view[13];
                tz = s_view[2] * px + s_view[6] * py + s_view[10] * pz + s_view[14];

                float3 cov = computeCov2DScalar(tx, ty, tz, focal_x, focal_y, tan_fovx, tan_fovy, c3d, s_view);
                float det = cov.x * cov.z - cov.y * cov.y;
                if (det > 0.0f) {
                    float det_inv = 1.0f / det;
                    conic = make_float3(cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv);

                    float mid = 0.5f * (cov.x + cov.z);
                    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
                    int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(mid + disc, mid - disc)));

                    float hom_x = s_proj[0] * px + s_proj[4] * py + s_proj[8] * pz + s_proj[12];
                    float hom_y = s_proj[1] * px + s_proj[5] * py + s_proj[9] * pz + s_proj[13];
                    float hom_w = s_proj[3] * px + s_proj[7] * py + s_proj[11] * pz + s_proj[15];
                    float inv_w = 1.0f / (hom_w + 0.0000001f);
                    pt_img = make_float2(ndc2Pix(hom_x * inv_w, W), ndc2Pix(hom_y * inv_w, H));

                    int b_xmin, b_ymin, b_xmax, b_ymax;
                    getRectBase(pt_img, my_radius, b_xmin, b_ymin, b_xmax, b_ymax, grid_x, grid_y);

                    if (b_xmax > b_xmin && b_ymax > b_ymin) {
                        float max_q = 2.0f * __logf(255.0f * opa) + 0.01f;
                        int rx = min(my_radius, max(1, (int)ceilf(sqrtf(max_q * cov.x))));
                        int ry = min(my_radius, max(1, (int)ceilf(sqrtf(max_q * cov.z))));
                        rx8 = (uint8_t)min(255, rx);
                        ry8 = (uint8_t)min(255, ry);

                        int t_xmin = max(b_xmin, (int)floorf((pt_img.x - (float)rx) / (float)BLOCK_X));
                        int t_ymin = max(b_ymin, (int)floorf((pt_img.y - (float)ry) / (float)BLOCK_Y));
                        int t_xmax = min(b_xmax, (int)floorf((pt_img.x + (float)rx) / (float)BLOCK_X) + 1);
                        int t_ymax = min(b_ymax, (int)floorf((pt_img.y + (float)ry) / (float)BLOCK_Y) + 1);

                        if (t_xmax > t_xmin && t_ymax > t_ymin) {
                            int rw = t_xmax - t_xmin;
                            int rh = t_ymax - t_ymin;
                            int area = rw * rh;
                            if (area == 1) {
                                if (tileIntersectsEllipse(t_xmin, t_ymin, W, H, pt_img, conic, max_q)) {
                                    tmask = 1ULL;
                                    tiles = 1u;
                                }
                            } else if (area <= 63) {
                                int bit = 0;
                                for (int yy = t_ymin; yy < t_ymax; yy++) {
                                    for (int xx = t_xmin; xx < t_xmax; xx++, bit++) {
                                        if (tileIntersectsEllipse(xx, yy, W, H, pt_img, conic, max_q)) {
                                            tmask |= (1ULL << bit);
                                        }
                                    }
                                }
                                tiles = (uint32_t)__popcll(tmask);
                            } else {
                                tmask = ~0ULL;
                                tiles = (uint32_t)area;
                            }

                            if (tiles > 0u) {
                                surv = true;
                                rect_u16 = make_ushort4((uint16_t)t_xmin, (uint16_t)t_ymin, (uint16_t)t_xmax, (uint16_t)t_ymax);
                                atomicOr(&s_anchor_col_active, (1u << a));
                            }
                        }
                    }
                }
            }

            uint32_t ballot = __ballot_sync(0xffffffff, surv);
            if (lane == 0) s_warp_scan[warp] = __popc(ballot);
            __syncthreads();

            int base_surv = s_num_surv;
            if (tid == 0) {
                uint32_t acc = (uint32_t)base_surv;
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    uint32_t c = s_warp_scan[w];
                    s_warp_scan[w] = acc;
                    acc += c;
                }
                s_num_surv = (int)acc;
            }
            __syncthreads();

            if (surv) {
                uint32_t pos = s_warp_scan[warp] + __popc(ballot & ((1u << lane) - 1u));
                s_surv_a[pos] = (uint8_t)a;
                s_surv_k[pos] = (uint8_t)k;
                s_surv_rxy[pos] = (uint16_t)rx8 | ((uint16_t)ry8 << 8);
                s_surv_tiles[pos] = tiles;

                size_t g_idx = chunk_out_base + pos;
                out_depths[g_idx] = tz;
                out_rects[g_idx] = rect_u16;
                out_tile_masks[g_idx] = tmask;
                float4* pg4 = reinterpret_cast<float4*>(out_packed_gauss + g_idx);
                pg4[0] = make_float4(pt_img.x, pt_img.y, conic.x, conic.y);
                float2* pg2 = reinterpret_cast<float2*>(&out_packed_gauss[g_idx].cz);
                pg2[0] = make_float2(conic.z, opa);
            }
            __syncthreads();
        }

        const int num_surv = s_num_surv;
        if (num_surv == 0) {
            if (tid == 0) {
                out_chunk_tiles[chunk_id] = 0;
                out_chunk_scount[chunk_id] = 0;
            }
            __syncthreads();
            continue;
        }

        // ---- Step 2E: Tiled Zero-Bank-Conflict Color MLP Layer 0 ----
        evalLayer0Tiled(warp, lane, count, in_dim_col, s_anchor_col_active, s_in_T, W0_col_T, b0_col, s_h);
        __syncthreads();

        // ---- Step 2F: Color MLP Layer 1 + Aligned 64-bit Tail Write + Parallel 128-Thread Prefix Sum ----
        for (int s = tid; s < num_surv; s += 128) {
            int a = s_surv_a[s];
            int k = s_surv_k[s];
            const float* hvec = s_h[a];
            const int row_base = k * 3;
            float rgb[3];
            #pragma unroll
            for (int ch = 0; ch < 3; ch++) {
                const float* w = W1_col_P + (row_base + ch) * 33;
                float sum = b1_col[row_base + ch];
                #pragma unroll
                for (int j = 0; j < 32; j++) sum += w[j] * hvec[j];
                rgb[ch] = fast_sigmoid(sum);
            }
            size_t g_idx = chunk_out_base + s;
            uint64_t r16 = (uint64_t)(uint16_t)(rgb[0] * 65535.0f + 0.5f);
            uint64_t g16 = (uint64_t)(uint16_t)(rgb[1] * 65535.0f + 0.5f);
            uint64_t b16 = (uint64_t)(uint16_t)(rgb[2] * 65535.0f + 0.5f);
            uint64_t rxy = (uint64_t)s_surv_rxy[s];
            uint64_t tail64 = r16 | (g16 << 16) | (b16 << 32) | (rxy << 48);
            *reinterpret_cast<uint64_t*>(&out_packed_gauss[g_idx].r16) = tail64;
        }

        // Parallel 128-thread inclusive prefix sum over s_surv_tiles[0 .. num_surv-1]
        uint32_t running = 0u;
        for (int base_s = 0; base_s < num_surv; base_s += 128) {
            int s = base_s + tid;
            uint32_t v = (s < num_surv) ? s_surv_tiles[s] : 0u;
            // Intra-warp inclusive scan
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                uint32_t n = __shfl_up_sync(0xffffffff, v, d);
                if (lane >= d) v += n;
            }
            if (lane == 31) s_warp_scan[warp] = v;
            __syncthreads();
            uint32_t warp_off = running;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                if (w < warp) warp_off += s_warp_scan[w];
            }
            uint32_t total_step = running + s_warp_scan[0] + s_warp_scan[1] + s_warp_scan[2] + s_warp_scan[3];
            if (s < num_surv) {
                out_local_tile_offs[chunk_out_base + s] = warp_off + v;
            }
            running = total_step;
            __syncthreads();
        }
        if (tid == 0) {
            out_chunk_tiles[chunk_id] = running;
            out_chunk_scount[chunk_id] = (uint32_t)num_surv;
        }
        __syncthreads();
    }
}

// ============================================================================
// 3. Scan Chunk Tile Counts + Zero Tile Ranges
// ============================================================================
__global__ void k_scan_chunks_and_zero_ranges(
    const uint32_t* __restrict__ d_num_vis,
    const uint32_t* __restrict__ chunk_tiles,
    uint32_t* __restrict__ chunk_tile_offsets,
    uint32_t* __restrict__ h_pinned_num_rendered,
    uint32_t* __restrict__ d_num_rendered,
    int num_tiles,
    uint2* __restrict__ ranges)
{
    for (int t = threadIdx.x; t < num_tiles; t += 1024) {
        ranges[t] = make_uint2(0u, 0u);
    }

    int num_vis = (int)(*d_num_vis);
    int num_chunks = (num_vis + CHUNK_ANCHORS - 1) / CHUNK_ANCHORS;

    typedef cub::BlockScan<uint32_t, 1024> BlockScan;
    __shared__ typename BlockScan::TempStorage temp_storage;
    RunningPrefixCallback prefix_op(0);

    for (int base = 0; base < num_chunks; base += 1024) {
        int i = base + threadIdx.x;
        uint32_t val = (i < num_chunks) ? chunk_tiles[i] : 0u;
        uint32_t excl = 0u;
        BlockScan(temp_storage).ExclusiveSum(val, excl, prefix_op);
        __syncthreads();
        if (i < num_chunks) {
            chunk_tile_offsets[i] = excl;
        }
    }
    if (threadIdx.x == 0) {
        uint32_t total = prefix_op.running_total;
        *d_num_rendered = total;
        *h_pinned_num_rendered = total;
    }
}

// ============================================================================
// 4. Chunked Warp-Cooperative DuplicateWithKeys (Shared-Memory Preloaded + O(1) Bit Select)
// ============================================================================
__forceinline__ __device__ int selectNthBit64(uint64_t m, uint32_t rank) {
    uint32_t lo32 = (uint32_t)m;
    uint32_t c32 = (uint32_t)__popc(lo32);
    uint32_t w32 = (rank < c32) ? lo32 : (uint32_t)(m >> 32);
    int base = (rank < c32) ? 0 : 32;
    if (rank >= c32) rank -= c32;

    uint32_t lo16 = w32 & 0xFFFFu;
    uint32_t c16 = (uint32_t)__popc(lo16);
    if (rank >= c16) {
        w32 >>= 16;
        base += 16;
        rank -= c16;
    }

    uint32_t lo8 = w32 & 0xFFu;
    uint32_t c8 = (uint32_t)__popc(lo8);
    if (rank >= c8) {
        w32 >>= 8;
        base += 8;
        rank -= c8;
    }

    for (uint32_t r = 0; r < rank; r++) {
        w32 &= (w32 - 1u);
    }
    return base + (__ffs((int)w32) - 1);
}

template <typename KeyT>
__global__ void k_duplicate_with_keys_chunked_T(
    const uint32_t* __restrict__ d_num_vis,
    const uint32_t* __restrict__ chunk_tile_offsets,
    const uint32_t* __restrict__ chunk_tiles,
    const uint32_t* __restrict__ chunk_scount,
    const uint32_t* __restrict__ local_tile_offs,
    const float* __restrict__ depths,
    const ushort4* __restrict__ rects,
    const uint64_t* __restrict__ tile_masks,
    int grid_x,
    int depth_bits,
    KeyT* __restrict__ keys_unsorted,
    uint32_t* __restrict__ vals_unsorted)
{
    __shared__ uint32_t s_loff[320];
    __shared__ uint32_t s_dval[320];
    __shared__ ushort4 s_rect[320];
    __shared__ uint64_t s_tmask[320];

    const int num_vis = (int)(*d_num_vis);
    const int num_chunks = (num_vis + CHUNK_ANCHORS - 1) / CHUNK_ANCHORS;

    for (int chunk_id = blockIdx.x; chunk_id < num_chunks; chunk_id += gridDim.x) {
        uint32_t T_chunk = chunk_tiles[chunk_id];
        if (T_chunk == 0u) continue;

        int S_chunk = (int)chunk_scount[chunk_id];
        uint32_t chunk_base_off = chunk_tile_offsets[chunk_id];
        size_t g_base = (size_t)chunk_id * (CHUNK_ANCHORS * 10);

        for (int s = threadIdx.x; s < S_chunk; s += blockDim.x) {
            size_t g_idx = g_base + s;
            s_loff[s] = local_tile_offs[g_idx];
            s_rect[s] = rects[g_idx];
            s_tmask[s] = tile_masks[g_idx];
            uint32_t fbits = __float_as_uint(depths[g_idx]);
            if constexpr (sizeof(KeyT) == 4) {
                constexpr uint32_t MIN_BITS = 120u << 23;
                constexpr uint32_t MAX_SPAN = (32u << 23) - 1u;
                uint32_t shifted = (fbits <= MIN_BITS) ? 0u : min(fbits - MIN_BITS, MAX_SPAN);
                s_dval[s] = shifted >> (28 - depth_bits);
            } else {
                s_dval[s] = fbits;
            }
        }
        __syncthreads();

        for (uint32_t t = threadIdx.x; t < T_chunk; t += blockDim.x) {
            int lo = 0, hi = S_chunk - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (s_loff[mid] <= t) lo = mid + 1;
                else hi = mid;
            }
            int s = lo;
            uint32_t prev_off = (s == 0) ? 0u : s_loff[s - 1];
            uint32_t rank_in_g = t - prev_off;

            ushort4 rc = s_rect[s];
            uint64_t tmask = s_tmask[s];
            int rw = (int)rc.z - (int)rc.x;

            int tx, ty;
            if (tmask == ~0ULL) {
                int dy = (int)(rank_in_g / (uint32_t)rw);
                int dx = (int)(rank_in_g - (uint32_t)(dy * rw));
                tx = (int)rc.x + dx;
                ty = (int)rc.y + dy;
            } else {
                int bit = selectNthBit64(tmask, rank_in_g);
                int dy = bit / rw;
                int dx = bit - dy * rw;
                tx = (int)rc.x + dx;
                ty = (int)rc.y + dy;
            }

            uint32_t tile_id = (uint32_t)(ty * grid_x + tx);
            uint32_t dval = s_dval[s];
            uint32_t out_pos = chunk_base_off + t;

            if constexpr (sizeof(KeyT) == 4) {
                keys_unsorted[out_pos] = (tile_id << depth_bits) | dval;
            } else {
                keys_unsorted[out_pos] = ((uint64_t)tile_id << 32) | (uint64_t)dval;
            }
            vals_unsorted[out_pos] = (uint32_t)(g_base + s);
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. Identify Tile Ranges (32-bit and 64-bit)
// ============================================================================
template <typename KeyT>
__global__ void k_identify_tile_ranges_T(
    int L,
    int depth_shift,
    const KeyT* __restrict__ point_list_keys,
    uint2* __restrict__ ranges)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    KeyT key = point_list_keys[idx];
    uint32_t currtile = (uint32_t)(key >> depth_shift);
    if (idx == 0) {
        ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = (uint32_t)(point_list_keys[idx - 1] >> depth_shift);
        if (currtile != prevtile) {
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1) {
        ranges[currtile].y = L;
    }
}

// ============================================================================
// 6. Fast Ada 1-Pixel/Thread 8x4-Subtile Rasterizer with Bare exp2f & Tunable Batch
// ============================================================================
#ifndef FAST_T_THRESH
#define FAST_T_THRESH 0.0009f
#endif
#ifndef FAST_RENDER_BATCH
#define FAST_RENDER_BATCH 128
#endif

__global__ void __launch_bounds__(BLOCK_SIZE)
k_render_fast(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const PackedGauss* __restrict__ packed_gauss,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color)
{
    const int tid = threadIdx.x;
    int local_x, local_y;
    if constexpr (BLOCK_X == 16) {
        const int warp_id = tid >> 5;
        const int lane_id = tid & 31;
        local_x = ((warp_id & 1) << 3) | (lane_id & 7);
        local_y = ((warp_id >> 1) << 2) | (lane_id >> 3);
    } else {
        local_x = tid & 7;
        local_y = tid >> 3;
    }

    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint32_t pix_x = blockIdx.x * BLOCK_X + local_x;
    const uint32_t pix_y = blockIdx.y * BLOCK_Y + local_y;
    const uint32_t pix_id = W * pix_y + pix_x;
    const float pixf_x = (float)pix_x;
    const float pixf_y = (float)pix_y;

    const bool inside = (pix_x < (uint32_t)W && pix_y < (uint32_t)H);
    bool done = !inside;

    const float bg0 = bg_color[0];
    const float bg1 = bg_color[1];
    const float bg2 = bg_color[2];

    const uint2 range = ranges[blockIdx.y * horizontal_blocks + blockIdx.x];
    if (range.x >= range.y) {
        if (inside) {
            const size_t hw = (size_t)H * (size_t)W;
            out_color[pix_id] = bg0;
            out_color[hw + pix_id] = bg1;
            out_color[2 * hw + pix_id] = bg2;
        }
        return;
    }

    const int total_in_tile = (int)(range.y - range.x);
    const int rounds = (total_in_tile + FAST_RENDER_BATCH - 1) / FAST_RENDER_BATCH;
    int toDo = total_in_tile;

    __shared__ float4 s_g0[FAST_RENDER_BATCH]; // xy.x, xy.y, -0.5*LOG2E*cx, -LOG2E*cy
    __shared__ float3 s_g1[FAST_RENDER_BATCH]; // -0.5*LOG2E*cz, opa, min_power_log2
    __shared__ ushort4 s_rgb[FAST_RENDER_BATCH];

    float T = 1.0f;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;
    constexpr float INV_65535 = 1.0f / 65535.0f;
    constexpr float LOG2_E = 1.4426950408889634f;
    constexpr float NEG_HALF_LOG2_E = -0.7213475204444817f;

    for (int i = 0; i < rounds; i++, toDo -= FAST_RENDER_BATCH) {
        if (__syncthreads_and(done)) {
            break;
        }

        if (tid < FAST_RENDER_BATCH) {
            int progress = i * FAST_RENDER_BATCH + tid;
            if (progress < total_in_tile) {
                uint32_t coll_id = point_list[range.x + progress];
                PackedGauss pg = packed_gauss[coll_id];
                s_g0[tid] = make_float4(pg.xy_x, pg.xy_y, NEG_HALF_LOG2_E * pg.cx, -LOG2_E * pg.cy);
                float min_p2 = -__log2f(255.0f * pg.opa) - 1.5e-3f;
                s_g1[tid] = make_float3(NEG_HALF_LOG2_E * pg.cz, pg.opa, min_p2);
                s_rgb[tid] = make_ushort4(pg.r16, pg.g16, pg.b16, 0);
            }
        }
        __syncthreads();

        if (!__all_sync(0xffffffff, done)) {
            const int batch_end = min(FAST_RENDER_BATCH, toDo);
            for (int j = 0; !done && j < batch_end; j++) {
                float4 g0 = s_g0[j];
                float dx = g0.x - pixf_x;
                float dy = g0.y - pixf_y;
                float3 g1 = s_g1[j];
                float p2 = (g0.z * dx + g0.w * dy) * dx + (g1.x * dy) * dy;
                if (p2 < g1.z || p2 > 0.0f) {
                    continue;
                }
                float alpha = fminf(0.99f, g1.y * fast_exp2(p2));
                if (alpha < (1.0f / 255.0f)) {
                    continue;
                }
                float test_T = T * (1.0f - alpha);
                if (test_T < FAST_T_THRESH) {
                    done = true;
                    break;
                }
                ushort4 rgb16 = s_rgb[j];
                float w = (alpha * T) * INV_65535;
                C0 += (float)rgb16.x * w;
                C1 += (float)rgb16.y * w;
                C2 += (float)rgb16.z * w;
                T = test_T;
            }
        }
    }

    if (inside) {
        const size_t hw = (size_t)H * (size_t)W;
        out_color[pix_id] = C0 + T * bg0;
        out_color[hw + pix_id] = C1 + T * bg1;
        out_color[2 * hw + pix_id] = C2 + T * bg2;
    }
}

uint32_t getHigherMsbHost(uint32_t n) {
    uint32_t msb = sizeof(n) * 4;
    uint32_t step = msb;
    while (step > 1) {
        step /= 2;
        if (n >> msb) msb += step;
        else msb -= step;
    }
    if (n >> msb) msb++;
    return msb;
}

static uint32_t* g_pinned_num_rendered = nullptr;
static bool g_smem_carveout_set = false;

uint32_t* getPinnedCounter() {
    if (g_pinned_num_rendered == nullptr) {
        cudaHostAlloc((void**)&g_pinned_num_rendered, sizeof(uint32_t), cudaHostAllocDefault);
    }
    if (!g_smem_carveout_set) {
        cudaFuncSetAttribute(k_fused_mlp_project_32_10<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_fused_mlp_project_32_10<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        g_smem_carveout_set = true;
    }
    return g_pinned_num_rendered;
}

} // namespace

// ============================================================================
// Extern "C" Entry Points
// ============================================================================
struct FastSceneCtx {
    int N;
    int K;
    int use_feat_bank;
    int in_dim_opa;
    int in_dim_cov;
    int in_dim_col;

    uint64_t anchor_pos_ptr;
    uint64_t anchor_feat_ptr;
    uint64_t anchor_cov3d_ptr;
    uint64_t anchor_scale3_ptr;
    uint64_t all_xyz_ptr;
    uint64_t mlp_params_ptr;

    uint64_t vis_mask_ptr;
    uint64_t block_counts_ptr;
    uint64_t block_offsets_ptr;
    uint64_t vis_indices_ptr;
    uint64_t d_num_vis_ptr;
    uint64_t d_num_rendered_ptr;

    uint64_t packed_gauss_ptr;
    uint64_t depths_ptr;
    uint64_t rects_ptr;
    uint64_t tile_masks_ptr;
    uint64_t local_tile_offs_ptr;
    uint64_t chunk_tiles_ptr;
    uint64_t chunk_scount_ptr;
    uint64_t chunk_tile_offsets_ptr;

    int binning_capacity;
    uint64_t keys_unsorted_ptr;
    uint64_t keys_sorted_ptr;
    uint64_t vals_unsorted_ptr;
    uint64_t vals_sorted_ptr;
    uint64_t sort_temp_ptr;
    size_t sort_temp_capacity;

    int ranges_capacity;
    uint64_t ranges_ptr;
};

extern "C" {

int fast_scaffold_ping(int x) {
    return x + 100;
}

void fast_precompute_scene_cuda(
    int N, int K,
    uint64_t anchor_ptr,
    uint64_t raw_scaling_ptr,
    uint64_t raw_rot_ptr,
    uint64_t offsets_ptr,
    uint64_t out_cov3d_ptr,
    uint64_t out_scale3_ptr,
    uint64_t out_all_xyz_ptr,
    uint64_t stream_ptr)
{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int blocks = (N + 255) / 256;
    k_precompute_scene<<<blocks, 256, 0, stream>>>(
        N, K,
        (const float*)anchor_ptr,
        (const float*)raw_scaling_ptr,
        (const float*)raw_rot_ptr,
        (const float*)offsets_ptr,
        (float*)out_cov3d_ptr,
        (float*)out_scale3_ptr,
        (float*)out_all_xyz_ptr);
}

void fast_ctx_prefilter(
    const FastSceneCtx* ctx,
    float scale_modifier,
    uint64_t viewmatrix_ptr,
    uint64_t projmatrix_ptr,
    int W, int H,
    float tan_fovx, float tan_fovy,
    uint64_t stream_ptr)
{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int N = ctx->N;
    int num_blocks = (N + 255) / 256;
    float focal_y = (float)H / (2.0f * tan_fovy);
    float focal_x = (float)W / (2.0f * tan_fovx);
    int grid_x = (W + PREFILTER_BX - 1) / PREFILTER_BX;
    int grid_y = (H + PREFILTER_BY - 1) / PREFILTER_BY;

    k_prefilter_count<<<num_blocks, 256, 0, stream>>>(
        N,
        (const float*)ctx->anchor_pos_ptr,
        (const float*)ctx->anchor_cov3d_ptr,
        scale_modifier * scale_modifier,
        (const float*)viewmatrix_ptr,
        (const float*)projmatrix_ptr,
        W, H, focal_x, focal_y, tan_fovx, tan_fovy,
        grid_x, grid_y,
        (uint8_t*)ctx->vis_mask_ptr,
        (uint32_t*)ctx->block_counts_ptr);

    k_scan_exclusive_single<<<1, 1024, 0, stream>>>(
        num_blocks,
        (const uint32_t*)ctx->block_counts_ptr,
        (uint32_t*)ctx->block_offsets_ptr,
        (uint32_t*)ctx->d_num_vis_ptr);

    k_compact_mask_deterministic<<<num_blocks, 256, 0, stream>>>(
        N,
        (const uint8_t*)ctx->vis_mask_ptr,
        (const uint32_t*)ctx->block_offsets_ptr,
        (uint32_t*)ctx->vis_indices_ptr);
}

void fast_ctx_compact_external_mask(
    const FastSceneCtx* ctx,
    uint64_t ext_vis_mask_ptr,
    uint64_t stream_ptr)
{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int N = ctx->N;
    int num_blocks = (N + 255) / 256;
    k_count_external_mask<<<num_blocks, 256, 0, stream>>>(
        N, (const uint8_t*)ext_vis_mask_ptr, (uint32_t*)ctx->block_counts_ptr);
    k_scan_exclusive_single<<<1, 1024, 0, stream>>>(
        num_blocks, (const uint32_t*)ctx->block_counts_ptr, (uint32_t*)ctx->block_offsets_ptr, (uint32_t*)ctx->d_num_vis_ptr);
    k_compact_mask_deterministic<<<num_blocks, 256, 0, stream>>>(
        N, (const uint8_t*)ext_vis_mask_ptr, (const uint32_t*)ctx->block_offsets_ptr, (uint32_t*)ctx->vis_indices_ptr);
}

size_t fast_query_sort_temp_bytes(int max_instances, int max_tiles) {
    int bit = (int)getHigherMsbHost((uint32_t)max_tiles);
    size_t temp32 = 0, temp64 = 0;
    uint32_t* d_k32 = nullptr;
    uint64_t* d_k64 = nullptr;
    uint32_t* d_v = nullptr;
    cub::DeviceRadixSort::SortPairs(nullptr, temp32, d_k32, d_k32, d_v, d_v, max_instances, 0, 32);
    cub::DeviceRadixSort::SortPairs(nullptr, temp64, d_k64, d_k64, d_v, d_v, max_instances, 0, 32 + min(32, bit));
    return (temp32 > temp64 ? temp32 : temp64) + 256;
}

int fast_ctx_bin_and_render(
    const FastSceneCtx* ctx,
    int num_rendered,
    int W, int H,
    uint64_t bg_color_ptr,
    uint64_t out_color_ptr,
    uint64_t stream_ptr)
{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    int num_tiles = grid_x * grid_y;
    dim3 tile_grid(grid_x, grid_y, 1);

    if (num_rendered > 0) {
        int tile_bits = (int)getHigherMsbHost((uint32_t)num_tiles);
        bool use_32bit = (tile_bits <= 16);

        if (use_32bit) {
            int depth_bits = min(28, 32 - tile_bits);
            int total_bits = depth_bits + tile_bits;
            size_t req_temp = 0;
            cub::DeviceRadixSort::SortPairs(
                nullptr, req_temp,
                (const uint32_t*)ctx->keys_unsorted_ptr, (uint32_t*)ctx->keys_sorted_ptr,
                (const uint32_t*)ctx->vals_unsorted_ptr, (uint32_t*)ctx->vals_sorted_ptr,
                num_rendered, 0, total_bits, stream);
            if (num_rendered > ctx->binning_capacity || req_temp > ctx->sort_temp_capacity) {
                return -num_rendered;
            }

            k_duplicate_with_keys_chunked_T<uint32_t><<<512, 128, 0, stream>>>(
                (const uint32_t*)ctx->d_num_vis_ptr,
                (const uint32_t*)ctx->chunk_tile_offsets_ptr,
                (const uint32_t*)ctx->chunk_tiles_ptr,
                (const uint32_t*)ctx->chunk_scount_ptr,
                (const uint32_t*)ctx->local_tile_offs_ptr,
                (const float*)ctx->depths_ptr,
                (const ushort4*)ctx->rects_ptr,
                (const uint64_t*)ctx->tile_masks_ptr,
                grid_x,
                depth_bits,
                (uint32_t*)ctx->keys_unsorted_ptr,
                (uint32_t*)ctx->vals_unsorted_ptr);

            cub::DeviceRadixSort::SortPairs(
                (void*)ctx->sort_temp_ptr, req_temp,
                (const uint32_t*)ctx->keys_unsorted_ptr, (uint32_t*)ctx->keys_sorted_ptr,
                (const uint32_t*)ctx->vals_unsorted_ptr, (uint32_t*)ctx->vals_sorted_ptr,
                num_rendered, 0, total_bits, stream);

            k_identify_tile_ranges_T<uint32_t><<<(num_rendered + 255) / 256, 256, 0, stream>>>(
                num_rendered,
                depth_bits,
                (const uint32_t*)ctx->keys_sorted_ptr,
                (uint2*)ctx->ranges_ptr);
        } else {
            size_t req_temp = 0;
            cub::DeviceRadixSort::SortPairs(
                nullptr, req_temp,
                (const uint64_t*)ctx->keys_unsorted_ptr, (uint64_t*)ctx->keys_sorted_ptr,
                (const uint32_t*)ctx->vals_unsorted_ptr, (uint32_t*)ctx->vals_sorted_ptr,
                num_rendered, 0, 32 + tile_bits, stream);
            if (num_rendered > ctx->binning_capacity || req_temp > ctx->sort_temp_capacity) {
                return -num_rendered;
            }

            k_duplicate_with_keys_chunked_T<uint64_t><<<512, 128, 0, stream>>>(
                (const uint32_t*)ctx->d_num_vis_ptr,
                (const uint32_t*)ctx->chunk_tile_offsets_ptr,
                (const uint32_t*)ctx->chunk_tiles_ptr,
                (const uint32_t*)ctx->chunk_scount_ptr,
                (const uint32_t*)ctx->local_tile_offs_ptr,
                (const float*)ctx->depths_ptr,
                (const ushort4*)ctx->rects_ptr,
                (const uint64_t*)ctx->tile_masks_ptr,
                grid_x,
                32,
                (uint64_t*)ctx->keys_unsorted_ptr,
                (uint32_t*)ctx->vals_unsorted_ptr);

            cub::DeviceRadixSort::SortPairs(
                (void*)ctx->sort_temp_ptr, req_temp,
                (const uint64_t*)ctx->keys_unsorted_ptr, (uint64_t*)ctx->keys_sorted_ptr,
                (const uint32_t*)ctx->vals_unsorted_ptr, (uint32_t*)ctx->vals_sorted_ptr,
                num_rendered, 0, 32 + tile_bits, stream);

            k_identify_tile_ranges_T<uint64_t><<<(num_rendered + 255) / 256, 256, 0, stream>>>(
                num_rendered,
                32,
                (const uint64_t*)ctx->keys_sorted_ptr,
                (uint2*)ctx->ranges_ptr);
        }
    }

    k_render_fast<<<tile_grid, BLOCK_SIZE, 0, stream>>>(
        (const uint2*)ctx->ranges_ptr,
        (const uint32_t*)ctx->vals_sorted_ptr,
        W, H,
        (const PackedGauss*)ctx->packed_gauss_ptr,
        (const float*)bg_color_ptr,
        (float*)out_color_ptr);

    return num_rendered;
}

int fast_ctx_fused_render(
    const FastSceneCtx* ctx,
    uint64_t app_bias_shift_ptr,
    float scale_modifier,
    uint64_t viewmatrix_ptr,
    uint64_t projmatrix_ptr,
    uint64_t campos_ptr,
    int W, int H,
    float tan_fovx, float tan_fovy,
    uint64_t bg_color_ptr,
    uint64_t out_color_ptr,
    uint64_t stream_ptr)
{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    float focal_y = (float)H / (2.0f * tan_fovy);
    float focal_x = (float)W / (2.0f * tan_fovx);
    int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    int num_tiles = grid_x * grid_y;

    uint32_t* h_pinned = getPinnedCounter();

    if (ctx->use_feat_bank) {
        k_fused_mlp_project_32_10<true><<<256, 128, 0, stream>>>(
            (const uint32_t*)ctx->d_num_vis_ptr,
            (const uint32_t*)ctx->vis_indices_ptr,
            (const float*)ctx->anchor_pos_ptr,
            (const float*)ctx->anchor_feat_ptr,
            (const float*)ctx->anchor_scale3_ptr,
            (const float*)ctx->all_xyz_ptr,
            (const float*)ctx->mlp_params_ptr,
            (const float*)app_bias_shift_ptr,
            ctx->in_dim_opa, ctx->in_dim_cov, ctx->in_dim_col,
            scale_modifier,
            (const float*)viewmatrix_ptr,
            (const float*)projmatrix_ptr,
            (const float*)campos_ptr,
            W, H, focal_x, focal_y, tan_fovx, tan_fovy,
            grid_x, grid_y,
            (PackedGauss*)ctx->packed_gauss_ptr,
            (float*)ctx->depths_ptr,
            (ushort4*)ctx->rects_ptr,
            (uint64_t*)ctx->tile_masks_ptr,
            (uint32_t*)ctx->local_tile_offs_ptr,
            (uint32_t*)ctx->chunk_tiles_ptr,
            (uint32_t*)ctx->chunk_scount_ptr);
    } else {
        k_fused_mlp_project_32_10<false><<<256, 128, 0, stream>>>(
            (const uint32_t*)ctx->d_num_vis_ptr,
            (const uint32_t*)ctx->vis_indices_ptr,
            (const float*)ctx->anchor_pos_ptr,
            (const float*)ctx->anchor_feat_ptr,
            (const float*)ctx->anchor_scale3_ptr,
            (const float*)ctx->all_xyz_ptr,
            (const float*)ctx->mlp_params_ptr,
            (const float*)app_bias_shift_ptr,
            ctx->in_dim_opa, ctx->in_dim_cov, ctx->in_dim_col,
            scale_modifier,
            (const float*)viewmatrix_ptr,
            (const float*)projmatrix_ptr,
            (const float*)campos_ptr,
            W, H, focal_x, focal_y, tan_fovx, tan_fovy,
            grid_x, grid_y,
            (PackedGauss*)ctx->packed_gauss_ptr,
            (float*)ctx->depths_ptr,
            (ushort4*)ctx->rects_ptr,
            (uint64_t*)ctx->tile_masks_ptr,
            (uint32_t*)ctx->local_tile_offs_ptr,
            (uint32_t*)ctx->chunk_tiles_ptr,
            (uint32_t*)ctx->chunk_scount_ptr);
    }

    k_scan_chunks_and_zero_ranges<<<1, 1024, 0, stream>>>(
        (const uint32_t*)ctx->d_num_vis_ptr,
        (const uint32_t*)ctx->chunk_tiles_ptr,
        (uint32_t*)ctx->chunk_tile_offsets_ptr,
        h_pinned,
        (uint32_t*)ctx->d_num_rendered_ptr,
        num_tiles,
        (uint2*)ctx->ranges_ptr);

    cudaStreamSynchronize(stream);
    int num_rendered = (int)(*h_pinned);

    return fast_ctx_bin_and_render(
        ctx, num_rendered, W, H, bg_color_ptr, out_color_ptr, stream_ptr);
}

} // extern "C"
