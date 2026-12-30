#include "_fast_kernels.h"
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <cmath>
#include <algorithm>
#include <cstring>

#define BLOCK_X 16
#define BLOCK_Y 16
#define LOG2E 1.4426950408889634f
#define INV_LOG2E 0.6931471805599453f
#define LOG2_255 7.994353436858858f
#define OPACITY_THRESH (1.0f / 255.0f)
#define LARGE_TILE_THRESH 16

// Compact 7.8 KB FP16 constant memory struct -> FITS 100% INSIDE 8 KB L1 CONSTANT CACHE!!
struct MLPWeightsFP16 {
    float W1_op_v[32][4];     // 512 B (keep W1_v in FP32 for exact view projection)
    float W1_col_v[32][4];    // 512 B
    float W1_cov_v[32][4];    // 512 B
    __half2 W2_op[10][16];    // 640 B
    float b2_op[10];          // 40 B
    __half2 W2_col[30][16];   // 1920 B
    float b2_col[30];         // 120 B
    __half2 W2_cov[70][16];   // 4480 B
    float b2_cov[70];         // 280 B
}; // Total = 9,016 B (W2 tables alone = 7,040 B < 8 KB L1 const cache!)

__constant__ MLPWeightsHost c_mlp;
__constant__ MLPWeightsFP16 c_mlp_h;

static inline uint32_t getHigherMsb(uint32_t n) {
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

__forceinline__ __device__ float ndc2Pix(float v, int S) {
    return ((v + 1.0f) * S - 1.0f) * 0.5f;
}

__forceinline__ __device__ float fast_sigmoid(float x) {
    return __frcp_rn(1.0f + __expf(-x));
}

__forceinline__ __device__ float fast_tanh_pos(float x) {
    float e = __expf(-2.0f * x);
    return (1.0f - e) * __frcp_rn(1.0f + e);
}

// 32-byte aligned packed render struct (1 single L2 sector!)
struct __align__(16) RenderGauss {
    float4 d0; // { x, y, a = -0.5*LOG2E*cx, b = -LOG2E*cy }
    float4 d1; // { c = -0.5*LOG2E*cz, log2_op, rg_h2, b_h }
};

// 16-byte aligned packed dup struct (1 single LDG.128!)
// x: (rmin_y << 16) | rmin_x
// y: (rmax_y << 16) | rmax_x
// z: pre-quantized depth key (or raw float depth bits for 64-bit)
// w: tile_info (bit31=0 => 4x4 bitmask in low 16b; bit31=1 => g_tiles in low 31b)
struct LargeGaussianEntry {
    uint32_t g_idx;
    uint32_t local_off;
    uint32_t expected_tiles;
    uint32_t pad;
};

struct DevBuf {
    char* ptr = nullptr;
    size_t cap = 0;
    void ensure(size_t need) {
        if (need > cap) {
            if (ptr) cudaFree(ptr);
            size_t alloc = std::max(need, cap + (cap >> 1));
            alloc = ((alloc + 4095) / 4096) * 4096;
            cudaMalloc(&ptr, alloc);
            cap = alloc;
        }
    }
};

struct PinnedInt {
    int* ptr = nullptr;
    void init() {
        if (!ptr) cudaHostAlloc(&ptr, sizeof(int) * 4, cudaHostAllocDefault);
    }
};

static DevBuf g_vis_buf;
static DevBuf g_geom_buf;
static DevBuf g_bin_buf;
static DevBuf g_img_buf;
static PinnedInt g_pinned;
static uint64_t g_last_mask_key = 0;
static int g_last_N_total = 0;
static int* g_vis_ids_ptr = nullptr;
static int* g_d_num_vis_ptr = nullptr;

static inline char* align_ptr(char*& p, size_t bytes) {
    uintptr_t addr = (reinterpret_cast<uintptr_t>(p) + 127) & ~uintptr_t(127);
    p = reinterpret_cast<char*>(addr + bytes);
    return reinterpret_cast<char*>(addr);
}

void upload_mlp_weights(cudaStream_t stream, const MLPWeightsHost& w) {
    cudaMemcpyToSymbolAsync(c_mlp, &w, sizeof(MLPWeightsHost), 0, cudaMemcpyHostToDevice, stream);

    MLPWeightsFP16 wh;
    std::memcpy(wh.W1_op_v, w.W1_op_v, sizeof(wh.W1_op_v));
    std::memcpy(wh.W1_col_v, w.W1_col_v, sizeof(wh.W1_col_v));
    std::memcpy(wh.W1_cov_v, w.W1_cov_v, sizeof(wh.W1_cov_v));
    std::memcpy(wh.b2_op, w.b2_op, sizeof(wh.b2_op));
    std::memcpy(wh.b2_col, w.b2_col, sizeof(wh.b2_col));
    std::memcpy(wh.b2_cov, w.b2_cov, sizeof(wh.b2_cov));
    for (int r = 0; r < 10; r++)
        for (int j = 0; j < 16; j++)
            wh.W2_op[r][j] = __floats2half2_rn(w.W2_op[r][2*j], w.W2_op[r][2*j + 1]);
    for (int r = 0; r < 30; r++)
        for (int j = 0; j < 16; j++)
            wh.W2_col[r][j] = __floats2half2_rn(w.W2_col[r][2*j], w.W2_col[r][2*j + 1]);
    for (int r = 0; r < 70; r++)
        for (int j = 0; j < 16; j++)
            wh.W2_cov[r][j] = __floats2half2_rn(w.W2_cov[r][2*j], w.W2_cov[r][2*j + 1]);

    cudaMemcpyToSymbolAsync(c_mlp_h, &wh, sizeof(MLPWeightsFP16), 0, cudaMemcpyHostToDevice, stream);
}

// =========================================================================
// 0. Static Anchor Cov3D Precomputation
// =========================================================================
__global__ void computeAnchorCov3DKernel(
    int N,
    const float* __restrict__ scales,
    const float* __restrict__ rotations,
    float* __restrict__ out_cov3d
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sx = scales[3 * idx + 0];
    float sy = scales[3 * idx + 1];
    float sz = scales[3 * idx + 2];

    float r = rotations[4 * idx + 0];
    float x = rotations[4 * idx + 1];
    float y = rotations[4 * idx + 2];
    float z = rotations[4 * idx + 3];

    float m00 = sx * (1.f - 2.f * (y * y + z * z));
    float m10 = sy * (2.f * (x * y - r * z));
    float m20 = sz * (2.f * (x * z + r * y));

    float m01 = sx * (2.f * (x * y + r * z));
    float m11 = sy * (1.f - 2.f * (x * x + z * z));
    float m21 = sz * (2.f * (y * z - r * x));

    float m02 = sx * (2.f * (x * z - r * y));
    float m12 = sy * (2.f * (y * z + r * x));
    float m22 = sz * (1.f - 2.f * (x * x + y * y));

    out_cov3d[6 * idx + 0] = m00 * m00 + m10 * m10 + m20 * m20;
    out_cov3d[6 * idx + 1] = m00 * m01 + m10 * m11 + m20 * m21;
    out_cov3d[6 * idx + 2] = m00 * m02 + m10 * m12 + m20 * m22;
    out_cov3d[6 * idx + 3] = m01 * m01 + m11 * m11 + m21 * m21;
    out_cov3d[6 * idx + 4] = m01 * m02 + m11 * m12 + m21 * m22;
    out_cov3d[6 * idx + 5] = m02 * m02 + m12 * m12 + m22 * m22;
}

void launch_compute_anchor_cov3d(
    cudaStream_t stream, int N, const float* scales, const float* rotations, float* out_cov3d
) {
    if (N <= 0) return;
    computeAnchorCov3DKernel<<<(N + 255) / 256, 256, 0, stream>>>(N, scales, rotations, out_cov3d);
}

// =========================================================================
// 1. Fast Prefilter Anchors Kernel (exact 16x16 match to baseline)
// =========================================================================
__global__ void prefilterAnchorsKernel(
    int N,
    const float* __restrict__ anchor,
    const float* __restrict__ cov3d,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    float scale_mod_sq,
    int W, int H,
    dim3 grid,
    uint8_t* __restrict__ out_mask
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float px = anchor[3 * idx + 0];
    float py = anchor[3 * idx + 1];
    float pz = anchor[3 * idx + 2];

    float vz = viewmatrix[2] * px + viewmatrix[6] * py + viewmatrix[10] * pz + viewmatrix[14];
    if (vz <= 0.2f) { out_mask[idx] = 0; return; }

    float vx = viewmatrix[0] * px + viewmatrix[4] * py + viewmatrix[8] * pz + viewmatrix[12];
    float vy = viewmatrix[1] * px + viewmatrix[5] * py + viewmatrix[9] * pz + viewmatrix[13];

    float hx = projmatrix[0] * px + projmatrix[4] * py + projmatrix[8] * pz + projmatrix[12];
    float hy = projmatrix[1] * px + projmatrix[5] * py + projmatrix[9] * pz + projmatrix[13];
    float hw = projmatrix[3] * px + projmatrix[7] * py + projmatrix[11] * pz + projmatrix[15];
    float pw = __frcp_rn(hw + 1e-7f);
    float pt_x = ndc2Pix(hx * pw, W);
    float pt_y = ndc2Pix(hy * pw, H);

    float c0 = cov3d[6 * idx + 0] * scale_mod_sq;
    float c1 = cov3d[6 * idx + 1] * scale_mod_sq;
    float c2 = cov3d[6 * idx + 2] * scale_mod_sq;
    float c3 = cov3d[6 * idx + 3] * scale_mod_sq;
    float c4 = cov3d[6 * idx + 4] * scale_mod_sq;
    float c5 = cov3d[6 * idx + 5] * scale_mod_sq;

    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    float inv_vz = __frcp_rn(vz);
    float tx = min(limx, max(-limx, vx * inv_vz)) * vz;
    float ty = min(limy, max(-limy, vy * inv_vz)) * vz;

    float j00 = focal_x * inv_vz;
    float j02 = -(focal_x * tx) * inv_vz * inv_vz;
    float j11 = focal_y * inv_vz;
    float j12 = -(focal_y * ty) * inv_vz * inv_vz;

    float t00 = viewmatrix[0] * j00 + viewmatrix[2] * j02;
    float t10 = viewmatrix[4] * j00 + viewmatrix[6] * j02;
    float t20 = viewmatrix[8] * j00 + viewmatrix[10] * j02;

    float t01 = viewmatrix[1] * j11 + viewmatrix[2] * j12;
    float t11 = viewmatrix[5] * j11 + viewmatrix[6] * j12;
    float t21 = viewmatrix[9] * j11 + viewmatrix[10] * j12;

    float vt00 = c0 * t00 + c1 * t10 + c2 * t20;
    float vt10 = c1 * t00 + c3 * t10 + c4 * t20;
    float vt20 = c2 * t00 + c4 * t10 + c5 * t20;

    float vt01 = c0 * t01 + c1 * t11 + c2 * t21;
    float vt11 = c1 * t01 + c3 * t11 + c4 * t21;
    float vt21 = c2 * t01 + c4 * t11 + c5 * t21;

    float cov_xx = t00 * vt00 + t10 * vt10 + t20 * vt20 + 0.3f;
    float cov_xy = t00 * vt01 + t10 * vt11 + t20 * vt21;
    float cov_yy = t01 * vt01 + t11 * vt11 + t21 * vt21 + 0.3f;

    float det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (det == 0.0f) { out_mask[idx] = 0; return; }

    float mid = 0.5f * (cov_xx + cov_yy);
    float disc = sqrtf(max(0.1f, mid * mid - det));
    int my_radius = (int)ceilf(3.0f * sqrtf(mid + disc));

    int rmin_x = min((int)grid.x, max(0, (int)((pt_x - my_radius) / 16)));
    int rmax_x = min((int)grid.x, max(0, (int)((pt_x + my_radius + 15) / 16)));
    int rmin_y = min((int)grid.y, max(0, (int)((pt_y - my_radius) / 16)));
    int rmax_y = min((int)grid.y, max(0, (int)((pt_y + my_radius + 15) / 16)));

    out_mask[idx] = ((rmax_x > rmin_x) && (rmax_y > rmin_y)) ? 1 : 0;
}

void launch_prefilter_anchors(
    cudaStream_t stream, int N,
    const float* anchor, const float* anchor_cov3d,
    const float* viewmatrix, const float* projmatrix,
    float tan_fovx, float tan_fovy, float scale_modifier,
    int H, int W, uint8_t* out_mask, uint64_t mask_ptr_key
) {
    if (N <= 0) return;
    float focal_y = H / (2.0f * tan_fovy);
    float focal_x = W / (2.0f * tan_fovx);
    dim3 tile_grid((W + 15) / 16, (H + 15) / 16, 1);

    prefilterAnchorsKernel<<<(N + 255) / 256, 256, 0, stream>>>(
        N, anchor, anchor_cov3d, viewmatrix, projmatrix,
        tan_fovx, tan_fovy, focal_x, focal_y, scale_modifier * scale_modifier,
        W, H, tile_grid, out_mask
    );

    size_t sel_bytes = 0;
    cub::CountingInputIterator<int> itr(0);
    cub::DeviceSelect::Flagged(nullptr, sel_bytes, itr, out_mask, (int*)nullptr, (int*)nullptr, N, stream);

    size_t need = (size_t)N * sizeof(int) + sizeof(int) * 4 + sel_bytes + 512;
    g_vis_buf.ensure(need);
    char* p = g_vis_buf.ptr;
    g_vis_ids_ptr = (int*)align_ptr(p, (size_t)N * sizeof(int));
    g_d_num_vis_ptr = (int*)align_ptr(p, sizeof(int) * 4);
    void* sel_tmp = (void*)align_ptr(p, sel_bytes);

    cub::DeviceSelect::Flagged(sel_tmp, sel_bytes, itr, out_mask, g_vis_ids_ptr, g_d_num_vis_ptr, N, stream);
    g_last_mask_key = mask_ptr_key;
    g_last_N_total = N;
}

// =========================================================================
// Exact Ellipse-Slab Helper (16x16 tiles)
// =========================================================================
struct EllipseSlabParams {
    float x0, y0, s, inv_syy, inv_cxx, t_op, y_ext, y_star;
};

__forceinline__ __device__ EllipseSlabParams makeSlabParamsFromRenderGauss(const RenderGauss& rg) {
    // Use (-a, -b/2, -c) directly against t = log2_op + LOG2_255 -> ZERO INV_LOG2E round-trip!
    // (-a)*x^2 + 2*(-0.5*b)*x*y + (-c)*y^2 <= log2_op + LOG2_255
    float ca = -rg.d0.z;        // > 0
    float cb = -0.5f * rg.d0.w; //
    float cc = -rg.d1.x;        // > 0
    float t  = rg.d1.y + LOG2_255;
    EllipseSlabParams ep;
    ep.x0 = rg.d0.x;
    ep.y0 = rg.d0.y;
    float det_c = fmaxf(1e-20f, ca * cc - cb * cb);
    float inv_ca = __frcp_rn(ca);
    ep.inv_cxx = inv_ca;
    ep.s = -cb * inv_ca;
    ep.inv_syy = det_c * inv_ca;
    ep.t_op = t;
    ep.y_ext = sqrtf(fmaxf(0.0f, t * __frcp_rn(ep.inv_syy)));
    ep.y_star = -cb * sqrtf(fmaxf(0.0f, t * __frcp_rn(cc * det_c)));
    return ep;
}

__forceinline__ __device__ void rowTileRange16(
    const EllipseSlabParams& ep, int ty, int rmin_x, int rmax_x, int& tx_lo, int& tx_hi
) {
    float ya = (float)(ty * 16) - ep.y0;
    float yb = (float)(ty * 16 + 15) - ep.y0;
    if (ya > ep.y_ext || yb < -ep.y_ext) { tx_lo = 0; tx_hi = 0; return; }
    float y_a = fmaxf(ya, -ep.y_ext);
    float y_b = fminf(yb, ep.y_ext);

    float yR = fminf(fmaxf(ep.y_star, y_a), y_b);
    float dxR = sqrtf(fmaxf(0.0f, (ep.t_op - yR * yR * ep.inv_syy) * ep.inv_cxx));
    float x_hi = ep.x0 + ep.s * yR + dxR + 1e-4f;

    float yL = fminf(fmaxf(-ep.y_star, y_a), y_b);
    float dxL = sqrtf(fmaxf(0.0f, (ep.t_op - yL * yL * ep.inv_syy) * ep.inv_cxx));
    float x_lo = ep.x0 + ep.s * yL - dxL - 1e-4f;

    int lo = (int)ceilf((x_lo - 15.0f) * 0.0625f);
    int hi = (int)floorf(x_hi * 0.0625f) + 1;
    tx_lo = max(rmin_x, lo);
    tx_hi = min(rmax_x, hi);
    if (tx_hi < tx_lo) tx_hi = tx_lo;
}

__forceinline__ __device__ uint32_t quantizeDepthKey(float depth, int d_bits) {
    uint32_t depth_bits = __float_as_uint(depth);
    int d_shift = max(0, 28 - d_bits);
    uint32_t d_shifted = (depth_bits > 0x3e000000u) ? ((depth_bits - 0x3e000000u) >> d_shift) : 0u;
    uint32_t d_mask = (d_bits >= 32) ? 0xffffffffu : ((1u << d_bits) - 1u);
    return min(d_shifted, d_mask);
}

// =========================================================================
// 2. Fused Generate + Preprocess Kernel (templated FP32 L2 vs FP16 __hfma2 L2!)
// =========================================================================
template <bool USE_FP16_L2, bool USE_32BIT_KEY>
__global__ void __launch_bounds__(128)
fusedGenPreprocKernelV3(
    int num_vis,
    const int* __restrict__ visible_ids,
    const float* __restrict__ anchor,
    const float* __restrict__ static_xyz,
    const float* __restrict__ static_scale_base,
    const __half* __restrict__ s_op_h,
    const __half* __restrict__ s_col_h,
    const __half* __restrict__ s_cov_h,
    const float* __restrict__ cam_pos,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    float scale_modifier,
    int W, int H,
    dim3 grid,
    int d_bits,
    RenderGauss* __restrict__ out_rg,
    uint4* __restrict__ out_dup_info,  // { rmin_xy, rmax_xy, depth_q_or_bits, tile_info }
    uint16_t* __restrict__ out_act_mask,
    uint32_t* __restrict__ out_anc_tiles,
    LargeGaussianEntry* __restrict__ large_list,
    uint32_t* __restrict__ d_num_large,
    uint32_t max_large
) {
    __shared__ float s_vm[16];
    __shared__ float s_pm[16];
    __shared__ float s_cam[3];
    __shared__ float s_log2_op[10][128];

    int tid = threadIdx.x;
    if (tid < 16) s_vm[tid] = viewmatrix[tid];
    else if (tid < 32) s_pm[tid - 16] = projmatrix[tid - 16];
    else if (tid < 35) s_cam[tid - 32] = cam_pos[tid - 32];
    __syncthreads();

    int vi = blockIdx.x * 128 + tid;
    if (vi >= num_vis) return;

    int a = visible_ids[vi];

    float ax = anchor[3 * a + 0];
    float ay = anchor[3 * a + 1];
    float az = anchor[3 * a + 2];

    float dx = ax - s_cam[0];
    float dy = ay - s_cam[1];
    float dz = az - s_cam[2];
    float dist2 = dx * dx + dy * dy + dz * dz;
    float inv_dist = rsqrtf(dist2);
    float dist = dist2 * inv_dist;
    float vx = dx * inv_dist;
    float vy = dy * inv_dist;
    float vz = dz * inv_dist;

    // Hidden vector: either 16 __half2 registers (FP16 L2) or 32 float registers (FP32 L2)
    __half2 hh[16];
    float hf[USE_FP16_L2 ? 1 : 32];

    // --- Stage 1: Opacity MLP ---
    const float4* sop4 = reinterpret_cast<const float4*>(s_op_h + (size_t)a * 32);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float4 raw = sop4[i];
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            float2 f2 = __half22float2(h2[u]);
            int b = i * 8 + u * 2;
            float z0 = fmaxf(0.0f, f2.x + c_mlp_h.W1_op_v[b+0][0]*vx + c_mlp_h.W1_op_v[b+0][1]*vy + c_mlp_h.W1_op_v[b+0][2]*vz + c_mlp_h.W1_op_v[b+0][3]*dist);
            float z1 = fmaxf(0.0f, f2.y + c_mlp_h.W1_op_v[b+1][0]*vx + c_mlp_h.W1_op_v[b+1][1]*vy + c_mlp_h.W1_op_v[b+1][2]*vz + c_mlp_h.W1_op_v[b+1][3]*dist);
            if constexpr (USE_FP16_L2) {
                hh[i * 4 + u] = __floats2half2_rn(z0, z1);
            } else {
                hf[b+0] = z0;
                hf[b+1] = z1;
            }
        }
    }

    uint32_t act_mask = 0;
    #pragma unroll
    for (int k = 0; k < 10; k++) {
        float acc;
        if constexpr (USE_FP16_L2) {
            __half2 acc2 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                acc2 = __hfma2(c_mlp_h.W2_op[k][j], hh[j], acc2);
            }
            float2 af = __half22float2(acc2);
            acc = c_mlp_h.b2_op[k] + af.x + af.y;
        } else {
            acc = c_mlp.b2_op[k];
            #pragma unroll
            for (int j = 0; j < 32; j++) {
                acc += c_mlp.W2_op[k][j] * hf[j];
            }
        }
        if (acc > 0.0f) {
            float op = fast_tanh_pos(acc);
            if (op >= OPACITY_THRESH) {
                s_log2_op[k][tid] = __log2f(op);
                act_mask |= (1u << k);
            }
        }
    }

    if (act_mask == 0) {
        out_act_mask[vi] = 0;
        out_anc_tiles[vi] = 0;
        return;
    }

    // --- Stage 2: Cov MLP Layer 1 ---
    const float4* scov4 = reinterpret_cast<const float4*>(s_cov_h + (size_t)a * 32);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float4 raw = scov4[i];
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            float2 f2 = __half22float2(h2[u]);
            int b = i * 8 + u * 2;
            float z0 = fmaxf(0.0f, f2.x + c_mlp_h.W1_cov_v[b+0][0]*vx + c_mlp_h.W1_cov_v[b+0][1]*vy + c_mlp_h.W1_cov_v[b+0][2]*vz + c_mlp_h.W1_cov_v[b+0][3]*dist);
            float z1 = fmaxf(0.0f, f2.y + c_mlp_h.W1_cov_v[b+1][0]*vx + c_mlp_h.W1_cov_v[b+1][1]*vy + c_mlp_h.W1_cov_v[b+1][2]*vz + c_mlp_h.W1_cov_v[b+1][3]*dist);
            if constexpr (USE_FP16_L2) {
                hh[i * 4 + u] = __floats2half2_rn(z0, z1);
            } else {
                hf[b+0] = z0;
                hf[b+1] = z1;
            }
        }
    }

    float sb0 = scale_modifier * static_scale_base[3 * a + 0];
    float sb1 = scale_modifier * static_scale_base[3 * a + 1];
    float sb2 = scale_modifier * static_scale_base[3 * a + 2];

    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;

    uint32_t surv_mask = 0;
    uint32_t total_anc_tiles = 0;

    for (int k = 0; k < 10; k++) {
        if (!((act_mask >> k) & 1u)) continue;

        size_t xyz_off = ((size_t)a * 10 + k) * 3;
        float px = static_xyz[xyz_off + 0];
        float py = static_xyz[xyz_off + 1];
        float pz = static_xyz[xyz_off + 2];

        float tvz = s_vm[2] * px + s_vm[6] * py + s_vm[10] * pz + s_vm[14];
        if (tvz <= 0.2f) continue;

        float tvx = s_vm[0] * px + s_vm[4] * py + s_vm[8] * pz + s_vm[12];
        float tvy = s_vm[1] * px + s_vm[5] * py + s_vm[9] * pz + s_vm[13];

        float hx = s_pm[0] * px + s_pm[4] * py + s_pm[8] * pz + s_pm[12];
        float hy = s_pm[1] * px + s_pm[5] * py + s_pm[9] * pz + s_pm[13];
        float hw = s_pm[3] * px + s_pm[7] * py + s_pm[11] * pz + s_pm[15];
        float pw = __frcp_rn(hw + 1e-7f);
        float pt_x = ndc2Pix(hx * pw, W);
        float pt_y = ndc2Pix(hy * pw, H);

        float sr0, sr1, sr2, q0, q1, q2, q3;
        if constexpr (USE_FP16_L2) {
            int row = k * 7;
            __half2 z0 = __float2half2_rn(0.f), z1 = z0, z2 = z0, z3 = z0, z4 = z0, z5 = z0, z6 = z0;
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                __half2 hj = hh[j];
                z0 = __hfma2(c_mlp_h.W2_cov[row+0][j], hj, z0);
                z1 = __hfma2(c_mlp_h.W2_cov[row+1][j], hj, z1);
                z2 = __hfma2(c_mlp_h.W2_cov[row+2][j], hj, z2);
                z3 = __hfma2(c_mlp_h.W2_cov[row+3][j], hj, z3);
                z4 = __hfma2(c_mlp_h.W2_cov[row+4][j], hj, z4);
                z5 = __hfma2(c_mlp_h.W2_cov[row+5][j], hj, z5);
                z6 = __hfma2(c_mlp_h.W2_cov[row+6][j], hj, z6);
            }
            float2 f;
            f = __half22float2(z0); sr0 = c_mlp_h.b2_cov[row+0] + f.x + f.y;
            f = __half22float2(z1); sr1 = c_mlp_h.b2_cov[row+1] + f.x + f.y;
            f = __half22float2(z2); sr2 = c_mlp_h.b2_cov[row+2] + f.x + f.y;
            f = __half22float2(z3); q0  = c_mlp_h.b2_cov[row+3] + f.x + f.y;
            f = __half22float2(z4); q1  = c_mlp_h.b2_cov[row+4] + f.x + f.y;
            f = __half22float2(z5); q2  = c_mlp_h.b2_cov[row+5] + f.x + f.y;
            f = __half22float2(z6); q3  = c_mlp_h.b2_cov[row+6] + f.x + f.y;
        } else {
            int row = k * 7;
            float a0 = c_mlp.b2_cov[row+0], a1 = c_mlp.b2_cov[row+1], a2 = c_mlp.b2_cov[row+2];
            float a3 = c_mlp.b2_cov[row+3], a4 = c_mlp.b2_cov[row+4], a5 = c_mlp.b2_cov[row+5], a6 = c_mlp.b2_cov[row+6];
            #pragma unroll
            for (int j = 0; j < 32; j++) {
                float hj = hf[j];
                a0 += c_mlp.W2_cov[row+0][j] * hj;
                a1 += c_mlp.W2_cov[row+1][j] * hj;
                a2 += c_mlp.W2_cov[row+2][j] * hj;
                a3 += c_mlp.W2_cov[row+3][j] * hj;
                a4 += c_mlp.W2_cov[row+4][j] * hj;
                a5 += c_mlp.W2_cov[row+5][j] * hj;
                a6 += c_mlp.W2_cov[row+6][j] * hj;
            }
            sr0 = a0; sr1 = a1; sr2 = a2;
            q0 = a3; q1 = a4; q2 = a5; q3 = a6;
        }

        float sx = sb0 * fast_sigmoid(sr0);
        float sy = sb1 * fast_sigmoid(sr1);
        float sz = sb2 * fast_sigmoid(sr2);

        float inv_q = rsqrtf(fmaxf(q0*q0 + q1*q1 + q2*q2 + q3*q3, 1e-24f));
        float r = q0 * inv_q, x = q1 * inv_q, y = q2 * inv_q, z = q3 * inv_q;

        float m00 = sx * (1.f - 2.f * (y * y + z * z));
        float m10 = sy * (2.f * (x * y - r * z));
        float m20 = sz * (2.f * (x * z + r * y));

        float m01 = sx * (2.f * (x * y + r * z));
        float m11 = sy * (1.f - 2.f * (x * x + z * z));
        float m21 = sz * (2.f * (y * z - r * x));

        float m02 = sx * (2.f * (x * z - r * y));
        float m12 = sy * (2.f * (y * z + r * x));
        float m22 = sz * (1.f - 2.f * (x * x + y * y));

        float c0 = m00 * m00 + m10 * m10 + m20 * m20;
        float c1 = m00 * m01 + m10 * m11 + m20 * m21;
        float c2 = m00 * m02 + m10 * m12 + m20 * m22;
        float c3 = m01 * m01 + m11 * m11 + m21 * m21;
        float c4 = m01 * m02 + m11 * m12 + m21 * m22;
        float c5 = m02 * m02 + m12 * m12 + m22 * m22;

        float inv_vz = __frcp_rn(tvz);
        float tx = min(limx, max(-limx, tvx * inv_vz)) * tvz;
        float ty = min(limy, max(-limy, tvy * inv_vz)) * tvz;

        float j00 = focal_x * inv_vz;
        float j02 = -(focal_x * tx) * inv_vz * inv_vz;
        float j11 = focal_y * inv_vz;
        float j12 = -(focal_y * ty) * inv_vz * inv_vz;

        float t00 = s_vm[0] * j00 + s_vm[2] * j02;
        float t10 = s_vm[4] * j00 + s_vm[6] * j02;
        float t20 = s_vm[8] * j00 + s_vm[10] * j02;

        float t01 = s_vm[1] * j11 + s_vm[2] * j12;
        float t11 = s_vm[5] * j11 + s_vm[6] * j12;
        float t21 = s_vm[9] * j11 + s_vm[10] * j12;

        float vt00 = c0 * t00 + c1 * t10 + c2 * t20;
        float vt10 = c1 * t00 + c3 * t10 + c4 * t20;
        float vt20 = c2 * t00 + c4 * t10 + c5 * t20;

        float vt01 = c0 * t01 + c1 * t11 + c2 * t21;
        float vt11 = c1 * t01 + c3 * t11 + c4 * t21;
        float vt21 = c2 * t01 + c4 * t11 + c5 * t21;

        float cov_xx = t00 * vt00 + t10 * vt10 + t20 * vt20 + 0.3f;
        float cov_xy = t00 * vt01 + t10 * vt11 + t20 * vt21;
        float cov_yy = t01 * vt01 + t11 * vt11 + t21 * vt21 + 0.3f;

        float det = cov_xx * cov_yy - cov_xy * cov_xy;
        if (det <= 0.0f) continue;
        float det_inv = __frcp_rn(det);

        float con_x = cov_yy * det_inv;
        float con_y = -cov_xy * det_inv;
        float con_z = cov_xx * det_inv;

        float mid = 0.5f * (cov_xx + cov_yy);
        float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
        float r_base = ceilf(3.0f * sqrtf(mid + disc));

        float log2_op = s_log2_op[k][tid];
        float t_op = (2.0f * INV_LOG2E) * (log2_op + LOG2_255);
        float rx = fminf(r_base, ceilf(sqrtf(fmaxf(0.0f, t_op * cov_xx))));
        float ry = fminf(r_base, ceilf(sqrtf(fmaxf(0.0f, t_op * cov_yy))));

        int rmin_x = max(0, (int)ceilf((pt_x - rx - 15.0f) * 0.0625f));
        int rmax_x = min((int)grid.x, (int)floorf((pt_x + rx) * 0.0625f) + 1);
        int rmin_y = max(0, (int)ceilf((pt_y - ry - 15.0f) * 0.0625f));
        int rmax_y = min((int)grid.y, (int)floorf((pt_y + ry) * 0.0625f) + 1);
        if (rmax_x <= rmin_x || rmax_y <= rmin_y) continue;

        int nw = rmax_x - rmin_x;
        int nh = rmax_y - rmin_y;
        uint32_t g_tiles = 0;
        uint32_t tile_info = 0;

        RenderGauss rg_val;
        rg_val.d0 = make_float4(pt_x, pt_y, -0.5f * LOG2E * con_x, -LOG2E * con_y);
        rg_val.d1 = make_float4(-0.5f * LOG2E * con_z, log2_op, 0.0f, 0.0f);

        if (nw == 1 && nh == 1) {
            g_tiles = 1;
            tile_info = 1u;
        } else if (nw <= 4 && nh <= 4) {
            EllipseSlabParams ep = makeSlabParamsFromRenderGauss(rg_val);
            uint32_t bmask = 0;
            for (int rty = rmin_y; rty < rmax_y; rty++) {
                int tx_lo, tx_hi;
                rowTileRange16(ep, rty, rmin_x, rmax_x, tx_lo, tx_hi);
                int cnt = tx_hi - tx_lo;
                if (cnt > 0) {
                    uint32_t row_bits = ((1u << cnt) - 1u) << (tx_lo - rmin_x);
                    bmask |= row_bits << ((rty - rmin_y) * 4);
                    g_tiles += (uint32_t)cnt;
                }
            }
            tile_info = bmask;
        } else {
            EllipseSlabParams ep = makeSlabParamsFromRenderGauss(rg_val);
            for (int rty = rmin_y; rty < rmax_y; rty++) {
                int tx_lo, tx_hi;
                rowTileRange16(ep, rty, rmin_x, rmax_x, tx_lo, tx_hi);
                g_tiles += (uint32_t)(tx_hi - tx_lo);
            }
            tile_info = 0x80000000u | g_tiles;
        }
        if (g_tiles == 0) continue;

        uint32_t g = (uint32_t)vi * 10u + (uint32_t)k;
        out_rg[g].d0 = rg_val.d0;
        out_rg[g].d1.x = rg_val.d1.x;
        out_rg[g].d1.y = rg_val.d1.y;

        uint32_t dkey = USE_32BIT_KEY ? quantizeDepthKey(tvz, d_bits) : __float_as_uint(tvz);
        out_dup_info[g] = make_uint4(
            ((uint32_t)rmin_y << 16) | (uint32_t)rmin_x,
            ((uint32_t)rmax_y << 16) | (uint32_t)rmax_x,
            dkey,
            tile_info
        );

        if (g_tiles > LARGE_TILE_THRESH) {
            uint32_t lidx = atomicAdd(d_num_large, 1u);
            if (lidx < max_large) {
                large_list[lidx] = { g, total_anc_tiles, g_tiles, 0u };
            }
        }

        total_anc_tiles += g_tiles;
        surv_mask |= (1u << k);
    }

    out_act_mask[vi] = (uint16_t)surv_mask;
    out_anc_tiles[vi] = total_anc_tiles;

    if (surv_mask == 0) return;

    // --- Stage 3: Color MLP ---
    const float4* scol4 = reinterpret_cast<const float4*>(s_col_h + (size_t)a * 32);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float4 raw = scol4[i];
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            float2 f2 = __half22float2(h2[u]);
            int b = i * 8 + u * 2;
            float z0 = fmaxf(0.0f, f2.x + c_mlp_h.W1_col_v[b+0][0]*vx + c_mlp_h.W1_col_v[b+0][1]*vy + c_mlp_h.W1_col_v[b+0][2]*vz + c_mlp_h.W1_col_v[b+0][3]*dist);
            float z1 = fmaxf(0.0f, f2.y + c_mlp_h.W1_col_v[b+1][0]*vx + c_mlp_h.W1_col_v[b+1][1]*vy + c_mlp_h.W1_col_v[b+1][2]*vz + c_mlp_h.W1_col_v[b+1][3]*dist);
            if constexpr (USE_FP16_L2) {
                hh[i * 4 + u] = __floats2half2_rn(z0, z1);
            } else {
                hf[b+0] = z0;
                hf[b+1] = z1;
            }
        }
    }

    for (int k = 0; k < 10; k++) {
        if (!((surv_mask >> k) & 1u)) continue;
        uint32_t g = (uint32_t)vi * 10u + (uint32_t)k;
        int row = k * 3;
        float r0, r1, r2;
        if constexpr (USE_FP16_L2) {
            __half2 z0 = __float2half2_rn(0.f), z1 = z0, z2 = z0;
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                __half2 hj = hh[j];
                z0 = __hfma2(c_mlp_h.W2_col[row+0][j], hj, z0);
                z1 = __hfma2(c_mlp_h.W2_col[row+1][j], hj, z1);
                z2 = __hfma2(c_mlp_h.W2_col[row+2][j], hj, z2);
            }
            float2 f;
            f = __half22float2(z0); r0 = c_mlp_h.b2_col[row+0] + f.x + f.y;
            f = __half22float2(z1); r1 = c_mlp_h.b2_col[row+1] + f.x + f.y;
            f = __half22float2(z2); r2 = c_mlp_h.b2_col[row+2] + f.x + f.y;
        } else {
            r0 = c_mlp.b2_col[row+0]; r1 = c_mlp.b2_col[row+1]; r2 = c_mlp.b2_col[row+2];
            #pragma unroll
            for (int j = 0; j < 32; j++) {
                float hj = hf[j];
                r0 += c_mlp.W2_col[row+0][j] * hj;
                r1 += c_mlp.W2_col[row+1][j] * hj;
                r2 += c_mlp.W2_col[row+2][j] * hj;
            }
        }
        __half2 rg_h2 = __floats2half2_rn(fast_sigmoid(r0), fast_sigmoid(r1));
        __half2 b0_h2 = __floats2half2_rn(fast_sigmoid(r2), 0.0f);
        out_rg[g].d1.z = __uint_as_float(*reinterpret_cast<uint32_t*>(&rg_h2));
        out_rg[g].d1.w = __uint_as_float(*reinterpret_cast<uint32_t*>(&b0_h2));
    }
}

// =========================================================================
// 3. Single-LDG.128 Bitmask Key Duplication + Parallel Large Dup
// =========================================================================
template <typename KeyT, bool USE_32BIT>
__global__ void dupSmallKernelV3(
    int num_vis,
    const uint16_t* __restrict__ act_mask,
    const uint32_t* __restrict__ anc_offsets,
    const RenderGauss* __restrict__ rg_arr,
    const uint4* __restrict__ dup_infos,
    dim3 grid,
    int d_bits,
    KeyT* __restrict__ keys_out,
    uint32_t* __restrict__ vals_out
) {
    int vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= num_vis) return;
    uint32_t mask = act_mask[vi];
    if (mask == 0) return;

    uint32_t off = (vi == 0) ? 0u : anc_offsets[vi - 1];
    uint32_t grid_x = grid.x;

    while (mask) {
        int k = __ffs(mask) - 1;
        mask &= mask - 1;
        uint32_t g = (uint32_t)vi * 10u + (uint32_t)k;
        uint4 di = dup_infos[g]; // 1 single LDG.128!
        uint32_t rmin_x = di.x & 0xffffu;
        uint32_t rmin_y = di.x >> 16;
        uint32_t dkey = di.z;
        uint32_t info = di.w;

        if ((info & 0x80000000u) == 0u) {
            uint32_t bm = info;
            while (bm) {
                int bit_i = __ffs(bm) - 1;
                bm &= bm - 1;
                uint32_t tile_id = (rmin_y + (uint32_t)(bit_i >> 2)) * grid_x + (rmin_x + (uint32_t)(bit_i & 3));
                if constexpr (USE_32BIT) keys_out[off] = (tile_id << d_bits) | dkey;
                else keys_out[off] = ((uint64_t)tile_id << 32) | dkey;
                vals_out[off] = g;
                off++;
            }
        } else {
            uint32_t g_tiles = info & 0x7fffffffu;
            if (g_tiles > LARGE_TILE_THRESH) {
                off += g_tiles;
                continue;
            }
            int rmax_x = (int)(di.y & 0xffffu);
            int rmax_y = (int)(di.y >> 16);
            EllipseSlabParams ep = makeSlabParamsFromRenderGauss(rg_arr[g]);
            for (int rty = (int)rmin_y; rty < rmax_y; rty++) {
                int tx_lo, tx_hi;
                rowTileRange16(ep, rty, (int)rmin_x, rmax_x, tx_lo, tx_hi);
                uint32_t row_base = (uint32_t)rty * grid_x;
                for (int tx = tx_lo; tx < tx_hi; tx++) {
                    uint32_t tile_id = row_base + (uint32_t)tx;
                    if constexpr (USE_32BIT) keys_out[off] = (tile_id << d_bits) | dkey;
                    else keys_out[off] = ((uint64_t)tile_id << 32) | dkey;
                    vals_out[off] = g;
                    off++;
                }
            }
        }
    }
}

template <typename KeyT, bool USE_32BIT>
__global__ void dupLargeKernelV3(
    const LargeGaussianEntry* __restrict__ large_list,
    const uint32_t* __restrict__ d_num_large,
    uint32_t max_large,
    const uint32_t* __restrict__ anc_offsets,
    const RenderGauss* __restrict__ rg_arr,
    const uint4* __restrict__ dup_infos,
    dim3 grid,
    int d_bits,
    KeyT* __restrict__ keys_out,
    uint32_t* __restrict__ vals_out
) {
    uint32_t num_large = min(*d_num_large, max_large);
    __shared__ uint32_t s_row_off[257];
    __shared__ int16_t s_row_lo[256];

    for (uint32_t idx = blockIdx.x; idx < num_large; idx += gridDim.x) {
        LargeGaussianEntry ent = large_list[idx];
        uint32_t g = ent.g_idx;
        uint32_t vi = g / 10u;
        uint32_t base_off = ((vi == 0) ? 0u : anc_offsets[vi - 1]) + ent.local_off;
        uint32_t max_off = base_off + ent.expected_tiles;

        uint4 di = dup_infos[g];
        int rmin_x = (int)(di.x & 0xffffu), rmin_y = (int)(di.x >> 16);
        int rmax_x = (int)(di.y & 0xffffu), rmax_y = (int)(di.y >> 16);
        uint32_t dkey = di.z;
        int nrows = rmax_y - rmin_y;

        EllipseSlabParams ep = makeSlabParamsFromRenderGauss(rg_arr[g]);

        uint32_t chunk_off = base_off;
        for (int row_base = 0; row_base < nrows; row_base += 256) {
            int chunk_rows = min(256, nrows - row_base);
            for (int r = threadIdx.x; r < chunk_rows; r += blockDim.x) {
                int tx_lo, tx_hi;
                rowTileRange16(ep, rmin_y + row_base + r, rmin_x, rmax_x, tx_lo, tx_hi);
                s_row_lo[r] = (int16_t)tx_lo;
                s_row_off[r] = (uint32_t)(tx_hi - tx_lo);
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                uint32_t run = 0;
                for (int r = 0; r < chunk_rows; r++) {
                    uint32_t c = s_row_off[r];
                    s_row_off[r] = run;
                    run += c;
                }
                s_row_off[chunk_rows] = run;
            }
            __syncthreads();

            uint32_t grid_x = grid.x;
            uint32_t total = s_row_off[chunk_rows];
            for (uint32_t k = threadIdx.x; k < total; k += blockDim.x) {
                int lo_r = 0, hi_r = chunk_rows - 1;
                while (lo_r < hi_r) {
                    int mid_r = (lo_r + hi_r + 1) >> 1;
                    if (s_row_off[mid_r] <= k) lo_r = mid_r;
                    else hi_r = mid_r - 1;
                }
                int col = (int)(k - s_row_off[lo_r]);
                uint32_t tile_id = (uint32_t)(rmin_y + row_base + lo_r) * grid_x + (uint32_t)(s_row_lo[lo_r] + col);
                uint32_t dst = chunk_off + k;
                if (dst < max_off) {
                    if constexpr (USE_32BIT) keys_out[dst] = (tile_id << d_bits) | dkey;
                    else keys_out[dst] = ((uint64_t)tile_id << 32) | dkey;
                    vals_out[dst] = g;
                }
            }
            __syncthreads();
            chunk_off += total;
        }
    }
}

// =========================================================================
// 4. Identify Tile Ranges
// =========================================================================
template <typename KeyT>
__global__ void identifyTileRangesKernel(int L, const KeyT* __restrict__ keys, int shift, uint32_t num_tiles, uint2* __restrict__ ranges) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;
    uint32_t currtile = (uint32_t)(keys[idx] >> shift);
    if (currtile >= num_tiles) return;
    if (idx == 0) {
        ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = (uint32_t)(keys[idx - 1] >> shift);
        if (currtile != prevtile) {
            if (prevtile < num_tiles) ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1) {
        ranges[currtile].y = L;
    }
}

// =========================================================================
// 5. Exact Sub-Tile Masked 16x16 Render Kernels
// =========================================================================
__forceinline__ __device__ void unpackRGB(float f_rg, float f_b, float& r, float& g, float& b) {
    uint32_t urg = __float_as_uint(f_rg);
    uint32_t ub = __float_as_uint(f_b);
    float2 rg2 = __half22float2(*reinterpret_cast<const __half2*>(&urg));
    float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&ub));
    r = rg2.x;
    g = rg2.y;
    b = b2.x;
}

__forceinline__ __device__ bool ellipseHitsBox(
    float xL, float xR, float yB, float yT,
    float a, float b, float c, float inv_2a, float inv_2c, float thresh
) {
    float dx_near = fminf(fmaxf(0.0f, xL), xR);
    float dy_near = fminf(fmaxf(0.0f, yB), yT);
    if (dx_near == 0.0f && dy_near == 0.0f) return true;
    float pmax = -1e30f;
    if (dx_near != 0.0f) {
        float dy1 = fminf(fmaxf(-b * dx_near * inv_2c, yB), yT);
        pmax = (a * dx_near + b * dy1) * dx_near + c * dy1 * dy1;
    }
    if (dy_near != 0.0f) {
        float dx2 = fminf(fmaxf(-b * dy_near * inv_2a, xL), xR);
        float p2 = (a * dx2 + b * dy_near) * dx2 + c * dy_near * dy_near;
        pmax = fmaxf(pmax, p2);
    }
    return pmax >= thresh;
}

__forceinline__ __device__ void splatPixel(
    float p, float log2_op,
    bool& done, float& T, float& cr, float& cg, float& cb,
    bool& rgb_loaded, float& gr, float& gg, float& gb,
    float f_rg, float f_b
) {
    if (!done && p <= 0.0f) {
        float lp = p + log2_op;
        if (lp >= -LOG2_255) {
            float alpha = fminf(0.99f, exp2f(lp));
            if (alpha >= OPACITY_THRESH) {
                float test_T = T * (1.0f - alpha);
                if (test_T < 0.0001f) {
                    done = true;
                } else {
                    if (!rgb_loaded) {
                        unpackRGB(f_rg, f_b, gr, gg, gb);
                        rgb_loaded = true;
                    }
                    float w = alpha * T;
                    cr += gr * w;
                    cg += gg * w;
                    cb += gb * w;
                    T = test_T;
                }
            }
        }
    }
}

// Mode 3 / 6: 16x16, 4 warps (128 threads), 2x1 pixels/thread, exact 4-bit 8x8 qmask
__global__ void __launch_bounds__(128, 12)
renderKernel_16x16_4w_2x1_qmask(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const RenderGauss* __restrict__ rg_arr,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color
) {
    uint32_t h_blocks = (W + 15) / 16;
    int tr = threadIdx.x;
    int warp_id = tr >> 5;
    int lane = tr & 31;

    float tile_x0 = (float)(blockIdx.x * 16);
    float tile_y0 = (float)(blockIdx.y * 16);

    int qx = (warp_id & 1) * 8;
    int qy = (warp_id >> 1) * 8;
    int lx = lane & 7;
    int ly = (lane >> 3) * 2;
    int px = blockIdx.x * 16 + qx + lx;
    int py0 = blockIdx.y * 16 + qy + ly;
    int py1 = py0 + 1;

    float pxf = (float)px;
    float py0f = (float)py0;

    bool in0 = (px < W && py0 < H);
    bool in1 = (px < W && py1 < H);
    bool d0 = !in0, d1 = !in1;

    uint2 range = ranges[blockIdx.y * h_blocks + blockIdx.x];
    int toDo = (int)(range.y - range.x);
    int rounds = (toDo + 127) >> 7;

    __shared__ RenderGauss s_g[128];
    __shared__ uint8_t s_qmask[128];

    float T0 = 1.f, T1 = 1.f;
    float r0 = 0.f, g0 = 0.f, b0 = 0.f;
    float r1 = 0.f, g1 = 0.f, b1 = 0.f;

    for (int i = 0; i < rounds; i++, toDo -= 128) {
        bool thread_done = (d0 && d1);
        if (__syncthreads_count(thread_done) == 128) break;

        int progress = (i << 7) + tr;
        if ((int)range.x + progress < (int)range.y) {
            uint32_t cid = point_list[range.x + progress];
            RenderGauss g = rg_arr[cid];
            s_g[tr] = g;

            float x0 = g.d0.x, y0 = g.d0.y;
            float a = g.d0.z, b = g.d0.w, c = g.d1.x, l2o = g.d1.y;
            float inv_2a = __frcp_rn(2.0f * a);
            float inv_2c = __frcp_rn(2.0f * c);
            float thresh = -(l2o + LOG2_255) - 1e-3f;

            float xL0 = tile_x0 - x0, xR0 = tile_x0 + 7.0f - x0;
            float xL1 = tile_x0 + 8.0f - x0, xR1 = tile_x0 + 15.0f - x0;
            float yB0 = tile_y0 - y0, yT0 = tile_y0 + 7.0f - y0;
            float yB1 = tile_y0 + 8.0f - y0, yT1 = tile_y0 + 15.0f - y0;

            uint8_t qm = 0;
            if (ellipseHitsBox(xL0, xR0, yB0, yT0, a, b, c, inv_2a, inv_2c, thresh)) qm |= 1;
            if (ellipseHitsBox(xL1, xR1, yB0, yT0, a, b, c, inv_2a, inv_2c, thresh)) qm |= 2;
            if (ellipseHitsBox(xL0, xR0, yB1, yT1, a, b, c, inv_2a, inv_2c, thresh)) qm |= 4;
            if (ellipseHitsBox(xL1, xR1, yB1, yT1, a, b, c, inv_2a, inv_2c, thresh)) qm |= 8;
            s_qmask[tr] = qm;
        }
        __syncthreads();

        if (__all_sync(0xffffffff, thread_done)) continue;

        int lim = min(128, toDo);
        uint8_t my_bit = (uint8_t)(1u << warp_id);
        for (int base = 0; base < lim; base += 32) {
            int idx_g = base + lane;
            bool hit = (idx_g < lim) && ((s_qmask[idx_g] & my_bit) != 0);
            uint32_t active = __ballot_sync(0xffffffff, hit);
            while (active) {
                int bit_j = __ffs(active) - 1;
                active &= active - 1;
                if (d0 && d1) continue;
                RenderGauss g = s_g[base + bit_j];
                float dx = g.d0.x - pxf;
                float dy0 = g.d0.y - py0f;
                float a = g.d0.z, b = g.d0.w, c = g.d1.x, l2o = g.d1.y;

                float ax = a * dx;
                float cy0 = c * dy0;
                float p0 = (ax + b * dy0) * dx + cy0 * dy0;
                float p1 = p0 - 2.0f * cy0 - b * dx + c;

                bool rgb_ok = false;
                float gr = 0.f, gg = 0.f, gb = 0.f;
                splatPixel(p0, l2o, d0, T0, r0, g0, b0, rgb_ok, gr, gg, gb, g.d1.z, g.d1.w);
                splatPixel(p1, l2o, d1, T1, r1, g1, b1, rgb_ok, gr, gg, gb, g.d1.z, g.d1.w);
            }
            if (__all_sync(0xffffffff, d0 && d1)) break;
        }
    }

    float bg0 = bg_color[0], bg1 = bg_color[1], bg2 = bg_color[2];
    int HW = H * W;
    if (in0) { int id = py0 * W + px; out_color[id] = r0 + T0*bg0; out_color[HW+id] = g0 + T0*bg1; out_color[2*HW+id] = b0 + T0*bg2; }
    if (in1) { int id = py1 * W + px; out_color[id] = r1 + T1*bg0; out_color[HW+id] = g1 + T1*bg1; out_color[2*HW+id] = b1 + T1*bg2; }
}

// Mode 5 / 7: 16x16, 8 warps (256 threads), 1x1 pixel/thread, exact 8-bit 8x4 OCTANT mask!!
// Warp layout in 16x16 tile:
//   warp_id = (oy * 2 + ox), ox in {0,1} (x in [0..7], [8..15]), oy in {0..3} (y in [0..3], [4..7], [8..11], [12..15])
//   Within warp (32 lanes): lx = lane & 7 (0..7), ly = lane >> 3 (0..3)
__global__ void __launch_bounds__(256, 6)
renderKernel_16x16_8w_1x1_omask(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const RenderGauss* __restrict__ rg_arr,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color
) {
    uint32_t h_blocks = (W + 15) / 16;
    int tr = threadIdx.x;   // 0..255
    int warp_id = tr >> 5;  // 0..7
    int lane = tr & 31;     // 0..31

    float tile_x0 = (float)(blockIdx.x * 16);
    float tile_y0 = (float)(blockIdx.y * 16);

    int ox = (warp_id & 1) * 8;
    int oy = (warp_id >> 1) * 4;
    int px = blockIdx.x * 16 + ox + (lane & 7);
    int py = blockIdx.y * 16 + oy + (lane >> 3);

    float pxf = (float)px;
    float pyf = (float)py;

    bool inside = (px < W && py < H);
    bool done = !inside;

    uint2 range = ranges[blockIdx.y * h_blocks + blockIdx.x];
    int toDo = (int)(range.y - range.x);
    int rounds = (toDo + 255) >> 8;

    __shared__ RenderGauss s_g[256];
    __shared__ uint8_t s_omask[256];

    float T = 1.f;
    float cr = 0.f, cg = 0.f, cb = 0.f;

    for (int i = 0; i < rounds; i++, toDo -= 256) {
        if (__syncthreads_count(done) == 256) break;

        int progress = (i << 8) + tr;
        if ((int)range.x + progress < (int)range.y) {
            uint32_t cid = point_list[range.x + progress];
            RenderGauss g = rg_arr[cid];
            s_g[tr] = g;

            // Hierarchical 2-level exact 8x4 octant mask (check 8x8 first, refine hit halves to 8x4!)
            float x0 = g.d0.x, y0 = g.d0.y;
            float a = g.d0.z, b = g.d0.w, c = g.d1.x, l2o = g.d1.y;
            float inv_2a = __frcp_rn(2.0f * a);
            float inv_2c = __frcp_rn(2.0f * c);
            float thresh = -(l2o + LOG2_255) - 1e-3f;

            float xL0 = tile_x0 - x0, xR0 = tile_x0 + 7.0f - x0;
            float xL1 = tile_x0 + 8.0f - x0, xR1 = tile_x0 + 15.0f - x0;

            uint8_t om = 0;
            // Top half y in [0..7]
            if (ellipseHitsBox(xL0, xR0, tile_y0 - y0, tile_y0 + 7.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) {
                if (ellipseHitsBox(xL0, xR0, tile_y0 - y0, tile_y0 + 3.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) om |= 1;
                if (ellipseHitsBox(xL0, xR0, tile_y0 + 4.0f - y0, tile_y0 + 7.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) om |= 4;
            }
            if (ellipseHitsBox(xL1, xR1, tile_y0 - y0, tile_y0 + 7.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) {
                if (ellipseHitsBox(xL1, xR1, tile_y0 - y0, tile_y0 + 3.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) om |= 2;
                if (ellipseHitsBox(xL1, xR1, tile_y0 + 4.0f - y0, tile_y0 + 7.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) om |= 8;
            }
            // Bottom half y in [8..15]
            if (ellipseHitsBox(xL0, xR0, tile_y0 + 8.0f - y0, tile_y0 + 15.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) {
                if (ellipseHitsBox(xL0, xR0, tile_y0 + 8.0f - y0, tile_y0 + 11.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) om |= 16;
                if (ellipseHitsBox(xL0, xR0, tile_y0 + 12.0f - y0, tile_y0 + 15.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) om |= 64;
            }
            if (ellipseHitsBox(xL1, xR1, tile_y0 + 8.0f - y0, tile_y0 + 15.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) {
                if (ellipseHitsBox(xL1, xR1, tile_y0 + 8.0f - y0, tile_y0 + 11.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) om |= 32;
                if (ellipseHitsBox(xL1, xR1, tile_y0 + 12.0f - y0, tile_y0 + 15.0f - y0, a, b, c, inv_2a, inv_2c, thresh)) om |= 128;
            }
            s_omask[tr] = om;
        }
        __syncthreads();

        if (__all_sync(0xffffffff, done)) continue;

        int lim = min(256, toDo);
        uint8_t my_bit = (uint8_t)(1u << warp_id);
        for (int base = 0; base < lim; base += 32) {
            int idx_g = base + lane;
            bool hit = (idx_g < lim) && ((s_omask[idx_g] & my_bit) != 0);
            uint32_t active = __ballot_sync(0xffffffff, hit);
            while (active) {
                int bit_j = __ffs(active) - 1;
                active &= active - 1;
                if (done) continue;
                RenderGauss g = s_g[base + bit_j];
                float dx = g.d0.x - pxf;
                float dy = g.d0.y - pyf;
                float p = (g.d0.z * dx + g.d0.w * dy) * dx + g.d1.x * dy * dy;
                if (p <= 0.0f) {
                    float lp = p + g.d1.y;
                    if (lp >= -LOG2_255) {
                        float alpha = fminf(0.99f, exp2f(lp));
                        if (alpha >= OPACITY_THRESH) {
                            float test_T = T * (1.0f - alpha);
                            if (test_T < 0.0001f) {
                                done = true;
                            } else {
                                float gr, gg, gb;
                                unpackRGB(g.d1.z, g.d1.w, gr, gg, gb);
                                float w = alpha * T;
                                cr += gr * w;
                                cg += gg * w;
                                cb += gb * w;
                                T = test_T;
                            }
                        }
                    }
                }
            }
            if (__all_sync(0xffffffff, done)) break;
        }
    }

    if (inside) {
        int HW = H * W;
        int id = py * W + px;
        out_color[id] = cr + T * bg_color[0];
        out_color[HW + id] = cg + T * bg_color[1];
        out_color[2 * HW + id] = cb + T * bg_color[2];
    }
}

__global__ void iotaKernel(int N, int* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = idx;
}

__global__ void fillBgKernel(int H, int W, const float* __restrict__ bg, float* __restrict__ out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = H * W;
    if (idx >= HW) return;
    out[idx] = bg[0];
    out[HW + idx] = bg[1];
    out[2 * HW + idx] = bg[2];
}

// =========================================================================
// Main Fused Pipeline Launcher
// =========================================================================
template <bool USE_FP16_L2, bool USE_OMASK_8W>
static void run_fused_v3_impl(
    cudaStream_t stream,
    int N_total,
    const float* anchor,
    const float* static_xyz,
    const float* static_scale_base,
    const __half* s_op_h,
    const __half* s_col_h,
    const __half* s_cov_h,
    const uint8_t* visible_mask,
    uint64_t mask_ptr_key,
    const float* bg_color,
    const float* cam_pos,
    const float* viewmatrix,
    const float* projmatrix,
    float tan_fovx,
    float tan_fovy,
    float scale_modifier,
    int H, int W,
    int sort_bits,
    float* out_color,
    bool do_profile,
    float* prof_times
) {
    g_pinned.init();
    cudaEvent_t ev[8];
    if (do_profile) {
        for (int i = 0; i < 8; i++) cudaEventCreate(&ev[i]);
        cudaEventRecord(ev[0], stream);
    }

    int num_vis = 0;
    if (visible_mask == nullptr) {
        num_vis = N_total;
        size_t need = (size_t)N_total * sizeof(int) + 256;
        g_vis_buf.ensure(need);
        g_vis_ids_ptr = (int*)g_vis_buf.ptr;
        if (N_total > 0) iotaKernel<<<(N_total + 255) / 256, 256, 0, stream>>>(N_total, g_vis_ids_ptr);
    } else {
        if (mask_ptr_key != g_last_mask_key || N_total != g_last_N_total) {
            size_t sel_bytes = 0;
            cub::CountingInputIterator<int> itr(0);
            cub::DeviceSelect::Flagged(nullptr, sel_bytes, itr, visible_mask, (int*)nullptr, (int*)nullptr, N_total, stream);
            size_t need = (size_t)N_total * sizeof(int) + sizeof(int) * 4 + sel_bytes + 512;
            g_vis_buf.ensure(need);
            char* p = g_vis_buf.ptr;
            g_vis_ids_ptr = (int*)align_ptr(p, (size_t)N_total * sizeof(int));
            g_d_num_vis_ptr = (int*)align_ptr(p, sizeof(int) * 4);
            void* sel_tmp = (void*)align_ptr(p, sel_bytes);
            cub::DeviceSelect::Flagged(sel_tmp, sel_bytes, itr, visible_mask, g_vis_ids_ptr, g_d_num_vis_ptr, N_total, stream);
        }
        g_last_mask_key = 0;
        cudaMemcpyAsync(&g_pinned.ptr[0], g_d_num_vis_ptr, sizeof(int), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        num_vis = g_pinned.ptr[0];
    }
    if (do_profile) cudaEventRecord(ev[1], stream);

    dim3 tile_grid((W + 15) / 16, (H + 15) / 16, 1);
    int num_tiles = tile_grid.x * tile_grid.y;

    if (num_vis <= 0) {
        fillBgKernel<<<(H * W + 255) / 256, 256, 0, stream>>>(H, W, bg_color, out_color);
        if (do_profile) {
            for (int i = 2; i < 8; i++) cudaEventRecord(ev[i], stream);
            cudaEventSynchronize(ev[7]);
            for (int i = 0; i < 7; i++) { cudaEventElapsedTime(&prof_times[i], ev[i], ev[i+1]); cudaEventDestroy(ev[i]); }
            cudaEventDestroy(ev[7]);
        }
        return;
    }

    int tile_bits = (int)getHigherMsb((uint32_t)num_tiles);
    bool use_32bit = (sort_bits <= 32) && (tile_bits <= 16) && (sort_bits - tile_bits >= 8);
    int d_bits = use_32bit ? (sort_bits - tile_bits) : 32;

    size_t max_gs = (size_t)num_vis * 10;
    uint32_t max_large = (uint32_t)max_gs;
    size_t scan_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, (uint32_t*)nullptr, (uint32_t*)nullptr, num_vis, stream);

    size_t geom_need =
        max_gs * (sizeof(RenderGauss) + sizeof(uint4)) +
        (size_t)num_vis * (sizeof(uint16_t) + 2 * sizeof(uint32_t)) +
        (size_t)max_large * sizeof(LargeGaussianEntry) +
        scan_bytes + 4096;
    g_geom_buf.ensure(geom_need);
    char* gp = g_geom_buf.ptr;
    RenderGauss* rg_arr = (RenderGauss*)align_ptr(gp, max_gs * sizeof(RenderGauss));
    uint4* dup_infos = (uint4*)align_ptr(gp, max_gs * sizeof(uint4));
    uint16_t* act_mask = (uint16_t*)align_ptr(gp, (size_t)num_vis * sizeof(uint16_t));
    uint32_t* anc_tiles = (uint32_t*)align_ptr(gp, (size_t)num_vis * sizeof(uint32_t));
    uint32_t* anc_offsets = (uint32_t*)align_ptr(gp, (size_t)num_vis * sizeof(uint32_t));
    LargeGaussianEntry* large_list = (LargeGaussianEntry*)align_ptr(gp, (size_t)max_large * sizeof(LargeGaussianEntry));
    uint32_t* d_num_large = (uint32_t*)align_ptr(gp, 16);
    void* scan_tmp = (void*)align_ptr(gp, scan_bytes);

    cudaMemsetAsync(d_num_large, 0, sizeof(uint32_t), stream);

    float focal_y = H / (2.0f * tan_fovy);
    float focal_x = W / (2.0f * tan_fovx);

    if (use_32bit) {
        fusedGenPreprocKernelV3<USE_FP16_L2, true><<<(num_vis + 127) / 128, 128, 0, stream>>>(
            num_vis, g_vis_ids_ptr, anchor, static_xyz, static_scale_base,
            s_op_h, s_col_h, s_cov_h,
            cam_pos, viewmatrix, projmatrix,
            tan_fovx, tan_fovy, focal_x, focal_y, scale_modifier,
            W, H, tile_grid, d_bits,
            rg_arr, dup_infos, act_mask, anc_tiles, large_list, d_num_large, max_large
        );
    } else {
        fusedGenPreprocKernelV3<USE_FP16_L2, false><<<(num_vis + 127) / 128, 128, 0, stream>>>(
            num_vis, g_vis_ids_ptr, anchor, static_xyz, static_scale_base,
            s_op_h, s_col_h, s_cov_h,
            cam_pos, viewmatrix, projmatrix,
            tan_fovx, tan_fovy, focal_x, focal_y, scale_modifier,
            W, H, tile_grid, 32,
            rg_arr, dup_infos, act_mask, anc_tiles, large_list, d_num_large, max_large
        );
    }
    if (do_profile) cudaEventRecord(ev[2], stream);

    cub::DeviceScan::InclusiveSum(scan_tmp, scan_bytes, anc_tiles, anc_offsets, num_vis, stream);
    cudaMemcpyAsync(&g_pinned.ptr[1], anc_offsets + num_vis - 1, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    int num_rendered = g_pinned.ptr[1];
    if (do_profile) {
        cudaEventRecord(ev[3], stream);
        prof_times[7] = (float)num_rendered;
    }

    if (num_rendered <= 0) {
        fillBgKernel<<<(H * W + 255) / 256, 256, 0, stream>>>(H, W, bg_color, out_color);
        if (do_profile) {
            for (int i = 4; i < 8; i++) cudaEventRecord(ev[i], stream);
            cudaEventSynchronize(ev[7]);
            for (int i = 0; i < 7; i++) { cudaEventElapsedTime(&prof_times[i], ev[i], ev[i+1]); cudaEventDestroy(ev[i]); }
            cudaEventDestroy(ev[7]);
        }
        return;
    }

    g_img_buf.ensure((size_t)num_tiles * sizeof(uint2) + 256);
    uint2* ranges = (uint2*)g_img_buf.ptr;
    uint32_t* vals_out_ptr = nullptr;

    if (use_32bit) {
        size_t sort_bytes = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, sort_bytes,
            (uint32_t*)nullptr, (uint32_t*)nullptr,
            (uint32_t*)nullptr, (uint32_t*)nullptr,
            num_rendered, 0, sort_bits, stream
        );
        size_t bin_need = (size_t)num_rendered * (4 * sizeof(uint32_t)) + sort_bytes + 1024;
        g_bin_buf.ensure(bin_need);
        char* bp = g_bin_buf.ptr;
        uint32_t* keys_in = (uint32_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint32_t));
        uint32_t* keys_out = (uint32_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint32_t));
        uint32_t* vals_in = (uint32_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint32_t));
        uint32_t* vals_out = (uint32_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint32_t));
        void* sort_tmp = (void*)align_ptr(bp, sort_bytes);

        dupSmallKernelV3<uint32_t, true><<<(num_vis + 255) / 256, 256, 0, stream>>>(
            num_vis, act_mask, anc_offsets, rg_arr, dup_infos, tile_grid, d_bits, keys_in, vals_in
        );
        dupLargeKernelV3<uint32_t, true><<<512, 128, 0, stream>>>(
            large_list, d_num_large, max_large, anc_offsets, rg_arr, dup_infos, tile_grid, d_bits, keys_in, vals_in
        );
        if (do_profile) cudaEventRecord(ev[4], stream);

        cub::DeviceRadixSort::SortPairs(
            sort_tmp, sort_bytes, keys_in, keys_out, vals_in, vals_out,
            num_rendered, 0, sort_bits, stream
        );
        if (do_profile) cudaEventRecord(ev[5], stream);

        cudaMemsetAsync(ranges, 0, (size_t)num_tiles * sizeof(uint2), stream);
        identifyTileRangesKernel<uint32_t><<<(num_rendered + 255) / 256, 256, 0, stream>>>(
            num_rendered, keys_out, d_bits, (uint32_t)num_tiles, ranges
        );
        vals_out_ptr = vals_out;
    } else {
        size_t sort_bytes = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, sort_bytes,
            (uint64_t*)nullptr, (uint64_t*)nullptr,
            (uint32_t*)nullptr, (uint32_t*)nullptr,
            num_rendered, 0, 32 + tile_bits, stream
        );
        size_t bin_need = (size_t)num_rendered * (2 * sizeof(uint64_t) + 2 * sizeof(uint32_t)) + sort_bytes + 1024;
        g_bin_buf.ensure(bin_need);
        char* bp = g_bin_buf.ptr;
        uint64_t* keys_in = (uint64_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint64_t));
        uint64_t* keys_out = (uint64_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint64_t));
        uint32_t* vals_in = (uint32_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint32_t));
        uint32_t* vals_out = (uint32_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint32_t));
        void* sort_tmp = (void*)align_ptr(bp, sort_bytes);

        dupSmallKernelV3<uint64_t, false><<<(num_vis + 255) / 256, 256, 0, stream>>>(
            num_vis, act_mask, anc_offsets, rg_arr, dup_infos, tile_grid, 32, keys_in, vals_in
        );
        dupLargeKernelV3<uint64_t, false><<<512, 128, 0, stream>>>(
            large_list, d_num_large, max_large, anc_offsets, rg_arr, dup_infos, tile_grid, 32, keys_in, vals_in
        );
        if (do_profile) cudaEventRecord(ev[4], stream);

        cub::DeviceRadixSort::SortPairs(
            sort_tmp, sort_bytes, keys_in, keys_out, vals_in, vals_out,
            num_rendered, 0, 32 + tile_bits, stream
        );
        if (do_profile) cudaEventRecord(ev[5], stream);

        cudaMemsetAsync(ranges, 0, (size_t)num_tiles * sizeof(uint2), stream);
        identifyTileRangesKernel<uint64_t><<<(num_rendered + 255) / 256, 256, 0, stream>>>(
            num_rendered, keys_out, 32, (uint32_t)num_tiles, ranges
        );
        vals_out_ptr = vals_out;
    }
    if (do_profile) cudaEventRecord(ev[6], stream);

    if constexpr (USE_OMASK_8W) {
        renderKernel_16x16_8w_1x1_omask<<<tile_grid, 256, 0, stream>>>(
            ranges, vals_out_ptr, W, H, rg_arr, bg_color, out_color
        );
    } else {
        renderKernel_16x16_4w_2x1_qmask<<<tile_grid, 128, 0, stream>>>(
            ranges, vals_out_ptr, W, H, rg_arr, bg_color, out_color
        );
    }
    if (do_profile) {
        cudaEventRecord(ev[7], stream);
        cudaEventSynchronize(ev[7]);
        for (int i = 0; i < 7; i++) {
            cudaEventElapsedTime(&prof_times[i], ev[i], ev[i + 1]);
            cudaEventDestroy(ev[i]);
        }
        cudaEventDestroy(ev[7]);
    }
}

void launch_fused_scaffold_render_v2(
    cudaStream_t stream,
    int N_total,
    const float* anchor,
    const float* static_xyz,
    const float* static_scale_base,
    const void* s_op_fp16,
    const void* s_col_fp16,
    const void* s_cov_fp16,
    const uint8_t* visible_mask,
    uint64_t mask_ptr_key,
    const float* bg_color,
    const float* cam_pos,
    const float* viewmatrix,
    const float* projmatrix,
    float tan_fovx,
    float tan_fovy,
    float scale_modifier,
    int H, int W,
    int tile_mode,
    int sort_bits,
    float* out_color,
    bool do_profile,
    float* prof_times
) {
    if (tile_mode == 5) {
        run_fused_v3_impl<false, true>(
            stream, N_total, anchor, static_xyz, static_scale_base,
            (const __half*)s_op_fp16, (const __half*)s_col_fp16, (const __half*)s_cov_fp16,
            visible_mask, mask_ptr_key, bg_color, cam_pos, viewmatrix, projmatrix,
            tan_fovx, tan_fovy, scale_modifier, H, W, sort_bits, out_color, do_profile, prof_times
        );
    } else if (tile_mode == 6) {
        run_fused_v3_impl<true, false>(
            stream, N_total, anchor, static_xyz, static_scale_base,
            (const __half*)s_op_fp16, (const __half*)s_col_fp16, (const __half*)s_cov_fp16,
            visible_mask, mask_ptr_key, bg_color, cam_pos, viewmatrix, projmatrix,
            tan_fovx, tan_fovy, scale_modifier, H, W, sort_bits, out_color, do_profile, prof_times
        );
    } else if (tile_mode == 7) {
        run_fused_v3_impl<true, true>(
            stream, N_total, anchor, static_xyz, static_scale_base,
            (const __half*)s_op_fp16, (const __half*)s_col_fp16, (const __half*)s_cov_fp16,
            visible_mask, mask_ptr_key, bg_color, cam_pos, viewmatrix, projmatrix,
            tan_fovx, tan_fovy, scale_modifier, H, W, sort_bits, out_color, do_profile, prof_times
        );
    } else {
        run_fused_v3_impl<false, false>(
            stream, N_total, anchor, static_xyz, static_scale_base,
            (const __half*)s_op_fp16, (const __half*)s_col_fp16, (const __half*)s_cov_fp16,
            visible_mask, mask_ptr_key, bg_color, cam_pos, viewmatrix, projmatrix,
            tan_fovx, tan_fovy, scale_modifier, H, W, sort_bits, out_color, do_profile, prof_times
        );
    }
}

// =========================================================================
// Fallback Standalone Fast Rasterizer (uses 16x16 8w omask!)
// =========================================================================
__global__ void fallbackPreprocKernelV2(
    int P,
    const float* __restrict__ means3D,
    const float* __restrict__ colors,
    const float* __restrict__ scales,
    float scale_modifier,
    const float* __restrict__ rotations,
    const float* __restrict__ opacities,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    dim3 grid,
    int* __restrict__ radii,
    RenderGauss* __restrict__ rg_arr,
    float* __restrict__ depths,
    ushort4* __restrict__ rects,
    uint32_t* __restrict__ tiles_touched
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;
    radii[idx] = 0;
    tiles_touched[idx] = 0;

    float op = opacities[idx];
    if (op < OPACITY_THRESH) return;

    float px = means3D[3 * idx + 0], py = means3D[3 * idx + 1], pz = means3D[3 * idx + 2];
    float vz = viewmatrix[2] * px + viewmatrix[6] * py + viewmatrix[10] * pz + viewmatrix[14];
    if (vz <= 0.2f) return;
    float vx = viewmatrix[0] * px + viewmatrix[4] * py + viewmatrix[8] * pz + viewmatrix[12];
    float vy = viewmatrix[1] * px + viewmatrix[5] * py + viewmatrix[9] * pz + viewmatrix[13];

    float hx = projmatrix[0] * px + projmatrix[4] * py + projmatrix[8] * pz + projmatrix[12];
    float hy = projmatrix[1] * px + projmatrix[5] * py + projmatrix[9] * pz + projmatrix[13];
    float hw = projmatrix[3] * px + projmatrix[7] * py + projmatrix[11] * pz + projmatrix[15];
    float pw = __frcp_rn(hw + 1e-7f);
    float pt_x = ndc2Pix(hx * pw, W);
    float pt_y = ndc2Pix(hy * pw, H);

    float sx = scale_modifier * scales[3 * idx + 0];
    float sy = scale_modifier * scales[3 * idx + 1];
    float sz = scale_modifier * scales[3 * idx + 2];
    float r = rotations[4 * idx + 0], x = rotations[4 * idx + 1], y = rotations[4 * idx + 2], z = rotations[4 * idx + 3];

    float m00 = sx * (1.f - 2.f * (y * y + z * z)), m10 = sy * (2.f * (x * y - r * z)), m20 = sz * (2.f * (x * z + r * y));
    float m01 = sx * (2.f * (x * y + r * z)), m11 = sy * (1.f - 2.f * (x * x + z * z)), m21 = sz * (2.f * (y * z - r * x));
    float m02 = sx * (2.f * (x * z - r * y)), m12 = sy * (2.f * (y * z + r * x)), m22 = sz * (1.f - 2.f * (x * x + y * y));

    float c0 = m00*m00 + m10*m10 + m20*m20, c1 = m00*m01 + m10*m11 + m20*m21, c2 = m00*m02 + m10*m12 + m20*m22;
    float c3 = m01*m01 + m11*m11 + m21*m21, c4 = m01*m02 + m11*m12 + m21*m22, c5 = m02*m02 + m12*m12 + m22*m22;

    float limx = 1.3f * tan_fovx, limy = 1.3f * tan_fovy;
    float inv_vz = __frcp_rn(vz);
    float tx = min(limx, max(-limx, vx * inv_vz)) * vz;
    float ty = min(limy, max(-limy, vy * inv_vz)) * vz;
    float j00 = focal_x * inv_vz, j02 = -(focal_x * tx) * inv_vz * inv_vz;
    float j11 = focal_y * inv_vz, j12 = -(focal_y * ty) * inv_vz * inv_vz;

    float t00 = viewmatrix[0] * j00 + viewmatrix[2] * j02, t10 = viewmatrix[4] * j00 + viewmatrix[6] * j02, t20 = viewmatrix[8] * j00 + viewmatrix[10] * j02;
    float t01 = viewmatrix[1] * j11 + viewmatrix[2] * j12, t11 = viewmatrix[5] * j11 + viewmatrix[6] * j12, t21 = viewmatrix[9] * j11 + viewmatrix[10] * j12;

    float vt00 = c0*t00 + c1*t10 + c2*t20, vt10 = c1*t00 + c3*t10 + c4*t20, vt20 = c2*t00 + c4*t10 + c5*t20;
    float vt01 = c0*t01 + c1*t11 + c2*t21, vt11 = c1*t01 + c3*t11 + c4*t21, vt21 = c2*t01 + c4*t11 + c5*t21;

    float cov_xx = t00*vt00 + t10*vt10 + t20*vt20 + 0.3f;
    float cov_xy = t00*vt01 + t10*vt11 + t20*vt21;
    float cov_yy = t01*vt01 + t11*vt11 + t21*vt21 + 0.3f;

    float det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (det <= 0.0f) return;
    float det_inv = __frcp_rn(det);
    float con_x = cov_yy * det_inv, con_y = -cov_xy * det_inv, con_z = cov_xx * det_inv;

    float mid = 0.5f * (cov_xx + cov_yy);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    float r_base = ceilf(3.0f * sqrtf(mid + disc));
    float log2_op = __log2f(op);
    float t_op = (2.0f * INV_LOG2E) * (log2_op + LOG2_255);
    float rx = fminf(r_base, ceilf(sqrtf(fmaxf(0.0f, t_op * cov_xx))));
    float ry = fminf(r_base, ceilf(sqrtf(fmaxf(0.0f, t_op * cov_yy))));

    int rmin_x = max(0, (int)ceilf((pt_x - rx - 15.0f) * 0.0625f));
    int rmax_x = min((int)grid.x, (int)floorf((pt_x + rx) * 0.0625f) + 1);
    int rmin_y = max(0, (int)ceilf((pt_y - ry - 15.0f) * 0.0625f));
    int rmax_y = min((int)grid.y, (int)floorf((pt_y + ry) * 0.0625f) + 1);
    if (rmax_x <= rmin_x || rmax_y <= rmin_y) return;

    RenderGauss rg_val;
    __half2 rg_h2 = __floats2half2_rn(colors[3 * idx + 0], colors[3 * idx + 1]);
    __half2 b0_h2 = __floats2half2_rn(colors[3 * idx + 2], 0.0f);
    rg_val.d0 = make_float4(pt_x, pt_y, -0.5f * LOG2E * con_x, -LOG2E * con_y);
    rg_val.d1 = make_float4(
        -0.5f * LOG2E * con_z, log2_op,
        __uint_as_float(*reinterpret_cast<uint32_t*>(&rg_h2)),
        __uint_as_float(*reinterpret_cast<uint32_t*>(&b0_h2))
    );

    uint32_t g_tiles = 0;
    if ((rmax_x - rmin_x) == 1 && (rmax_y - rmin_y) == 1) {
        g_tiles = 1;
    } else {
        EllipseSlabParams ep = makeSlabParamsFromRenderGauss(rg_val);
        for (int rty = rmin_y; rty < rmax_y; rty++) {
            int tx_lo, tx_hi;
            rowTileRange16(ep, rty, rmin_x, rmax_x, tx_lo, tx_hi);
            g_tiles += (uint32_t)(tx_hi - tx_lo);
        }
    }
    if (g_tiles == 0) return;

    radii[idx] = (int)r_base;
    rg_arr[idx] = rg_val;
    depths[idx] = vz;
    rects[idx] = make_ushort4((uint16_t)rmin_x, (uint16_t)rmin_y, (uint16_t)rmax_x, (uint16_t)rmax_y);
    tiles_touched[idx] = g_tiles;
}

__global__ void fallbackDupKernelV2(
    int P,
    const RenderGauss* __restrict__ rg_arr,
    const float* __restrict__ depths,
    const ushort4* __restrict__ rects,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ tiles_touched,
    dim3 grid,
    uint64_t* __restrict__ keys,
    uint32_t* __restrict__ vals
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P || tiles_touched[idx] == 0) return;
    uint32_t off = (idx == 0) ? 0u : offsets[idx - 1];
    ushort4 rc = rects[idx];
    int rmin_x = rc.x, rmin_y = rc.y, rmax_x = rc.z, rmax_y = rc.w;
    uint32_t dbits = __float_as_uint(depths[idx]);
    if ((rmax_x - rmin_x) == 1 && (rmax_y - rmin_y) == 1) {
        keys[off] = ((uint64_t)((uint32_t)rmin_y * grid.x + (uint32_t)rmin_x) << 32) | dbits;
        vals[off] = idx;
        return;
    }
    EllipseSlabParams ep = makeSlabParamsFromRenderGauss(rg_arr[idx]);
    for (int rty = rmin_y; rty < rmax_y; rty++) {
        int tx_lo, tx_hi;
        rowTileRange16(ep, rty, rmin_x, rmax_x, tx_lo, tx_hi);
        uint32_t row_base = (uint32_t)rty * grid.x;
        for (int tx = tx_lo; tx < tx_hi; tx++) {
            keys[off] = ((uint64_t)(row_base + (uint32_t)tx) << 32) | dbits;
            vals[off] = idx;
            off++;
        }
    }
}

void launch_fast_rasterize_only(
    cudaStream_t stream, int P, int H, int W,
    const float* bg, const float* means3D, const float* colors, const float* opacity,
    const float* scales, const float* rotations, float scale_modifier,
    const float* viewmatrix, const float* projmatrix,
    float tan_fovx, float tan_fovy, float* out_color, int* radii
) {
    g_pinned.init();
    dim3 tile_grid((W + 15) / 16, (H + 15) / 16, 1);
    int num_tiles = tile_grid.x * tile_grid.y;

    if (P <= 0) {
        fillBgKernel<<<(H * W + 255) / 256, 256, 0, stream>>>(H, W, bg, out_color);
        return;
    }

    float focal_y = H / (2.0f * tan_fovy);
    float focal_x = W / (2.0f * tan_fovx);

    size_t scan_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, (uint32_t*)nullptr, (uint32_t*)nullptr, P, stream);
    size_t geom_need = (size_t)P * (sizeof(RenderGauss) + sizeof(float) + sizeof(ushort4) + 2 * sizeof(uint32_t)) + scan_bytes + 1024;
    g_geom_buf.ensure(geom_need);
    char* gp = g_geom_buf.ptr;
    RenderGauss* rg_arr = (RenderGauss*)align_ptr(gp, (size_t)P * sizeof(RenderGauss));
    float* depths = (float*)align_ptr(gp, (size_t)P * sizeof(float));
    ushort4* rects = (ushort4*)align_ptr(gp, (size_t)P * sizeof(ushort4));
    uint32_t* tiles_touched = (uint32_t*)align_ptr(gp, (size_t)P * sizeof(uint32_t));
    uint32_t* point_offsets = (uint32_t*)align_ptr(gp, (size_t)P * sizeof(uint32_t));
    void* scan_tmp = (void*)align_ptr(gp, scan_bytes);

    fallbackPreprocKernelV2<<<(P + 255) / 256, 256, 0, stream>>>(
        P, means3D, colors, scales, scale_modifier, rotations, opacity,
        viewmatrix, projmatrix, W, H, tan_fovx, tan_fovy, focal_x, focal_y,
        tile_grid, radii, rg_arr, depths, rects, tiles_touched
    );
    cub::DeviceScan::InclusiveSum(scan_tmp, scan_bytes, tiles_touched, point_offsets, P, stream);
    cudaMemcpyAsync(&g_pinned.ptr[2], point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    int num_rendered = g_pinned.ptr[2];

    if (num_rendered <= 0) {
        fillBgKernel<<<(H * W + 255) / 256, 256, 0, stream>>>(H, W, bg, out_color);
        return;
    }

    g_img_buf.ensure((size_t)num_tiles * sizeof(uint2) + 256);
    uint2* ranges = (uint2*)g_img_buf.ptr;

    int bit = (int)getHigherMsb((uint32_t)num_tiles);
    size_t sort_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, sort_bytes,
        (uint64_t*)nullptr, (uint64_t*)nullptr,
        (uint32_t*)nullptr, (uint32_t*)nullptr,
        num_rendered, 0, 32 + bit, stream
    );
    size_t bin_need = (size_t)num_rendered * (2 * sizeof(uint64_t) + 2 * sizeof(uint32_t)) + sort_bytes + 1024;
    g_bin_buf.ensure(bin_need);
    char* bp = g_bin_buf.ptr;
    uint64_t* keys_in = (uint64_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint64_t));
    uint64_t* keys_out = (uint64_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint64_t));
    uint32_t* vals_in = (uint32_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint32_t));
    uint32_t* vals_out = (uint32_t*)align_ptr(bp, (size_t)num_rendered * sizeof(uint32_t));
    void* sort_tmp = (void*)align_ptr(bp, sort_bytes);

    fallbackDupKernelV2<<<(P + 255) / 256, 256, 0, stream>>>(
        P, rg_arr, depths, rects, point_offsets, tiles_touched, tile_grid, keys_in, vals_in
    );
    cub::DeviceRadixSort::SortPairs(sort_tmp, sort_bytes, keys_in, keys_out, vals_in, vals_out, num_rendered, 0, 32 + bit, stream);
    cudaMemsetAsync(ranges, 0, (size_t)num_tiles * sizeof(uint2), stream);
    identifyTileRangesKernel<uint64_t><<<(num_rendered + 255) / 256, 256, 0, stream>>>(num_rendered, keys_out, 32, (uint32_t)num_tiles, ranges);
    renderKernel_16x16_4w_2x1_qmask<<<tile_grid, 128, 0, stream>>>(ranges, vals_out, W, H, rg_arr, bg, out_color);
}
