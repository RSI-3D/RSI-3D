#include "api.h"
#include "common.cuh"

namespace fastgs {

constexpr int BWD_WARPS = 4;
constexpr int BWD_THREADS = BWD_WARPS * 32;

// Structure-of-Arrays (SoA) per-warp shared state: 100% ZERO shared-memory bank conflicts!
struct WarpSharedState {
    uint32_t last_contrib[64];
    float pix_x[64];
    float pix_y[64];
    float T_final[64];
    float bg_dot[64];
    float dL0[64];
    float dL1[64];
    float dL2[64];
    float init_T[32];
    float init_ar0[32];
    float init_ar1[32];
    float init_ar2[32];
    uint8_t live_idx[256];
};

__device__ __forceinline__ float warpReduceMin(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warpReduceMax(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

template <bool ACCUM_STATS>
__global__ void __launch_bounds__(BWD_THREADS, 6)
PerGaussianRenderOptCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int active_B,
    const uint4* __restrict__ active_buckets,
    const float4* __restrict__ sampled_Tar,
    const float* __restrict__ bg_color,
    const float2* __restrict__ points_xy_image,
    const float2* __restrict__ extent2D,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ colors,
    const uint32_t* __restrict__ n_contrib,
    const float4* __restrict__ tile_final,
    const float* __restrict__ dL_dpixels,
    double* __restrict__ dL_dmean2D_xy,
    double* __restrict__ dL_dconic,
    float2* __restrict__ dL_dmean2D_abs,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_dcolors)
{
    __shared__ WarpSharedState s_ws[BWD_WARPS];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t global_bucket_idx = blockIdx.x * BWD_WARPS + warp_id;
    if (global_bucket_idx >= (uint32_t)active_B) return;

    const uint4 binfo = active_buckets[global_bucket_idx];
    const uint32_t tile_id = binfo.x;
    const uint32_t sample_bucket_idx = binfo.y;
    const int bucket_start = (int)binfo.z;
    const uint32_t tile_max_c = binfo.w;

    const uint2 range = ranges[tile_id];
    const int num_splats_in_tile = range.y - range.x;
    const int splat_idx_in_tile = bucket_start + lane;
    const int splat_idx_global = range.x + splat_idx_in_tile;
    const int max_lane = min(32, min(num_splats_in_tile, (int)tile_max_c) - bucket_start);

    int gaussian_idx = 0;
    float2 xy = {0.0f, 0.0f};
    float4 con_o = {0.0f, 0.0f, 0.0f, 0.0f};
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;

    float my_xmin = 1e9f, my_xmax = -1e9f, my_ymin = 1e9f, my_ymax = -1e9f;
    if (lane < max_lane) {
        gaussian_idx = point_list[splat_idx_global];
        xy = points_xy_image[gaussian_idx];
        con_o = conic_opacity[gaussian_idx];
        c0 = colors[gaussian_idx * 3 + 0];
        c1 = colors[gaussian_idx * 3 + 1];
        c2 = colors[gaussian_idx * 3 + 2];

        if (con_o.w >= (1.0f / 255.0f)) {
            float2 ext = extent2D[gaussian_idx];
            my_xmin = xy.x - ext.x;
            my_xmax = xy.x + ext.x;
            my_ymin = xy.y - ext.y;
            my_ymax = xy.y + ext.y;
        }
    }

    const float w_xmin = warpReduceMin(my_xmin);
    const float w_xmax = warpReduceMax(my_xmax);
    const float w_ymin = warpReduceMin(my_ymin);
    const float w_ymax = warpReduceMax(my_ymax);
    if (w_xmin > w_xmax) return;

    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint2 tile = { tile_id % horizontal_blocks, tile_id / horizontal_blocks };
    const uint2 pix_min = { tile.x * BLOCK_X, tile.y * BLOCK_Y };

    const int tile_x_end = min((int)pix_min.x + 15, W - 1);
    const int tile_y_end = min((int)pix_min.y + 15, H - 1);
    const float f_xmin = fmaxf((float)pix_min.x, ceilf(w_xmin));
    const float f_xmax = fminf((float)tile_x_end, floorf(w_xmax));
    const float f_ymin = fmaxf((float)pix_min.y, ceilf(w_ymin));
    const float f_ymax = fminf((float)tile_y_end, floorf(w_ymax));
    if (!(f_xmin <= f_xmax && f_ymin <= f_ymax)) return;

    const int ix_min = (int)f_xmin;
    const int ix_max = (int)f_xmax;
    const int iy_min = (int)f_ymin;
    const int iy_max = (int)f_ymax;
    const int chunk_start = (iy_min - (int)pix_min.y) >> 1;
    const int chunk_end   = (iy_max - (int)pix_min.y) >> 1;

    // Phase 1: Coalesced tile-linear 32-wide filter + ballot compaction over overlapping Y chunks only!
    WarpSharedState& ws = s_ws[warp_id];
    const uint32_t* tile_n_contrib = n_contrib + size_t(tile_id) * BLOCK_SIZE;
    int K = 0;
    for (int chunk = chunk_start; chunk <= chunk_end; ++chunk) {
        const int p = (chunk << 5) + lane;
        const int px = (int)pix_min.x + (p & 15);
        const int py = (int)pix_min.y + (p >> 4);
        bool live = false;
        if (px >= ix_min && px <= ix_max && py >= iy_min && py <= iy_max) {
            uint32_t p_last = tile_n_contrib[p];
            live = ((uint32_t)bucket_start < p_last);
        }
        uint32_t mask = __ballot_sync(0xffffffff, live);
        if (mask != 0) {
            int pos = K + __popc(mask & ((1u << lane) - 1));
            if (live) {
                ws.live_idx[pos] = (uint8_t)p;
            }
            K += __popc(mask);
        }
    }
    if (K == 0) return;

    // Phase 2: Double-buffered 64-slot bank-conflict-free SoA constant state + 4-register systolic pipeline!
    float Reg_mean2D_x = 0.0f, Reg_mean2D_y = 0.0f, Reg_mean2D_z = 0.0f, Reg_mean2D_w = 0.0f;
    float Reg_conic_x = 0.0f, Reg_conic_y = 0.0f, Reg_conic_w = 0.0f;
    float Reg_opacity = 0.0f;
    float Reg_col0 = 0.0f, Reg_col1 = 0.0f, Reg_col2 = 0.0f;
    bool had_hit = false;

    const float bg0 = bg_color[0], bg1 = bg_color[1], bg2 = bg_color[2];
    const float ddelx_dx = 0.5f * W;
    const float ddely_dy = 0.5f * H;
    const size_t HW = size_t(H) * size_t(W);
    const float4* bucket_Tar = sampled_Tar + size_t(sample_bucket_idx) * BLOCK_SIZE;
    const float4* tile_fin_ptr = tile_final + size_t(tile_id) * BLOCK_SIZE;

    float T = 0.0f, ar0 = 0.0f, ar1 = 0.0f, ar2 = 0.0f;

    const int total_steps = K + max_lane - 1;
    for (int step = 0; step < total_steps; ++step) {
        if ((step & 31) == 0 && step < K) {
            __syncwarp();
            int load_k = step + lane;
            if (load_k < K) {
                int p = ws.live_idx[load_k];
                uint32_t px = pix_min.x + (p & 15);
                uint32_t py = pix_min.y + (p >> 4);
                size_t pix_id = size_t(py) * W + px;
                float4 tf = tile_fin_ptr[p];
                float4 tar = bucket_Tar[p];

                int slot = load_k & 63;
                ws.last_contrib[slot] = tile_n_contrib[p];
                ws.pix_x[slot] = (float)px;
                ws.pix_y[slot] = (float)py;
                ws.T_final[slot] = tf.x;
                float g0 = dL_dpixels[pix_id];
                float g1 = dL_dpixels[HW + pix_id];
                float g2 = dL_dpixels[2 * HW + pix_id];
                ws.dL0[slot] = g0;
                ws.dL1[slot] = g1;
                ws.dL2[slot] = g2;
                ws.bg_dot[slot] = bg0 * g0 + bg1 * g1 + bg2 * g2;

                ws.init_T[lane] = tar.x;
                ws.init_ar0[lane] = tar.y - tf.y;
                ws.init_ar1[lane] = tar.z - tf.z;
                ws.init_ar2[lane] = tar.w - tf.w;
            }
            __syncwarp();
        }

        // Only 4 warp shuffles instead of 12!
        T   = __shfl_up_sync(0xffffffff, T, 1);
        ar0 = __shfl_up_sync(0xffffffff, ar0, 1);
        ar1 = __shfl_up_sync(0xffffffff, ar1, 1);
        ar2 = __shfl_up_sync(0xffffffff, ar2, 1);

        if (lane == 0 && step < K) {
            int islot = step & 31;
            T   = ws.init_T[islot];
            ar0 = ws.init_ar0[islot];
            ar1 = ws.init_ar1[islot];
            ar2 = ws.init_ar2[islot];
        }

        const int k = step - lane;
        if (lane < max_lane && k >= 0 && k < K) {
            const int slot = k & 63;
            if ((uint32_t)splat_idx_in_tile < ws.last_contrib[slot]) {
                const float dx = xy.x - ws.pix_x[slot];
                const float dy = xy.y - ws.pix_y[slot];
                const float power = -0.5f * (con_o.x * dx * dx + con_o.z * dy * dy) - con_o.y * dx * dy;
                if (power <= 0.0f && power >= -5.545f) {
                    const float G = expf(power);
                    const float alpha = fminf(0.99f, con_o.w * G);
                    if (alpha >= (1.0f / 255.0f)) {
                        had_hit = true;
                        const float dchannel_dcolor = alpha * T;
                        const float one_minus_alpha_reci = 1.0f / (1.0f - alpha);

                        ar0 += dchannel_dcolor * c0;
                        ar1 += dchannel_dcolor * c1;
                        ar2 += dchannel_dcolor * c2;

                        const float dL0 = ws.dL0[slot];
                        const float dL1 = ws.dL1[slot];
                        const float dL2 = ws.dL2[slot];

                        Reg_col0 += dchannel_dcolor * dL0;
                        Reg_col1 += dchannel_dcolor * dL1;
                        Reg_col2 += dchannel_dcolor * dL2;

                        float dL_dalpha = (c0 * T + one_minus_alpha_reci * ar0) * dL0
                                        + (c1 * T + one_minus_alpha_reci * ar1) * dL1
                                        + (c2 * T + one_minus_alpha_reci * ar2) * dL2
                                        + (-ws.T_final[slot] * one_minus_alpha_reci) * ws.bg_dot[slot];

                        T *= (1.0f - alpha);

                        const float dL_dG = con_o.w * dL_dalpha;
                        const float gdx = G * dx;
                        const float gdy = G * dy;
                        const float dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
                        const float dG_ddely = -gdy * con_o.z - gdx * con_o.y;

                        const float tmp_x = dL_dG * dG_ddelx * ddelx_dx;
                        const float tmp_y = dL_dG * dG_ddely * ddely_dy;
                        Reg_mean2D_x += tmp_x;
                        Reg_mean2D_y += tmp_y;
                        if (ACCUM_STATS) {
                            Reg_mean2D_z += fabsf(tmp_x);
                            Reg_mean2D_w += fabsf(tmp_y);
                        }

                        Reg_conic_x += -0.5f * gdx * dx * dL_dG;
                        Reg_conic_y += -0.5f * gdx * dy * dL_dG;
                        Reg_conic_w += -0.5f * gdy * dy * dL_dG;
                        Reg_opacity += G * dL_dalpha;
                    }
                }
            }
        }
    }

    if (had_hit) {
        atomicAdd(&dL_dmean2D_xy[gaussian_idx * 2 + 0], (double)Reg_mean2D_x);
        atomicAdd(&dL_dmean2D_xy[gaussian_idx * 2 + 1], (double)Reg_mean2D_y);
        if (ACCUM_STATS) {
            atomicAdd(&dL_dmean2D_abs[gaussian_idx].x, Reg_mean2D_z);
            atomicAdd(&dL_dmean2D_abs[gaussian_idx].y, Reg_mean2D_w);
        }
        atomicAdd(&dL_dconic[gaussian_idx * 3 + 0], (double)Reg_conic_x);
        atomicAdd(&dL_dconic[gaussian_idx * 3 + 1], (double)Reg_conic_y);
        atomicAdd(&dL_dconic[gaussian_idx * 3 + 2], (double)Reg_conic_w);
        atomicAdd(&dL_dopacity[gaussian_idx], Reg_opacity);
        atomicAdd(&dL_dcolors[gaussian_idx * 3 + 0], Reg_col0);
        atomicAdd(&dL_dcolors[gaussian_idx * 3 + 1], Reg_col1);
        atomicAdd(&dL_dcolors[gaussian_idx * 3 + 2], Reg_col2);
    }
}

__global__ void backwardPreprocessAccumCUDA(
    int num_vis_warps,
    int P,
    const int* __restrict__ visible_warps,
    int D, int M,
    const float3* __restrict__ means,
    const int* __restrict__ radii,
    const float* __restrict__ cov3Ds,
    const float4* __restrict__ conic_opacities,
    const float* __restrict__ dc,
    const float* __restrict__ shs,
    const bool* __restrict__ clamped,
    const glm::vec3* __restrict__ raw_scales,
    const glm::vec4* __restrict__ raw_rotations,
    float scale_modifier,
    float h_x, float h_y,
    float tan_fovx, float tan_fovy,
    const float* __restrict__ view_matrix,
    const float* __restrict__ proj,
    const glm::vec3* __restrict__ campos,
    const double* __restrict__ dL_dmean2D_xy,
    const double* __restrict__ dL_dconics,
    const float2* __restrict__ dL_dmean2D_abs,
    const float* __restrict__ dL_dopacity,
    const float* __restrict__ dL_dcolor,
    float3* __restrict__ grad_xyz,
    glm::vec3* __restrict__ grad_dc,
    glm::vec3* __restrict__ grad_sh,
    float* __restrict__ grad_opacity,
    glm::vec3* __restrict__ grad_scaling,
    glm::vec4* __restrict__ grad_rotation,
    bool accum_stats,
    float* __restrict__ max_radii2D,
    float* __restrict__ xyz_grad_accum,
    float* __restrict__ xyz_grad_accum_abs,
    float* __restrict__ denom_accum)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int vw = tid >> 5;
    if (vw >= num_vis_warps) return;
    const int idx = (visible_warps[vw] << 5) + (tid & 31);
    if (idx >= P) return;
    const int rad = radii[idx];
    if (rad <= 0) return;

    const double dm2d_xd = dL_dmean2D_xy[2 * idx + 0];
    const double dm2d_yd = dL_dmean2D_xy[2 * idx + 1];
    const float dm2d_x = (float)dm2d_xd;
    const float dm2d_y = (float)dm2d_yd;

    if (accum_stats) {
        const float2 dm_abs = dL_dmean2D_abs[idx];
        float old_r = max_radii2D[idx];
        float fr = (float)rad;
        if (fr > old_r) max_radii2D[idx] = fr;
        xyz_grad_accum[idx] += sqrtf(dm2d_x * dm2d_x + dm2d_y * dm2d_y);
        xyz_grad_accum_abs[idx] += sqrtf(dm_abs.x * dm_abs.x + dm_abs.y * dm_abs.y);
        denom_accum[idx] += 1.0f;
    }

    const float dopac = dL_dopacity[idx];
    const float dcol_r = dL_dcolor[3 * idx + 0];
    const float dcol_g = dL_dcolor[3 * idx + 1];
    const float dcol_b = dL_dcolor[3 * idx + 2];
    const double dcon_x = dL_dconics[3 * idx + 0];
    const double dcon_y = dL_dconics[3 * idx + 1];
    const double dcon_z = dL_dconics[3 * idx + 2];

    if (dopac == 0.0f && dcol_r == 0.0f && dcol_g == 0.0f && dcol_b == 0.0f &&
        dm2d_xd == 0.0 && dm2d_yd == 0.0 &&
        dcon_x == 0.0 && dcon_y == 0.0 && dcon_z == 0.0) {
        return;
    }

    const float3 mean = means[idx];
    const float* cov3D = cov3Ds + 6 * idx;

    float3 t = transformPoint4x3(mean, view_matrix);
    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    const float txtz = t.x / t.z;
    const float tytz = t.y / t.z;
    t.x = fminf(limx, fmaxf(-limx, txtz)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, tytz)) * t.z;
    const float x_grad_mul = (txtz < -limx || txtz > limx) ? 0.0f : 1.0f;
    const float y_grad_mul = (tytz < -limy || tytz > limy) ? 0.0f : 1.0f;

    glm::mat3 J = glm::mat3(
        h_x / t.z, 0.0f, -(h_x * t.x) / (t.z * t.z),
        0.0f, h_y / t.z, -(h_y * t.y) / (t.z * t.z),
        0.0f, 0.0f, 0.0f);

    glm::mat3 W = glm::mat3(
        view_matrix[0], view_matrix[4], view_matrix[8],
        view_matrix[1], view_matrix[5], view_matrix[9],
        view_matrix[2], view_matrix[6], view_matrix[10]);

    glm::mat3 Vrk = glm::mat3(
        cov3D[0], cov3D[1], cov3D[2],
        cov3D[1], cov3D[3], cov3D[4],
        cov3D[2], cov3D[4], cov3D[5]);

    glm::mat3 T = W * J;
    glm::mat3 cov2D = glm::transpose(T) * glm::transpose(Vrk) * T;

    double a_d = double(cov2D[0][0]) + 0.3;
    double b_d = double(cov2D[0][1]);
    double c_d = double(cov2D[1][1]) + 0.3;

    double denom_d = a_d * c_d - b_d * b_d;
    float dL_da = 0.0f, dL_db = 0.0f, dL_dc = 0.0f;
    double denom2inv_d = 1.0 / ((denom_d * denom_d) + 0.0000001);

    float dL_dcov[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (denom2inv_d != 0.0) {
        dL_da = (float)(denom2inv_d * (-c_d * c_d * dcon_x + 2.0 * b_d * c_d * dcon_y + (denom_d - a_d * c_d) * dcon_z));
        dL_dc = (float)(denom2inv_d * (-a_d * a_d * dcon_z + 2.0 * a_d * b_d * dcon_y + (denom_d - a_d * c_d) * dcon_x));
        dL_db = (float)(denom2inv_d * 2.0 * (b_d * c_d * dcon_x - (denom_d + 2.0 * b_d * b_d) * dcon_y + a_d * b_d * dcon_z));

        dL_dcov[0] = (T[0][0] * T[0][0] * dL_da + T[0][0] * T[1][0] * dL_db + T[1][0] * T[1][0] * dL_dc);
        dL_dcov[3] = (T[0][1] * T[0][1] * dL_da + T[0][1] * T[1][1] * dL_db + T[1][1] * T[1][1] * dL_dc);
        dL_dcov[5] = (T[0][2] * T[0][2] * dL_da + T[0][2] * T[1][2] * dL_db + T[1][2] * T[1][2] * dL_dc);

        dL_dcov[1] = 2.0f * T[0][0] * T[0][1] * dL_da + (T[0][0] * T[1][1] + T[0][1] * T[1][0]) * dL_db + 2.0f * T[1][0] * T[1][1] * dL_dc;
        dL_dcov[2] = 2.0f * T[0][0] * T[0][2] * dL_da + (T[0][0] * T[1][2] + T[0][2] * T[1][0]) * dL_db + 2.0f * T[1][0] * T[1][2] * dL_dc;
        dL_dcov[4] = 2.0f * T[0][2] * T[0][1] * dL_da + (T[0][1] * T[1][2] + T[0][2] * T[1][1]) * dL_db + 2.0f * T[1][1] * T[1][2] * dL_dc;
    }

    float dL_dT00 = 2.0f * (T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_da +
        (T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_db;
    float dL_dT01 = 2.0f * (T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_da +
        (T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_db;
    float dL_dT02 = 2.0f * (T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_da +
        (T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_db;
    float dL_dT10 = 2.0f * (T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_dc +
        (T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_db;
    float dL_dT11 = 2.0f * (T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_dc +
        (T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_db;
    float dL_dT12 = 2.0f * (T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_dc +
        (T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_db;

    float dL_dJ00 = W[0][0] * dL_dT00 + W[0][1] * dL_dT01 + W[0][2] * dL_dT02;
    float dL_dJ02 = W[2][0] * dL_dT00 + W[2][1] * dL_dT01 + W[2][2] * dL_dT02;
    float dL_dJ11 = W[1][0] * dL_dT10 + W[1][1] * dL_dT11 + W[1][2] * dL_dT12;
    float dL_dJ12 = W[2][0] * dL_dT10 + W[2][1] * dL_dT11 + W[2][2] * dL_dT12;

    float tz = 1.0f / t.z;
    float tz2 = tz * tz;
    float tz3 = tz2 * tz;

    float dL_dtx = x_grad_mul * -h_x * tz2 * dL_dJ02;
    float dL_dty = y_grad_mul * -h_y * tz2 * dL_dJ12;
    float dL_dtz = -h_x * tz2 * dL_dJ00 - h_y * tz2 * dL_dJ11 + (2.0f * h_x * t.x) * tz3 * dL_dJ02 + (2.0f * h_y * t.y) * tz3 * dL_dJ12;

    float3 dL_dmean_total = transformVec4x3Transpose({ dL_dtx, dL_dty, dL_dtz }, view_matrix);

    float4 m_hom = transformPoint4x4(mean, proj);
    float m_w = 1.0f / (m_hom.w + 0.0000001f);
    float mul1 = (proj[0] * mean.x + proj[4] * mean.y + proj[8] * mean.z + proj[12]) * m_w * m_w;
    float mul2 = (proj[1] * mean.x + proj[5] * mean.y + proj[9] * mean.z + proj[13]) * m_w * m_w;
    dL_dmean_total.x += (proj[0] * m_w - proj[3] * mul1) * dm2d_x + (proj[1] * m_w - proj[3] * mul2) * dm2d_y;
    dL_dmean_total.y += (proj[4] * m_w - proj[7] * mul1) * dm2d_x + (proj[5] * m_w - proj[7] * mul2) * dm2d_y;
    dL_dmean_total.z += (proj[8] * m_w - proj[11] * mul1) * dm2d_x + (proj[9] * m_w - proj[11] * mul2) * dm2d_y;

    if (dcol_r != 0.0f || dcol_g != 0.0f || dcol_b != 0.0f) {
        glm::vec3 dL_dRGB(
            clamped[3 * idx + 0] ? 0.0f : dcol_r,
            clamped[3 * idx + 1] ? 0.0f : dcol_g,
            clamped[3 * idx + 2] ? 0.0f : dcol_b);

        if (dL_dRGB.x != 0.0f || dL_dRGB.y != 0.0f || dL_dRGB.z != 0.0f) {
            glm::vec3 pos(mean.x, mean.y, mean.z);
            glm::vec3 dir_orig = pos - *campos;
            glm::vec3 dir = dir_orig / glm::length(dir_orig);

            grad_dc[idx] += SH_C0 * dL_dRGB;

            glm::vec3 dRGBdx(0.0f), dRGBdy(0.0f), dRGBdz(0.0f);
            if (D > 0 && shs != nullptr) {
                const glm::vec3* sh = reinterpret_cast<const glm::vec3*>(shs) + idx * M;
                glm::vec3* out_sh = grad_sh + idx * M;
                float x = dir.x, y = dir.y, z = dir.z;

                out_sh[0] += (-SH_C1 * y) * dL_dRGB;
                out_sh[1] += ( SH_C1 * z) * dL_dRGB;
                out_sh[2] += (-SH_C1 * x) * dL_dRGB;

                dRGBdx = -SH_C1 * sh[2];
                dRGBdy = -SH_C1 * sh[0];
                dRGBdz =  SH_C1 * sh[1];

                if (D > 1) {
                    float xx = x * x, yy = y * y, zz = z * z;
                    float xy = x * y, yz = y * z, xz = x * z;

                    out_sh[3] += (SH_C2[0] * xy) * dL_dRGB;
                    out_sh[4] += (SH_C2[1] * yz) * dL_dRGB;
                    out_sh[5] += (SH_C2[2] * (2.0f * zz - xx - yy)) * dL_dRGB;
                    out_sh[6] += (SH_C2[3] * xz) * dL_dRGB;
                    out_sh[7] += (SH_C2[4] * (xx - yy)) * dL_dRGB;

                    dRGBdx += SH_C2[0] * y * sh[3] + SH_C2[2] * 2.0f * -x * sh[5] + SH_C2[3] * z * sh[6] + SH_C2[4] * 2.0f * x * sh[7];
                    dRGBdy += SH_C2[0] * x * sh[3] + SH_C2[1] * z * sh[4] + SH_C2[2] * 2.0f * -y * sh[5] + SH_C2[4] * 2.0f * -y * sh[7];
                    dRGBdz += SH_C2[1] * y * sh[4] + SH_C2[2] * 4.0f * z * sh[5] + SH_C2[3] * x * sh[6];

                    if (D > 2) {
                        out_sh[8]  += (SH_C3[0] * y * (3.0f * xx - yy)) * dL_dRGB;
                        out_sh[9]  += (SH_C3[1] * xy * z) * dL_dRGB;
                        out_sh[10] += (SH_C3[2] * y * (4.0f * zz - xx - yy)) * dL_dRGB;
                        out_sh[11] += (SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy)) * dL_dRGB;
                        out_sh[12] += (SH_C3[4] * x * (4.0f * zz - xx - yy)) * dL_dRGB;
                        out_sh[13] += (SH_C3[5] * z * (xx - yy)) * dL_dRGB;
                        out_sh[14] += (SH_C3[6] * x * (xx - 3.0f * yy)) * dL_dRGB;

                        dRGBdx += (
                            SH_C3[0] * sh[8] * 6.0f * xy +
                            SH_C3[1] * sh[9] * yz +
                            SH_C3[2] * sh[10] * -2.0f * xy +
                            SH_C3[3] * sh[11] * -6.0f * xz +
                            SH_C3[4] * sh[12] * (-3.0f * xx + 4.0f * zz - yy) +
                            SH_C3[5] * sh[13] * 2.0f * xz +
                            SH_C3[6] * sh[14] * 3.0f * (xx - yy));

                        dRGBdy += (
                            SH_C3[0] * sh[8] * 3.0f * (xx - yy) +
                            SH_C3[1] * sh[9] * xz +
                            SH_C3[2] * sh[10] * (-3.0f * yy + 4.0f * zz - xx) +
                            SH_C3[3] * sh[11] * -6.0f * yz +
                            SH_C3[4] * sh[12] * -2.0f * xy +
                            SH_C3[5] * sh[13] * -2.0f * yz +
                            SH_C3[6] * sh[14] * -6.0f * xy);

                        dRGBdz += (
                            SH_C3[1] * sh[9] * xy +
                            SH_C3[2] * sh[10] * 8.0f * yz +
                            SH_C3[3] * sh[11] * 3.0f * (2.0f * zz - xx - yy) +
                            SH_C3[4] * sh[12] * 8.0f * xz +
                            SH_C3[5] * sh[13] * (xx - yy));
                    }
                }
            }

            glm::vec3 dL_ddir(glm::dot(dRGBdx, dL_dRGB), glm::dot(dRGBdy, dL_dRGB), glm::dot(dRGBdz, dL_dRGB));
            float3 dL_dmean_sh = dnormvdv(
                float3{ dir_orig.x, dir_orig.y, dir_orig.z },
                float3{ dL_ddir.x, dL_ddir.y, dL_ddir.z });
            dL_dmean_total.x += dL_dmean_sh.x;
            dL_dmean_total.y += dL_dmean_sh.y;
            dL_dmean_total.z += dL_dmean_sh.z;
        }
    }

    if (dL_dmean_total.x != 0.0f || dL_dmean_total.y != 0.0f || dL_dmean_total.z != 0.0f) {
        grad_xyz[idx].x += dL_dmean_total.x;
        grad_xyz[idx].y += dL_dmean_total.y;
        grad_xyz[idx].z += dL_dmean_total.z;
    }

    if (dopac != 0.0f) {
        float opac = conic_opacities[idx].w;
        grad_opacity[idx] += dopac * opac * (1.0f - opac);
    }

    {
        glm::vec3 rs = raw_scales[idx];
        glm::vec3 scale(expf(rs.x), expf(rs.y), expf(rs.z));

        glm::vec4 rr = raw_rotations[idx];
        float n2 = rr.x * rr.x + rr.y * rr.y + rr.z * rr.z + rr.w * rr.w;
        float norm_len = sqrtf(n2);
        float inv_norm = 1.0f / fmaxf(norm_len, 1e-12f);
        glm::vec4 q = rr * inv_norm;

        float r = q.x, x = q.y, y = q.z, z = q.w;
        glm::mat3 R_mat = glm::mat3(
            1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
            2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
            2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y));

        glm::vec3 s = scale_modifier * scale;
        glm::mat3 S_mat(1.0f);
        S_mat[0][0] = s.x; S_mat[1][1] = s.y; S_mat[2][2] = s.z;
        glm::mat3 M_mat = S_mat * R_mat;

        glm::mat3 dL_dSigma = glm::mat3(
            dL_dcov[0], 0.5f * dL_dcov[1], 0.5f * dL_dcov[2],
            0.5f * dL_dcov[1], dL_dcov[3], 0.5f * dL_dcov[4],
            0.5f * dL_dcov[2], 0.5f * dL_dcov[4], dL_dcov[5]);

        glm::mat3 dL_dM = 2.0f * M_mat * dL_dSigma;
        glm::mat3 Rt = glm::transpose(R_mat);
        glm::mat3 dL_dMt = glm::transpose(dL_dM);

        glm::vec3 dL_dscale(
            glm::dot(Rt[0], dL_dMt[0]),
            glm::dot(Rt[1], dL_dMt[1]),
            glm::dot(Rt[2], dL_dMt[2]));
        grad_scaling[idx] += (scale_modifier * scale) * dL_dscale;

        dL_dMt[0] *= s.x;
        dL_dMt[1] *= s.y;
        dL_dMt[2] *= s.z;

        glm::vec4 dL_dq;
        dL_dq.x = 2.0f * z * (dL_dMt[0][1] - dL_dMt[1][0]) + 2.0f * y * (dL_dMt[2][0] - dL_dMt[0][2]) + 2.0f * x * (dL_dMt[1][2] - dL_dMt[2][1]);
        dL_dq.y = 2.0f * y * (dL_dMt[1][0] + dL_dMt[0][1]) + 2.0f * z * (dL_dMt[2][0] + dL_dMt[0][2]) + 2.0f * r * (dL_dMt[1][2] - dL_dMt[2][1]) - 4.0f * x * (dL_dMt[2][2] + dL_dMt[1][1]);
        dL_dq.z = 2.0f * x * (dL_dMt[1][0] + dL_dMt[0][1]) + 2.0f * r * (dL_dMt[2][0] - dL_dMt[0][2]) + 2.0f * z * (dL_dMt[1][2] + dL_dMt[2][1]) - 4.0f * y * (dL_dMt[2][2] + dL_dMt[0][0]);
        dL_dq.w = 2.0f * r * (dL_dMt[0][1] - dL_dMt[1][0]) + 2.0f * x * (dL_dMt[2][0] + dL_dMt[0][2]) + 2.0f * y * (dL_dMt[1][2] + dL_dMt[2][1]) - 4.0f * z * (dL_dMt[1][1] + dL_dMt[0][0]);

        glm::vec4 dL_drr;
        if (norm_len > 1e-12f) {
            float dot_qd = q.x * dL_dq.x + q.y * dL_dq.y + q.z * dL_dq.z + q.w * dL_dq.w;
            dL_drr = (dL_dq - q * dot_qd) * inv_norm;
        } else {
            dL_drr = dL_dq * inv_norm;
        }
        grad_rotation[idx] += dL_drr;
    }
}

void raster_backward_accum(
    RasterWorkspace& ws,
    int P, int active_sh_deg, int max_sh_rest_coeffs,
    int R, int B_cap,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float scale_modifier,
    const float* bg_color,
    const float* viewmatrix,
    const float* projmatrix,
    const float* cam_pos,
    const float* raw_xyz,
    const float* raw_dc,
    const float* raw_sh,
    const float* raw_opacity,
    const float* raw_scaling,
    const float* raw_rotation,
    const float* dL_dpix,
    float* grad_xyz,
    float* grad_dc,
    float* grad_sh,
    float* grad_opacity,
    float* grad_scaling,
    float* grad_rotation,
    bool accum_densify_stats,
    float* max_radii2D,
    float* xyz_grad_accum,
    float* xyz_grad_accum_abs,
    float* denom,
    cudaStream_t stream)
{
    if (P <= 0 || R <= 0 || ws.cur_num_visible <= 0) return;

    // Wait only for the active_buckets D2H copy (already completed while SSIM fwd+bwd ran!)
    cudaEventSynchronize(ws.bucket_event);
    int actual_B = ws.pinned_ints[2];
    if (actual_B <= 0) return;

    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);

    char* gbytes = reinterpret_cast<char*>(ws.grad_work_buf);
    double* dL_dmean2D_xy = reinterpret_cast<double*>(gbytes);
    double* dL_dconic = reinterpret_cast<double*>(gbytes + 16 * size_t(P));
    float2* dL_dmean2D_abs = reinterpret_cast<float2*>(gbytes + 40 * size_t(P));
    float* dL_dopacity = reinterpret_cast<float*>(gbytes + 48 * size_t(P));
    float* dL_dcolor = reinterpret_cast<float*>(gbytes + 52 * size_t(P));

    int num_blocks_bwd = (actual_B + BWD_WARPS - 1) / BWD_WARPS;
    if (accum_densify_stats) {
        PerGaussianRenderOptCUDA<true><<<num_blocks_bwd, BWD_THREADS, 0, stream>>>(
            ws.cur_ranges, ws.cur_point_list,
            W, H, actual_B,
            ws.active_buckets_buf,
            ws.cur_sampled_Tar,
            bg_color, ws.cur_means2D, ws.cur_extent2D, ws.cur_conic_opacity, ws.cur_rgb,
            ws.cur_n_contrib, ws.cur_tile_final,
            dL_dpix, dL_dmean2D_xy, dL_dconic, dL_dmean2D_abs, dL_dopacity, dL_dcolor);
    } else {
        PerGaussianRenderOptCUDA<false><<<num_blocks_bwd, BWD_THREADS, 0, stream>>>(
            ws.cur_ranges, ws.cur_point_list,
            W, H, actual_B,
            ws.active_buckets_buf,
            ws.cur_sampled_Tar,
            bg_color, ws.cur_means2D, ws.cur_extent2D, ws.cur_conic_opacity, ws.cur_rgb,
            ws.cur_n_contrib, ws.cur_tile_final,
            dL_dpix, dL_dmean2D_xy, dL_dconic, dL_dmean2D_abs, dL_dopacity, dL_dcolor);
    }

    int num_vis_warps = ws.cur_num_visible;
    int vis_threads = num_vis_warps * 32;
    backwardPreprocessAccumCUDA<<<(vis_threads + 255) / 256, 256, 0, stream>>>(
        num_vis_warps,
        P,
        ws.visible_ids_buf,
        active_sh_deg, max_sh_rest_coeffs,
        reinterpret_cast<const float3*>(raw_xyz),
        ws.radii_buf,
        ws.cur_cov3D,
        ws.cur_conic_opacity,
        raw_dc, raw_sh,
        ws.cur_clamped,
        reinterpret_cast<const glm::vec3*>(raw_scaling),
        reinterpret_cast<const glm::vec4*>(raw_rotation),
        scale_modifier,
        focal_x, focal_y,
        tan_fovx, tan_fovy,
        viewmatrix,
        projmatrix,
        reinterpret_cast<const glm::vec3*>(cam_pos),
        dL_dmean2D_xy,
        dL_dconic,
        dL_dmean2D_abs,
        dL_dopacity,
        dL_dcolor,
        reinterpret_cast<float3*>(grad_xyz),
        reinterpret_cast<glm::vec3*>(grad_dc),
        reinterpret_cast<glm::vec3*>(grad_sh),
        grad_opacity,
        reinterpret_cast<glm::vec3*>(grad_scaling),
        reinterpret_cast<glm::vec4*>(grad_rotation),
        accum_densify_stats,
        max_radii2D,
        xyz_grad_accum,
        xyz_grad_accum_abs,
        denom);
}

} // namespace fastgs
