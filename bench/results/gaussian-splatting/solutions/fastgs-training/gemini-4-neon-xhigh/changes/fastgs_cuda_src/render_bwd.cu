#include "fastgs_common.cuh"

// 4 warps per block (128 threads) -> high occupancy + zero 24-blocks/SM cap on RTX 4090!
#define BWD_WARPS_PER_BLOCK 4
#define BWD_THREADS (BWD_WARPS_PER_BLOCK * 32)

template <bool BG_NONZERO>
struct BgSmem {
    float v[BWD_WARPS_PER_BLOCK][64];
};
template <>
struct BgSmem<false> {};

template <bool NEED_ABS_GRAD, bool BG_NONZERO>
__global__ void __launch_bounds__(BWD_THREADS)
renderBackwardCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int W_full, int H_full, int B,
    const uint32_t* __restrict__ per_tile_bucket_offset,
    const uint32_t* __restrict__ bucket_to_tile,
    const float4* __restrict__ sampled_tar,
    const float* __restrict__ bg_color,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ colors,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    const uint32_t* __restrict__ max_contrib,
    const float* __restrict__ pixel_colors,
    const float* __restrict__ dL_dpixels,
    float4* __restrict__ dL_dmean2D,
    float4* __restrict__ dL_dconic2D,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_dcolors)
{
    const uint32_t warp_in_block = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t global_bucket_idx = blockIdx.x * BWD_WARPS_PER_BLOCK + warp_in_block;
    if (global_bucket_idx >= (uint32_t)B) return;

    const uint32_t tile_id = bucket_to_tile[global_bucket_idx];
    const uint32_t bbm = (tile_id == 0) ? 0u : per_tile_bucket_offset[tile_id - 1];
    const uint32_t bucket_idx_in_tile = global_bucket_idx - bbm;
    const uint32_t bucket_start = bucket_idx_in_tile << 5;

    if (bucket_start >= max_contrib[tile_id]) return;

    const uint2 range = ranges[tile_id];
    const int num_splats_in_tile = (int)(range.y - range.x);
    const int splat_idx_in_tile = (int)bucket_start + (int)lane;
    const bool valid_splat = (splat_idx_in_tile < num_splats_in_tile);

    int gaussian_idx = 0;
    float2 xy = {0.0f, 0.0f};
    float4 con_o = {0.0f, 0.0f, 0.0f, 0.0f};
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    if (valid_splat) {
        gaussian_idx = (int)point_list[range.x + splat_idx_in_tile];
        xy = points_xy_image[gaussian_idx];
        con_o = conic_opacity[gaussian_idx];
        const float* cp = colors + gaussian_idx * 3;
        c0 = cp[0]; c1 = cp[1]; c2 = cp[2];
    }

    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint32_t tile_x = tile_id % horizontal_blocks;
    const uint32_t tile_y = tile_id / horizontal_blocks;
    const uint32_t pix_min_x = tile_x * BLOCK_X;
    const uint32_t pix_min_y = tile_y * BLOCK_Y;

    const float xy_rel_x = xy.x - (float)pix_min_x;
    const float xy_rel_y = xy.y - (float)pix_min_y;

    float bg0 = 0.0f, bg1 = 0.0f, bg2 = 0.0f;
    if constexpr (BG_NONZERO) {
        bg0 = bg_color[0];
        bg1 = bg_color[1];
        bg2 = bg_color[2];
    }

    const size_t plane = (size_t)H * W;
    const float4* sTAR_bucket = sampled_tar + (size_t)global_bucket_idx * BLOCK_SIZE;

    // Ring-buffer shared staging: eliminates 4 of 8 __shfl_up_sync per step and frees 4+ registers!
    __shared__ float4 s_tar[BWD_WARPS_PER_BLOCK][32];    // {T, ar0, ar1, ar2}
    __shared__ float4 s_dl_lc[BWD_WARPS_PER_BLOCK][64];  // ring buffer of {dL0, dL1, dL2, __uint_as_float(lc)}
    __shared__ BgSmem<BG_NONZERO> s_negTfBg;

    // Accumulators in registers
    float g_mx = 0.0f, g_my = 0.0f;
    float g_mz = 0.0f, g_mw = 0.0f;
    float g_cx = 0.0f, g_cy = 0.0f, g_cw = 0.0f;
    float g_op = 0.0f;
    float g_c0 = 0.0f, g_c1 = 0.0f, g_c2 = 0.0f;
    bool touched = false;

    const float hcx = -0.5f * con_o.x;
    const float hcz = -0.5f * con_o.z;
    const float ncy = -con_o.y;

    // Only 4 mutable systolic state registers shifted per step!
    float T = 0.0f;
    float ar0 = 0.0f, ar1 = 0.0f, ar2 = 0.0f;
    int tail_live = 0;

    for (int chunk = 0; chunk < 9; ++chunk) {
        const int base = chunk << 5;
        int steps = (chunk < 8) ? 32 : 31;
        unsigned live_mask = 0u;

        if (chunk < 8) {
            const int pidx = base + (int)lane;
            const int ring_slot = pidx & 63;
            const uint32_t px = pix_min_x + (pidx & 15);
            const uint32_t py = pix_min_y + (pidx >> 4);
            bool is_live = false;
            float4 tar_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 dl_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float nbg = 0.0f;

            if (px < (uint32_t)W && py < (uint32_t)H) {
                const uint32_t pix_id = py * (uint32_t)W + px;
                const uint32_t lc = n_contrib[pix_id];
                if (bucket_start < lc) {
                    is_live = true;
                    float4 tar = sTAR_bucket[pidx];
                    const float l0 = dL_dpixels[pix_id];
                    const float l1 = dL_dpixels[plane + pix_id];
                    const float l2 = dL_dpixels[2 * plane + pix_id];
                    tar_val = make_float4(
                        tar.x,
                        tar.y - pixel_colors[pix_id],
                        tar.z - pixel_colors[plane + pix_id],
                        tar.w - pixel_colors[2 * plane + pix_id]
                    );
                    dl_val = make_float4(l0, l1, l2, __uint_as_float(lc));
                    if constexpr (BG_NONZERO) {
                        nbg = -final_Ts[pix_id] * (bg0 * l0 + bg1 * l1 + bg2 * l2);
                    }
                }
            }
            s_tar[warp_in_block][lane] = tar_val;
            s_dl_lc[warp_in_block][ring_slot] = dl_val;
            if constexpr (BG_NONZERO) {
                s_negTfBg.v[warp_in_block][ring_slot] = nbg;
            }
            live_mask = __ballot_sync(0xffffffff, is_live);
            __syncwarp();

            if (live_mask == 0u && tail_live == 0) {
                continue;
            }
            if (live_mask == 0u) {
                steps = tail_live;
                tail_live = 0;
            } else {
                tail_live = 31 - __clz(live_mask);
            }
        } else {
            if (tail_live == 0) break;
            steps = tail_live;
        }

        for (int s = 0; s < steps; ++s) {
            const int i = base + s;

            // Only 4 shuffles per step (50% less MIO shuffle traffic!)
            T   = __shfl_up_sync(0xffffffff, T, 1);
            ar0 = __shfl_up_sync(0xffffffff, ar0, 1);
            ar1 = __shfl_up_sync(0xffffffff, ar1, 1);
            ar2 = __shfl_up_sync(0xffffffff, ar2, 1);

            if (lane == 0 && chunk < 8) {
                float4 tar = s_tar[warp_in_block][s];
                T = tar.x;
                ar0 = tar.y;
                ar1 = tar.z;
                ar2 = tar.w;
            }

            const int idx = i - (int)lane;
            if (valid_splat && idx >= 0 && idx < BLOCK_SIZE) {
                const float dx = xy_rel_x - (float)(idx & 15);
                const float dy = xy_rel_y - (float)(idx >> 4);
                const float power = hcx * dx * dx + hcz * dy * dy + ncy * dx * dy;
                if (power <= 0.0f) {
                    const int rslot = idx & 63;
                    const float4 dl = s_dl_lc[warp_in_block][rslot];
                    if ((uint32_t)splat_idx_in_tile < __float_as_uint(dl.w)) {
                        const float G = __expf(power);
                        const float alpha = fminf(0.99f, con_o.w * G);
                        if (alpha >= (1.0f / 255.0f)) {
                            const float dch_dc = alpha * T;
                            const float inv_1ma = 1.0f / (1.0f - alpha);

                            ar0 += dch_dc * c0;
                            ar1 += dch_dc * c1;
                            ar2 += dch_dc * c2;

                            g_c0 += dch_dc * dl.x;
                            g_c1 += dch_dc * dl.y;
                            g_c2 += dch_dc * dl.z;

                            float dL_dalpha = (c0 * T + inv_1ma * ar0) * dl.x
                                            + (c1 * T + inv_1ma * ar1) * dl.y
                                            + (c2 * T + inv_1ma * ar2) * dl.z;
                            if constexpr (BG_NONZERO) {
                                dL_dalpha += s_negTfBg.v[warp_in_block][rslot] * inv_1ma;
                            }
                            T *= (1.0f - alpha);

                            const float g_dL = G * dL_dalpha;
                            g_op += g_dL;
                            const float gdx = g_dL * dx;
                            const float gdy = g_dL * dy;
                            const float tmp_x = -(gdx * con_o.x + gdy * con_o.y);
                            const float tmp_y = -(gdy * con_o.z + gdx * con_o.y);
                            g_mx += tmp_x;
                            g_my += tmp_y;
                            if constexpr (NEED_ABS_GRAD) {
                                g_mz += fabsf(tmp_x);
                                g_mw += fabsf(tmp_y);
                            }
                            g_cx += gdx * dx;
                            g_cy += gdx * dy;
                            g_cw += gdy * dy;
                            touched = true;
                        }
                    }
                }
            }
        }
    }

    if (valid_splat && touched) {
        const float sw_x = con_o.w * (0.5f * (float)W_full);
        const float sw_y = con_o.w * (0.5f * (float)H_full);
        const float sw_c = -0.5f * con_o.w;
        atomicAdd(&dL_dmean2D[gaussian_idx].x, g_mx * sw_x);
        atomicAdd(&dL_dmean2D[gaussian_idx].y, g_my * sw_y);
        if constexpr (NEED_ABS_GRAD) {
            atomicAdd(&dL_dmean2D[gaussian_idx].z, g_mz * sw_x);
            atomicAdd(&dL_dmean2D[gaussian_idx].w, g_mw * sw_y);
        }
        atomicAdd(&dL_dconic2D[gaussian_idx].x, g_cx * sw_c);
        atomicAdd(&dL_dconic2D[gaussian_idx].y, g_cy * sw_c);
        atomicAdd(&dL_dconic2D[gaussian_idx].w, g_cw * sw_c);
        atomicAdd(&dL_dopacity[gaussian_idx], g_op);
        atomicAdd(&dL_dcolors[gaussian_idx * 3 + 0], g_c0);
        atomicAdd(&dL_dcolors[gaussian_idx * 3 + 1], g_c1);
        atomicAdd(&dL_dcolors[gaussian_idx * 3 + 2], g_c2);
    }
}

namespace fastgs {

static bool s_carveout_init = false;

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
    cudaStream_t stream)
{
    if (B <= 0) return;
    if (!s_carveout_init) {
        s_carveout_init = true;
        cudaFuncSetAttribute(renderBackwardCUDA<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(renderBackwardCUDA<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(renderBackwardCUDA<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(renderBackwardCUDA<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    int blocks = (B + BWD_WARPS_PER_BLOCK - 1) / BWD_WARPS_PER_BLOCK;
    if (need_abs_grad) {
        if (!bg_nonzero) {
            renderBackwardCUDA<true, false><<<blocks, BWD_THREADS, 0, stream>>>(
                ranges, point_list, W, H, W_full, H_full, B, bucket_offsets, bucket_to_tile,
                sampled_tar, bg_color, means2D, conic_opacity, rgb,
                final_T, n_contrib, max_contrib, pixel_colors, dL_dpix,
                dL_dmean2D, dL_dconic, dL_dopacity, dL_dcolor);
        } else {
            renderBackwardCUDA<true, true><<<blocks, BWD_THREADS, 0, stream>>>(
                ranges, point_list, W, H, W_full, H_full, B, bucket_offsets, bucket_to_tile,
                sampled_tar, bg_color, means2D, conic_opacity, rgb,
                final_T, n_contrib, max_contrib, pixel_colors, dL_dpix,
                dL_dmean2D, dL_dconic, dL_dopacity, dL_dcolor);
        }
    } else {
        if (!bg_nonzero) {
            renderBackwardCUDA<false, false><<<blocks, BWD_THREADS, 0, stream>>>(
                ranges, point_list, W, H, W_full, H_full, B, bucket_offsets, bucket_to_tile,
                sampled_tar, bg_color, means2D, conic_opacity, rgb,
                final_T, n_contrib, max_contrib, pixel_colors, dL_dpix,
                dL_dmean2D, dL_dconic, dL_dopacity, dL_dcolor);
        } else {
            renderBackwardCUDA<false, true><<<blocks, BWD_THREADS, 0, stream>>>(
                ranges, point_list, W, H, W_full, H_full, B, bucket_offsets, bucket_to_tile,
                sampled_tar, bg_color, means2D, conic_opacity, rgb,
                final_T, n_contrib, max_contrib, pixel_colors, dL_dpix,
                dL_dmean2D, dL_dconic, dL_dopacity, dL_dcolor);
        }
    }
}

} // namespace fastgs
