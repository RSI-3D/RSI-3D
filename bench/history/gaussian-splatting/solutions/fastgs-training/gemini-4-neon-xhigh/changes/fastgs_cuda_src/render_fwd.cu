#include "fastgs_common.cuh"

template <bool SAVE_FOR_BWD, bool BG_NONZERO>
__global__ void __launch_bounds__(BLOCK_SIZE)
renderForwardCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    const uint32_t* __restrict__ per_tile_bucket_offset,
    uint32_t* __restrict__ bucket_to_tile,
    float4* __restrict__ sampled_tar,
    int W, int H,
    const float2* __restrict__ points_xy_image,
    const float* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    float* __restrict__ final_T,
    uint32_t* __restrict__ n_contrib,
    uint32_t* __restrict__ max_contrib,
    float* __restrict__ pixel_colors,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color)
{
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint32_t tile_id = blockIdx.y * horizontal_blocks + blockIdx.x;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tr = ty * BLOCK_X + tx;

    const uint32_t px = blockIdx.x * BLOCK_X + tx;
    const uint32_t py = blockIdx.y * BLOCK_Y + ty;
    const uint32_t pix_id = py * W + px;
    const float2 pixf = { (float)px, (float)py };

    const bool inside = (px < (uint32_t)W) && (py < (uint32_t)H);
    bool done = !inside;

    const uint2 range = ranges[tile_id];
    int toDo = (int)(range.y - range.x);
    const int rounds = (toDo + BLOCK_SIZE - 1) / BLOCK_SIZE;

    uint32_t bbm = 0;
    if constexpr (SAVE_FOR_BWD) {
        bbm = (tile_id == 0) ? 0 : per_tile_bucket_offset[tile_id - 1];
        int num_buckets = (toDo + 31) >> 5;
        for (int b = tr; b < num_buckets; b += BLOCK_SIZE) {
            bucket_to_tile[bbm + b] = tile_id;
        }
    }

    __shared__ float2 s_xy[BLOCK_SIZE];
    __shared__ float4 s_con_o[BLOCK_SIZE]; // pre-scaled: (-0.5*cx, -cy, -0.5*cz, op)
    __shared__ float3 s_rgb[BLOCK_SIZE];

    float T = 1.0f;
    uint32_t contributor = 0;
    uint32_t last_contributor = 0;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;

    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE) {
        if (__syncthreads_count(done) == BLOCK_SIZE)
            break;

        int progress = i * BLOCK_SIZE + tr;
        if (range.x + progress < range.y) {
            int coll_id = (int)point_list[range.x + progress];
            s_xy[tr] = points_xy_image[coll_id];
            float4 co = conic_opacity[coll_id];
            s_con_o[tr] = make_float4(-0.5f * co.x, -co.y, -0.5f * co.z, co.w);
            const float* f = features + coll_id * 3;
            s_rgb[tr] = make_float3(f[0], f[1], f[2]);
        }
        __syncthreads();

        const int batch_n = min(BLOCK_SIZE, toDo);
        if (!done) {
            for (int j = 0; j < batch_n; j++) {
                if constexpr (SAVE_FOR_BWD) {
                    if ((j & 31) == 0) {
                        sampled_tar[(size_t)bbm * BLOCK_SIZE + tr] = make_float4(T, C0, C1, C2);
                        ++bbm;
                    }
                }
                contributor++;

                const float2 xy = s_xy[j];
                const float dx = xy.x - pixf.x;
                const float dy = xy.y - pixf.y;
                const float4 con_o = s_con_o[j];
                const float power = con_o.x * dx * dx + con_o.z * dy * dy + con_o.y * dx * dy;
                if (power > 0.0f)
                    continue;

                const float alpha = fminf(0.99f, con_o.w * __expf(power));
                if (alpha < (1.0f / 255.0f))
                    continue;

                const float test_T = T * (1.0f - alpha);
                if (test_T < 0.0001f) {
                    done = true;
                    break;
                }

                const float w = alpha * T;
                const float3 col = s_rgb[j];
                C0 += col.x * w;
                C1 += col.y * w;
                C2 += col.z * w;
                T = test_T;
                last_contributor = contributor;
            }
        }
    }

    if (inside) {
        const size_t plane = (size_t)H * W;
        if constexpr (BG_NONZERO) {
            out_color[pix_id] = C0 + T * bg_color[0];
            out_color[plane + pix_id] = C1 + T * bg_color[1];
            out_color[2 * plane + pix_id] = C2 + T * bg_color[2];
            if constexpr (SAVE_FOR_BWD) {
                final_T[pix_id] = T;
                n_contrib[pix_id] = last_contributor;
                pixel_colors[pix_id] = C0;
                pixel_colors[plane + pix_id] = C1;
                pixel_colors[2 * plane + pix_id] = C2;
            }
        } else {
            out_color[pix_id] = C0;
            out_color[plane + pix_id] = C1;
            out_color[2 * plane + pix_id] = C2;
            if constexpr (SAVE_FOR_BWD) {
                n_contrib[pix_id] = last_contributor;
            }
        }
    }

    // Fast warp+shared max reduction for max_contrib
    uint32_t v = last_contributor;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = max(v, __shfl_down_sync(0xffffffff, v, off));
    __shared__ uint32_t warp_max[8];
    if ((tr & 31) == 0) warp_max[tr >> 5] = v;
    __syncthreads();
    if (tr < 8) {
        uint32_t wv = warp_max[tr];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            wv = max(wv, __shfl_down_sync(0xff, wv, off));
        if (tr == 0) max_contrib[tile_id] = wv;
    }
}

__global__ void __launch_bounds__(BLOCK_SIZE)
countMetricCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ conic_opacity,
    const uint32_t* __restrict__ max_contrib,
    const uint8_t* __restrict__ metric_map,
    int* __restrict__ metric_count)
{
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint32_t tile_id = blockIdx.y * horizontal_blocks + blockIdx.x;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tr = ty * BLOCK_X + tx;

    const uint32_t px = blockIdx.x * BLOCK_X + tx;
    const uint32_t py = blockIdx.y * BLOCK_Y + ty;
    const bool inside = (px < (uint32_t)W) && (py < (uint32_t)H);
    const bool flagged = inside ? (metric_map[py * W + px] != 0) : false;

    if (!__syncthreads_or(flagged))
        return;

    const uint2 range = ranges[tile_id];
    const uint32_t total_len = min(range.y - range.x, max_contrib[tile_id]);
    int toDo = (int)total_len;
    if (toDo <= 0)
        return;
    const int rounds = (toDo + BLOCK_SIZE - 1) / BLOCK_SIZE;

    __shared__ int s_id[BLOCK_SIZE];
    __shared__ float2 s_xy[BLOCK_SIZE];
    __shared__ float4 s_con_o[BLOCK_SIZE];

    const float2 pixf = { (float)px, (float)py };
    const uint32_t lane = tr & 31;
    bool done = !flagged;
    float T = 1.0f;

    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE) {
        if (__syncthreads_count(done) == BLOCK_SIZE)
            break;

        int progress = i * BLOCK_SIZE + tr;
        if (progress < (int)total_len) {
            int coll_id = (int)point_list[range.x + progress];
            s_id[tr] = coll_id;
            s_xy[tr] = points_xy_image[coll_id];
            float4 co = conic_opacity[coll_id];
            s_con_o[tr] = make_float4(-0.5f * co.x, -co.y, -0.5f * co.z, co.w);
        }
        __syncthreads();

        const int batch_n = min(BLOCK_SIZE, toDo);
        if (!__any_sync(0xffffffff, !done))
            continue;

        for (int j = 0; j < batch_n; j++) {
            bool hit = false;
            if (!done) {
                const float2 xy = s_xy[j];
                const float dx = xy.x - pixf.x;
                const float dy = xy.y - pixf.y;
                const float4 con_o = s_con_o[j];
                const float power = con_o.x * dx * dx + con_o.z * dy * dy + con_o.y * dx * dy;
                if (power <= 0.0f) {
                    const float alpha = fminf(0.99f, con_o.w * __expf(power));
                    if (alpha >= (1.0f / 255.0f)) {
                        const float test_T = T * (1.0f - alpha);
                        if (test_T < 0.0001f) {
                            done = true;
                        } else {
                            T = test_T;
                            hit = true;
                        }
                    }
                }
            }
            unsigned mask = __ballot_sync(0xffffffff, hit);
            if (mask) {
                if (lane == (__ffs(mask) - 1)) {
                    atomicAdd(&metric_count[s_id[j]], __popc(mask));
                }
            }
        }
    }
}

namespace fastgs {

static bool s_fwd_carveout_init = false;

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
    cudaStream_t stream)
{
    if (!s_fwd_carveout_init) {
        s_fwd_carveout_init = true;
        cudaFuncSetAttribute(renderForwardCUDA<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(renderForwardCUDA<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(renderForwardCUDA<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(renderForwardCUDA<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    if (save_for_backward) {
        if (!bg_nonzero) {
            renderForwardCUDA<true, false><<<tile_grid, block, 0, stream>>>(
                ranges, point_list, bucket_offsets, bucket_to_tile,
                sampled_tar, W, H, means2D, rgb, conic_opacity,
                final_T, n_contrib, max_contrib, pixel_colors, bg_color, out_color);
        } else {
            renderForwardCUDA<true, true><<<tile_grid, block, 0, stream>>>(
                ranges, point_list, bucket_offsets, bucket_to_tile,
                sampled_tar, W, H, means2D, rgb, conic_opacity,
                final_T, n_contrib, max_contrib, pixel_colors, bg_color, out_color);
        }
    } else {
        if (!bg_nonzero) {
            renderForwardCUDA<false, false><<<tile_grid, block, 0, stream>>>(
                ranges, point_list, bucket_offsets, bucket_to_tile,
                sampled_tar, W, H, means2D, rgb, conic_opacity,
                final_T, n_contrib, max_contrib, pixel_colors, bg_color, out_color);
        } else {
            renderForwardCUDA<false, true><<<tile_grid, block, 0, stream>>>(
                ranges, point_list, bucket_offsets, bucket_to_tile,
                sampled_tar, W, H, means2D, rgb, conic_opacity,
                final_T, n_contrib, max_contrib, pixel_colors, bg_color, out_color);
        }
    }
}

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
    cudaStream_t stream)
{
    countMetricCUDA<<<tile_grid, block, 0, stream>>>(
        ranges, point_list, W, H, means2D, conic_opacity, max_contrib, metric_map, metric_count);
}

} // namespace fastgs
