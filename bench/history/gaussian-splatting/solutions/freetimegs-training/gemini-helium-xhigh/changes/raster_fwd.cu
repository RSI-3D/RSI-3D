// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include "raster_common.cuh"
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

static uint32_t getHigherMsb(uint32_t n) {
    uint32_t msb = 16, step = 16;
    while (step > 1) {
        step /= 2;
        msb = (n >> msb) ? (msb + step) : (msb - step);
    }
    if (n >> msb) msb++;
    return msb;
}

// Fused temporal prep + reg sum + early temporal opacity culling + EWA preprocess + SH!
// Also zeroes per-visible gradient accumulators (dL_dmean2D/dconic/dopacity/dcolor)
// so backward needs ZERO cudaMemsets!
__global__ void ftgs_preprocess_fwd_kernel(
    int P, int D, int M,
    float t_val, float max_dur_div6, bool inf_dur, bool compute_reg,
    const float* __restrict__ means,
    const float* __restrict__ vel,
    const float* __restrict__ times,
    const float* __restrict__ durations,
    const float* __restrict__ gates_raw,
    const float* __restrict__ opac_raw,
    const float* __restrict__ scales_raw,
    const float* __restrict__ quats_raw,
    const float* __restrict__ dc,
    const float* __restrict__ shs,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float3 campos,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    dim3 grid,
    // outputs
    int* __restrict__ radii,
    uint32_t* __restrict__ tiles_touched,
    float2* __restrict__ points_xy,
    float* __restrict__ depths,
    float* __restrict__ cov3Ds,
    float* __restrict__ rgb,
    float4* __restrict__ conic_opacity,
    uint8_t* __restrict__ clamped_rgb,
    // zeroed-on-visible packed grad buffer: 9 floats/Gaussian (mx,my,cx,cy,cw,op,cr,cg,cb)
    float* __restrict__ dL_dgrad,
    // optional reg sums (3 floats: op, scale, 1-gate)
    float* __restrict__ reg_sums
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float l_op = 0.f, l_sc = 0.f, l_gt = 0.f;

    if (idx < P) {
        radii[idx] = 0;
        tiles_touched[idx] = 0;

        float ti = times[idx];
        float dt = t_val - ti;
        float gr = gates_raw[idx];
        float gate = 1.0f / (1.0f + expf(-20.0f * gr));
        float dr = durations[idx];
        float tscale = inf_dur ? expf(dr) : (max_dur_div6 / (1.0f + expf(-dr)));
        float u = dt / tscale;
        float e = expf(-0.5f * u * u);
        float top = gate + (1.0f - gate) * e;
        float op = 1.0f / (1.0f + expf(-opac_raw[idx]));
        float opt = op * top;

        if (compute_reg) {
            int i3 = idx * 3;
            l_op = opt;
            l_sc = expf(scales_raw[i3 + 0]) + expf(scales_raw[i3 + 1]) + expf(scales_raw[i3 + 2]);
            l_gt = 1.0f - gate;
        }

        // Massive FreeTimeGS early exit: skip ~60-94% temporally inactive Gaussians!
        if (opt >= (1.0f / 255.0f)) {
            int i3 = idx * 3;
            float3 p_orig = make_float3(
                means[i3 + 0] + dt * vel[i3 + 0],
                means[i3 + 1] + dt * vel[i3 + 1],
                means[i3 + 2] + dt * vel[i3 + 2]
            );
            float3 p_view = transformPoint4x3(p_orig, viewmatrix);
            if (p_view.z > 0.2f) {
                float4 p_hom = transformPoint4x4(p_orig, projmatrix);
                float p_w = 1.0f / (p_hom.w + 1e-7f);
                float2 point_image = make_float2(ndc2Pix(p_hom.x * p_w, W), ndc2Pix(p_hom.y * p_w, H));

                int i4 = idx * 4;
                float q0 = quats_raw[i4 + 0], q1 = quats_raw[i4 + 1], q2 = quats_raw[i4 + 2], q3 = quats_raw[i4 + 3];
                float iq = 1.0f / fmaxf(sqrtf(q0*q0 + q1*q1 + q2*q2 + q3*q3), 1e-12f);
                float4 q = make_float4(q0 * iq, q1 * iq, q2 * iq, q3 * iq);
                float3 sc = make_float3(expf(scales_raw[i3 + 0]), expf(scales_raw[i3 + 1]), expf(scales_raw[i3 + 2]));

                float c3d[6];
                computeCov3D_f(sc, q, c3d);
                float3 cov = computeCov2D_f(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, c3d, viewmatrix);
                float det = cov.x * cov.z - cov.y * cov.y;
                if (det != 0.0f) {
                    float det_inv = 1.0f / det;
                    float4 con_o = make_float4(cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv, opt);
                    uint32_t tcount = duplicateToTilesTouched(point_image, con_o, grid, 1.0f, 0, 0, 0.f, nullptr, nullptr);
                    if (tcount > 0) {
                        float mid = 0.5f * (cov.x + cov.z);
                        float disc_e = sqrtf(fmaxf(0.1f, mid * mid - det));
                        int my_rad = (int)ceilf(3.0f * sqrtf(fmaxf(mid + disc_e, mid - disc_e)));

                        // Compute SH -> RGB
                        float dx = p_orig.x - campos.x;
                        float dy = p_orig.y - campos.y;
                        float dz = p_orig.z - campos.z;
                        float inv_len = rsqrtf(dx * dx + dy * dy + dz * dz);
                        float x = dx * inv_len, y = dy * inv_len, z = dz * inv_len;

                        float rr = SH_C0 * dc[i3 + 0];
                        float rg = SH_C0 * dc[i3 + 1];
                        float rb = SH_C0 * dc[i3 + 2];

                        if (D > 0) {
                            const float* sh = shs + size_t(idx) * M * 3;
                            float c1 = -SH_C1 * y, c2 = SH_C1 * z, c3 = -SH_C1 * x;
                            rr += c1 * sh[0] + c2 * sh[3] + c3 * sh[6];
                            rg += c1 * sh[1] + c2 * sh[4] + c3 * sh[7];
                            rb += c1 * sh[2] + c2 * sh[5] + c3 * sh[8];
                            if (D > 1) {
                                float xx = x*x, yy = y*y, zz = z*z;
                                float xy = x*y, yz = y*z, xz = x*z;
                                float d0 = SH_C2[0]*xy, d1 = SH_C2[1]*yz, d2 = SH_C2[2]*(2.f*zz-xx-yy), d3 = SH_C2[3]*xz, d4 = SH_C2[4]*(xx-yy);
                                rr += d0*sh[9]  + d1*sh[12] + d2*sh[15] + d3*sh[18] + d4*sh[21];
                                rg += d0*sh[10] + d1*sh[13] + d2*sh[16] + d3*sh[19] + d4*sh[22];
                                rb += d0*sh[11] + d1*sh[14] + d2*sh[17] + d3*sh[20] + d4*sh[23];
                                if (D > 2) {
                                    float e0 = SH_C3[0]*y*(3.f*xx-yy), e1 = SH_C3[1]*xy*z, e2 = SH_C3[2]*y*(4.f*zz-xx-yy);
                                    float e3 = SH_C3[3]*z*(2.f*zz-3.f*xx-3.f*yy), e4 = SH_C3[4]*x*(4.f*zz-xx-yy);
                                    float e5 = SH_C3[5]*z*(xx-yy), e6 = SH_C3[6]*x*(xx-3.f*yy);
                                    rr += e0*sh[24] + e1*sh[27] + e2*sh[30] + e3*sh[33] + e4*sh[36] + e5*sh[39] + e6*sh[42];
                                    rg += e0*sh[25] + e1*sh[28] + e2*sh[31] + e3*sh[34] + e4*sh[37] + e5*sh[40] + e6*sh[43];
                                    rb += e0*sh[26] + e1*sh[29] + e2*sh[32] + e3*sh[35] + e4*sh[38] + e5*sh[41] + e6*sh[44];
                                }
                            }
                        }
                        rr += 0.5f; rg += 0.5f; rb += 0.5f;
                        uint8_t cm = (rr < 0.f ? 1 : 0) | (rg < 0.f ? 2 : 0) | (rb < 0.f ? 4 : 0);
                        clamped_rgb[idx] = cm;
                        rgb[i3 + 0] = fmaxf(rr, 0.f);
                        rgb[i3 + 1] = fmaxf(rg, 0.f);
                        rgb[i3 + 2] = fmaxf(rb, 0.f);

                        #pragma unroll
                        for (int k = 0; k < 6; ++k) cov3Ds[idx * 6 + k] = c3d[k];
                        depths[idx] = p_view.z;
                        radii[idx] = my_rad;
                        points_xy[idx] = point_image;
                        conic_opacity[idx] = con_o;
                        tiles_touched[idx] = tcount;

                        // Clear packed backward accumulators (16-float cache-line aligned) ONLY for visible Gaussians!
                        float4* gd4 = reinterpret_cast<float4*>(dL_dgrad + size_t(idx) * 16);
                        gd4[0] = make_float4(0.f, 0.f, 0.f, 0.f);
                        gd4[1] = make_float4(0.f, 0.f, 0.f, 0.f);
                        gd4[2] = make_float4(0.f, 0.f, 0.f, 0.f);
                    }
                }
            }
        }
    }

    if (compute_reg) {
        for (int off = 16; off > 0; off >>= 1) {
            l_op += __shfl_down_sync(0xffffffff, l_op, off);
            l_sc += __shfl_down_sync(0xffffffff, l_sc, off);
            l_gt += __shfl_down_sync(0xffffffff, l_gt, off);
        }
        __shared__ float sop[8], ssc[8], sgt[8];
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        if (lane == 0) { sop[warp] = l_op; ssc[warp] = l_sc; sgt[warp] = l_gt; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float a = 0.f, b = 0.f, c = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { a += sop[w]; b += ssc[w]; c += sgt[w]; }
            atomicAdd(&reg_sums[0], a);
            atomicAdd(&reg_sums[1], b);
            atomicAdd(&reg_sums[2], c);
        }
    }
}

__global__ void ftgs_dup_keys_kernel(
    int P,
    const float* __restrict__ times,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const uint32_t* __restrict__ offsets,
    const float4* __restrict__ con_o,
    const uint32_t* __restrict__ tiles_touched,
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ vals_unsorted,
    dim3 grid
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;
    if (tiles_touched[idx] > 0) {
        uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
        duplicateToTilesTouched(points_xy[idx], con_o[idx], grid, 1.0f, idx, off, depths[idx], keys_unsorted, vals_unsorted);
    }
}

__global__ void ftgs_identify_tile_ranges_kernel(
    int L,
    const uint64_t* __restrict__ keys,
    uint2* __restrict__ ranges
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;
    uint32_t currtile = uint32_t(keys[idx] >> 32);
    if (idx == 0) {
        ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = uint32_t(keys[idx - 1] >> 32);
        if (currtile != prevtile) {
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1) {
        ranges[currtile].y = L;
    }
}

// Forward render directly to clamped HWC FP32 + 3-bit clamp mask!
// Zero SampleState, zero out_depth, zero pixel_colors!
__global__ void __launch_bounds__(FTGS_BLOCK_SIZE)
ftgs_render_fwd_kernel(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float2* __restrict__ points_xy,
    const float* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    float* __restrict__ final_T,
    uint32_t* __restrict__ n_contrib,
    uint32_t* __restrict__ max_contrib,
    float* __restrict__ out_color_hwc,
    uint8_t* __restrict__ out_clamped_mask
) {
    const uint32_t hblocks = (W + FTGS_BX - 1) / FTGS_BX;
    const uint32_t tile_id = blockIdx.y * hblocks + blockIdx.x;
    const uint2 range = ranges[tile_id];
    const int num_splats = int(range.y - range.x);
    const int rounds = (num_splats + FTGS_BLOCK_SIZE - 1) / FTGS_BLOCK_SIZE;
    int toDo = num_splats;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // 8x4 square-ish warp layout inside 16x16 tile for better spatial locality
    const int lx = (warp & 1) * 8 + (lane & 7);
    const int ly = (warp >> 1) * 4 + (lane >> 3);
    const int px = blockIdx.x * FTGS_BX + lx;
    const int py = blockIdx.y * FTGS_BY + ly;
    const bool inside = (px < W && py < H);
    const uint32_t pix_id = py * W + px;
    const float2 pixf = make_float2(float(px), float(py));

    __shared__ float2 collected_xy[FTGS_BLOCK_SIZE];
    __shared__ float4 collected_co[FTGS_BLOCK_SIZE];
    __shared__ float3 collected_rgb[FTGS_BLOCK_SIZE];

    bool done = !inside;
    float T = 1.0f;
    uint32_t contributor = 0;
    uint32_t last_contributor = 0;
    float cr = 0.f, cg = 0.f, cb = 0.f;

    for (int i = 0; i < rounds; ++i, toDo -= FTGS_BLOCK_SIZE) {
        if (__syncthreads_count(done) == FTGS_BLOCK_SIZE) break;
        int progress = i * FTGS_BLOCK_SIZE + tid;
        if (range.x + progress < range.y) {
            int coll_id = point_list[range.x + progress];
            collected_xy[tid] = points_xy[coll_id];
            collected_co[tid] = conic_opacity[coll_id];
            int c3 = coll_id * 3;
            collected_rgb[tid] = make_float3(features[c3 + 0], features[c3 + 1], features[c3 + 2]);
        }
        __syncthreads();

        int lim = min(FTGS_BLOCK_SIZE, toDo);
        for (int j = 0; !done && j < lim; ++j) {
            ++contributor;
            float2 xy = collected_xy[j];
            float dx = xy.x - pixf.x;
            float dy = xy.y - pixf.y;
            float4 co = collected_co[j];
            float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
            if (power > 0.f || power < -5.542f) continue;
            float alpha = fminf(0.99f, co.w * __expf(power));
            if (alpha < (1.0f / 255.0f)) continue;
            float test_T = T * (1.0f - alpha);
            if (test_T < 0.0001f) {
                done = true;
                continue;
            }
            float w = alpha * T;
            float3 col = collected_rgb[j];
            cr += col.x * w;
            cg += col.y * w;
            cb += col.z * w;
            T = test_T;
            last_contributor = contributor;
        }
    }

    if (inside) {
        final_T[pix_id] = T;
        n_contrib[pix_id] = last_contributor;
        // Clamp [0, 1] directly and store 3-bit clamp mask for backward!
        uint8_t cm = (cr < 0.f || cr > 1.f ? 1 : 0)
                   | (cg < 0.f || cg > 1.f ? 2 : 0)
                   | (cb < 0.f || cb > 1.f ? 4 : 0);
        out_clamped_mask[pix_id] = cm;
        int p3 = pix_id * 3;
        out_color_hwc[p3 + 0] = fminf(fmaxf(cr, 0.f), 1.f);
        out_color_hwc[p3 + 1] = fminf(fmaxf(cg, 0.f), 1.f);
        out_color_hwc[p3 + 2] = fminf(fmaxf(cb, 0.f), 1.f);
    }

    // Block max reduction of last_contributor
    uint32_t mc = last_contributor;
    for (int off = 16; off > 0; off >>= 1) {
        mc = max(mc, __shfl_down_sync(0xffffffff, mc, off));
    }
    __shared__ uint32_t smax[8];
    if (lane == 0) smax[warp] = mc;
    __syncthreads();
    if (tid == 0) {
        uint32_t best = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) best = max(best, smax[w]);
        max_contrib[tile_id] = best;
    }
}

// Host launch entrypoints (no PyTorch headers!)
extern "C" {

size_t ftgs_scan_temp_bytes(int P) {
    size_t temp = 0;
    uint32_t* dummy = nullptr;
    cub::DeviceScan::InclusiveSum(nullptr, temp, dummy, dummy, P);
    return temp;
}

size_t ftgs_sort_temp_bytes(int R) {
    size_t temp = 0;
    uint64_t* k = nullptr;
    uint32_t* v = nullptr;
    cub::DeviceRadixSort::SortPairs(nullptr, temp, k, k, v, v, R);
    return temp;
}

void ftgs_launch_preprocess_fwd(
    cudaStream_t stream,
    int P, int D, int M,
    float t_val, float max_duration, bool compute_reg,
    const float* means, const float* vel, const float* times, const float* durations,
    const float* gates_raw, const float* opac_raw, const float* scales_raw, const float* quats_raw,
    const float* dc, const float* shs,
    const float* viewmatrix, const float* projmatrix, float cx, float cy, float cz,
    int W, int H, float tan_fovx, float tan_fovy,
    int* radii, uint32_t* tiles_touched, float2* points_xy, float* depths,
    float* cov3Ds, float* rgb, float4* conic_opacity, uint8_t* clamped_rgb,
    float* dL_dgrad,
    float* reg_sums
) {
    dim3 grid((W + FTGS_BX - 1) / FTGS_BX, (H + FTGS_BY - 1) / FTGS_BY);
    float focal_x = W / (2.0f * tan_fovx);
    float focal_y = H / (2.0f * tan_fovy);
    bool inf_dur = !isfinite(max_duration);
    float md6 = inf_dur ? 0.f : (max_duration / 6.0f);
    if (compute_reg) cudaMemsetAsync(reg_sums, 0, 3 * sizeof(float), stream);
    ftgs_preprocess_fwd_kernel<<<(P + 255) / 256, 256, 0, stream>>>(
        P, D, M, t_val, md6, inf_dur, compute_reg,
        means, vel, times, durations, gates_raw, opac_raw, scales_raw, quats_raw,
        dc, shs, viewmatrix, projmatrix, make_float3(cx, cy, cz),
        W, H, tan_fovx, tan_fovy, focal_x, focal_y, grid,
        radii, tiles_touched, points_xy, depths, cov3Ds, rgb, conic_opacity, clamped_rgb,
        dL_dgrad, reg_sums
    );
}

void ftgs_launch_scan(
    cudaStream_t stream,
    void* temp_buf, size_t temp_bytes,
    const uint32_t* tiles_touched, uint32_t* point_offsets, int P,
    int* pinned_num_rendered
) {
    cub::DeviceScan::InclusiveSum(temp_buf, temp_bytes, tiles_touched, point_offsets, P, stream);
    cudaMemcpyAsync(pinned_num_rendered, point_offsets + P - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
}

void ftgs_launch_bin_and_render(
    cudaStream_t stream,
    int P, int R, int W, int H, int begin_bit,
    const float* times,
    const float2* points_xy, const float* depths, const uint32_t* offsets,
    const float4* con_o, const uint32_t* tiles_touched, const float* rgb,
    uint64_t* keys_unsorted, uint64_t* keys_sorted,
    uint32_t* vals_unsorted, uint32_t* vals_sorted,
    void* sort_temp, size_t sort_temp_bytes,
    uint2* ranges,
    float* final_T, uint32_t* n_contrib, uint32_t* max_contrib,
    float* out_color_hwc, uint8_t* out_clamped_mask
) {
    dim3 grid((W + FTGS_BX - 1) / FTGS_BX, (H + FTGS_BY - 1) / FTGS_BY);
    int num_tiles = grid.x * grid.y;
    cudaMemsetAsync(ranges, 0, size_t(num_tiles) * sizeof(uint2), stream);

    if (R > 0) {
        ftgs_dup_keys_kernel<<<(P + 255) / 256, 256, 0, stream>>>(
            P, times, points_xy, depths, offsets, con_o, tiles_touched,
            keys_unsorted, vals_unsorted, grid
        );
        int bit = getHigherMsb(num_tiles);
        cub::DeviceRadixSort::SortPairs(
            sort_temp, sort_temp_bytes,
            keys_unsorted, keys_sorted,
            vals_unsorted, vals_sorted,
            R, begin_bit, 32 + bit, stream
        );
        ftgs_identify_tile_ranges_kernel<<<(R + 255) / 256, 256, 0, stream>>>(
            R, keys_sorted, ranges
        );
    }

    ftgs_render_fwd_kernel<<<grid, FTGS_BLOCK_SIZE, 0, stream>>>(
        ranges, vals_sorted, W, H,
        points_xy, rgb, con_o,
        final_T, n_contrib, max_contrib,
        out_color_hwc, out_clamped_mask
    );
}

} // extern "C"
