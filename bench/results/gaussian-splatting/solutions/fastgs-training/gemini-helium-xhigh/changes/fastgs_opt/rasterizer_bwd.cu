#include "rasterizer_internal.cuh"
using namespace fgs;
namespace {
// =========================================================================
// Optimized PerGaussianRenderCUDA Backward (B3_S6, zero pack pass!):
//   - Scalar S = dot(accum_rec, dL) [+ T_final * dot(bg, dL)] -> 6 shfl_up!
//   - Reads dL_dpix directly (eliminates 70 us/iter packDLPix4CUDA DRAM thrash!)
//   - ZERO_BG template skips bg reads and dot product when bg == (0,0,0)!
//   - Bit-packed (touched << 31) | gid and ~0u invalid sentinel -> fewer regs!
//   - __launch_bounds__(128, 10) -> 83% SM occupancy on sm_89!
// =========================================================================
#define BWD_WARPS 4
#define BWD_THREADS (BWD_WARPS * 32)
#define Q_CAP 64
#define Q_MASK (Q_CAP - 1)

template<bool ZERO_BG>
__global__ void __launch_bounds__(BWD_THREADS, 10)
perGaussianBackwardCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int W_full, int H_full, int B,
    const uint32_t* __restrict__ per_tile_bucket_offset,
    const uint32_t* __restrict__ bucket_to_tile,
    const uint2* __restrict__ tar_h4,
    const float4* __restrict__ pixel_color_T,
    const float* __restrict__ bg_color,
    const float* __restrict__ dL_dpixels,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ conic_opacity,
    const float4* __restrict__ rgb4,
    const uint32_t* __restrict__ n_contrib,
    const uint32_t* __restrict__ max_contrib,
    float4* __restrict__ dL_dmean2D,
    float* __restrict__ dL_dconic3,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_dcolors,
    uint8_t* __restrict__ touched_flag)
{
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    uint32_t global_bucket_idx = blockIdx.x * BWD_WARPS + warp_in_block;
    if (global_bucket_idx >= (uint32_t)B) return;

    uint32_t tile_id = bucket_to_tile[global_bucket_idx];
    uint2 range = ranges[tile_id];
    uint32_t bbm = (tile_id == 0) ? 0 : per_tile_bucket_offset[tile_id - 1];
    uint32_t bucket_start = (global_bucket_idx - bbm) << 5;
    if (bucket_start >= max_contrib[tile_id]) return;

    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint32_t pix_min_x = (tile_id % horizontal_blocks) * BLOCK_X;
    const uint32_t pix_min_y = (tile_id / horizontal_blocks) * BLOCK_Y;

    uint32_t splat_idx_in_tile = bucket_start + lane;
    uint32_t gid_t = 0x7fffffffu;
    float rel_x = 0.f, rel_y = 0.f;
    float4 con_o = {0.f, 0.f, 0.f, 0.f};
    float pmin = 1.0f;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f;
    if (splat_idx_in_tile < (range.y - range.x)) {
        gid_t = point_list[range.x + splat_idx_in_tile];
        float2 xy = __ldg(&points_xy_image[gid_t]);
        rel_x = xy.x - (float)pix_min_x;
        rel_y = xy.y - (float)pix_min_y;
        con_o = __ldg(&conic_opacity[gid_t]);
        pmin = (con_o.w >= (1.0f / 255.0f)) ? (-__logf(con_o.w * 255.0f) - 1e-3f) : 1.0f;
        float4 col = __ldg(&rgb4[gid_t]);
        c0 = col.x; c1 = col.y; c2 = col.z;
    }

    float g_m0 = 0.f, g_m1 = 0.f, g_m2 = 0.f, g_m3 = 0.f;
    float g_co0 = 0.f, g_co1 = 0.f, g_co2 = 0.f;
    float g_op = 0.f;
    float g_c0 = 0.f, g_c1 = 0.f, g_c2 = 0.f;

    const float ddelx_dx = 0.5f * (float)W_full;
    const float ddely_dy = 0.5f * (float)H_full;
    const size_t hw = size_t(H) * W;
    const float bg0 = ZERO_BG ? 0.f : bg_color[0];
    const float bg1 = ZERO_BG ? 0.f : bg_color[1];
    const float bg2 = ZERO_BG ? 0.f : bg_color[2];
    const uint2* bucket_tar = tar_h4 + size_t(global_bucket_idx) * BLOCK_SIZE;

    __shared__ float4 q_dL_S[BWD_WARPS][Q_CAP];
    __shared__ float q_T[BWD_WARPS][Q_CAP];
    __shared__ uint32_t q_pl[BWD_WARPS][Q_CAP];

    float T = 0.f, S = 0.f;
    float dL0 = 0.f, dL1 = 0.f, dL2 = 0.f;
    uint32_t pl = 0u;
    int head = 0, tail = 0;

    auto body = [&]() __attribute__((always_inline)) {
        int lc_rel = (int)(pl >> 8);
        if ((gid_t & 0x7fffffffu) != 0x7fffffffu && lane < lc_rel) {
            float dx = rel_x - (float)(pl & 15u);
            float dy = rel_y - (float)((pl >> 4) & 15u);
            float power = -0.5f * (con_o.x * dx * dx + con_o.z * dy * dy) - con_o.y * dx * dy;
            if (power <= 0.0f && power >= pmin) {
                float G = __expf(power);
                float alpha = fminf(0.99f, con_o.w * G);
                if (alpha >= (1.0f / 255.0f)) {
                    float w = alpha * T;
                    float oma_inv = 1.0f / (1.0f - alpha);
                    float cd = c0 * dL0 + c1 * dL1 + c2 * dL2;
                    S -= w * cd;
                    g_c0 += w * dL0; g_c1 += w * dL1; g_c2 += w * dL2;
                    float dL_dalpha = T * cd - S * oma_inv;
                    T *= (1.0f - alpha);
                    float dL_dG = con_o.w * dL_dalpha;
                    float gdx = G * dx, gdy = G * dy;
                    float tmp_x = dL_dG * (-gdx * con_o.x - gdy * con_o.y) * ddelx_dx;
                    float tmp_y = dL_dG * (-gdy * con_o.z - gdx * con_o.y) * ddely_dy;
                    g_m0 += tmp_x; g_m1 += tmp_y;
                    g_m2 += fabsf(tmp_x); g_m3 += fabsf(tmp_y);
                    g_co0 += -0.5f * gdx * dx * dL_dG;
                    g_co1 += -0.5f * gdx * dy * dL_dG;
                    g_co2 += -0.5f * gdy * dy * dL_dG;
                    g_op += G * dL_dalpha;
                    gid_t |= 0x80000000u;
                }
            }
        }
    };

    for (int chunk = 0; chunk < 8; ++chunk) {
        int idx = (chunk << 5) + lane;
        uint32_t lx = idx & 15;
        uint32_t ly = idx >> 4;
        uint32_t px = pix_min_x + lx;
        uint32_t py = pix_min_y + ly;
        bool valid_pix = (px < (uint32_t)W) && (py < (uint32_t)H);
        uint32_t pix_id = py * W + px;
        uint32_t lc = valid_pix ? __ldg(&n_contrib[pix_id]) : 0u;
        bool alive = (lc > bucket_start);
        uint32_t mask = __ballot_sync(0xffffffff, alive);
        if (mask == 0u) continue;

        if (alive) {
            int pos = __popc(mask & ((1u << lane) - 1u));
            int slot = (tail + pos) & Q_MASK;
            float4 sT = unpack_h4(__ldg(&bucket_tar[idx]));
            float4 pCT = __ldg(&pixel_color_T[pix_id]);
            float d0 = __ldg(&dL_dpixels[pix_id]);
            float d1 = __ldg(&dL_dpixels[hw + pix_id]);
            float d2 = __ldg(&dL_dpixels[2 * hw + pix_id]);
            float S_init = (pCT.x - sT.x) * d0 + (pCT.y - sT.y) * d1 + (pCT.z - sT.z) * d2;
            if constexpr (!ZERO_BG) {
                S_init += pCT.w * (bg0 * d0 + bg1 * d1 + bg2 * d2);
            }
            uint32_t rel = min(32u, lc - bucket_start);
            q_dL_S[warp_in_block][slot] = make_float4(d0, d1, d2, S_init);
            q_T[warp_in_block][slot] = sT.w;
            q_pl[warp_in_block][slot] = (rel << 8) | (ly << 4) | lx;
        }
        tail += __popc(mask);
        __syncwarp();

        while (tail - head >= 32) {
            for (int s = 0; s < 32; ++s) {
                T = __shfl_up_sync(0xffffffff, T, 1);
                S = __shfl_up_sync(0xffffffff, S, 1);
                dL0 = __shfl_up_sync(0xffffffff, dL0, 1);
                dL1 = __shfl_up_sync(0xffffffff, dL1, 1);
                dL2 = __shfl_up_sync(0xffffffff, dL2, 1);
                pl = __shfl_up_sync(0xffffffff, pl, 1);
                if (lane == 0) {
                    int slot = (head + s) & Q_MASK;
                    float4 d = q_dL_S[warp_in_block][slot];
                    T = q_T[warp_in_block][slot];
                    pl = q_pl[warp_in_block][slot];
                    dL0 = d.x; dL1 = d.y; dL2 = d.z; S = d.w;
                }
                body();
            }
            head += 32;
            __syncwarp();
        }
    }

    if (tail == 0) return;

    int rem = tail - head;
    for (int s = 0; s < rem + 31; ++s) {
        T = __shfl_up_sync(0xffffffff, T, 1);
        S = __shfl_up_sync(0xffffffff, S, 1);
        dL0 = __shfl_up_sync(0xffffffff, dL0, 1);
        dL1 = __shfl_up_sync(0xffffffff, dL1, 1);
        dL2 = __shfl_up_sync(0xffffffff, dL2, 1);
        pl = __shfl_up_sync(0xffffffff, pl, 1);
        if (lane == 0) {
            if (s < rem) {
                int slot = (head + s) & Q_MASK;
                float4 d = q_dL_S[warp_in_block][slot];
                T = q_T[warp_in_block][slot];
                pl = q_pl[warp_in_block][slot];
                dL0 = d.x; dL1 = d.y; dL2 = d.z; S = d.w;
            } else {
                pl = 0u;
            }
        }
        body();
    }

    if (gid_t & 0x80000000u) {
        uint32_t gid = gid_t & 0x7fffffffu;
        touched_flag[gid] = 1;
        float* dm = reinterpret_cast<float*>(dL_dmean2D + gid);
        atomicAdd(dm + 0, g_m0);
        atomicAdd(dm + 1, g_m1);
        atomicAdd(dm + 2, g_m2);
        atomicAdd(dm + 3, g_m3);
        float* dco = dL_dconic3 + size_t(gid) * 3;
        atomicAdd(dco + 0, g_co0);
        atomicAdd(dco + 1, g_co1);
        atomicAdd(dco + 2, g_co2);
        atomicAdd(dL_dopacity + gid, g_op);
        float* dc = dL_dcolors + size_t(gid) * 3;
        atomicAdd(dc + 0, g_c0);
        atomicAdd(dc + 1, g_c1);
        atomicAdd(dc + 2, g_c2);
    }
}

// =========================================================================
// Fused Backward Preprocess:
//   - SoA SH [45, P] (100% coalesced!)
//   - Sparse visible-only exit (ZERO writes for radii <= 0!)
//   - Fused sigmoid/exp/normalize backward directly into param.grad!
//   - Fused update_densify_stats (when UPDATE_STATS=true)!
//   - Direct accumulate (+=) or overwrite (=) into param.grad!

// =========================================================================
// Fast exact IEEE float32 Adam kernel + in-place grad zeroing!
// =========================================================================
__global__ void adamStepZeroGradCUDA(
    size_t N,
    float* __restrict__ param,
    float* __restrict__ grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    float lr_step,   // lr / bc1
    float inv_sbc2,  // 1.0 / sqrt(bc2)
    float eps)
{
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n4 = N >> 2;
    if (idx < n4) {
        float4 p = reinterpret_cast<float4*>(param)[idx];
        float4 g = reinterpret_cast<float4*>(grad)[idx];
        float4 m = reinterpret_cast<float4*>(exp_avg)[idx];
        float4 v = reinterpret_cast<float4*>(exp_avg_sq)[idx];

        constexpr float b1 = 0.9f, omb1 = 0.1f, b2 = 0.999f, omb2 = 0.001f;
        m.x = b1 * m.x + omb1 * g.x; v.x = b2 * v.x + omb2 * (g.x * g.x); p.x -= lr_step * m.x / (sqrtf(v.x) * inv_sbc2 + eps);
        m.y = b1 * m.y + omb1 * g.y; v.y = b2 * v.y + omb2 * (g.y * g.y); p.y -= lr_step * m.y / (sqrtf(v.y) * inv_sbc2 + eps);
        m.z = b1 * m.z + omb1 * g.z; v.z = b2 * v.z + omb2 * (g.z * g.z); p.z -= lr_step * m.z / (sqrtf(v.z) * inv_sbc2 + eps);
        m.w = b1 * m.w + omb1 * g.w; v.w = b2 * v.w + omb2 * (g.w * g.w); p.w -= lr_step * m.w / (sqrtf(v.w) * inv_sbc2 + eps);

        reinterpret_cast<float4*>(param)[idx] = p;
        reinterpret_cast<float4*>(exp_avg)[idx] = m;
        reinterpret_cast<float4*>(exp_avg_sq)[idx] = v;
        reinterpret_cast<float4*>(grad)[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
        size_t s = (n4 << 2) + (idx - n4);
        if (s < N) {
            float g = grad[s];
            float m = 0.9f * exp_avg[s] + 0.1f * g;
            float v = 0.999f * exp_avg_sq[s] + 0.001f * (g * g);
            param[s] -= lr_step * m / (sqrtf(v) * inv_sbc2 + eps);
            exp_avg[s] = m;
            exp_avg_sq[s] = v;
            grad[s] = 0.0f;
        }
    }
}

// Fused single-launch exact IEEE float32 Adam for all 5 main param groups!
__global__ void adamStepMain5CUDA(
    int P,
    float* __restrict__ p_xyz, float* __restrict__ g_xyz, float* __restrict__ m_xyz, float* __restrict__ v_xyz, float ls_xyz,
    float* __restrict__ p_dc,  float* __restrict__ g_dc,  float* __restrict__ m_dc,  float* __restrict__ v_dc,  float ls_dc,
    float* __restrict__ p_op,  float* __restrict__ g_op,  float* __restrict__ m_op,  float* __restrict__ v_op,  float ls_op,
    float* __restrict__ p_sc,  float* __restrict__ g_sc,  float* __restrict__ m_sc,  float* __restrict__ v_sc,  float ls_sc,
    float* __restrict__ p_ro,  float* __restrict__ g_ro,  float* __restrict__ m_ro,  float* __restrict__ v_ro,  float ls_ro,
    float inv_sbc2, float eps,
    int b0, int b1, int b2, int b3)
{
    int bid = blockIdx.x;
    float *p, *g, *m, *v;
    float lr_step;
    size_t N, local_idx;
    if (bid < b0) {
        p = p_xyz; g = g_xyz; m = m_xyz; v = v_xyz; lr_step = ls_xyz; N = size_t(P) * 3;
        local_idx = size_t(bid) * blockDim.x + threadIdx.x;
    } else if (bid < b1) {
        p = p_dc; g = g_dc; m = m_dc; v = v_dc; lr_step = ls_dc; N = size_t(P) * 3;
        local_idx = size_t(bid - b0) * blockDim.x + threadIdx.x;
    } else if (bid < b2) {
        p = p_op; g = g_op; m = m_op; v = v_op; lr_step = ls_op; N = size_t(P);
        local_idx = size_t(bid - b1) * blockDim.x + threadIdx.x;
    } else if (bid < b3) {
        p = p_sc; g = g_sc; m = m_sc; v = v_sc; lr_step = ls_sc; N = size_t(P) * 3;
        local_idx = size_t(bid - b2) * blockDim.x + threadIdx.x;
    } else {
        p = p_ro; g = g_ro; m = m_ro; v = v_ro; lr_step = ls_ro; N = size_t(P) * 4;
        local_idx = size_t(bid - b3) * blockDim.x + threadIdx.x;
    }
    size_t n4 = N >> 2;
    if (local_idx < n4) {
        float4 pv = reinterpret_cast<float4*>(p)[local_idx];
        float4 gv = reinterpret_cast<float4*>(g)[local_idx];
        float4 mv = reinterpret_cast<float4*>(m)[local_idx];
        float4 vv = reinterpret_cast<float4*>(v)[local_idx];
        constexpr float beta1 = 0.9f, omb1 = 0.1f, beta2 = 0.999f, omb2 = 0.001f;
        mv.x = beta1 * mv.x + omb1 * gv.x; vv.x = beta2 * vv.x + omb2 * (gv.x * gv.x); pv.x -= lr_step * mv.x / (sqrtf(vv.x) * inv_sbc2 + eps);
        mv.y = beta1 * mv.y + omb1 * gv.y; vv.y = beta2 * vv.y + omb2 * (gv.y * gv.y); pv.y -= lr_step * mv.y / (sqrtf(vv.y) * inv_sbc2 + eps);
        mv.z = beta1 * mv.z + omb1 * gv.z; vv.z = beta2 * vv.z + omb2 * (gv.z * gv.z); pv.z -= lr_step * mv.z / (sqrtf(vv.z) * inv_sbc2 + eps);
        mv.w = beta1 * mv.w + omb1 * gv.w; vv.w = beta2 * vv.w + omb2 * (gv.w * gv.w); pv.w -= lr_step * mv.w / (sqrtf(vv.w) * inv_sbc2 + eps);
        reinterpret_cast<float4*>(p)[local_idx] = pv;
        reinterpret_cast<float4*>(m)[local_idx] = mv;
        reinterpret_cast<float4*>(v)[local_idx] = vv;
        reinterpret_cast<float4*>(g)[local_idx] = make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
        size_t s = (n4 << 2) + (local_idx - n4);
        if (s < N) {
            float gv = g[s];
            float mv = 0.9f * m[s] + 0.1f * gv;
            float vv = 0.999f * v[s] + 0.001f * (gv * gv);
            p[s] -= lr_step * mv / (sqrtf(vv) * inv_sbc2 + eps);
            m[s] = mv; v[s] = vv; g[s] = 0.0f;
        }
    }
}

__global__ void updateDensifyStatsCUDA(
    int P,
    const int* __restrict__ radii,
    const float4* __restrict__ viewspace_grad,
    float* __restrict__ max_radii2D,
    float* __restrict__ grad_accum,
    float* __restrict__ grad_accum_abs,
    float* __restrict__ denom)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    int r = radii[i];
    if (r <= 0) return;
    float rf = (float)r;
    if (rf > max_radii2D[i]) max_radii2D[i] = rf;
    float4 g = viewspace_grad[i];
    grad_accum[i] += sqrtf(g.x * g.x + g.y * g.y);
    grad_accum_abs[i] += sqrtf(g.z * g.z + g.w * g.w);
    denom[i] += 1.0f;
}


} // anonymous namespace

extern "C" void launch_raster_backward_raw(
    int P, int degree, int W, int H,
    const float* bg, const float* means3D, const int* radii,
    const float* raw_scales, float scale_modifier, const float* raw_rotations, const float* raw_opacity,
    const float* viewmatrix, const float* projmatrix, const float* campos,
    float tan_fovx, float tan_fovy,
    const float* dc, const float* shs_soa, const float* dL_dpix,
    float* g_mean3D, float* g_dc, float* g_sh_soa,
    float* g_raw_opacity, float* g_raw_scale, float* g_raw_rot,
    bool accum, bool update_stats, bool zero_bg,
    float* max_radii2D, float* grad_accum, float* grad_accum_abs, float* denom,
    void* stream_ptr)
{
    if (P == 0) return;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int R = g_cache.last_R, B = g_cache.last_B;
    int W_full = g_cache.last_W_full > 0 ? g_cache.last_W_full : W;
    int H_full = g_cache.last_H_full > 0 ? g_cache.last_H_full : H;
    const float focal_y = H_full / (2.0f * tan_fovy);
    const float focal_x = W_full / (2.0f * tan_fovx);

    size_t floats_bytes = size_t(P) * 11 * sizeof(float);
    size_t bwd_bytes = floats_bytes + ((size_t(P) + 15) & ~size_t(15));
    g_cache.bwd_ws.ensure(bwd_bytes);
    float* bwd_base = (float*)g_cache.bwd_ws.ptr;
    float4* dL_dmean2D = (float4*)bwd_base;
    float* dL_dconic3 = bwd_base + size_t(P) * 4;
    float* dL_dopacity = bwd_base + size_t(P) * 7;
    float* dL_dcolors = bwd_base + size_t(P) * 8;
    uint8_t* touched_flag = reinterpret_cast<uint8_t*>(bwd_base + size_t(P) * 11);
    cudaMemsetAsync(bwd_base, 0, bwd_bytes, stream);

    if (B > 0 && R > 0) {
        int blocks = (B + BWD_WARPS - 1) / BWD_WARPS;
        if (zero_bg) {
            perGaussianBackwardCUDA<true><<<blocks, BWD_THREADS, 0, stream>>>(
                g_cache.ptrs.ranges, g_cache.ptrs.point_list, W, H, W_full, H_full, B,
                g_cache.ptrs.bucket_offsets, g_cache.ptrs.bucket_to_tile, g_cache.ptrs.tar_h4,
                g_cache.ptrs.pixel_color_T, bg, dL_dpix,
                g_cache.ptrs.means2D, g_cache.ptrs.conic_opacity, g_cache.ptrs.rgb4,
                g_cache.ptrs.n_contrib, g_cache.ptrs.max_contrib,
                dL_dmean2D, dL_dconic3, dL_dopacity, dL_dcolors, touched_flag);
        } else {
            perGaussianBackwardCUDA<false><<<blocks, BWD_THREADS, 0, stream>>>(
                g_cache.ptrs.ranges, g_cache.ptrs.point_list, W, H, W_full, H_full, B,
                g_cache.ptrs.bucket_offsets, g_cache.ptrs.bucket_to_tile, g_cache.ptrs.tar_h4,
                g_cache.ptrs.pixel_color_T, bg, dL_dpix,
                g_cache.ptrs.means2D, g_cache.ptrs.conic_opacity, g_cache.ptrs.rgb4,
                g_cache.ptrs.n_contrib, g_cache.ptrs.max_contrib,
                dL_dmean2D, dL_dconic3, dL_dopacity, dL_dcolors, touched_flag);
        }
    }

    launch_bwd_prep(
        degree, P, means3D, radii, g_cache.ptrs.cov3D, dc, shs_soa, g_cache.ptrs.clamped,
        raw_scales, scale_modifier, raw_rotations, raw_opacity, viewmatrix, projmatrix, (const float3*)campos,
        focal_x, focal_y, tan_fovx, tan_fovy,
        dL_dmean2D, dL_dconic3, dL_dopacity, dL_dcolors, touched_flag,
        g_mean3D, g_dc, g_sh_soa, g_raw_opacity, g_raw_scale, g_raw_rot,
        accum, update_stats, max_radii2D, grad_accum, grad_accum_abs, denom, stream);
}
extern "C" void launch_adam_step_zero(
    int numel, float* param, float* grad, float* exp_avg, float* exp_avg_sq,
    float lr, int step, float eps, void* stream_ptr)
{
    if (numel <= 0) return;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    double bc1 = 1.0 - std::pow(0.9, (double)step);
    double bc2 = 1.0 - std::pow(0.999, (double)step);
    float lr_step = (float)((double)lr / bc1);
    float inv_sbc2 = (float)(1.0 / std::sqrt(bc2));
    size_t n = (size_t)numel;
    size_t threads_needed = (n >> 2) + (n & 3);
    int blocks = (int)((threads_needed + 255) / 256);
    adamStepZeroGradCUDA<<<blocks, 256, 0, stream>>>(n, param, grad, exp_avg, exp_avg_sq, lr_step, inv_sbc2, eps);
}

extern "C" void launch_adam_step_main5(
    int P,
    float* p_xyz, float* g_xyz, float* m_xyz, float* v_xyz, float lr_xyz,
    float* p_dc,  float* g_dc,  float* m_dc,  float* v_dc,  float lr_dc,
    float* p_op,  float* g_op,  float* m_op,  float* v_op,  float lr_op,
    float* p_sc,  float* g_sc,  float* m_sc,  float* v_sc,  float lr_sc,
    float* p_ro,  float* g_ro,  float* m_ro,  float* v_ro,  float lr_ro,
    int step, float eps, void* stream_ptr)
{
    if (P <= 0) return;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    double bc1 = 1.0 - std::pow(0.9, (double)step);
    double bc2 = 1.0 - std::pow(0.999, (double)step);
    float inv_bc1 = (float)(1.0 / bc1);
    float inv_sbc2 = (float)(1.0 / std::sqrt(bc2));
    auto nblk = [](size_t n) { return (int)((((n >> 2) + (n & 3)) + 255) / 256); };
    int c0 = nblk(size_t(P) * 3);
    int c1 = c0 + nblk(size_t(P) * 3);
    int c2 = c1 + nblk(size_t(P));
    int c3 = c2 + nblk(size_t(P) * 3);
    int tot = c3 + nblk(size_t(P) * 4);
    adamStepMain5CUDA<<<tot, 256, 0, stream>>>(
        P,
        p_xyz, g_xyz, m_xyz, v_xyz, (float)((double)lr_xyz * (double)inv_bc1),
        p_dc,  g_dc,  m_dc,  v_dc,  (float)((double)lr_dc  * (double)inv_bc1),
        p_op,  g_op,  m_op,  v_op,  (float)((double)lr_op  * (double)inv_bc1),
        p_sc,  g_sc,  m_sc,  v_sc,  (float)((double)lr_sc  * (double)inv_bc1),
        p_ro,  g_ro,  m_ro,  v_ro,  (float)((double)lr_ro  * (double)inv_bc1),
        inv_sbc2, eps, c0, c1, c2, c3);
}

extern "C" void launch_update_densify_stats(
    int P, const int* radii, const float* viewspace_grad,
    float* max_radii2D, float* grad_accum, float* grad_accum_abs, float* denom,
    void* stream_ptr)
{
    if (P == 0) return;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    updateDensifyStatsCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
        P, radii, (const float4*)viewspace_grad, max_radii2D, grad_accum, grad_accum_abs, denom);
}
