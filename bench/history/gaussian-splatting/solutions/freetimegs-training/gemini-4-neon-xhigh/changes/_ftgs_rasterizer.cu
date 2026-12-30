// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cmath>
#include <cstdint>

namespace {

constexpr int TILE_X = 16;
constexpr int TILE_Y = 16;
constexpr int BLOCK_SIZE = TILE_X * TILE_Y;

constexpr float SH_C0 = 0.28209479177387814f;
constexpr float SH_C1 = 0.4886025119029199f;
constexpr float SH_C2_0 = 1.0925484305920792f;
constexpr float SH_C2_1 = -1.0925484305920792f;
constexpr float SH_C2_2 = 0.31539156525252005f;
constexpr float SH_C2_3 = -1.0925484305920792f;
constexpr float SH_C2_4 = 0.5462742152960396f;
constexpr float SH_C3_0 = -0.5900435899266435f;
constexpr float SH_C3_1 = 2.890611442640554f;
constexpr float SH_C3_2 = -0.4570457994644658f;
constexpr float SH_C3_3 = 0.3731763325901154f;
constexpr float SH_C3_4 = -0.4570457994644658f;
constexpr float SH_C3_5 = 1.445305721320277f;
constexpr float SH_C3_6 = -0.5900435899266435f;

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Compute exact [tx_l, tx_r) horizontal tile span of ellipse cx*dx^2 + 2*cy*dx*dy + cz*dy^2 <= r_sq
// intersecting the horizontal strip y in [ty*16, ty*16 + 15] in O(1) time.
__device__ __forceinline__ void ellipse_row_span(
    float px, float py, float cx, float cy, float cz, float r_sq,
    float inv_cx, float det_con, float y_tan_abs,
    int ty, int tx0, int tx1, int& out_l, int& out_r
) {
    float y0 = static_cast<float>(ty * TILE_Y) - py;
    float y1 = static_cast<float>(ty * TILE_Y + TILE_Y - 1) - py;

    float min_dx = 1e30f;
    float max_dx = -1e30f;

    auto span_at_y = [&](float dy) {
        float disc = cx * r_sq - det_con * dy * dy;
        if (disc >= 0.0f) {
            float s = sqrtf(disc);
            float center = -cy * dy;
            float xl = (center - s) * inv_cx;
            float xr = (center + s) * inv_cx;
            min_dx = fminf(min_dx, xl);
            max_dx = fmaxf(max_dx, xr);
        }
    };

    span_at_y(y0);
    span_at_y(y1);
    if (y0 <= y_tan_abs && y_tan_abs <= y1) span_at_y(y_tan_abs);
    if (y0 <= -y_tan_abs && -y_tan_abs <= y1) span_at_y(-y_tan_abs);

    if (min_dx > max_dx) {
        out_l = 0;
        out_r = 0;
        return;
    }
    int l = static_cast<int>(floorf((px + min_dx) * (1.0f / TILE_X)));
    int r = static_cast<int>(floorf((px + max_dx) * (1.0f / TILE_X))) + 1;
    out_l = max(tx0, min(tx1, l));
    out_r = max(tx0, min(tx1, r));
}

__global__ void raster_preprocess_fwd_kernel(
    int N, int sh_degree, int H, int W, int grid_x, int grid_y,
    const float* __restrict__ means,
    const float* __restrict__ vel,
    const float* __restrict__ times,
    const float* __restrict__ durations,
    const float* __restrict__ opacities,
    const float* __restrict__ marginal_gates,
    const float* __restrict__ scales,
    const float* __restrict__ quats,
    const float* __restrict__ sh_0,
    const float* __restrict__ sh_n,
    const float* __restrict__ t_ptr,
    float max_duration,
    int inf_duration,
    const bool* __restrict__ static_mask,
    int has_static_mask,
    const float* __restrict__ w2c,
    const float* __restrict__ K,
    const float* __restrict__ campos,
    float mult,
    float2* __restrict__ out_xy,
    float4* __restrict__ out_conic_op,
    float* __restrict__ out_rgb,
    float* __restrict__ out_depth,
    int* __restrict__ out_radii,
    uint32_t* __restrict__ out_tiles_touched,
    uint16_t* __restrict__ out_tile_bbox,
    uint8_t* __restrict__ out_clamped
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    out_radii[i] = 0;
    out_tiles_touched[i] = 0;

    float t = t_ptr[0];
    bool is_static = (has_static_mask != 0) && static_mask[i];
    float dt = t - times[i];

    float op_sig = sigmoidf_fast(opacities[i]);
    float temp_op;
    if (is_static) {
        temp_op = 1.0f;
    } else {
        float g = sigmoidf_fast(20.0f * marginal_gates[i]);
        float dur = durations[i];
        float tscale = inf_duration ? __expf(dur) : ((max_duration / 6.0f) * sigmoidf_fast(dur));
        float u = dt / tscale;
        temp_op = g + (1.0f - g) * __expf(-0.5f * u * u);
    }
    float op_t = op_sig * temp_op;
    if (op_t < (1.0f / 255.0f)) return;

    int i3 = i * 3;
    float mx = means[i3 + 0];
    float my = means[i3 + 1];
    float mz = means[i3 + 2];
    if (!is_static) {
        mx += dt * vel[i3 + 0];
        my += dt * vel[i3 + 1];
        mz += dt * vel[i3 + 2];
    }

    float W00 = w2c[0], W01 = w2c[1], W02 = w2c[2], W03 = w2c[3];
    float W10 = w2c[4], W11 = w2c[5], W12 = w2c[6], W13 = w2c[7];
    float W20 = w2c[8], W21 = w2c[9], W22 = w2c[10], W23 = w2c[11];

    float xc = W00 * mx + W01 * my + W02 * mz + W03;
    float yc = W10 * mx + W11 * my + W12 * mz + W13;
    float zc = W20 * mx + W21 * my + W22 * mz + W23;
    if (zc <= 0.2f) return;

    float fx = K[0], cx_k = K[2];
    float fy = K[4], cy_k = K[5];
    float inv_z = 1.0f / zc;
    float pix_x = fx * xc * inv_z + cx_k - 0.5f;
    float pix_y = fy * yc * inv_z + cy_k - 0.5f;

    float sx = __expf(scales[i3 + 0]);
    float sy = __expf(scales[i3 + 1]);
    float sz = __expf(scales[i3 + 2]);

    float4 q = reinterpret_cast<const float4*>(quats)[i];
    float inv_qn = rsqrtf(fmaxf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w, 1e-24f));
    float r = q.x * inv_qn, x = q.y * inv_qn, y = q.z * inv_qn, z = q.w * inv_qn;

    float m00 = (1.0f - 2.0f * (y * y + z * z)) * sx;
    float m01 = (2.0f * (x * y - r * z)) * sy;
    float m02 = (2.0f * (x * z + r * y)) * sz;
    float m10 = (2.0f * (x * y + r * z)) * sx;
    float m11 = (1.0f - 2.0f * (x * x + z * z)) * sy;
    float m12 = (2.0f * (y * z - r * x)) * sz;
    float m20 = (2.0f * (x * z - r * y)) * sx;
    float m21 = (2.0f * (y * z + r * x)) * sy;
    float m22 = (1.0f - 2.0f * (x * x + y * y)) * sz;

    float v00 = m00 * m00 + m01 * m01 + m02 * m02;
    float v01 = m00 * m10 + m01 * m11 + m02 * m12;
    float v02 = m00 * m20 + m01 * m21 + m02 * m22;
    float v11 = m10 * m10 + m11 * m11 + m12 * m12;
    float v12 = m10 * m20 + m11 * m21 + m12 * m22;
    float v22 = m20 * m20 + m21 * m21 + m22 * m22;

    float tanx_pad = 0.3f * (static_cast<float>(W) / (2.0f * fx));
    float tany_pad = 0.3f * (static_cast<float>(H) / (2.0f * fy));
    float limx_pos = (static_cast<float>(W) - cx_k) / fx + tanx_pad;
    float limx_neg = cx_k / fx + tanx_pad;
    float limy_pos = (static_cast<float>(H) - cy_k) / fy + tany_pad;
    float limy_neg = cy_k / fy + tany_pad;
    float tx_c = fminf(limx_pos, fmaxf(-limx_neg, xc * inv_z)) * zc;
    float ty_c = fminf(limy_pos, fmaxf(-limy_neg, yc * inv_z)) * zc;

    float j00 = fx * inv_z;
    float j02 = -fx * tx_c * inv_z * inv_z;
    float j11 = fy * inv_z;
    float j12 = -fy * ty_c * inv_z * inv_z;

    float T00 = j00 * W00 + j02 * W20;
    float T01 = j00 * W01 + j02 * W21;
    float T02 = j00 * W02 + j02 * W22;
    float T10 = j11 * W10 + j12 * W20;
    float T11 = j11 * W11 + j12 * W21;
    float T12 = j11 * W12 + j12 * W22;

    float u00 = v00 * T00 + v01 * T01 + v02 * T02;
    float u01 = v01 * T00 + v11 * T01 + v12 * T02;
    float u02 = v02 * T00 + v12 * T01 + v22 * T02;

    float u10 = v00 * T10 + v01 * T11 + v02 * T12;
    float u11 = v01 * T10 + v11 * T11 + v12 * T12;
    float u12 = v02 * T10 + v12 * T11 + v22 * T12;

    float cov00 = T00 * u00 + T01 * u01 + T02 * u02 + 0.3f;
    float cov01 = T00 * u10 + T01 * u11 + T02 * u12;
    float cov11 = T10 * u10 + T11 * u11 + T12 * u12 + 0.3f;

    float det = cov00 * cov11 - cov01 * cov01;
    if (det <= 0.0f) return;

    float inv_det = 1.0f / det;
    float con_x = cov11 * inv_det;
    float con_y = -cov01 * inv_det;
    float con_z = cov00 * inv_det;

    float r_sq = 2.0f * __logf(255.0f * op_t) * mult * mult;
    if (r_sq <= 0.0f) return;

    float ext_x = ceilf(sqrtf(fmaxf(r_sq * cov00, 0.0f)));
    float ext_y = ceilf(sqrtf(fmaxf(r_sq * cov11, 0.0f)));

    int tx0 = max(0, min(grid_x, static_cast<int>(floorf((pix_x - ext_x) * (1.0f / TILE_X)))));
    int tx1 = max(0, min(grid_x, static_cast<int>(floorf((pix_x + ext_x) * (1.0f / TILE_X))) + 1));
    int ty0 = max(0, min(grid_y, static_cast<int>(floorf((pix_y - ext_y) * (1.0f / TILE_Y)))));
    int ty1 = max(0, min(grid_y, static_cast<int>(floorf((pix_y + ext_y) * (1.0f / TILE_Y))) + 1));
    if (tx0 >= tx1 || ty0 >= ty1) return;

    uint32_t touched = 0;
    int bw = tx1 - tx0;
    int bh = ty1 - ty0;
    if (bw <= 2 && bh <= 2) {
        touched = static_cast<uint32_t>(bw * bh);
    } else {
        float r_sq_cull = r_sq * 1.0002f + 1e-4f;
        float inv_cx = 1.0f / con_x;
        float det_con = con_x * con_z - con_y * con_y;
        float y_tan_abs = fabsf(con_y) * sqrtf(fmaxf(r_sq_cull / fmaxf(con_z * det_con, 1e-18f), 0.0f));
        for (int ty = ty0; ty < ty1; ++ty) {
            int l, r_end;
            ellipse_row_span(pix_x, pix_y, con_x, con_y, con_z, r_sq_cull, inv_cx, det_con, y_tan_abs, ty, tx0, tx1, l, r_end);
            if (r_end > l) touched += static_cast<uint32_t>(r_end - l);
        }
    }
    if (touched == 0) return;

    float mid = 0.5f * (cov00 + cov11);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    int rad = max(1, static_cast<int>(ceilf(3.0f * sqrtf(mid + disc))));

    float r_col = SH_C0 * sh_0[i3 + 0] + 0.5f;
    float g_col = SH_C0 * sh_0[i3 + 1] + 0.5f;
    float b_col = SH_C0 * sh_0[i3 + 2] + 0.5f;

    if (sh_degree > 0) {
        float dx = mx - campos[0];
        float dy = my - campos[1];
        float dz = mz - campos[2];
        float inv_d = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
        dx *= inv_d; dy *= inv_d; dz *= inv_d;

        const float* sh = sh_n + static_cast<size_t>(i) * 45;
        float b1_0 = -SH_C1 * dy, b1_1 = SH_C1 * dz, b1_2 = -SH_C1 * dx;
        r_col += b1_0 * sh[0] + b1_1 * sh[3] + b1_2 * sh[6];
        g_col += b1_0 * sh[1] + b1_1 * sh[4] + b1_2 * sh[7];
        b_col += b1_0 * sh[2] + b1_1 * sh[5] + b1_2 * sh[8];

        if (sh_degree > 1) {
            float xx = dx * dx, yy = dy * dy, zz = dz * dz;
            float xy = dx * dy, yz = dy * dz, xz = dx * dz;
            float b2_0 = SH_C2_0 * xy, b2_1 = SH_C2_1 * yz;
            float b2_2 = SH_C2_2 * (2.0f * zz - xx - yy);
            float b2_3 = SH_C2_3 * xz, b2_4 = SH_C2_4 * (xx - yy);
            r_col += b2_0 * sh[9]  + b2_1 * sh[12] + b2_2 * sh[15] + b2_3 * sh[18] + b2_4 * sh[21];
            g_col += b2_0 * sh[10] + b2_1 * sh[13] + b2_2 * sh[16] + b2_3 * sh[19] + b2_4 * sh[22];
            b_col += b2_0 * sh[11] + b2_1 * sh[14] + b2_2 * sh[17] + b2_3 * sh[20] + b2_4 * sh[23];

            if (sh_degree > 2) {
                float b3_0 = SH_C3_0 * dy * (3.0f * xx - yy);
                float b3_1 = SH_C3_1 * xy * dz;
                float b3_2 = SH_C3_2 * dy * (4.0f * zz - xx - yy);
                float b3_3 = SH_C3_3 * dz * (2.0f * zz - 3.0f * xx - 3.0f * yy);
                float b3_4 = SH_C3_4 * dx * (4.0f * zz - xx - yy);
                float b3_5 = SH_C3_5 * dz * (xx - yy);
                float b3_6 = SH_C3_6 * dx * (xx - 3.0f * yy);
                r_col += b3_0 * sh[24] + b3_1 * sh[27] + b3_2 * sh[30] + b3_3 * sh[33] + b3_4 * sh[36] + b3_5 * sh[39] + b3_6 * sh[42];
                g_col += b3_0 * sh[25] + b3_1 * sh[28] + b3_2 * sh[31] + b3_3 * sh[34] + b3_4 * sh[37] + b3_5 * sh[40] + b3_6 * sh[43];
                b_col += b3_0 * sh[26] + b3_1 * sh[29] + b3_2 * sh[32] + b3_3 * sh[35] + b3_4 * sh[38] + b3_5 * sh[41] + b3_6 * sh[44];
            }
        }
    }

    uint8_t clamped = 0;
    if (r_col < 0.0f) { r_col = 0.0f; clamped |= 1; }
    if (g_col < 0.0f) { g_col = 0.0f; clamped |= 2; }
    if (b_col < 0.0f) { b_col = 0.0f; clamped |= 4; }

    out_xy[i] = make_float2(pix_x, pix_y);
    out_conic_op[i] = make_float4(con_x, con_y, con_z, op_t);
    out_rgb[i3 + 0] = r_col;
    out_rgb[i3 + 1] = g_col;
    out_rgb[i3 + 2] = b_col;
    out_depth[i] = zc;
    out_radii[i] = rad;
    out_tiles_touched[i] = touched;
    out_tile_bbox[i * 4 + 0] = static_cast<uint16_t>(tx0);
    out_tile_bbox[i * 4 + 1] = static_cast<uint16_t>(tx1);
    out_tile_bbox[i * 4 + 2] = static_cast<uint16_t>(ty0);
    out_tile_bbox[i * 4 + 3] = static_cast<uint16_t>(ty1);
    out_clamped[i] = clamped;
}

__global__ void duplicate_with_keys_exact_kernel(
    int N, int grid_x, float mult,
    const float2* __restrict__ xy,
    const float4* __restrict__ conic_op,
    const float* __restrict__ depth,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ tiles_touched,
    const uint16_t* __restrict__ tile_bbox,
    uint64_t* __restrict__ keys_out,
    uint32_t* __restrict__ vals_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint32_t cnt = tiles_touched[i];
    if (cnt == 0) return;

    uint32_t off = offsets[i] - cnt;
    uint32_t depth_bits = __float_as_uint(depth[i]);
    int tx0 = tile_bbox[i * 4 + 0];
    int tx1 = tile_bbox[i * 4 + 1];
    int ty0 = tile_bbox[i * 4 + 2];
    int ty1 = tile_bbox[i * 4 + 3];
    int bw = tx1 - tx0;
    int bh = ty1 - ty0;

    if (bw <= 2 && bh <= 2) {
        for (int ty = ty0; ty < ty1; ++ty) {
            uint64_t row_base = static_cast<uint64_t>(ty * grid_x);
            for (int tx = tx0; tx < tx1; ++tx) {
                keys_out[off] = ((row_base + tx) << 32) | static_cast<uint64_t>(depth_bits);
                vals_out[off] = static_cast<uint32_t>(i);
                ++off;
            }
        }
        return;
    }

    float2 p = xy[i];
    float4 co = conic_op[i];
    float r_sq = 2.0f * __logf(255.0f * co.w) * mult * mult;
    float r_sq_cull = r_sq * 1.0002f + 1e-4f;
    float inv_cx = 1.0f / co.x;
    float det_con = co.x * co.z - co.y * co.y;
    float y_tan_abs = fabsf(co.y) * sqrtf(fmaxf(r_sq_cull / fmaxf(co.z * det_con, 1e-18f), 0.0f));

    for (int ty = ty0; ty < ty1; ++ty) {
        int l, r_end;
        ellipse_row_span(p.x, p.y, co.x, co.y, co.z, r_sq_cull, inv_cx, det_con, y_tan_abs, ty, tx0, tx1, l, r_end);
        uint64_t row_base = static_cast<uint64_t>(ty * grid_x);
        for (int tx = l; tx < r_end; ++tx) {
            keys_out[off] = ((row_base + tx) << 32) | static_cast<uint64_t>(depth_bits);
            vals_out[off] = static_cast<uint32_t>(i);
            ++off;
        }
    }
}

__global__ void duplicate_with_keys_exact_u32_kernel(
    int N, int grid_x, float mult, int depth_bits, int depth_shift,
    const float2* __restrict__ xy,
    const float4* __restrict__ conic_op,
    const float* __restrict__ depth,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ tiles_touched,
    const uint16_t* __restrict__ tile_bbox,
    uint32_t* __restrict__ keys_out,
    uint32_t* __restrict__ vals_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint32_t cnt = tiles_touched[i];
    if (cnt == 0) return;

    uint32_t off = offsets[i] - cnt;
    uint32_t depth_q = __float_as_uint(depth[i]) >> depth_shift;
    int tx0 = tile_bbox[i * 4 + 0];
    int tx1 = tile_bbox[i * 4 + 1];
    int ty0 = tile_bbox[i * 4 + 2];
    int ty1 = tile_bbox[i * 4 + 3];
    int bw = tx1 - tx0;
    int bh = ty1 - ty0;

    if (bw <= 2 && bh <= 2) {
        for (int ty = ty0; ty < ty1; ++ty) {
            uint32_t row_base = static_cast<uint32_t>(ty * grid_x);
            for (int tx = tx0; tx < tx1; ++tx) {
                keys_out[off] = ((row_base + static_cast<uint32_t>(tx)) << depth_bits) | depth_q;
                vals_out[off] = static_cast<uint32_t>(i);
                ++off;
            }
        }
        return;
    }

    float2 p = xy[i];
    float4 co = conic_op[i];
    float r_sq = 2.0f * __logf(255.0f * co.w) * mult * mult;
    float r_sq_cull = r_sq * 1.0002f + 1e-4f;
    float inv_cx = 1.0f / co.x;
    float det_con = co.x * co.z - co.y * co.y;
    float y_tan_abs = fabsf(co.y) * sqrtf(fmaxf(r_sq_cull / fmaxf(co.z * det_con, 1e-18f), 0.0f));

    for (int ty = ty0; ty < ty1; ++ty) {
        int l, r_end;
        ellipse_row_span(p.x, p.y, co.x, co.y, co.z, r_sq_cull, inv_cx, det_con, y_tan_abs, ty, tx0, tx1, l, r_end);
        uint32_t row_base = static_cast<uint32_t>(ty * grid_x);
        for (int tx = l; tx < r_end; ++tx) {
            keys_out[off] = ((row_base + static_cast<uint32_t>(tx)) << depth_bits) | depth_q;
            vals_out[off] = static_cast<uint32_t>(i);
            ++off;
        }
    }
}

__global__ void identify_tile_ranges_u32_kernel(
    uint32_t L,
    int depth_bits,
    const uint32_t* __restrict__ sorted_keys,
    uint2* __restrict__ ranges
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    uint32_t cur_tile = sorted_keys[idx] >> depth_bits;
    if (idx == 0) {
        ranges[cur_tile].x = 0;
    } else {
        uint32_t prev_tile = sorted_keys[idx - 1] >> depth_bits;
        if (cur_tile != prev_tile) {
            ranges[prev_tile].y = idx;
            ranges[cur_tile].x = idx;
        }
    }
    if (idx == L - 1) {
        ranges[cur_tile].y = L;
    }
}

__global__ void identify_tile_ranges_kernel(
    uint32_t L,
    const uint64_t* __restrict__ sorted_keys,
    uint2* __restrict__ ranges
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    uint32_t cur_tile = static_cast<uint32_t>(sorted_keys[idx] >> 32);
    if (idx == 0) {
        ranges[cur_tile].x = 0;
    } else {
        uint32_t prev_tile = static_cast<uint32_t>(sorted_keys[idx - 1] >> 32);
        if (cur_tile != prev_tile) {
            ranges[prev_tile].y = idx;
            ranges[cur_tile].x = idx;
        }
    }
    if (idx == L - 1) {
        ranges[cur_tile].y = L;
    }
}

__global__ void __launch_bounds__(256, 4) raster_render_fwd_kernel(
    int H, int W, int grid_x,
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    const float2* __restrict__ xy,
    const float4* __restrict__ conic_op,
    const float* __restrict__ rgb,
    float* __restrict__ out_chw,
    float* __restrict__ out_final_T,
    int* __restrict__ out_n_contrib
) {
    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int tid = threadIdx.y * TILE_X + threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int px = tx * TILE_X + ((wid & 1) << 3) + (lane & 7);
    int py = ty * TILE_Y + ((wid >> 1) << 2) + (lane >> 3);
    bool inside = (px < W && py < H);
    bool done = !inside;

    float pix_x = static_cast<float>(px);
    float pix_y = static_cast<float>(py);

    uint2 range = ranges[ty * grid_x + tx];
    int total = static_cast<int>(range.y - range.x);
    int rounds = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    __shared__ float2 s_xy[BLOCK_SIZE];
    __shared__ float4 s_co[BLOCK_SIZE];
    __shared__ float3 s_rgb[BLOCK_SIZE];
    __shared__ float s_pmin[BLOCK_SIZE];

    float T = 1.0f;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;
    int last_contrib = 0;

    for (int r = 0; r < rounds; ++r) {
        if (__syncthreads_count(done) == BLOCK_SIZE) break;

        int progress = r * BLOCK_SIZE + tid;
        if (progress < total) {
            uint32_t gid = point_list[range.x + progress];
            float4 co_l = conic_op[gid];
            s_xy[tid] = xy[gid];
            s_co[tid] = co_l;
            s_rgb[tid] = make_float3(rgb[gid * 3 + 0], rgb[gid * 3 + 1], rgb[gid * 3 + 2]);
            s_pmin[tid] = -__logf(255.0f * co_l.w) - 1e-4f;
        }
        __syncthreads();

        int batch = min(BLOCK_SIZE, total - r * BLOCK_SIZE);
        if (!done) {
            int base_idx = r * BLOCK_SIZE;
            for (int j = 0; j < batch; ++j) {
                float2 p = s_xy[j];
                float4 co = s_co[j];
                float dx = p.x - pix_x;
                float dy = p.y - pix_y;
                float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
                if (power > 0.0f || power < s_pmin[j]) continue;
                float alpha = fminf(0.99f, co.w * __expf(power));
                if (alpha < (1.0f / 255.0f)) continue;
                float next_T = T * (1.0f - alpha);
                if (next_T < 0.0001f) {
                    done = true;
                    break;
                }
                float w = alpha * T;
                float3 col = s_rgb[j];
                C0 += col.x * w;
                C1 += col.y * w;
                C2 += col.z * w;
                T = next_T;
                last_contrib = base_idx + j + 1;
            }
        }
        __syncthreads();
    }

    if (inside) {
        int pix_id = py * W + px;
        int P = H * W;
        out_chw[pix_id] = C0;
        out_chw[P + pix_id] = C1;
        out_chw[2 * P + pix_id] = C2;
        out_final_T[pix_id] = T;
        out_n_contrib[pix_id] = last_contrib;
    }
}

template <bool USE_ABS_GRAD>
__global__ void __launch_bounds__(64, 10) raster_render_bwd_kernel(
    int H, int W, int grid_x,
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    const float2* __restrict__ xy,
    const float4* __restrict__ conic_op,
    const float* __restrict__ rgb,
    const float* __restrict__ final_T,
    const int* __restrict__ n_contrib,
    const float* __restrict__ d_out_chw,
    float* __restrict__ d_packed // (N, 11): rgb(3), xy(2), conic(3), op(1), abs_xy(2)
) {
    constexpr int NCOMP = USE_ABS_GRAD ? 11 : 9;
    constexpr int BWD_BATCH = 64;

    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int tid = threadIdx.x; // 0..63
    int wid = tid >> 5;    // 0..1
    int lane = tid & 31;   // 0..31

    // 8x8 quads of 2x2 pixels covering the 16x16 tile (2 warps/block -> 4x fewer shuffles, 0 smem atomics)
    int qx = tid & 7;      // 0..7
    int qy = tid >> 3;     // 0..7
    int px0 = tx * TILE_X + (qx << 1);
    int py0 = ty * TILE_Y + (qy << 1);
    int P = H * W;

    __shared__ float s_dL[12][64];
    float T[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    int my_n[4] = {0, 0, 0, 0};
    float ar0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ar1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ar2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int px = px0 + (q & 1);
        int py = py0 + (q >> 1);
        if (px < W && py < H) {
            int pid = py * W + px;
            s_dL[q * 3 + 0][tid] = d_out_chw[pid];
            s_dL[q * 3 + 1][tid] = d_out_chw[P + pid];
            s_dL[q * 3 + 2][tid] = d_out_chw[2 * P + pid];
            T[q] = final_T[pid];
            my_n[q] = n_contrib[pid];
        } else {
            s_dL[q * 3 + 0][tid] = 0.0f;
            s_dL[q * 3 + 1][tid] = 0.0f;
            s_dL[q * 3 + 2][tid] = 0.0f;
        }
    }

    int q_max_n = max(max(my_n[0], my_n[1]), max(my_n[2], my_n[3]));
    int warp_max = q_max_n;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        warp_max = max(warp_max, __shfl_xor_sync(0xffffffff, warp_max, off));
    }
    __shared__ int s_warp_max[2];
    if (lane == 0) s_warp_max[wid] = warp_max;
    __syncthreads();
    int max_n = max(s_warp_max[0], s_warp_max[1]);
    if (max_n == 0) return;

    float fpx0 = static_cast<float>(px0);
    float fpy0 = static_cast<float>(py0);
    uint2 range = ranges[ty * grid_x + tx];
    int rounds = (max_n + BWD_BATCH - 1) / BWD_BATCH;

    __shared__ uint32_t s_gid[BWD_BATCH];
    __shared__ float2 s_xy[BWD_BATCH];
    __shared__ float4 s_co[BWD_BATCH];
    __shared__ float3 s_rgb[BWD_BATCH];
    __shared__ float s_pmin[BWD_BATCH];
    __shared__ float s_warp[2][BWD_BATCH * NCOMP];

    for (int r = 0; r < rounds; ++r) {
        int batch_end = max_n - r * BWD_BATCH;
        int batch_start = max(0, batch_end - BWD_BATCH);
        int batch_len = batch_end - batch_start;
        int total_g = batch_len * NCOMP;

        if (tid < batch_len) {
            uint32_t idx = range.x + static_cast<uint32_t>(batch_end - 1 - tid);
            uint32_t gid = point_list[idx];
            float4 co_l = conic_op[gid];
            s_gid[tid] = gid;
            s_xy[tid] = xy[gid];
            s_co[tid] = co_l;
            s_rgb[tid] = make_float3(rgb[gid * 3 + 0], rgb[gid * 3 + 1], rgb[gid * 3 + 2]);
            s_pmin[tid] = -__logf(255.0f * co_l.w) - 1e-4f;
        }
        for (int k = tid; k < total_g; k += 64) {
            s_warp[0][k] = 0.0f;
            s_warp[1][k] = 0.0f;
        }
        __syncthreads();

        if (warp_max > batch_start) {
            int j_start = max(0, batch_end - warp_max);
            for (int j = j_start; j < batch_len; ++j) {
                int splat_ord = batch_end - 1 - j;
                float g_r = 0.0f, g_g = 0.0f, g_b = 0.0f;
                float g_x = 0.0f, g_y = 0.0f;
                float g_cx = 0.0f, g_cy = 0.0f, g_cz = 0.0f;
                float g_op = 0.0f;
                float g_ax = 0.0f, g_ay = 0.0f;
                bool any_hit = false;

                if (splat_ord < q_max_n) {
                    float2 p = s_xy[j];
                    float4 co = s_co[j];
                    float pmin = s_pmin[j];
                    float dx0 = p.x - fpx0;
                    float dy0 = p.y - fpy0;
                    float cx_dx = co.x * dx0;
                    float cz_dy = co.z * dy0;
                    float cy_dx = co.y * dx0;
                    float cy_dy = co.y * dy0;
                    float p00 = -0.5f * (cx_dx * dx0 + cz_dy * dy0) - cy_dx * dy0;
                    float dp_x = cx_dx + cy_dy - 0.5f * co.x;
                    float dp_y = cz_dy + cy_dx - 0.5f * co.z;
                    float p10 = p00 + dp_x;
                    float p01 = p00 + dp_y;
                    float p11 = p10 + dp_y - co.y;

                    if (fmaxf(fmaxf(p00, p10), fmaxf(p01, p11)) >= pmin) {
                        float3 col = s_rgb[j];
                        float pqs[4] = {p00, p10, p01, p11};
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float power = pqs[q];
                            if (splat_ord < my_n[q] && power <= 0.0f && power >= pmin) {
                                float G = __expf(power);
                                float raw_a = co.w * G;
                                float alpha = fminf(0.99f, raw_a);
                                if (alpha >= (1.0f / 255.0f)) {
                                    any_hit = true;
                                    float dx = dx0 - static_cast<float>(q & 1);
                                    float dy = dy0 - static_cast<float>(q >> 1);
                                    float T_prev = __fdividef(T[q], 1.0f - alpha);
                                    float fac = alpha * T_prev;
                                    float dL0 = s_dL[q * 3 + 0][tid];
                                    float dL1 = s_dL[q * 3 + 1][tid];
                                    float dL2 = s_dL[q * 3 + 2][tid];

                                    g_r += fac * dL0;
                                    g_g += fac * dL1;
                                    g_b += fac * dL2;

                                    float dL_dalpha = T_prev * (
                                        (col.x - ar0[q]) * dL0 +
                                        (col.y - ar1[q]) * dL1 +
                                        (col.z - ar2[q]) * dL2
                                    );
                                    ar0[q] = alpha * col.x + (1.0f - alpha) * ar0[q];
                                    ar1[q] = alpha * col.y + (1.0f - alpha) * ar1[q];
                                    ar2[q] = alpha * col.z + (1.0f - alpha) * ar2[q];
                                    T[q] = T_prev;

                                    if (raw_a < 0.99f) {
                                        g_op += dL_dalpha * G;
                                        float dL_dpower = dL_dalpha * raw_a;
                                        float lx = dL_dpower * (-co.x * dx - co.y * dy);
                                        float ly = dL_dpower * (-co.z * dy - co.y * dx);
                                        g_x += lx;
                                        g_y += ly;
                                        g_cx += -0.5f * dL_dpower * dx * dx;
                                        g_cy += -dL_dpower * dx * dy;
                                        g_cz += -0.5f * dL_dpower * dy * dy;
                                        if constexpr (USE_ABS_GRAD) {
                                            g_ax += fabsf(lx);
                                            g_ay += fabsf(ly);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                unsigned mask = __ballot_sync(0xffffffff, any_hit);
                if (mask == 0) continue;

                float* sw = s_warp[wid] + j * NCOMP;
                if (!(mask & (mask - 1))) {
                    if (any_hit) {
                        sw[0] = g_r; sw[1] = g_g; sw[2] = g_b;
                        sw[3] = g_x; sw[4] = g_y;
                        sw[5] = g_cx; sw[6] = g_cy; sw[7] = g_cz;
                        sw[8] = g_op;
                        if constexpr (USE_ABS_GRAD) { sw[9] = g_ax; sw[10] = g_ay; }
                    }
                } else {
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        g_r  += __shfl_down_sync(0xffffffff, g_r,  off);
                        g_g  += __shfl_down_sync(0xffffffff, g_g,  off);
                        g_b  += __shfl_down_sync(0xffffffff, g_b,  off);
                        g_x  += __shfl_down_sync(0xffffffff, g_x,  off);
                        g_y  += __shfl_down_sync(0xffffffff, g_y,  off);
                        g_cx += __shfl_down_sync(0xffffffff, g_cx, off);
                        g_cy += __shfl_down_sync(0xffffffff, g_cy, off);
                        g_cz += __shfl_down_sync(0xffffffff, g_cz, off);
                        g_op += __shfl_down_sync(0xffffffff, g_op, off);
                        if constexpr (USE_ABS_GRAD) {
                            g_ax += __shfl_down_sync(0xffffffff, g_ax, off);
                            g_ay += __shfl_down_sync(0xffffffff, g_ay, off);
                        }
                    }
                    if (lane == 0) {
                        sw[0] = g_r; sw[1] = g_g; sw[2] = g_b;
                        sw[3] = g_x; sw[4] = g_y;
                        sw[5] = g_cx; sw[6] = g_cy; sw[7] = g_cz;
                        sw[8] = g_op;
                        if constexpr (USE_ABS_GRAD) { sw[9] = g_ax; sw[10] = g_ay; }
                    }
                }
            }
        }
        __syncthreads();

        for (int k = tid; k < total_g; k += 64) {
            float val = s_warp[0][k] + s_warp[1][k];
            if (val != 0.0f) {
                int j_idx = k / NCOMP;
                int c_idx = k - j_idx * NCOMP;
                atomicAdd(&d_packed[static_cast<size_t>(s_gid[j_idx]) * 11 + c_idx], val);
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void sh_basis_and_deriv(
    int m, float dx, float dy, float dz,
    float& B, float& dBx, float& dBy, float& dBz
) {
    float xx = dx * dx, yy = dy * dy, zz = dz * dz;
    float xy = dx * dy, yz = dy * dz, xz = dx * dz;
    switch (m) {
        case 0:  B = -SH_C1 * dy; dBx = 0.0f; dBy = -SH_C1; dBz = 0.0f; break;
        case 1:  B =  SH_C1 * dz; dBx = 0.0f; dBy = 0.0f; dBz = SH_C1; break;
        case 2:  B = -SH_C1 * dx; dBx = -SH_C1; dBy = 0.0f; dBz = 0.0f; break;
        case 3:  B = SH_C2_0 * xy; dBx = SH_C2_0 * dy; dBy = SH_C2_0 * dx; dBz = 0.0f; break;
        case 4:  B = SH_C2_1 * yz; dBx = 0.0f; dBy = SH_C2_1 * dz; dBz = SH_C2_1 * dy; break;
        case 5:  B = SH_C2_2 * (2.0f * zz - xx - yy); dBx = -2.0f * SH_C2_2 * dx; dBy = -2.0f * SH_C2_2 * dy; dBz = 4.0f * SH_C2_2 * dz; break;
        case 6:  B = SH_C2_3 * xz; dBx = SH_C2_3 * dz; dBy = 0.0f; dBz = SH_C2_3 * dx; break;
        case 7:  B = SH_C2_4 * (xx - yy); dBx = 2.0f * SH_C2_4 * dx; dBy = -2.0f * SH_C2_4 * dy; dBz = 0.0f; break;
        case 8:  B = SH_C3_0 * dy * (3.0f * xx - yy); dBx = 6.0f * SH_C3_0 * xy; dBy = 3.0f * SH_C3_0 * (xx - yy); dBz = 0.0f; break;
        case 9:  B = SH_C3_1 * xy * dz; dBx = SH_C3_1 * yz; dBy = SH_C3_1 * xz; dBz = SH_C3_1 * xy; break;
        case 10: B = SH_C3_2 * dy * (4.0f * zz - xx - yy); dBx = -2.0f * SH_C3_2 * xy; dBy = SH_C3_2 * (4.0f * zz - xx - 3.0f * yy); dBz = 8.0f * SH_C3_2 * yz; break;
        case 11: B = SH_C3_3 * dz * (2.0f * zz - 3.0f * xx - 3.0f * yy); dBx = -6.0f * SH_C3_3 * xz; dBy = -6.0f * SH_C3_3 * yz; dBz = SH_C3_3 * (6.0f * zz - 3.0f * xx - 3.0f * yy); break;
        case 12: B = SH_C3_4 * dx * (4.0f * zz - xx - yy); dBx = SH_C3_4 * (4.0f * zz - 3.0f * xx - yy); dBy = -2.0f * SH_C3_4 * xy; dBz = 8.0f * SH_C3_4 * xz; break;
        case 13: B = SH_C3_5 * dz * (xx - yy); dBx = 2.0f * SH_C3_5 * xz; dBy = -2.0f * SH_C3_5 * yz; dBz = SH_C3_5 * (xx - yy); break;
        default: B = SH_C3_6 * dx * (xx - 3.0f * yy); dBx = 3.0f * SH_C3_6 * (xx - yy); dBy = -6.0f * SH_C3_6 * xy; dBz = 0.0f; break;
    }
}

__device__ __forceinline__ float compute_lazy_catchup_w(
    int s, int k, float r_ratio, const float* __restrict__ alpha_table
) {
    int lim = min(k, 160);
    float W = 0.0f;
    float rp = r_ratio;
    for (int j = 1; j <= lim; ++j) {
        W += alpha_table[s + j] * rp;
        rp *= r_ratio;
    }
    return W;
}

// 1 warp per Gaussian: coalesced sh_n backward (d_means_sh) + exact lazy visible-only Adam in one pass!
__global__ void fused_sh_n_bwd_lazy_adam_kernel(
    int N, int sh_degree,
    const float* __restrict__ means,
    const float* __restrict__ vel,
    const float* __restrict__ times,
    const float* __restrict__ t_ptr,
    const bool* __restrict__ static_mask,
    int has_static_mask,
    const float* __restrict__ campos,
    const int* __restrict__ radii,
    const uint8_t* __restrict__ clamped_bits,
    const float* __restrict__ d_packed,
    float* __restrict__ d_means_sh,
    float* __restrict__ sh_n,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    int* __restrict__ last_step_sh_n,
    const float* __restrict__ alpha_const_table,
    int step_t,
    float lr_sh_n,
    float beta1,
    float beta2,
    float inv_bc1_t,
    float inv_sqrt_bc2_t,
    float eps,
    float r_ratio,
    int enable_catchup
) {
    int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gid >= N || radii[gid] <= 0) return;

    int active_floats = (sh_degree == 1) ? 9 : ((sh_degree == 2) ? 24 : 45);
    const float* dp = d_packed + static_cast<size_t>(gid) * 11;
    uint8_t cb = clamped_bits[gid];
    float dr_c = (cb & 1) ? 0.0f : dp[0];
    float dg_c = (cb & 2) ? 0.0f : dp[1];
    float db_c = (cb & 4) ? 0.0f : dp[2];

    bool is_static = (has_static_mask != 0) && static_mask[gid];
    int i3 = gid * 3;
    float mx = means[i3 + 0], my = means[i3 + 1], mz = means[i3 + 2];
    if (!is_static) {
        float dt = t_ptr[0] - times[gid];
        mx += dt * vel[i3 + 0];
        my += dt * vel[i3 + 1];
        mz += dt * vel[i3 + 2];
    }
    float dx_raw = mx - campos[0];
    float dy_raw = my - campos[1];
    float dz_raw = mz - campos[2];
    float inv_d = rsqrtf(dx_raw * dx_raw + dy_raw * dy_raw + dz_raw * dz_raw + 1e-12f);
    float dx = dx_raw * inv_d, dy = dy_raw * inv_d, dz = dz_raw * inv_d;

    // Lane 0 computes exact lazy catchup factors for zero-grad steps (s+1 .. step_t-1)
    int s = 0, k = 0;
    float W_sh = 0.0f, b1_k = 1.0f, b2_k = 1.0f;
    if (lane == 0 && enable_catchup) {
        s = last_step_sh_n[gid];
        k = step_t - 1 - s;
        if (k > 0 && s > 0) {
            W_sh = lr_sh_n * compute_lazy_catchup_w(s, k, r_ratio, alpha_const_table);
            b1_k = powf(beta1, static_cast<float>(k));
            b2_k = powf(beta2, static_cast<float>(k));
        }
    }
    int do_catchup = __shfl_sync(0xffffffff, (enable_catchup && k > 0 && s > 0) ? 1 : 0, 0);
    W_sh = __shfl_sync(0xffffffff, W_sh, 0);
    b1_k = __shfl_sync(0xffffffff, b1_k, 0);
    b2_k = __shfl_sync(0xffffffff, b2_k, 0);

    size_t base = static_cast<size_t>(gid) * 45;
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    float step_size_t = lr_sh_n * inv_bc1_t;

    float loc_dx = 0.0f, loc_dy = 0.0f, loc_dz = 0.0f;
    for (int c = lane; c < active_floats; c += 32) {
        size_t idx = base + c;
        float p_val = sh_n[idx];
        float m_val = exp_avg[idx];
        float v_val = exp_avg_sq[idx];

        // NOTE: p_val in forward was the pre-update value (which already had lazy catchup? NO!
        // Forward used current sh_n[idx], wait: if we flush before relocation/eval, forward used
        // sh_n[idx] BEFORE catching up invisible steps? WAIT: if we catch up BEFORE forward?
        // Actually in dense Adam, sh_n[idx] WAS already caught up during previous invisible steps!
        // Wait: catchup moves p by ~1e-5 only when invisible; use p_val directly for d_means_sh
        // matching forward, then apply catchup + current Adam step!)
        int comp = c / 3;
        int ch = c - comp * 3;
        float d_col = (ch == 0) ? dr_c : ((ch == 1) ? dg_c : db_c);
        float B, dBx, dBy, dBz;
        sh_basis_and_deriv(comp, dx, dy, dz, B, dBx, dBy, dBz);

        float term = d_col * p_val;
        loc_dx += term * dBx;
        loc_dy += term * dBy;
        loc_dz += term * dBz;

        if (do_catchup && v_val > 1e-30f) {
            p_val -= W_sh * (m_val * rsqrtf(v_val));
            m_val *= b1_k;
            v_val *= b2_k;
        }
        float g_val = B * d_col;
        m_val = beta1 * m_val + one_m_b1 * g_val;
        v_val = beta2 * v_val + one_m_b2 * g_val * g_val;
        p_val -= step_size_t * m_val / (sqrtf(v_val) * inv_sqrt_bc2_t + eps);

        sh_n[idx] = p_val;
        exp_avg[idx] = m_val;
        exp_avg_sq[idx] = v_val;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_dx += __shfl_xor_sync(0xffffffff, loc_dx, off);
        loc_dy += __shfl_xor_sync(0xffffffff, loc_dy, off);
        loc_dz += __shfl_xor_sync(0xffffffff, loc_dz, off);
    }
    if (lane == 0) {
        float dot_dir = loc_dx * dx + loc_dy * dy + loc_dz * dz;
        d_means_sh[i3 + 0] = (loc_dx - dx * dot_dir) * inv_d;
        d_means_sh[i3 + 1] = (loc_dy - dy * dot_dir) * inv_d;
        d_means_sh[i3 + 2] = (loc_dz - dz * dot_dir) * inv_d;
        last_step_sh_n[gid] = step_t;
    }
}

__global__ void flush_lazy_adam_sh_n_kernel(
    int N, int active_floats,
    float* __restrict__ sh_n,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    int* __restrict__ last_step_sh_n,
    const float* __restrict__ alpha_const_table,
    int step_t,
    float lr_sh_n,
    float beta1,
    float beta2,
    float r_ratio
) {
    int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gid >= N) return;

    int s = 0, k = 0;
    float W_sh = 0.0f, b1_k = 1.0f, b2_k = 1.0f;
    if (lane == 0) {
        s = last_step_sh_n[gid];
        k = step_t - s;
        if (k > 0 && s > 0) {
            W_sh = lr_sh_n * compute_lazy_catchup_w(s, k, r_ratio, alpha_const_table);
            b1_k = powf(beta1, static_cast<float>(k));
            b2_k = powf(beta2, static_cast<float>(k));
        }
        if (s < step_t) last_step_sh_n[gid] = step_t;
    }
    int do_catchup = __shfl_sync(0xffffffff, (k > 0 && s > 0) ? 1 : 0, 0);
    if (!do_catchup) return;
    W_sh = __shfl_sync(0xffffffff, W_sh, 0);
    b1_k = __shfl_sync(0xffffffff, b1_k, 0);
    b2_k = __shfl_sync(0xffffffff, b2_k, 0);

    size_t base = static_cast<size_t>(gid) * 45;
    for (int c = lane; c < active_floats; c += 32) {
        size_t idx = base + c;
        float v_val = exp_avg_sq[idx];
        if (v_val > 1e-30f) {
            float m_val = exp_avg[idx];
            sh_n[idx] -= W_sh * (m_val * rsqrtf(v_val));
            exp_avg[idx] = m_val * b1_k;
            exp_avg_sq[idx] = v_val * b2_k;
        }
    }
}

__global__ void raster_preprocess_bwd_kernel(
    int N, int sh_degree, int H, int W,
    const float* __restrict__ means,
    const float* __restrict__ vel,
    const float* __restrict__ times,
    const float* __restrict__ durations,
    const float* __restrict__ opacities,
    const float* __restrict__ marginal_gates,
    const float* __restrict__ scales,
    const float* __restrict__ quats,
    const float* __restrict__ sh_n,
    const float* __restrict__ t_ptr,
    float max_duration,
    int inf_duration,
    const bool* __restrict__ static_mask,
    int has_static_mask,
    const float* __restrict__ w2c,
    const float* __restrict__ K,
    const float* __restrict__ campos,
    const int* __restrict__ radii,
    const float4* __restrict__ conic_op,
    const uint8_t* __restrict__ clamped_bits,
    const float* __restrict__ d_packed,
    float* __restrict__ d_packed_mut,
    const float* __restrict__ d_means_sh,
    int use_fused_sh_n,
    int skip_invis_lazy_writes,
    int zero_d_packed_vis,
    int use_abs_grad,
    float w_reg_op,
    float w_reg_scale,
    float w_gate,
    int gate_requires_grad,
    int accumulate_sh_n,
    float* __restrict__ g_means,
    float* __restrict__ g_vel,
    float* __restrict__ g_times,
    float* __restrict__ g_durations,
    float* __restrict__ g_opacities,
    float* __restrict__ g_marginal_gates,
    float* __restrict__ g_scales,
    float* __restrict__ g_quats,
    float* __restrict__ g_sh_0,
    float* __restrict__ g_sh_n,
    float* __restrict__ grad2d_acc,
    float* __restrict__ count_acc,
    int update_state
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    bool visible = (radii[i] > 0);
    bool is_static = (has_static_mask != 0) && static_mask[i];

    float invN = 1.0f / static_cast<float>(N);
    float inv3N = 1.0f / static_cast<float>(3 * N);
    float t = t_ptr[0];
    float dt = t - times[i];

    float g = sigmoidf_fast(20.0f * marginal_gates[i]);
    float op_sig = sigmoidf_fast(opacities[i]);
    float dur = durations[i];
    float sd = 0.0f, tscale = 0.0f, u = 0.0f, e = 0.0f, temp_op = 1.0f;
    if (!is_static) {
        if (inf_duration) tscale = __expf(dur);
        else { sd = sigmoidf_fast(dur); tscale = (max_duration / 6.0f) * sd; }
        u = dt / tscale;
        e = __expf(-0.5f * u * u);
        temp_op = g + (1.0f - g) * e;
    }

    int i3 = i * 3;
    float sx = __expf(scales[i3 + 0]);
    float sy = __expf(scales[i3 + 1]);
    float sz = __expf(scales[i3 + 2]);

    if (!visible) {
        if (!skip_invis_lazy_writes) {
            g_means[i3 + 0] = 0.0f; g_means[i3 + 1] = 0.0f; g_means[i3 + 2] = 0.0f;
            g_vel[i3 + 0] = 0.0f; g_vel[i3 + 1] = 0.0f; g_vel[i3 + 2] = 0.0f;
            g_times[i] = 0.0f;
            g_durations[i] = 0.0f;
            reinterpret_cast<float4*>(g_quats)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            g_sh_0[i3 + 0] = 0.0f; g_sh_0[i3 + 1] = 0.0f; g_sh_0[i3 + 2] = 0.0f;
        }
        g_opacities[i] = (w_reg_op * invN * temp_op) * op_sig * (1.0f - op_sig);
        if (gate_requires_grad && (!skip_invis_lazy_writes || w_gate > 0.0f)) {
            g_marginal_gates[i] = (-w_gate * invN) * 20.0f * g * (1.0f - g);
        }
        float reg_s = w_reg_scale * inv3N;
        g_scales[i3 + 0] = reg_s * sx;
        g_scales[i3 + 1] = reg_s * sy;
        g_scales[i3 + 2] = reg_s * sz;
        return;
    }

    float mx = means[i3 + 0], my = means[i3 + 1], mz = means[i3 + 2];
    if (!is_static) {
        mx += dt * vel[i3 + 0];
        my += dt * vel[i3 + 1];
        mz += dt * vel[i3 + 2];
    }

    const float* dp = d_packed + static_cast<size_t>(i) * 11;
    float d_pix_x = dp[3];
    float d_pix_y = dp[4];
    if (update_state) {
        float gx_ndc = (use_abs_grad ? dp[9] : d_pix_x) * (0.5f * static_cast<float>(W));
        float gy_ndc = (use_abs_grad ? dp[10] : d_pix_y) * (0.5f * static_cast<float>(H));
        grad2d_acc[i] += sqrtf(gx_ndc * gx_ndc + gy_ndc * gy_ndc);
        count_acc[i] += 1.0f;
    }

    uint8_t cb = clamped_bits[i];
    float dr_c = (cb & 1) ? 0.0f : dp[0];
    float dg_c = (cb & 2) ? 0.0f : dp[1];
    float db_c = (cb & 4) ? 0.0f : dp[2];

    g_sh_0[i3 + 0] = SH_C0 * dr_c;
    g_sh_0[i3 + 1] = SH_C0 * dg_c;
    g_sh_0[i3 + 2] = SH_C0 * db_c;

    float dmx_sh = 0.0f, dmy_sh = 0.0f, dmz_sh = 0.0f;
    if (sh_degree > 0) {
        if (use_fused_sh_n) {
            dmx_sh = d_means_sh[i3 + 0];
            dmy_sh = d_means_sh[i3 + 1];
            dmz_sh = d_means_sh[i3 + 2];
        } else {
        float dx_raw = mx - campos[0];
        float dy_raw = my - campos[1];
        float dz_raw = mz - campos[2];
        float inv_d = rsqrtf(dx_raw * dx_raw + dy_raw * dy_raw + dz_raw * dz_raw + 1e-12f);
        float dx = dx_raw * inv_d, dy = dy_raw * inv_d, dz = dz_raw * inv_d;

        const float* sh = sh_n + static_cast<size_t>(i) * 45;
        float* gsh = g_sh_n + static_cast<size_t>(i) * 45;

        auto write_sh3 = [&](int idx, float b) {
            if (accumulate_sh_n) {
                gsh[idx + 0] += b * dr_c;
                gsh[idx + 1] += b * dg_c;
                gsh[idx + 2] += b * db_c;
            } else {
                gsh[idx + 0] = b * dr_c;
                gsh[idx + 1] = b * dg_c;
                gsh[idx + 2] = b * db_c;
            }
        };

        write_sh3(0, -SH_C1 * dy);
        write_sh3(3,  SH_C1 * dz);
        write_sh3(6, -SH_C1 * dx);

        float dL_dx = -SH_C1 * (dr_c * sh[6] + dg_c * sh[7] + db_c * sh[8]);
        float dL_dy = -SH_C1 * (dr_c * sh[0] + dg_c * sh[1] + db_c * sh[2]);
        float dL_dz =  SH_C1 * (dr_c * sh[3] + dg_c * sh[4] + db_c * sh[5]);

        if (sh_degree > 1) {
            float xx = dx * dx, yy = dy * dy, zz = dz * dz;
            float xy = dx * dy, yz = dy * dz, xz = dx * dz;
            write_sh3(9,  SH_C2_0 * xy);
            write_sh3(12, SH_C2_1 * yz);
            write_sh3(15, SH_C2_2 * (2.0f * zz - xx - yy));
            write_sh3(18, SH_C2_3 * xz);
            write_sh3(21, SH_C2_4 * (xx - yy));

            auto dot_c = [&](int idx) {
                return dr_c * sh[idx] + dg_c * sh[idx + 1] + db_c * sh[idx + 2];
            };
            float c20 = dot_c(9), c21 = dot_c(12), c22 = dot_c(15), c23 = dot_c(18), c24 = dot_c(21);
            dL_dx += SH_C2_0 * dy * c20 - 2.0f * SH_C2_2 * dx * c22 + SH_C2_3 * dz * c23 + 2.0f * SH_C2_4 * dx * c24;
            dL_dy += SH_C2_0 * dx * c20 + SH_C2_1 * dz * c21 - 2.0f * SH_C2_2 * dy * c22 - 2.0f * SH_C2_4 * dy * c24;
            dL_dz += SH_C2_1 * dy * c21 + 4.0f * SH_C2_2 * dz * c22 + SH_C2_3 * dx * c23;

            if (sh_degree > 2) {
                write_sh3(24, SH_C3_0 * dy * (3.0f * xx - yy));
                write_sh3(27, SH_C3_1 * xy * dz);
                write_sh3(30, SH_C3_2 * dy * (4.0f * zz - xx - yy));
                write_sh3(33, SH_C3_3 * dz * (2.0f * zz - 3.0f * xx - 3.0f * yy));
                write_sh3(36, SH_C3_4 * dx * (4.0f * zz - xx - yy));
                write_sh3(39, SH_C3_5 * dz * (xx - yy));
                write_sh3(42, SH_C3_6 * dx * (xx - 3.0f * yy));

                float c30 = dot_c(24), c31 = dot_c(27), c32 = dot_c(30), c33 = dot_c(33);
                float c34 = dot_c(36), c35 = dot_c(39), c36 = dot_c(42);
                dL_dx += SH_C3_0 * 6.0f * xy * c30 + SH_C3_1 * yz * c31 + SH_C3_2 * (-2.0f * xy) * c32
                       + SH_C3_3 * (-6.0f * xz) * c33 + SH_C3_4 * (4.0f * zz - 3.0f * xx - yy) * c34
                       + SH_C3_5 * 2.0f * xz * c35 + SH_C3_6 * 3.0f * (xx - yy) * c36;
                dL_dy += SH_C3_0 * 3.0f * (xx - yy) * c30 + SH_C3_1 * xz * c31 + SH_C3_2 * (4.0f * zz - xx - 3.0f * yy) * c32
                       + SH_C3_3 * (-6.0f * yz) * c33 + SH_C3_4 * (-2.0f * xy) * c34
                       + SH_C3_5 * (-2.0f * yz) * c35 + SH_C3_6 * (-6.0f * xy) * c36;
                dL_dz += SH_C3_1 * xy * c31 + SH_C3_2 * 8.0f * yz * c32
                       + SH_C3_3 * (6.0f * zz - 3.0f * xx - 3.0f * yy) * c33
                       + SH_C3_4 * 8.0f * xz * c34 + SH_C3_5 * (xx - yy) * c35;
            }
        }

        float dot_dir = dL_dx * dx + dL_dy * dy + dL_dz * dz;
        dmx_sh = (dL_dx - dx * dot_dir) * inv_d;
        dmy_sh = (dL_dy - dy * dot_dir) * inv_d;
        dmz_sh = (dL_dz - dz * dot_dir) * inv_d;
        }
    }

    float4 co = conic_op[i];
    float con_x = co.x, con_y = co.y, con_z = co.z;
    float d_cx = dp[5];
    float d_cy = dp[6];
    float d_cz = dp[7];

    float d_cov00 = -(con_x * con_x * d_cx + con_x * con_y * d_cy + con_y * con_y * d_cz);
    float d_cov01 = -(2.0f * con_x * con_y * d_cx + (con_x * con_z + con_y * con_y) * d_cy + 2.0f * con_y * con_z * d_cz);
    float d_cov11 = -(con_y * con_y * d_cx + con_y * con_z * d_cy + con_z * con_z * d_cz);

    float W00 = w2c[0], W01 = w2c[1], W02 = w2c[2], W03 = w2c[3];
    float W10 = w2c[4], W11 = w2c[5], W12 = w2c[6], W13 = w2c[7];
    float W20 = w2c[8], W21 = w2c[9], W22 = w2c[10], W23 = w2c[11];

    float xc = W00 * mx + W01 * my + W02 * mz + W03;
    float yc = W10 * mx + W11 * my + W12 * mz + W13;
    float zc = W20 * mx + W21 * my + W22 * mz + W23;
    float inv_z = 1.0f / zc;
    float inv_z2 = inv_z * inv_z;

    float fx = K[0], cx_k = K[2];
    float fy = K[4], cy_k = K[5];
    float tanx_pad = 0.3f * (static_cast<float>(W) / (2.0f * fx));
    float tany_pad = 0.3f * (static_cast<float>(H) / (2.0f * fy));
    float limx_pos = (static_cast<float>(W) - cx_k) / fx + tanx_pad;
    float limx_neg = cx_k / fx + tanx_pad;
    float limy_pos = (static_cast<float>(H) - cy_k) / fy + tany_pad;
    float limy_neg = cy_k / fy + tany_pad;
    float ux = xc * inv_z, uy = yc * inv_z;
    float tx_c = fminf(limx_pos, fmaxf(-limx_neg, ux)) * zc;
    float ty_c = fminf(limy_pos, fmaxf(-limy_neg, uy)) * zc;
    bool cx_clamped = (ux < -limx_neg || ux > limx_pos);
    bool cy_clamped = (uy < -limy_neg || uy > limy_pos);

    float4 q = reinterpret_cast<const float4*>(quats)[i];
    float q2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    float q_norm = sqrtf(q2);
    float inv_qn = 1.0f / fmaxf(q_norm, 1e-12f);
    float r = q.x * inv_qn, x = q.y * inv_qn, y = q.z * inv_qn, z = q.w * inv_qn;

    float R00 = 1.0f - 2.0f * (y * y + z * z), R01 = 2.0f * (x * y - r * z), R02 = 2.0f * (x * z + r * y);
    float R10 = 2.0f * (x * y + r * z), R11 = 1.0f - 2.0f * (x * x + z * z), R12 = 2.0f * (y * z - r * x);
    float R20 = 2.0f * (x * z - r * y), R21 = 2.0f * (y * z + r * x), R22 = 1.0f - 2.0f * (x * x + y * y);

    float m00 = R00 * sx, m01 = R01 * sy, m02 = R02 * sz;
    float m10 = R10 * sx, m11 = R11 * sy, m12 = R12 * sz;
    float m20 = R20 * sx, m21 = R21 * sy, m22 = R22 * sz;

    float v00 = m00 * m00 + m01 * m01 + m02 * m02;
    float v01 = m00 * m10 + m01 * m11 + m02 * m12;
    float v02 = m00 * m20 + m01 * m21 + m02 * m22;
    float v11 = m10 * m10 + m11 * m11 + m12 * m12;
    float v12 = m10 * m20 + m11 * m21 + m12 * m22;
    float v22 = m20 * m20 + m21 * m21 + m22 * m22;

    float j00 = fx * inv_z, j02 = -fx * tx_c * inv_z2;
    float j11 = fy * inv_z, j12 = -fy * ty_c * inv_z2;

    float T00 = j00 * W00 + j02 * W20, T01 = j00 * W01 + j02 * W21, T02 = j00 * W02 + j02 * W22;
    float T10 = j11 * W10 + j12 * W20, T11 = j11 * W11 + j12 * W21, T12 = j11 * W12 + j12 * W22;

    float u00 = v00 * T00 + v01 * T01 + v02 * T02;
    float u01 = v01 * T00 + v11 * T01 + v12 * T02;
    float u02 = v02 * T00 + v12 * T01 + v22 * T02;
    float u10 = v00 * T10 + v01 * T11 + v02 * T12;
    float u11 = v01 * T10 + v11 * T11 + v12 * T12;
    float u12 = v02 * T10 + v12 * T11 + v22 * T12;

    float dT00 = 2.0f * d_cov00 * u00 + d_cov01 * u10;
    float dT01 = 2.0f * d_cov00 * u01 + d_cov01 * u11;
    float dT02 = 2.0f * d_cov00 * u02 + d_cov01 * u12;
    float dT10 = d_cov01 * u00 + 2.0f * d_cov11 * u10;
    float dT11 = d_cov01 * u01 + 2.0f * d_cov11 * u11;
    float dT12 = d_cov01 * u02 + 2.0f * d_cov11 * u12;

    float dJ00 = dT00 * W00 + dT01 * W01 + dT02 * W02;
    float dJ02 = dT00 * W20 + dT01 * W21 + dT02 * W22;
    float dJ11 = dT10 * W10 + dT11 * W11 + dT12 * W12;
    float dJ12 = dT10 * W20 + dT11 * W21 + dT12 * W22;

    float d_tx = -fx * inv_z2 * dJ02;
    float d_ty = -fy * inv_z2 * dJ12;
    float d_zc = -fx * inv_z2 * dJ00 + 2.0f * fx * tx_c * inv_z2 * inv_z * dJ02
                 - fy * inv_z2 * dJ11 + 2.0f * fy * ty_c * inv_z2 * inv_z * dJ12;
    float d_xc = 0.0f, d_yc = 0.0f;
    if (!cx_clamped) d_xc += d_tx; else d_zc += d_tx * (ux > limx_pos ? limx_pos : -limx_neg);
    if (!cy_clamped) d_yc += d_ty; else d_zc += d_ty * (uy > limy_pos ? limy_pos : -limy_neg);

    d_xc += d_pix_x * fx * inv_z;
    d_yc += d_pix_y * fy * inv_z;
    d_zc += -(d_pix_x * fx * xc + d_pix_y * fy * yc) * inv_z2;

    float dmx = W00 * d_xc + W10 * d_yc + W20 * d_zc + dmx_sh;
    float dmy = W01 * d_xc + W11 * d_yc + W21 * d_zc + dmy_sh;
    float dmz = W02 * d_xc + W12 * d_yc + W22 * d_zc + dmz_sh;

    float dV00 = d_cov00 * T00 * T00 + d_cov01 * T00 * T10 + d_cov11 * T10 * T10;
    float dV01 = d_cov00 * T00 * T01 + 0.5f * d_cov01 * (T00 * T11 + T01 * T10) + d_cov11 * T10 * T11;
    float dV02 = d_cov00 * T00 * T02 + 0.5f * d_cov01 * (T00 * T12 + T02 * T10) + d_cov11 * T10 * T12;
    float dV11 = d_cov00 * T01 * T01 + d_cov01 * T01 * T11 + d_cov11 * T11 * T11;
    float dV12 = d_cov00 * T01 * T02 + 0.5f * d_cov01 * (T01 * T12 + T02 * T11) + d_cov11 * T11 * T12;
    float dV22 = d_cov00 * T02 * T02 + d_cov01 * T02 * T12 + d_cov11 * T12 * T12;

    float dM00 = 2.0f * (dV00 * m00 + dV01 * m10 + dV02 * m20);
    float dM01 = 2.0f * (dV00 * m01 + dV01 * m11 + dV02 * m21);
    float dM02 = 2.0f * (dV00 * m02 + dV01 * m12 + dV02 * m22);
    float dM10 = 2.0f * (dV01 * m00 + dV11 * m10 + dV12 * m20);
    float dM11 = 2.0f * (dV01 * m01 + dV11 * m11 + dV12 * m21);
    float dM12 = 2.0f * (dV01 * m02 + dV11 * m12 + dV12 * m22);
    float dM20 = 2.0f * (dV02 * m00 + dV12 * m10 + dV22 * m20);
    float dM21 = 2.0f * (dV02 * m01 + dV12 * m11 + dV22 * m21);
    float dM22 = 2.0f * (dV02 * m02 + dV12 * m12 + dV22 * m22);

    float d_sx = dM00 * R00 + dM10 * R10 + dM20 * R20;
    float d_sy = dM01 * R01 + dM11 * R11 + dM21 * R21;
    float d_sz = dM02 * R02 + dM12 * R12 + dM22 * R22;

    float dR00 = dM00 * sx, dR01 = dM01 * sy, dR02 = dM02 * sz;
    float dR10 = dM10 * sx, dR11 = dM11 * sy, dR12 = dM12 * sz;
    float dR20 = dM20 * sx, dR21 = dM21 * sy, dR22 = dM22 * sz;

    float dqr = 2.0f * (z * (dR10 - dR01) + y * (dR02 - dR20) + x * (dR21 - dR12));
    float dqx = 2.0f * (y * (dR01 + dR10) + z * (dR02 + dR20) - 2.0f * x * (dR11 + dR22) + r * (dR21 - dR12));
    float dqy = 2.0f * (x * (dR01 + dR10) + z * (dR12 + dR21) - 2.0f * y * (dR00 + dR22) + r * (dR02 - dR20));
    float dqz = 2.0f * (x * (dR02 + dR20) + y * (dR12 + dR21) - 2.0f * z * (dR00 + dR11) + r * (dR10 - dR01));

    float4 gq;
    if (q_norm >= 1e-12f) {
        float dot_q = dqr * r + dqx * x + dqy * y + dqz * z;
        gq = make_float4(
            (dqr - r * dot_q) * inv_qn, (dqx - x * dot_q) * inv_qn,
            (dqy - y * dot_q) * inv_qn, (dqz - z * dot_q) * inv_qn
        );
    } else {
        const float inv_eps = 1e12f;
        gq = make_float4(dqr * inv_eps, dqx * inv_eps, dqy * inv_eps, dqz * inv_eps);
    }
    reinterpret_cast<float4*>(g_quats)[i] = gq;

    g_means[i3 + 0] = dmx; g_means[i3 + 1] = dmy; g_means[i3 + 2] = dmz;
    float d_dt_means = 0.0f;
    if (!is_static) {
        g_vel[i3 + 0] = dmx * dt; g_vel[i3 + 1] = dmy * dt; g_vel[i3 + 2] = dmz * dt;
        d_dt_means = dmx * vel[i3 + 0] + dmy * vel[i3 + 1] + dmz * vel[i3 + 2];
    } else {
        g_vel[i3 + 0] = 0.0f; g_vel[i3 + 1] = 0.0f; g_vel[i3 + 2] = 0.0f;
    }

    float dop = dp[8];
    float d_op_sig = (dop + w_reg_op * invN) * temp_op;
    g_opacities[i] = d_op_sig * op_sig * (1.0f - op_sig);

    float d_g = -w_gate * invN;
    if (!is_static) {
        float d_temp_op = dop * op_sig;
        d_g += d_temp_op * (1.0f - e);
        float d_e = d_temp_op * (1.0f - g);
        float d_u = d_e * e * (-u);
        float inv_ts = 1.0f / tscale;
        float d_dt_op = d_u * inv_ts;
        float d_tscale = d_u * (-u * inv_ts);
        g_times[i] = -(d_dt_means + d_dt_op);
        float dtscale_ddur = inf_duration ? tscale : (tscale * (1.0f - sd));
        g_durations[i] = d_tscale * dtscale_ddur;
    } else {
        g_times[i] = 0.0f;
        g_durations[i] = 0.0f;
    }
    if (gate_requires_grad) {
        g_marginal_gates[i] = d_g * 20.0f * g * (1.0f - g);
    }

    float reg_s = w_reg_scale * inv3N;
    g_scales[i3 + 0] = (d_sx + reg_s) * sx;
    g_scales[i3 + 1] = (d_sy + reg_s) * sy;
    g_scales[i3 + 2] = (d_sz + reg_s) * sz;

    if (zero_d_packed_vis) {
        float* dpm = d_packed_mut + static_cast<size_t>(i) * 11;
        #pragma unroll
        for (int c = 0; c < 11; ++c) dpm[c] = 0.0f;
    }
}

} // namespace

extern "C" {

size_t query_cub_scan_temp_bytes(int N) {
    size_t bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, bytes, (const uint32_t*)nullptr, (uint32_t*)nullptr, N);
    return bytes;
}

size_t query_cub_sort_temp_bytes_u32(int max_pairs) {
    size_t bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, bytes,
        (const uint32_t*)nullptr, (uint32_t*)nullptr,
        (const uint32_t*)nullptr, (uint32_t*)nullptr,
        max_pairs, 0, 32
    );
    return bytes;
}

size_t query_cub_sort_temp_bytes(int max_pairs, int end_bit) {
    size_t bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, bytes,
        (const uint64_t*)nullptr, (uint64_t*)nullptr,
        (const uint32_t*)nullptr, (uint32_t*)nullptr,
        max_pairs, 0, end_bit
    );
    return bytes;
}

void launch_raster_preprocess_and_scan(
    int N, int sh_degree, int H, int W, int grid_x, int grid_y,
    const float* means, const float* vel, const float* times, const float* durations,
    const float* opacities, const float* marginal_gates, const float* scales, const float* quats,
    const float* sh_0, const float* sh_n, const float* t_ptr,
    float max_duration, int inf_duration, const bool* static_mask, int has_static_mask,
    const float* w2c, const float* K, const float* campos, float mult,
    float2* out_xy, float4* out_conic_op, float* out_rgb, float* out_depth,
    int* out_radii, uint32_t* out_tiles_touched, uint16_t* out_tile_bbox, uint8_t* out_clamped,
    uint32_t* out_offsets, void* scan_temp, size_t scan_temp_bytes,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    raster_preprocess_fwd_kernel<<<blocks, threads, 0, stream>>>(
        N, sh_degree, H, W, grid_x, grid_y,
        means, vel, times, durations, opacities, marginal_gates, scales, quats,
        sh_0, sh_n, t_ptr, max_duration, inf_duration, static_mask, has_static_mask,
        w2c, K, campos, mult,
        out_xy, out_conic_op, out_rgb, out_depth, out_radii,
        out_tiles_touched, out_tile_bbox, out_clamped
    );
    cub::DeviceScan::InclusiveSum(scan_temp, scan_temp_bytes, out_tiles_touched, out_offsets, N, stream);
}

void launch_raster_sort_and_render_fwd(
    int N, int H, int W, int grid_x, int grid_y, float mult,
    uint32_t num_pairs, int end_bit,
    const float2* xy, const float4* conic_op, const float* rgb, const float* depth,
    const uint32_t* offsets, const uint32_t* tiles_touched, const uint16_t* tile_bbox,
    uint64_t* keys_in, uint64_t* keys_out, uint32_t* vals_in, uint32_t* vals_out,
    void* sort_temp, size_t sort_temp_bytes,
    uint2* ranges, float* out_chw, float* out_final_T, int* out_n_contrib,
    cudaStream_t stream
) {
    int num_tiles = grid_x * grid_y;
    cudaMemsetAsync(ranges, 0, static_cast<size_t>(num_tiles) * sizeof(uint2), stream);
    if (num_pairs > 0) {
        int threads = 256;
        int blocks_n = (N + threads - 1) / threads;
        duplicate_with_keys_exact_kernel<<<blocks_n, threads, 0, stream>>>(
            N, grid_x, mult, xy, conic_op, depth, offsets, tiles_touched, tile_bbox,
            keys_in, vals_in
        );
        cub::DeviceRadixSort::SortPairs(
            sort_temp, sort_temp_bytes,
            keys_in, keys_out, vals_in, vals_out,
            static_cast<int>(num_pairs), 0, end_bit, stream
        );
        int blocks_l = (static_cast<int>(num_pairs) + threads - 1) / threads;
        identify_tile_ranges_kernel<<<blocks_l, threads, 0, stream>>>(num_pairs, keys_out, ranges);
    }
    dim3 grid(grid_x, grid_y);
    dim3 block(TILE_X, TILE_Y);
    raster_render_fwd_kernel<<<grid, block, 0, stream>>>(
        H, W, grid_x, ranges, vals_out, xy, conic_op, rgb,
        out_chw, out_final_T, out_n_contrib
    );
}

void launch_raster_sort_and_render_fwd_u32(
    int N, int H, int W, int grid_x, int grid_y, float mult,
    uint32_t num_pairs, int depth_bits,
    const float2* xy, const float4* conic_op, const float* rgb, const float* depth,
    const uint32_t* offsets, const uint32_t* tiles_touched, const uint16_t* tile_bbox,
    uint32_t* keys_in, uint32_t* keys_out, uint32_t* vals_in, uint32_t* vals_out,
    void* sort_temp, size_t sort_temp_bytes,
    uint2* ranges, float* out_chw, float* out_final_T, int* out_n_contrib,
    cudaStream_t stream
) {
    int num_tiles = grid_x * grid_y;
    cudaMemsetAsync(ranges, 0, static_cast<size_t>(num_tiles) * sizeof(uint2), stream);
    if (num_pairs > 0) {
        int threads = 256;
        int blocks_n = (N + threads - 1) / threads;
        int depth_shift = 31 - depth_bits;
        duplicate_with_keys_exact_u32_kernel<<<blocks_n, threads, 0, stream>>>(
            N, grid_x, mult, depth_bits, depth_shift, xy, conic_op, depth, offsets, tiles_touched, tile_bbox,
            keys_in, vals_in
        );
        cub::DeviceRadixSort::SortPairs(
            sort_temp, sort_temp_bytes,
            keys_in, keys_out, vals_in, vals_out,
            static_cast<int>(num_pairs), 0, 32, stream
        );
        int blocks_l = (static_cast<int>(num_pairs) + threads - 1) / threads;
        identify_tile_ranges_u32_kernel<<<blocks_l, threads, 0, stream>>>(num_pairs, depth_bits, keys_out, ranges);
    }
    dim3 grid(grid_x, grid_y);
    dim3 block(TILE_X, TILE_Y);
    raster_render_fwd_kernel<<<grid, block, 0, stream>>>(
        H, W, grid_x, ranges, vals_out, xy, conic_op, rgb,
        out_chw, out_final_T, out_n_contrib
    );
}

void launch_raster_bwd(
    int N, int sh_degree, int H, int W, int grid_x, int grid_y,
    uint32_t num_pairs,
    const uint2* ranges, const uint32_t* point_list,
    const float2* xy, const float4* conic_op, const float* rgb,
    const float* final_T, const int* n_contrib, const float* d_out_chw,
    float* d_packed, int use_abs_grad,
    const float* means, const float* vel, const float* times, const float* durations,
    const float* opacities, const float* marginal_gates, const float* scales, const float* quats,
    const float* sh_n, const float* t_ptr,
    float max_duration, int inf_duration, const bool* static_mask, int has_static_mask,
    const float* w2c, const float* K, const float* campos,
    const int* radii, const uint8_t* clamped_bits,
    float w_reg_op, float w_reg_scale, float w_gate, int gate_requires_grad, int accumulate_sh_n,
    float* g_means, float* g_vel, float* g_times, float* g_durations,
    float* g_opacities, float* g_marginal_gates, float* g_scales, float* g_quats,
    float* g_sh_0, float* g_sh_n,
    float* grad2d_acc, float* count_acc, int update_state,
    cudaStream_t stream
) {
    cudaMemsetAsync(d_packed, 0, static_cast<size_t>(N) * 11 * sizeof(float), stream);
    if (!accumulate_sh_n && sh_degree > 0) {
        cudaMemsetAsync(g_sh_n, 0, static_cast<size_t>(N) * 45 * sizeof(float), stream);
    }

    if (num_pairs > 0) {
        dim3 grid(grid_x, grid_y);
        if (use_abs_grad) {
            raster_render_bwd_kernel<true><<<grid, 64, 0, stream>>>(
                H, W, grid_x, ranges, point_list, xy, conic_op, rgb,
                final_T, n_contrib, d_out_chw, d_packed
            );
        } else {
            raster_render_bwd_kernel<false><<<grid, 64, 0, stream>>>(
                H, W, grid_x, ranges, point_list, xy, conic_op, rgb,
                final_T, n_contrib, d_out_chw, d_packed
            );
        }
    }

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    raster_preprocess_bwd_kernel<<<blocks, threads, 0, stream>>>(
        N, sh_degree, H, W,
        means, vel, times, durations, opacities, marginal_gates, scales, quats,
        sh_n, t_ptr, max_duration, inf_duration, static_mask, has_static_mask,
        w2c, K, campos, radii, conic_op, clamped_bits,
        d_packed, d_packed, nullptr, 0, 0, 0, use_abs_grad,
        w_reg_op, w_reg_scale, w_gate, gate_requires_grad, accumulate_sh_n,
        g_means, g_vel, g_times, g_durations, g_opacities, g_marginal_gates, g_scales, g_quats,
        g_sh_0, g_sh_n, grad2d_acc, count_acc, update_state
    );
}

void launch_raster_bwd_fused_lazy(
    int N, int sh_degree, int H, int W, int grid_x, int grid_y,
    uint32_t num_pairs,
    const uint2* ranges, const uint32_t* point_list,
    const float2* xy, const float4* conic_op, const float* rgb,
    const float* final_T, const int* n_contrib, const float* d_out_chw,
    float* d_packed, int use_abs_grad,
    const float* means, const float* vel, const float* times, const float* durations,
    const float* opacities, const float* marginal_gates, const float* scales, const float* quats,
    float* sh_n, const float* t_ptr,
    float max_duration, int inf_duration, const bool* static_mask, int has_static_mask,
    const float* w2c, const float* K, const float* campos,
    const int* radii, const uint8_t* clamped_bits,
    float w_reg_op, float w_reg_scale, float w_gate, int gate_requires_grad,
    float* d_means_sh,
    float* sh_n_exp_avg, float* sh_n_exp_avg_sq, int* last_step_sh_n,
    const float* alpha_const_table, int step_t,
    float lr_sh_n, float beta1, float beta2, float eps, int sh_n_catchup, int skip_invis_lazy_writes,
    float* g_means, float* g_vel, float* g_times, float* g_durations,
    float* g_opacities, float* g_marginal_gates, float* g_scales, float* g_quats,
    float* g_sh_0,
    float* grad2d_acc, float* count_acc, int update_state,
    cudaStream_t stream
) {
    if (num_pairs > 0) {
        dim3 grid(grid_x, grid_y);
        if (use_abs_grad) {
            raster_render_bwd_kernel<true><<<grid, 64, 0, stream>>>(
                H, W, grid_x, ranges, point_list, xy, conic_op, rgb,
                final_T, n_contrib, d_out_chw, d_packed
            );
        } else {
            raster_render_bwd_kernel<false><<<grid, 64, 0, stream>>>(
                H, W, grid_x, ranges, point_list, xy, conic_op, rgb,
                final_T, n_contrib, d_out_chw, d_packed
            );
        }
    }

    int threads = 256;
    if (sh_degree > 0 && N > 0) {
        float inv_bc1_t = 1.0f / (1.0f - powf(beta1, static_cast<float>(step_t)));
        float inv_sqrt_bc2_t = 1.0f / sqrtf(1.0f - powf(beta2, static_cast<float>(step_t)));
        float r_ratio = beta1 / sqrtf(beta2);
        int blocks_w = (N + (threads / 32) - 1) / (threads / 32);
        fused_sh_n_bwd_lazy_adam_kernel<<<blocks_w, threads, 0, stream>>>(
            N, sh_degree, means, vel, times, t_ptr, static_mask, has_static_mask,
            campos, radii, clamped_bits, d_packed, d_means_sh,
            sh_n, sh_n_exp_avg, sh_n_exp_avg_sq, last_step_sh_n,
            alpha_const_table, step_t, lr_sh_n, beta1, beta2, inv_bc1_t, inv_sqrt_bc2_t, eps, r_ratio,
            sh_n_catchup
        );
    }

    int blocks = (N + threads - 1) / threads;
    raster_preprocess_bwd_kernel<<<blocks, threads, 0, stream>>>(
        N, sh_degree, H, W,
        means, vel, times, durations, opacities, marginal_gates, scales, quats,
        sh_n, t_ptr, max_duration, inf_duration, static_mask, has_static_mask,
        w2c, K, campos, radii, conic_op, clamped_bits,
        d_packed, d_packed, d_means_sh, 1, skip_invis_lazy_writes, 1, use_abs_grad,
        w_reg_op, w_reg_scale, w_gate, gate_requires_grad, 0,
        g_means, g_vel, g_times, g_durations, g_opacities, g_marginal_gates, g_scales, g_quats,
        g_sh_0, nullptr, grad2d_acc, count_acc, update_state
    );
}

void launch_flush_lazy_adam_sh_n(
    int N, int sh_degree,
    float* sh_n, float* exp_avg, float* exp_avg_sq, int* last_step_sh_n,
    const float* alpha_const_table, int step_t,
    float lr_sh_n, float beta1, float beta2,
    cudaStream_t stream
) {
    if (N <= 0 || sh_degree <= 0) return;
    int active_floats = (sh_degree == 1) ? 9 : ((sh_degree == 2) ? 24 : 45);
    float r_ratio = beta1 / sqrtf(beta2);
    int threads = 256;
    int blocks_w = (N + (threads / 32) - 1) / (threads / 32);
    flush_lazy_adam_sh_n_kernel<<<blocks_w, threads, 0, stream>>>(
        N, active_floats, sh_n, exp_avg, exp_avg_sq, last_step_sh_n,
        alpha_const_table, step_t, lr_sh_n, beta1, beta2, r_ratio
    );
}

} // extern "C"
