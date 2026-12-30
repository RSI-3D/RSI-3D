#include "fastgs_common.cuh"

// Coalesced SOA layout for shs: shape (3*M, P), index = k * P + idx
__device__ __forceinline__ float3 computeColorFromSHFwdSOA(
    int idx, int P, int deg,
    float3 pos, float3 campos,
    const float* __restrict__ dc,
    const float* __restrict__ shs,
    uint8_t* __restrict__ clamped)
{
    float3 dir = f3_sub(pos, campos);
    float inv_len = rsqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
    float x = dir.x * inv_len;
    float y = dir.y * inv_len;
    float z = dir.z * inv_len;

    const float* dcp = dc + idx * 3;
    float r = SH_C0 * dcp[0];
    float g = SH_C0 * dcp[1];
    float b = SH_C0 * dcp[2];

    if (deg > 0) {
        const size_t pP = (size_t)P;
        const float* s = shs + idx;
        float c0 = -SH_C1 * y;
        float c1 =  SH_C1 * z;
        float c2 = -SH_C1 * x;
        r += c0 * s[0 * pP] + c1 * s[3 * pP] + c2 * s[6 * pP];
        g += c0 * s[1 * pP] + c1 * s[4 * pP] + c2 * s[7 * pP];
        b += c0 * s[2 * pP] + c1 * s[5 * pP] + c2 * s[8 * pP];

        if (deg > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            float c3 = SH_C2[0] * xy;
            float c4 = SH_C2[1] * yz;
            float c5 = SH_C2[2] * (2.0f * zz - xx - yy);
            float c6 = SH_C2[3] * xz;
            float c7 = SH_C2[4] * (xx - yy);
            r += c3 * s[9  * pP] + c4 * s[12 * pP] + c5 * s[15 * pP] + c6 * s[18 * pP] + c7 * s[21 * pP];
            g += c3 * s[10 * pP] + c4 * s[13 * pP] + c5 * s[16 * pP] + c6 * s[19 * pP] + c7 * s[22 * pP];
            b += c3 * s[11 * pP] + c4 * s[14 * pP] + c5 * s[17 * pP] + c6 * s[20 * pP] + c7 * s[23 * pP];

            if (deg > 2) {
                float c8  = SH_C3[0] * y * (3.0f * xx - yy);
                float c9  = SH_C3[1] * xy * z;
                float c10 = SH_C3[2] * y * (4.0f * zz - xx - yy);
                float c11 = SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
                float c12 = SH_C3[4] * x * (4.0f * zz - xx - yy);
                float c13 = SH_C3[5] * z * (xx - yy);
                float c14 = SH_C3[6] * x * (xx - 3.0f * yy);
                r += c8 * s[24 * pP] + c9 * s[27 * pP] + c10 * s[30 * pP] + c11 * s[33 * pP] + c12 * s[36 * pP] + c13 * s[39 * pP] + c14 * s[42 * pP];
                g += c8 * s[25 * pP] + c9 * s[28 * pP] + c10 * s[31 * pP] + c11 * s[34 * pP] + c12 * s[37 * pP] + c13 * s[40 * pP] + c14 * s[43 * pP];
                b += c8 * s[26 * pP] + c9 * s[29 * pP] + c10 * s[32 * pP] + c11 * s[35 * pP] + c12 * s[38 * pP] + c13 * s[41 * pP] + c14 * s[44 * pP];
            }
        }
    }
    r += 0.5f; g += 0.5f; b += 0.5f;
    uint8_t mask = (r < 0.0f ? 1 : 0) | (g < 0.0f ? 2 : 0) | (b < 0.0f ? 4 : 0);
    clamped[idx] = mask;
    return { fmaxf(r, 0.0f), fmaxf(g, 0.0f), fmaxf(b, 0.0f) };
}

__global__ void preprocessForwardCUDA(
    int P, int D, int M,
    const float* __restrict__ orig_points,
    const float* __restrict__ scales_raw,
    const float scale_modifier,
    const float* __restrict__ rotations_raw,
    const float* __restrict__ opacities_raw,
    const float* __restrict__ dc,
    const float* __restrict__ shs,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ cam_pos,
    const float mult,
    int W_full, int H_full,
    int crop_x0, int crop_y0,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    int* __restrict__ radii,
    float2* __restrict__ points_xy_image,
    float* __restrict__ depths,
    float* __restrict__ cov3Ds,
    float* __restrict__ rgb,
    float4* __restrict__ conic_opacity,
    uint8_t* __restrict__ clamped,
    dim3 grid,
    uint32_t* __restrict__ tiles_touched,
    uint64_t* __restrict__ tile_rects)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    radii[idx] = 0;
    tiles_touched[idx] = 0;

    float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
    float3 p_view = transformPoint4x3(p_orig, viewmatrix);
    if (p_view.z <= 0.2f) return;

    float opacity = fast_sigmoid(opacities_raw[idx]);
    if (opacity <= (1.0f / 255.0f)) return;

    // Fused exp(scales_raw) and normalize(rotations_raw) -> cov3D
    float sx = scale_modifier * __expf(scales_raw[3 * idx + 0]);
    float sy = scale_modifier * __expf(scales_raw[3 * idx + 1]);
    float sz = scale_modifier * __expf(scales_raw[3 * idx + 2]);

    float4 qraw = reinterpret_cast<const float4*>(rotations_raw)[idx];
    float qinv = rsqrtf(fmaxf(qraw.x * qraw.x + qraw.y * qraw.y + qraw.z * qraw.z + qraw.w * qraw.w, 1e-24f));
    float qr = qraw.x * qinv, qx = qraw.y * qinv, qy = qraw.z * qinv, qz = qraw.w * qinv;

    float r00 = 1.f - 2.f * (qy * qy + qz * qz);
    float r01 = 2.f * (qx * qy - qr * qz);
    float r02 = 2.f * (qx * qz + qr * qy);
    float r10 = 2.f * (qx * qy + qr * qz);
    float r11 = 1.f - 2.f * (qx * qx + qz * qz);
    float r12 = 2.f * (qy * qz - qr * qx);
    float r20 = 2.f * (qx * qz - qr * qy);
    float r21 = 2.f * (qy * qz + qr * qx);
    float r22 = 1.f - 2.f * (qx * qx + qy * qy);

    float m00 = sx * r00, m01 = sy * r01, m02 = sz * r02;
    float m10 = sx * r10, m11 = sy * r11, m12 = sz * r12;
    float m20 = sx * r20, m21 = sy * r21, m22 = sz * r22;

    float v00 = m00 * m00 + m01 * m01 + m02 * m02;
    float v01 = m00 * m10 + m01 * m11 + m02 * m12;
    float v02 = m00 * m20 + m01 * m21 + m02 * m22;
    float v11 = m10 * m10 + m11 * m11 + m12 * m12;
    float v12 = m10 * m20 + m11 * m21 + m12 * m22;
    float v22 = m20 * m20 + m21 * m21 + m22 * m22;

    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    float inv_tz = 1.0f / p_view.z;
    float tx = fminf(limx, fmaxf(-limx, p_view.x * inv_tz)) * p_view.z;
    float ty = fminf(limy, fmaxf(-limy, p_view.y * inv_tz)) * p_view.z;

    float j00 = focal_x * inv_tz;
    float j02 = -focal_x * tx * inv_tz * inv_tz;
    float j11 = focal_y * inv_tz;
    float j12 = -focal_y * ty * inv_tz * inv_tz;

    float t00 = viewmatrix[0] * j00 + viewmatrix[2]  * j02;
    float t01 = viewmatrix[4] * j00 + viewmatrix[6]  * j02;
    float t02 = viewmatrix[8] * j00 + viewmatrix[10] * j02;
    float t10 = viewmatrix[1] * j11 + viewmatrix[2]  * j12;
    float t11 = viewmatrix[5] * j11 + viewmatrix[6]  * j12;
    float t12 = viewmatrix[9] * j11 + viewmatrix[10] * j12;

    float u00 = v00 * t00 + v01 * t01 + v02 * t02;
    float u01 = v01 * t00 + v11 * t01 + v12 * t02;
    float u02 = v02 * t00 + v12 * t01 + v22 * t02;

    float u10 = v00 * t10 + v01 * t11 + v02 * t12;
    float u11 = v01 * t10 + v11 * t11 + v12 * t12;
    float u12 = v02 * t10 + v12 * t11 + v22 * t12;

    float cov_x = t00 * u00 + t01 * u01 + t02 * u02 + 0.3f;
    float cov_y = t00 * u10 + t01 * u11 + t02 * u12;
    float cov_z = t10 * u10 + t11 * u11 + t12 * u12 + 0.3f;

    float det = cov_x * cov_z - cov_y * cov_y;
    if (det <= 0.0f) return;
    float det_inv = 1.0f / det;
    float4 con_o = { cov_z * det_inv, -cov_y * det_inv, cov_x * det_inv, opacity };

    float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    float p_w = 1.0f / (p_hom.w + 1e-7f);
    float2 point_image = {
        ndc2Pix(p_hom.x * p_w, W_full) - (float)crop_x0,
        ndc2Pix(p_hom.y * p_w, H_full) - (float)crop_y0
    };

    uint64_t rpack = 0;
    uint32_t tiles_count = duplicateToTilesTouched(point_image, con_o, grid, mult, 0, 0, 0.0f, nullptr, nullptr, &rpack);
    if (tiles_count == 0) return;

    float mid = 0.5f * (cov_x + cov_z);
    float disc_eig = sqrtf(fmaxf(0.1f, mid * mid - det));
    float my_radius = ceilf(3.0f * sqrtf(mid + disc_eig));

    // Only write cov3D and compute SH for Gaussians overlapping the active viewport/crop!
    float* c3d = cov3Ds + (size_t)idx * 6;
    c3d[0] = v00; c3d[1] = v01; c3d[2] = v02;
    c3d[3] = v11; c3d[4] = v12; c3d[5] = v22;

    float3 cpos = { cam_pos[0], cam_pos[1], cam_pos[2] };
    float3 col = computeColorFromSHFwdSOA(idx, P, D, p_orig, cpos, dc, shs, clamped);
    rgb[idx * 3 + 0] = col.x;
    rgb[idx * 3 + 1] = col.y;
    rgb[idx * 3 + 2] = col.z;

    depths[idx] = p_view.z;
    radii[idx] = (int)my_radius;
    points_xy_image[idx] = point_image;
    conic_opacity[idx] = con_o;
    tiles_touched[idx] = tiles_count;
    tile_rects[idx] = rpack;
}

__global__ void duplicateWithKeysCUDA(
    int P, float mult,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const uint32_t* __restrict__ offsets,
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ vals_unsorted,
    const float4* __restrict__ con_o,
    const uint32_t* __restrict__ tiles_touched,
    const uint64_t* __restrict__ tile_rects,
    dim3 grid)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;
    uint32_t tc = tiles_touched[idx];
    if (tc == 0) return;

    uint32_t off = (idx == 0) ? 0u : offsets[idx - 1];
    uint64_t rp = tile_rects[idx];
    int x0 = (int)(rp & 0xFFFFu);
    int y0 = (int)((rp >> 16) & 0xFFFFu);
    int x1 = (int)((rp >> 32) & 0xFFFFu);
    int y1 = (int)((rp >> 48) & 0xFFFFu);
    if ((uint32_t)((x1 - x0) * (y1 - y0)) == tc) {
        // Fast path (~85-90% of Gaussians): exact 64-bit key emit with zero SNUGBOX recomputation!
        uint32_t depth_bits = __float_as_uint(depths[idx]);
        for (int y = y0; y < y1; ++y) {
            uint64_t row_base = (uint64_t)y * (uint64_t)grid.x;
            for (int x = x0; x < x1; ++x) {
                keys_unsorted[off] = ((row_base + (uint64_t)x) << 32) | (uint64_t)depth_bits;
                vals_unsorted[off] = (uint32_t)idx;
                off++;
            }
        }
    } else {
        duplicateToTilesTouched(
            points_xy[idx], con_o[idx], grid, mult,
            (uint32_t)idx, off, depths[idx],
            keys_unsorted, vals_unsorted);
    }
}

__global__ void identifyTileRangesCUDA(int L, const uint64_t* __restrict__ keys_sorted, uint2* __restrict__ ranges) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    uint32_t currtile = (uint32_t)(keys_sorted[idx] >> 32);
    if (idx == 0) {
        ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = (uint32_t)(keys_sorted[idx - 1] >> 32);
        if (currtile != prevtile) {
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1) {
        ranges[currtile].y = L;
    }
}

__global__ void perTileBucketCountCUDA(int num_tiles, const uint2* __restrict__ ranges, uint32_t* __restrict__ bucket_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_tiles) return;
    uint2 r = ranges[idx];
    bucket_count[idx] = (r.y - r.x + 31u) >> 5;
}

// Coalesced SOA backward SH helper: streams 1 SH coefficient (3 floats) at a time with 100% coalesced loads/stores!
template <bool COMPUTE_POS_GRAD>
__device__ __forceinline__ void shCoeffBwd(
    const float* __restrict__ s, float* __restrict__ gs, size_t pP,
    int k0, float weight, float3 dRGB_sh,
    float wx, float wy, float wz,
    float3& dRGBdx, float3& dRGBdy, float3& dRGBdz)
{
    gs[(size_t)(k0 + 0) * pP] += weight * dRGB_sh.x;
    gs[(size_t)(k0 + 1) * pP] += weight * dRGB_sh.y;
    gs[(size_t)(k0 + 2) * pP] += weight * dRGB_sh.z;
    if constexpr (COMPUTE_POS_GRAD) {
        float r = s[(size_t)(k0 + 0) * pP];
        float g = s[(size_t)(k0 + 1) * pP];
        float b = s[(size_t)(k0 + 2) * pP];
        if (wx != 0.0f) { dRGBdx.x += wx * r; dRGBdx.y += wx * g; dRGBdx.z += wx * b; }
        if (wy != 0.0f) { dRGBdy.x += wy * r; dRGBdy.y += wy * g; dRGBdy.z += wy * b; }
        if (wz != 0.0f) { dRGBdz.x += wz * r; dRGBdz.y += wz * g; dRGBdz.z += wz * b; }
    }
}

// Fused backward preprocess with 100% coalesced SOA SH memory access!
template <bool RECORD_STATS, bool COMPUTE_SH_GRAD, bool COMPUTE_SH_POS_GRAD>
__global__ void fusedBackwardPreprocessCUDA(
    int P, int D, int M,
    const float* __restrict__ means3D,
    const int* __restrict__ radii,
    const float* __restrict__ dc,
    const float* __restrict__ shs,
    const uint8_t* __restrict__ clamped,
    const float* __restrict__ scales_raw,
    const float* __restrict__ rotations_raw,
    float scale_modifier,
    const float* __restrict__ cov3Ds,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    const float* __restrict__ campos,
    const float4* __restrict__ dL_dmean2D,
    const float4* __restrict__ dL_dconic_arr,
    const float* __restrict__ dL_dopacity_arr,
    const float* __restrict__ dL_dcolor_arr,
    float* __restrict__ grad_xyz,
    float* __restrict__ grad_dc,
    float* __restrict__ grad_sh,
    float* __restrict__ grad_scales_raw,
    float* __restrict__ grad_rotations_raw,
    float* __restrict__ grad_opacity_raw,
    float stat_scale,
    float sh_grad_scale,
    float* __restrict__ max_radii2D,
    float* __restrict__ xyz_grad_accum,
    float* __restrict__ xyz_grad_accum_abs,
    float* __restrict__ denom)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;
    int r = radii[idx];
    if (r <= 0) return;

    float4 dm2 = dL_dmean2D[idx];
    if constexpr (RECORD_STATS) {
        max_radii2D[idx] = fmaxf(max_radii2D[idx], (float)r);
        xyz_grad_accum[idx] += stat_scale * hypotf(dm2.x, dm2.y);
        xyz_grad_accum_abs[idx] += stat_scale * hypotf(dm2.z, dm2.w);
        denom[idx] += 1.0f;
    }

    float d_opa = dL_dopacity_arr[idx];
    float dc_r = dL_dcolor_arr[idx * 3 + 0];
    float dc_g = dL_dcolor_arr[idx * 3 + 1];
    float dc_b = dL_dcolor_arr[idx * 3 + 2];
    if (d_opa == 0.0f && dc_r == 0.0f && dc_g == 0.0f && dc_b == 0.0f && dm2.x == 0.0f && dm2.y == 0.0f) {
        return;
    }

    // 1. Opacity activation backward (sigmoid) + accumulate
    float op = conic_opacity[idx].w;
    grad_opacity_raw[idx] += d_opa * op * (1.0f - op);

    float3 m = { means3D[3 * idx], means3D[3 * idx + 1], means3D[3 * idx + 2] };

    // 2. computeCov2D backward
    const float* c3d = cov3Ds + (size_t)idx * 6;
    float v00 = c3d[0], v01 = c3d[1], v02 = c3d[2];
    float v11 = c3d[3], v12 = c3d[4], v22 = c3d[5];

    float4 dcon = dL_dconic_arr[idx];
    float3 t = transformPoint4x3(m, viewmatrix);
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    float inv_tz = 1.0f / t.z;
    float txtz = t.x * inv_tz;
    float tytz = t.y * inv_tz;
    float x_grad_mul = (txtz < -limx || txtz > limx) ? 0.0f : 1.0f;
    float y_grad_mul = (tytz < -limy || tytz > limy) ? 0.0f : 1.0f;
    t.x = fminf(limx, fmaxf(-limx, txtz)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, tytz)) * t.z;

    float tz2 = inv_tz * inv_tz;
    float tz3 = tz2 * inv_tz;
    float j00 = focal_x * inv_tz;
    float j02 = -focal_x * t.x * tz2;
    float j11 = focal_y * inv_tz;
    float j12 = -focal_y * t.y * tz2;

    float t00 = viewmatrix[0] * j00 + viewmatrix[2]  * j02;
    float t01 = viewmatrix[4] * j00 + viewmatrix[6]  * j02;
    float t02 = viewmatrix[8] * j00 + viewmatrix[10] * j02;
    float t10 = viewmatrix[1] * j11 + viewmatrix[2]  * j12;
    float t11 = viewmatrix[5] * j11 + viewmatrix[6]  * j12;
    float t12 = viewmatrix[9] * j11 + viewmatrix[10] * j12;

    float u00 = v00 * t00 + v01 * t01 + v02 * t02;
    float u01 = v01 * t00 + v11 * t01 + v12 * t02;
    float u02 = v02 * t00 + v12 * t01 + v22 * t02;

    float u10 = v00 * t10 + v01 * t11 + v02 * t12;
    float u11 = v01 * t10 + v11 * t11 + v12 * t12;
    float u12 = v02 * t10 + v12 * t11 + v22 * t12;

    float a = t00 * u00 + t01 * u01 + t02 * u02 + 0.3f;
    float b = t00 * u10 + t01 * u11 + t02 * u12;
    float c = t10 * u10 + t11 * u11 + t12 * u12 + 0.3f;

    float den = a * c - b * b;
    float den2inv = 1.0f / (den * den + 1e-7f);
    float dL_da = den2inv * (-c * c * dcon.x + 2.0f * b * c * dcon.y + (den - a * c) * dcon.w);
    float dL_dc = den2inv * (-a * a * dcon.w + 2.0f * a * b * dcon.y + (den - a * c) * dcon.x);
    float dL_db = den2inv * 2.0f * (b * c * dcon.x - (den + 2.0f * b * b) * dcon.y + a * b * dcon.w);

    float dc0 = t00 * t00 * dL_da + t00 * t10 * dL_db + t10 * t10 * dL_dc;
    float dc3 = t01 * t01 * dL_da + t01 * t11 * dL_db + t11 * t11 * dL_dc;
    float dc5 = t02 * t02 * dL_da + t02 * t12 * dL_db + t12 * t12 * dL_dc;
    float dc1 = 2.0f * t00 * t01 * dL_da + (t00 * t11 + t01 * t10) * dL_db + 2.0f * t10 * t11 * dL_dc;
    float dc2 = 2.0f * t00 * t02 * dL_da + (t00 * t12 + t02 * t10) * dL_db + 2.0f * t10 * t12 * dL_dc;
    float dc4 = 2.0f * t02 * t01 * dL_da + (t01 * t12 + t02 * t11) * dL_db + 2.0f * t11 * t12 * dL_dc;

    float dL_dT00 = 2.0f * u00 * dL_da + u10 * dL_db;
    float dL_dT01 = 2.0f * u01 * dL_da + u11 * dL_db;
    float dL_dT02 = 2.0f * u02 * dL_da + u12 * dL_db;
    float dL_dT10 = 2.0f * u10 * dL_dc + u00 * dL_db;
    float dL_dT11 = 2.0f * u11 * dL_dc + u01 * dL_db;
    float dL_dT12 = 2.0f * u12 * dL_dc + u02 * dL_db;

    float dL_dJ00 = viewmatrix[0] * dL_dT00 + viewmatrix[4] * dL_dT01 + viewmatrix[8]  * dL_dT02;
    float dL_dJ02 = viewmatrix[2] * dL_dT00 + viewmatrix[6] * dL_dT01 + viewmatrix[10] * dL_dT02;
    float dL_dJ11 = viewmatrix[1] * dL_dT10 + viewmatrix[5] * dL_dT11 + viewmatrix[9]  * dL_dT12;
    float dL_dJ12 = viewmatrix[2] * dL_dT10 + viewmatrix[6] * dL_dT11 + viewmatrix[10] * dL_dT12;

    float dL_dtx = x_grad_mul * (-focal_x) * tz2 * dL_dJ02;
    float dL_dty = y_grad_mul * (-focal_y) * tz2 * dL_dJ12;
    float dL_dtz = -focal_x * tz2 * dL_dJ00 - focal_y * tz2 * dL_dJ11
                 + (2.0f * focal_x * t.x) * tz3 * dL_dJ02
                 + (2.0f * focal_y * t.y) * tz3 * dL_dJ12;

    float3 dL_dm = transformVec4x3Transpose({dL_dtx, dL_dty, dL_dtz}, viewmatrix);

    // 3. Projection gradient from dL_dmean2D
    float4 m_hom = transformPoint4x4(m, projmatrix);
    float m_w = 1.0f / (m_hom.w + 1e-7f);
    float mul1 = m_hom.x * m_w * m_w;
    float mul2 = m_hom.y * m_w * m_w;
    dL_dm.x += (projmatrix[0] * m_w - projmatrix[3]  * mul1) * dm2.x + (projmatrix[1] * m_w - projmatrix[3]  * mul2) * dm2.y;
    dL_dm.y += (projmatrix[4] * m_w - projmatrix[7]  * mul1) * dm2.x + (projmatrix[5] * m_w - projmatrix[7]  * mul2) * dm2.y;
    dL_dm.z += (projmatrix[8] * m_w - projmatrix[11] * mul1) * dm2.x + (projmatrix[9] * m_w - projmatrix[11] * mul2) * dm2.y;

    // 4. SH backward (100% coalesced SOA!)
    {
        uint8_t cmask = clamped[idx];
        float3 dRGB = {
            (cmask & 1) ? 0.0f : dc_r,
            (cmask & 2) ? 0.0f : dc_g,
            (cmask & 4) ? 0.0f : dc_b
        };
        if (dRGB.x != 0.0f || dRGB.y != 0.0f || dRGB.z != 0.0f) {
            grad_dc[idx * 3 + 0] += SH_C0 * dRGB.x;
            grad_dc[idx * 3 + 1] += SH_C0 * dRGB.y;
            grad_dc[idx * 3 + 2] += SH_C0 * dRGB.z;

            if constexpr (COMPUTE_SH_GRAD) {
                if (D > 0) {
                    float3 dir_orig = { m.x - campos[0], m.y - campos[1], m.z - campos[2] };
                    float inv_len = rsqrtf(dir_orig.x * dir_orig.x + dir_orig.y * dir_orig.y + dir_orig.z * dir_orig.z);
                    float x = dir_orig.x * inv_len;
                    float y = dir_orig.y * inv_len;
                    float z = dir_orig.z * inv_len;

                    const size_t pP = (size_t)P;
                    const float* s = shs + idx;
                    float* gs = grad_sh + idx;
                    float3 dRGB_sh = { dRGB.x * sh_grad_scale, dRGB.y * sh_grad_scale, dRGB.z * sh_grad_scale };

                    float3 dRGBdx = {0.f, 0.f, 0.f}, dRGBdy = {0.f, 0.f, 0.f}, dRGBdz = {0.f, 0.f, 0.f};

                    shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 0, -SH_C1 * y, dRGB_sh, 0.f, -SH_C1, 0.f, dRGBdx, dRGBdy, dRGBdz);
                    shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 3,  SH_C1 * z, dRGB_sh, 0.f, 0.f, SH_C1, dRGBdx, dRGBdy, dRGBdz);
                    shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 6, -SH_C1 * x, dRGB_sh, -SH_C1, 0.f, 0.f, dRGBdx, dRGBdy, dRGBdz);

                    if (D > 1) {
                        float xx = x * x, yy = y * y, zz = z * z;
                        float xy = x * y, yz = y * z, xz = x * z;
                        shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 9,  SH_C2[0] * xy, dRGB_sh, SH_C2[0] * y, SH_C2[0] * x, 0.f, dRGBdx, dRGBdy, dRGBdz);
                        shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 12, SH_C2[1] * yz, dRGB_sh, 0.f, SH_C2[1] * z, SH_C2[1] * y, dRGBdx, dRGBdy, dRGBdz);
                        shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 15, SH_C2[2] * (2.f * zz - xx - yy), dRGB_sh, -2.f * SH_C2[2] * x, -2.f * SH_C2[2] * y, 4.f * SH_C2[2] * z, dRGBdx, dRGBdy, dRGBdz);
                        shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 18, SH_C2[3] * xz, dRGB_sh, SH_C2[3] * z, 0.f, SH_C2[3] * x, dRGBdx, dRGBdy, dRGBdz);
                        shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 21, SH_C2[4] * (xx - yy), dRGB_sh, 2.f * SH_C2[4] * x, -2.f * SH_C2[4] * y, 0.f, dRGBdx, dRGBdy, dRGBdz);

                        if (D > 2) {
                            shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 24, SH_C3[0] * y * (3.f * xx - yy), dRGB_sh,
                                SH_C3[0] * 6.f * xy, SH_C3[0] * 3.f * (xx - yy), 0.f, dRGBdx, dRGBdy, dRGBdz);
                            shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 27, SH_C3[1] * xy * z, dRGB_sh,
                                SH_C3[1] * yz, SH_C3[1] * xz, SH_C3[1] * xy, dRGBdx, dRGBdy, dRGBdz);
                            shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 30, SH_C3[2] * y * (4.f * zz - xx - yy), dRGB_sh,
                                SH_C3[2] * (-2.f * xy), SH_C3[2] * (-3.f * yy + 4.f * zz - xx), SH_C3[2] * 8.f * yz, dRGBdx, dRGBdy, dRGBdz);
                            shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 33, SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy), dRGB_sh,
                                SH_C3[3] * (-6.f * xz), SH_C3[3] * (-6.f * yz), SH_C3[3] * 3.f * (2.f * zz - xx - yy), dRGBdx, dRGBdy, dRGBdz);
                            shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 36, SH_C3[4] * x * (4.f * zz - xx - yy), dRGB_sh,
                                SH_C3[4] * (-3.f * xx + 4.f * zz - yy), SH_C3[4] * (-2.f * xy), SH_C3[4] * 8.f * xz, dRGBdx, dRGBdy, dRGBdz);
                            shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 39, SH_C3[5] * z * (xx - yy), dRGB_sh,
                                SH_C3[5] * 2.f * xz, SH_C3[5] * (-2.f * yz), SH_C3[5] * (xx - yy), dRGBdx, dRGBdy, dRGBdz);
                            shCoeffBwd<COMPUTE_SH_POS_GRAD>(s, gs, pP, 42, SH_C3[6] * x * (xx - 3.f * yy), dRGB_sh,
                                SH_C3[6] * 3.f * (xx - yy), SH_C3[6] * (-6.f * xy), 0.f, dRGBdx, dRGBdy, dRGBdz);
                        }
                    }
                    if constexpr (COMPUTE_SH_POS_GRAD) {
                        float3 dL_ddir = { f3_dot(dRGBdx, dRGB), f3_dot(dRGBdy, dRGB), f3_dot(dRGBdz, dRGB) };
                        float3 dm_sh = dnormvdv3(dir_orig, dL_ddir);
                        dL_dm.x += dm_sh.x;
                        dL_dm.y += dm_sh.y;
                        dL_dm.z += dm_sh.z;
                    }
                }
            }
        }
    }

    grad_xyz[3 * idx + 0] += dL_dm.x;
    grad_xyz[3 * idx + 1] += dL_dm.y;
    grad_xyz[3 * idx + 2] += dL_dm.z;

    // 5. computeCov3D backward + exp/normalize activation backward
    {
        float sx = scale_modifier * __expf(scales_raw[3 * idx + 0]);
        float sy = scale_modifier * __expf(scales_raw[3 * idx + 1]);
        float sz = scale_modifier * __expf(scales_raw[3 * idx + 2]);

        float4 qraw = reinterpret_cast<const float4*>(rotations_raw)[idx];
        float qinv = rsqrtf(fmaxf(qraw.x * qraw.x + qraw.y * qraw.y + qraw.z * qraw.z + qraw.w * qraw.w, 1e-24f));
        float qr = qraw.x * qinv, qx = qraw.y * qinv, qy = qraw.z * qinv, qz = qraw.w * qinv;

        float r00 = 1.f - 2.f * (qy * qy + qz * qz);
        float r01 = 2.f * (qx * qy - qr * qz);
        float r02 = 2.f * (qx * qz + qr * qy);
        float r10 = 2.f * (qx * qy + qr * qz);
        float r11 = 1.f - 2.f * (qx * qx + qz * qz);
        float r12 = 2.f * (qy * qz - qr * qx);
        float r20 = 2.f * (qx * qz - qr * qy);
        float r21 = 2.f * (qy * qz + qr * qx);
        float r22 = 1.f - 2.f * (qx * qx + qy * qy);

        float m00 = sx * r00, m01 = sy * r01, m02 = sz * r02;
        float m10 = sx * r10, m11 = sy * r11, m12 = sz * r12;
        float m20 = sx * r20, m21 = sy * r21, m22 = sz * r22;

        float s00 = dc0, s01 = 0.5f * dc1, s02 = 0.5f * dc2;
        float s11 = dc3, s12 = 0.5f * dc4, s22 = dc5;

        float mt00 = 2.f * (m00 * s00 + m10 * s01 + m20 * s02);
        float mt01 = 2.f * (m00 * s01 + m10 * s11 + m20 * s12);
        float mt02 = 2.f * (m00 * s02 + m10 * s12 + m20 * s22);

        float mt10 = 2.f * (m01 * s00 + m11 * s01 + m21 * s02);
        float mt11 = 2.f * (m01 * s01 + m11 * s11 + m21 * s12);
        float mt12 = 2.f * (m01 * s02 + m11 * s12 + m21 * s22);

        float mt20 = 2.f * (m02 * s00 + m12 * s01 + m22 * s02);
        float mt21 = 2.f * (m02 * s01 + m12 * s11 + m22 * s12);
        float mt22 = 2.f * (m02 * s02 + m12 * s12 + m22 * s22);

        grad_scales_raw[3 * idx + 0] += (r00 * mt00 + r10 * mt01 + r20 * mt02) * sx;
        grad_scales_raw[3 * idx + 1] += (r01 * mt10 + r11 * mt11 + r21 * mt12) * sy;
        grad_scales_raw[3 * idx + 2] += (r02 * mt20 + r12 * mt21 + r22 * mt22) * sz;

        mt00 *= sx; mt01 *= sx; mt02 *= sx;
        mt10 *= sy; mt11 *= sy; mt12 *= sy;
        mt20 *= sz; mt21 *= sz; mt22 *= sz;

        float4 dL_dq;
        dL_dq.x = 2.f * qz * (mt01 - mt10) + 2.f * qy * (mt20 - mt02) + 2.f * qx * (mt12 - mt21);
        dL_dq.y = 2.f * qy * (mt10 + mt01) + 2.f * qz * (mt20 + mt02) + 2.f * qr * (mt12 - mt21) - 4.f * qx * (mt22 + mt11);
        dL_dq.z = 2.f * qx * (mt10 + mt01) + 2.f * qr * (mt20 - mt02) + 2.f * qz * (mt12 + mt21) - 4.f * qy * (mt22 + mt00);
        dL_dq.w = 2.f * qr * (mt01 - mt10) + 2.f * qx * (mt20 + mt02) + 2.f * qy * (mt12 + mt21) - 4.f * qz * (mt11 + mt00);

        float4 dL_dqraw = dnormvdv4(qraw, dL_dq);
        grad_rotations_raw[4 * idx + 0] += dL_dqraw.x;
        grad_rotations_raw[4 * idx + 1] += dL_dqraw.y;
        grad_rotations_raw[4 * idx + 2] += dL_dqraw.z;
        grad_rotations_raw[4 * idx + 3] += dL_dqraw.w;
    }
}

namespace fastgs {

void launchPreprocessForward(
    int P, int D, int M,
    const float* means3D,
    const float* scales_raw,
    const float scale_modifier,
    const float* rotations_raw,
    const float* opacities_raw,
    const float* dc,
    const float* shs,
    const float* viewmatrix,
    const float* projmatrix,
    const float* cam_pos,
    const float mult,
    int W_full, int H_full,
    int crop_x0, int crop_y0,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    int* radii,
    float2* means2D,
    float* depths,
    float* cov3Ds,
    float* rgb,
    float4* conic_opacity,
    uint8_t* clamped,
    dim3 grid,
    uint32_t* tiles_touched,
    uint64_t* tile_rects,
    cudaStream_t stream)
{
    preprocessForwardCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
        P, D, M, means3D, scales_raw, scale_modifier, rotations_raw, opacities_raw,
        dc, shs, viewmatrix, projmatrix, cam_pos, mult,
        W_full, H_full, crop_x0, crop_y0, focal_x, focal_y, tan_fovx, tan_fovy,
        radii, means2D, depths, cov3Ds, rgb, conic_opacity, clamped, grid, tiles_touched, tile_rects);
}

void launchDuplicateWithKeys(
    int P, float mult,
    const float2* means2D,
    const float* depths,
    const uint32_t* offsets,
    uint64_t* keys_unsorted,
    uint32_t* vals_unsorted,
    const float4* conic_opacity,
    const uint32_t* tiles_touched,
    const uint64_t* tile_rects,
    dim3 grid,
    cudaStream_t stream)
{
    duplicateWithKeysCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
        P, mult, means2D, depths, offsets, keys_unsorted, vals_unsorted,
        conic_opacity, tiles_touched, tile_rects, grid);
}

void launchIdentifyTileRanges(
    int L, const uint64_t* keys_sorted, uint2* ranges, cudaStream_t stream)
{
    if (L > 0)
        identifyTileRangesCUDA<<<(L + 255) / 256, 256, 0, stream>>>(L, keys_sorted, ranges);
}

void launchPerTileBucketCount(
    int num_tiles, const uint2* ranges, uint32_t* bucket_count, cudaStream_t stream)
{
    perTileBucketCountCUDA<<<(num_tiles + 255) / 256, 256, 0, stream>>>(num_tiles, ranges, bucket_count);
}

void launchFusedBackwardPreprocess(
    int P, int D, int M,
    const float* means3D,
    const int* radii,
    const float* dc,
    const float* shs,
    const uint8_t* clamped,
    const float* scales_raw,
    const float* rotations_raw,
    float scale_modifier,
    const float* cov3Ds,
    const float4* conic_opacity,
    const float* viewmatrix,
    const float* projmatrix,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    const float* campos,
    const float4* dL_dmean2D,
    const float4* dL_dconic,
    const float* dL_dopacity,
    const float* dL_dcolor,
    float* grad_xyz,
    float* grad_dc,
    float* grad_sh,
    float* grad_scales_raw,
    float* grad_rotations_raw,
    float* grad_opacity_raw,
    bool record_stats,
    float stat_scale,
    float sh_grad_scale,
    bool skip_sh_pos_grad,
    float* max_radii2D,
    float* xyz_grad_accum,
    float* xyz_grad_accum_abs,
    float* denom,
    cudaStream_t stream)
{
    int blocks = (P + 255) / 256;
    bool do_sh = (sh_grad_scale != 0.0f);
    bool do_pos = do_sh && (!skip_sh_pos_grad);
    #define LAUNCH_BPP(RS, DS, DP) \
        fusedBackwardPreprocessCUDA<RS, DS, DP><<<blocks, 256, 0, stream>>>( \
            P, D, M, means3D, radii, dc, shs, clamped, scales_raw, rotations_raw, scale_modifier, \
            cov3Ds, conic_opacity, viewmatrix, projmatrix, focal_x, focal_y, tan_fovx, tan_fovy, campos, \
            dL_dmean2D, dL_dconic, dL_dopacity, dL_dcolor, \
            grad_xyz, grad_dc, grad_sh, grad_scales_raw, grad_rotations_raw, grad_opacity_raw, \
            stat_scale, sh_grad_scale, \
            RS ? max_radii2D : nullptr, RS ? xyz_grad_accum : nullptr, \
            RS ? xyz_grad_accum_abs : nullptr, RS ? denom : nullptr)
    if (record_stats) {
        if (!do_sh)       LAUNCH_BPP(true, false, false);
        else if (!do_pos) LAUNCH_BPP(true, true,  false);
        else              LAUNCH_BPP(true, true,  true);
    } else {
        if (!do_sh)       LAUNCH_BPP(false, false, false);
        else if (!do_pos) LAUNCH_BPP(false, true,  false);
        else              LAUNCH_BPP(false, true,  true);
    }
    #undef LAUNCH_BPP
}

} // namespace fastgs
