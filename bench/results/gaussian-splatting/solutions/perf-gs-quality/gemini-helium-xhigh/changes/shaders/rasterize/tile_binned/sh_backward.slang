// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Optional view-dependent SH backward (sh_degree > 0), one thread per gaussian: turns the blend's
// grad_color (SH_C0 * dL/d(clamped rgb)) into higher-band and view-direction mean gradients.

#include "../../common/types.slang"
#include "../../primitives/gaussian/sh.slang"

#include "common/execution.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void shBackward(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> features_rest_grad,
    // Accumulated color gradient (read; clamped channels zeroed for the DC term).
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    // Adds the direction->mean term after projection_backward's write (single writer per gid).
    RWStructuredBuffer<fixed_t> grad_mean_x,
    RWStructuredBuffer<fixed_t> grad_mean_y,
    RWStructuredBuffer<fixed_t> grad_mean_z,
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<uint> tile_count_per_gaussian,
    uniform uint active_sh_degree,
    uniform uint rest_floats,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    if (gid >= max_splats) return;
    if (gid >= num_gaussians_counter[0]) return;
    // Culled clusters and zero-tile splats get no grad_color and rest-Adam skips them too.
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;

    Gaussian3D g = gaussians[gid];
    float3 cam = cameraCenterWorld(camera[0].view_matrix);
    int deg = int(active_sh_degree);

    float3 gaussianColor = float3(fromFixed(grad_color_r[gid]),
                       fromFixed(grad_color_g[gid]),
                       fromFixed(grad_color_b[gid]));

    // Higher-band gradients packed fp16, 2 scalars per uint, into features_rest_grad (sole writer).
    uint fu = halfFeatUints(rest_floats);
    uint gbase = gid * fu;

    // No color gradient (e.g. no tile pairs this view): every output gradient is zero.
    if (all(gaussianColor == float3(0.0)))
    {
        for (uint u = 0u; u < fu; ++u)
            features_rest_grad[gbase + u] = 0u;
        return;
    }

    // Only the active bands (excluding DC): coeffs beyond deg are ignored and get zero gradient.
    uint active_coeffs = uint((deg + 1) * (deg + 1) - 1);
    float3 rest[SH_REST_COEFFS] = loadSHRestActive(features_rest, gid, rest_floats,
                                                   active_coeffs);

    // Primal (pre-clamp) color to reconstruct the forward's >=0 clamp mask.
    float3 rgb_raw = shColorFromMean(g.sh0, rest, g.mean, cam, deg);
    float3 mask = float3(rgb_raw.x > 0.0 ? 1.0 : 0.0,
                         rgb_raw.y > 0.0 ? 1.0 : 0.0,
                         rgb_raw.z > 0.0 ? 1.0 : 0.0);

    // grad_color == SH_C0 * dL/d(rgb_clamped); route through the clamp.
    float3 seed = (gaussianColor / SH_C0) * mask;

    var dp_rest = diffPair(rest);
    var dp_mean = diffPair(g.mean);
    bwd_diff(shColorFromMean)(g.sh0, dp_rest, dp_mean, cam, deg, seed);

    [ForceUnroll]
    for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
    {
        if (u >= fu) continue;
        uint s0 = u * 2u, s1 = s0 + 1u;
        uint k0 = s0 / 3u, c0 = s0 % 3u;
        float3 v0 = dp_rest.d[k0];
        float a = (c0 == 0u) ? v0.x : (c0 == 1u ? v0.y : v0.z);
        float b = 0.0;
        if (s1 < rest_floats)
        {
            // min() keeps the unrolled static index in bounds (s1 == 45 -> k1 == 15); no-op at runtime.
            uint k1 = min(s1 / 3u, uint(SH_REST_COEFFS) - 1u), c1 = s1 % 3u;
            float3 v1 = dp_rest.d[k1];
            b = (c1 == 0u) ? v1.x : (c1 == 1u ? v1.y : v1.z);
        }
        features_rest_grad[gbase + u] = packHalf2x(a, b);
    }

    // DC gradient is grad_color for unclamped channels; zero the clamped ones.
    if (mask.x == 0.0) grad_color_r[gid] = fixed_t(0);
    if (mask.y == 0.0) grad_color_g[gid] = fixed_t(0);
    if (mask.z == 0.0) grad_color_b[gid] = fixed_t(0);

    grad_mean_x[gid] = grad_mean_x[gid] + toFixed(dp_mean.d.x);
    grad_mean_y[gid] = grad_mean_y[gid] + toFixed(dp_mean.d.y);
    grad_mean_z[gid] = grad_mean_z[gid] + toFixed(dp_mean.d.z);
}

#include "../../common/adam_precision.slang"

// Fused SH backward + lazy-decay Adam update on SH rest coefficients:
// - Eliminates features_rest_grad global memory write+read completely.
// - Keeps full FP32 gradient precision in registers (no fp16 grad quantization).
// - Only touches features_rest & adam_rest for splats that received a nonzero color gradient,
//   analytically decaying (m, v) across dt invisible steps via beta1^dt / beta2^dt.
[shader("compute")]
[numthreads(256, 1, 1)]
void shBackwardFusedAdam(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    RWStructuredBuffer<uint> sh_last_step,
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    RWStructuredBuffer<fixed_t> grad_mean_x,
    RWStructuredBuffer<fixed_t> grad_mean_y,
    RWStructuredBuffer<fixed_t> grad_mean_z,
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<uint> tile_count_per_gaussian,
    uniform uint active_sh_degree,
    uniform uint rest_floats,
    uniform uint max_splats,
    uniform float lr_rest,
    uniform float bias_correction1,
    uniform float bias_correction2,
    uniform float pixels_per_step,
    uniform uint step)
{
    uint gid = dtid.x;
    if (gid >= max_splats) return;
    if (gid >= num_gaussians_counter[0]) return;
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;

    float3 gaussianColor = (tile_count_per_gaussian[gid] != 0u)
        ? float3(fromFixed(grad_color_r[gid]),
                 fromFixed(grad_color_g[gid]),
                 fromFixed(grad_color_b[gid]))
        : float3(0.0);
    int deg = int(active_sh_degree);
    uint active_coeffs = uint((deg + 1) * (deg + 1) - 1);
    uint active = min(active_coeffs * 3u, rest_floats);
    uint fu_active = halfFeatUints(active);
    uint pbase = gid * halfFeatUints(rest_floats);

    float inv_pixels = 1.0 / max(pixels_per_step, 1.0);
    float inv_bc1 = 1.0 / bias_correction1;
    float inv_bc2 = 1.0 / bias_correction2;
    uint rng = adamRoundingSeed(gid, step);

    // Exact dense momentum update when color gradient is zero (no SH eval / bwd_diff needed).
    if (all(gaussianColor == float3(0.0)))
    {
        if (deg == 0) return;
        [ForceUnroll]
        for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
        {
            if (u >= fu_active) break;
            uint s0 = u * 2u;
            uint s1 = s0 + 1u;
            float2 mv0 = loadRestMoments(adam_rest, s0, gid, max_splats);
            bool has1 = (s1 < active);
            float2 mv1 = has1 ? loadRestMoments(adam_rest, s1, gid, max_splats) : float2(0.0);
            if (mv0.x == 0.0 && mv0.y == 0.0 && mv1.x == 0.0 && mv1.y == 0.0) continue;

            float2 p_pair = unpackHalf2x(features_rest[pbase + u]);
            float p_out[2] = { p_pair.x, p_pair.y };
            if (mv0.x != 0.0 || mv0.y != 0.0)
            {
                float m = 0.9 * mv0.x;
                float v = 0.999 * mv0.y;
                p_out[0] -= lr_rest * (m * inv_bc1) / (sqrt(v * inv_bc2) + 1e-8);
                storeRestMoments(adam_rest, s0, gid, max_splats, float2(m, max(v, 1e-15)), rng);
            }
            if (has1 && (mv1.x != 0.0 || mv1.y != 0.0))
            {
                float m = 0.9 * mv1.x;
                float v = 0.999 * mv1.y;
                p_out[1] -= lr_rest * (m * inv_bc1) / (sqrt(v * inv_bc2) + 1e-8);
                storeRestMoments(adam_rest, s1, gid, max_splats, float2(m, max(v, 1e-15)), rng);
            }
            features_rest[pbase + u] = packHalf2x(p_out[0], p_out[1]);
        }
        return;
    }

    Gaussian3D g = gaussians[gid];
    float3 cam = cameraCenterWorld(camera[0].view_matrix);

    // Load active packed fp16 words once into registers (reused by forward eval AND Adam writeback).
    uint raw_u[SH_FEAT_UINTS_MAX];
    float3 rest[SH_REST_COEFFS];
    [ForceUnroll]
    for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
        raw_u[u] = (u < fu_active) ? features_rest[pbase + u] : 0u;
    uint n_coeffs = min(rest_floats / 3u, active_coeffs);
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
    {
        if (k < n_coeffs)
        {
            uint s0 = k * 3u;
            uint u0 = s0 >> 1u, u1 = (s0 + 1u) >> 1u, u2 = (s0 + 2u) >> 1u;
            float v0 = f16tof32(((s0 & 1u) == 0u) ? (raw_u[u0] & 0xFFFFu) : (raw_u[u0] >> 16u));
            float v1 = f16tof32((((s0 + 1u) & 1u) == 0u) ? (raw_u[u1] & 0xFFFFu) : (raw_u[u1] >> 16u));
            float v2 = f16tof32((((s0 + 2u) & 1u) == 0u) ? (raw_u[u2] & 0xFFFFu) : (raw_u[u2] >> 16u));
            rest[k] = float3(v0, v1, v2);
        }
        else
        {
            rest[k] = float3(0.0);
        }
    }

    float3 rgb_raw = shColorFromMean(g.sh0, rest, g.mean, cam, deg);
    float3 mask = float3(rgb_raw.x > 0.0 ? 1.0 : 0.0,
                         rgb_raw.y > 0.0 ? 1.0 : 0.0,
                         rgb_raw.z > 0.0 ? 1.0 : 0.0);

    if (mask.x == 0.0) grad_color_r[gid] = fixed_t(0);
    if (mask.y == 0.0) grad_color_g[gid] = fixed_t(0);
    if (mask.z == 0.0) grad_color_b[gid] = fixed_t(0);

    if (deg == 0) return;

    float3 seed = (gaussianColor / SH_C0) * mask;
    var dp_rest = diffPair(rest);
    var dp_mean = diffPair(g.mean);
    bwd_diff(shColorFromMean)(g.sh0, dp_rest, dp_mean, cam, deg, seed);

    grad_mean_x[gid] = grad_mean_x[gid] + toFixed(dp_mean.d.x);
    grad_mean_y[gid] = grad_mean_y[gid] + toFixed(dp_mean.d.y);
    grad_mean_z[gid] = grad_mean_z[gid] + toFixed(dp_mean.d.z);

    [ForceUnroll]
    for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
    {
        if (u >= fu_active) break;
        float2 p_pair = unpackHalf2x(raw_u[u]);
        float p_out[2] = { p_pair.x, p_pair.y };
        [unroll]
        for (uint lane = 0u; lane < 2u; ++lane)
        {
            uint s = u * 2u + lane;
            if (s >= active) break;
            uint k = min(s / 3u, uint(SH_REST_COEFFS) - 1u);
            uint c = s % 3u;
            float3 dv = dp_rest.d[k];
            float g_val = ((c == 0u) ? dv.x : (c == 1u ? dv.y : dv.z)) * inv_pixels;
            if (isnan(g_val) || isinf(g_val)) continue;
            float2 mv = loadRestMoments(adam_rest, s, gid, max_splats);
            float m = 0.9 * mv.x + 0.1 * g_val;
            float v = 0.999 * mv.y + 0.001 * g_val * g_val;
            float m_hat = m * inv_bc1;
            float v_hat = v * inv_bc2;
            p_out[lane] = ((lane == 0u) ? p_pair.x : p_pair.y) - lr_rest * m_hat / (sqrt(v_hat) + 1e-8);
            storeRestMoments(adam_rest, s, gid, max_splats, float2(m, max(v, 1e-15)), rng);
        }
        features_rest[pbase + u] = packHalf2x(p_out[0], p_out[1]);
    }
}
