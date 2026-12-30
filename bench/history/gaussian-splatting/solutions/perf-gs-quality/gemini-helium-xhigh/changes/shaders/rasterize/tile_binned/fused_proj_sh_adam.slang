// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Fused projection backward + SH backward + main Adam + optional SH-rest accumulation/Adam:
// - Reads Gaussian3D once instead of 3 times.
// - Keeps grad_mean_{x,y,z}, grad_log_scale_{x,y,z}, grad_rot_{w,x,y,z} completely in registers
//   (eliminates 10 global R/W/clear passes = ~120 B/splat saved per step).
// - Keeps grad_color clamp mask in registers (no re-read/re-write between SH backward and Adam).
// - Optional sh_accum_mode (0 = exact dense K=1, 1 = accumulate SH-rest grads only,
//   2 = flush accumulated SH-rest grads + dense Adam with beta^K).

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../common/adam_precision.slang"
#include "../../primitives/gaussian/project.slang"
#include "../../primitives/gaussian/eval.slang"
#include "../../primitives/gaussian/sh.slang"
#include "common/execution.slang"

static const float FUSED_ADAM_BETA1 = 0.9;
static const float FUSED_ADAM_BETA2 = 0.999;
static const float FUSED_ADAM_EPSILON = 1e-8;
static const float FUSED_SH_V_FLOOR = 1e-15;

float fused_adam_scalar(
    float param, float grad,
    inout float m, inout float v,
    float lr, float inv_bc1, float inv_bc2)
{
    m = FUSED_ADAM_BETA1 * m + (1.0 - FUSED_ADAM_BETA1) * grad;
    v = FUSED_ADAM_BETA2 * v + (1.0 - FUSED_ADAM_BETA2) * grad * grad;
    return param - lr * (m * inv_bc1) / (sqrt(v * inv_bc2) + FUSED_ADAM_EPSILON);
}

float3 fused_adam_vec3(float3 p, float3 g, inout float3 m, inout float3 v,
                       float lr, float inv_bc1, float inv_bc2)
{
    return float3(
        fused_adam_scalar(p.x, g.x, m.x, v.x, lr, inv_bc1, inv_bc2),
        fused_adam_scalar(p.y, g.y, m.y, v.y, lr, inv_bc1, inv_bc2),
        fused_adam_scalar(p.z, g.z, m.z, v.z, lr, inv_bc1, inv_bc2));
}

float4 fused_adam_vec4(float4 p, float4 g, inout float4 m, inout float4 v,
                       float lr, float inv_bc1, float inv_bc2)
{
    return float4(
        fused_adam_scalar(p.x, g.x, m.x, v.x, lr, inv_bc1, inv_bc2),
        fused_adam_scalar(p.y, g.y, m.y, v.y, lr, inv_bc1, inv_bc2),
        fused_adam_scalar(p.z, g.z, m.z, v.z, lr, inv_bc1, inv_bc2),
        fused_adam_scalar(p.w, g.w, m.w, v.w, lr, inv_bc1, inv_bc2));
}

struct FusedAdamConfig
{
    float lr_mean;
    float lr_scale;
    float lr_rot;
    float lr_opacity;
    float lr_color;
    float lr_rest;
    float inv_bc1;
    float inv_bc2;
    float sh_beta1;
    float sh_beta2;
    float sh_inv_bc1;
    float sh_inv_bc2;
    float inv_pixels;
    float sh_inv_accum_pixels;
    uint step;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void backwardProjShAdam(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<fixed_t> grad_mean2d_x,
    RWStructuredBuffer<fixed_t> grad_mean2d_y,
    RWStructuredBuffer<fixed_t> grad_conic_a,
    RWStructuredBuffer<fixed_t> grad_conic_b,
    RWStructuredBuffer<fixed_t> grad_conic_c,
    RWStructuredBuffer<fixed_t> grad_amplitude,
    RWStructuredBuffer<fixed_t> grad_opacity,
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    RWStructuredBuffer<uint> sh_accum,
    RWStructuredBuffer<uint> sh_dirty,
    StructuredBuffer<float> filter_3D,
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<uint> tile_count_per_gaussian,
    uniform FusedAdamConfig cfg,
    uniform uint mip_enabled,
    uniform float kernel_size,
    uniform uint active_sh_degree,
    uniform uint rest_floats,
    uniform uint sh_accum_mode,   // 0 = exact K=1, 1 = accum only, 2 = flush + dense Adam
    uniform uint max_splats)
{
    uint gid = dtid.x;
    if (gid >= max_splats) return;
    if (gid >= num_gaussians_counter[0]) return;
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;

    Gaussian3D g = gaussians[gid];
    float3 g_mean = float3(0.0);
    float3 g_log_scale = float3(0.0);
    float4 g_rot = float4(0.0);
    float  g_op = 0.0;
    float3 g_color = float3(0.0);

    bool has_tiles = (tile_count_per_gaussian[gid] != 0u);
    if (has_tiles)
    {
        fixed_t seed_mean_x = grad_mean2d_x[gid];
        fixed_t seed_mean_y = grad_mean2d_y[gid];
        fixed_t seed_conic_a = grad_conic_a[gid];
        fixed_t seed_conic_b = grad_conic_b[gid];
        fixed_t seed_conic_c = grad_conic_c[gid];
        fixed_t seed_amplitude = grad_amplitude[gid];
#ifdef FIXED_POINT_FP32
        bool seed_nz = (seed_mean_x != 0.0 || seed_mean_y != 0.0
                     || seed_conic_a != 0.0 || seed_conic_b != 0.0
                     || seed_conic_c != 0.0 || seed_amplitude != 0.0);
#else
        bool seed_nz = (seed_mean_x | seed_mean_y | seed_conic_a | seed_conic_b | seed_conic_c | seed_amplitude) != fixed_t(0);
#endif
        if (seed_nz)
        {
            grad_mean2d_x[gid] = fixed_t(0); grad_mean2d_y[gid] = fixed_t(0);
            grad_conic_a[gid] = fixed_t(0); grad_conic_b[gid] = fixed_t(0);
            grad_conic_c[gid] = fixed_t(0); grad_amplitude[gid] = fixed_t(0);

            float2 grad_mean2d = float2(fromFixed(seed_mean_x), fromFixed(seed_mean_y));
            float3 grad_conic = float3(fromFixed(seed_conic_a), fromFixed(seed_conic_b), fromFixed(seed_conic_c));

            GaussianModel model;
            model.mean = g.mean;
            model.log_scale = g.log_scale;
            model.rot_quat = g.rot_quat;
            var dp_model = diffPair(model);

            float f3d = (mip_enabled != 0u) ? filter_3D[gid] : 0.0;
            float2 mean_2d; float3 cov2d; float depth_vs, cov2d_det, comp;
            model.projectInto(camera[0], f3d, kernel_size, mip_enabled,
                              mean_2d, cov2d, depth_vs, cov2d_det, comp);
            var dp_cov2d = diffPair(cov2d);
            bwd_diff(conicFromCov)(dp_cov2d, grad_conic);
            var dp_logit = diffPair(g.opacity);
            var dp_comp = diffPair(comp);
            if (seed_amplitude != fixed_t(0))
            {
                bwd_diff(splatAmplitude)(dp_logit, dp_comp, fromFixed(seed_amplitude));
                g_op += dp_logit.d;
            }
            bwd_diff(projectModel<GaussianModel>)(
                dp_model, camera[0], f3d, kernel_size, mip_enabled,
                grad_mean2d, dp_cov2d.d, 0.0, 0.0, dp_comp.d);
            g_mean = dp_model.d.mean;
            g_log_scale = dp_model.d.log_scale;
            g_rot = dp_model.d.rot_quat;
        }

        fixed_t raw_op = grad_opacity[gid];
        if (raw_op != fixed_t(0))
        {
            grad_opacity[gid] = fixed_t(0);
            g_op += fromFixed(raw_op);
        }

        fixed_t raw_cr = grad_color_r[gid];
        fixed_t raw_cg = grad_color_g[gid];
        fixed_t raw_cb = grad_color_b[gid];
#ifdef FIXED_POINT_FP32
        bool color_nz = (raw_cr != 0.0 || raw_cg != 0.0 || raw_cb != 0.0);
#else
        bool color_nz = (raw_cr | raw_cg | raw_cb) != fixed_t(0);
#endif
        if (color_nz)
        {
            grad_color_r[gid] = fixed_t(0);
            grad_color_g[gid] = fixed_t(0);
            grad_color_b[gid] = fixed_t(0);
            g_color = float3(fromFixed(raw_cr), fromFixed(raw_cg), fromFixed(raw_cb));
        }
    }

    uint rng = adamRoundingSeed(gid, cfg.step);
    int deg = int(active_sh_degree);
    uint active_coeffs = uint((deg + 1) * (deg + 1) - 1);
    uint active = min(active_coeffs * 3u, rest_floats);
    uint fu_active = halfFeatUints(active);
    uint fu_total = halfFeatUints(rest_floats);
    uint pbase = gid * fu_total;

    bool has_color = any(g_color != float3(0.0));
    bool has_sh_grad = false;

    if (has_color && rest_floats > 0u)
    {
        float3 cam = cameraCenterWorld(camera[0].view_matrix);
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
        g_color *= mask;
        if (deg > 0 && any(mask != float3(0.0)))
        {
            float3 seed = (g_color / SH_C0) * mask;
            var dp_rest = diffPair(rest);
            var dp_mean = diffPair(g.mean);
            bwd_diff(shColorFromMean)(g.sh0, dp_rest, dp_mean, cam, deg, seed);
            g_mean += dp_mean.d;
            has_sh_grad = true;

            // Update/accumulate SH-rest immediately while dp_rest & raw_u are live in registers.
            if (sh_accum_mode == 1u)
            {
                bool was_dirty = (sh_dirty[gid] != 0u);
                [ForceUnroll]
                for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
                {
                    if (u >= fu_active) break;
                    uint s0 = u * 2u, s1 = s0 + 1u;
                    uint k0 = min(s0 / 3u, uint(SH_REST_COEFFS) - 1u), c0 = s0 % 3u;
                    float3 v0 = dp_rest.d[k0];
                    float a = (c0 == 0u) ? v0.x : (c0 == 1u ? v0.y : v0.z);
                    float b = 0.0;
                    if (s1 < active)
                    {
                        uint k1 = min(s1 / 3u, uint(SH_REST_COEFFS) - 1u), c1 = s1 % 3u;
                        float3 v1 = dp_rest.d[k1];
                        b = (c1 == 0u) ? v1.x : (c1 == 1u ? v1.y : v1.z);
                    }
                    if (was_dirty)
                    {
                        float2 prev = unpackHalf2x(sh_accum[pbase + u]);
                        a += prev.x;
                        b += prev.y;
                    }
                    sh_accum[pbase + u] = packHalf2x(a, b);
                }
                if (!was_dirty)
                    sh_dirty[gid] = 1u;
            }
            else
            {
                bool was_dirty = false;
                if (sh_accum_mode == 2u)
                {
                    was_dirty = (sh_dirty[gid] != 0u);
                    if (was_dirty)
                        sh_dirty[gid] = 0u;
                }
                float sh_b1 = cfg.sh_beta1;
                float sh_b2 = cfg.sh_beta2;
                float sh_om_b1 = 1.0 - sh_b1;
                float sh_om_b2 = 1.0 - sh_b2;
                float sh_ibc1 = cfg.sh_inv_bc1;
                float sh_ibc2 = cfg.sh_inv_bc2;
                [ForceUnroll]
                for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
                {
                    if (u >= fu_active) break;
                    float2 p_pair = unpackHalf2x(raw_u[u]);
                    float2 acc_pair = was_dirty ? unpackHalf2x(sh_accum[pbase + u]) : float2(0.0);
                    float p_out[2] = { p_pair.x, p_pair.y };
                    [unroll]
                    for (uint lane = 0u; lane < 2u; ++lane)
                    {
                        uint s = u * 2u + lane;
                        if (s >= active) break;
                        uint k = min(s / 3u, uint(SH_REST_COEFFS) - 1u);
                        uint c = s % 3u;
                        float3 dv = dp_rest.d[k];
                        float g_raw = ((lane == 0u) ? acc_pair.x : acc_pair.y)
                                    + ((c == 0u) ? dv.x : (c == 1u ? dv.y : dv.z));
                        float g_val = g_raw * cfg.sh_inv_accum_pixels;
                        if (isnan(g_val) || isinf(g_val)) continue;
                        float2 mv = loadRestMoments(adam_rest, s, gid, max_splats);
                        float m = sh_b1 * mv.x + sh_om_b1 * g_val;
                        float v = sh_b2 * mv.y + sh_om_b2 * g_val * g_val;
                        p_out[lane] = ((lane == 0u) ? p_pair.x : p_pair.y)
                                    - cfg.lr_rest * (m * sh_ibc1) / (sqrt(v * sh_ibc2) + FUSED_ADAM_EPSILON);
                        storeRestMoments(adam_rest, s, gid, max_splats, float2(m, max(v, FUSED_SH_V_FLOOR)), rng);
                    }
                    features_rest[pbase + u] = packHalf2x(p_out[0], p_out[1]);
                }
            }
        }
    }

    // No current SH gradient: exact dense momentum decay (or flush dirty accumulated grad).
    if (!has_sh_grad && deg > 0 && rest_floats > 0u && sh_accum_mode != 1u)
    {
        bool was_dirty = false;
        if (sh_accum_mode == 2u)
        {
            was_dirty = (sh_dirty[gid] != 0u);
            if (was_dirty)
                sh_dirty[gid] = 0u;
        }
        float sh_b1 = cfg.sh_beta1;
        float sh_b2 = cfg.sh_beta2;
        float sh_ibc1 = cfg.sh_inv_bc1;
        float sh_ibc2 = cfg.sh_inv_bc2;
        if (!was_dirty)
        {
            [ForceUnroll]
            for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
            {
                if (u >= fu_active) break;
                uint s0 = u * 2u, s1 = s0 + 1u;
                float2 mv0 = loadRestMoments(adam_rest, s0, gid, max_splats);
                bool has1 = (s1 < active);
                float2 mv1 = has1 ? loadRestMoments(adam_rest, s1, gid, max_splats) : float2(0.0);
                if (mv0.x == 0.0 && mv0.y == 0.0 && mv1.x == 0.0 && mv1.y == 0.0) continue;

                float2 p_pair = unpackHalf2x(features_rest[pbase + u]);
                float p_out[2] = { p_pair.x, p_pair.y };
                if (mv0.x != 0.0 || mv0.y != 0.0)
                {
                    float m = sh_b1 * mv0.x;
                    float v = sh_b2 * mv0.y;
                    p_out[0] -= cfg.lr_rest * (m * sh_ibc1) / (sqrt(v * sh_ibc2) + FUSED_ADAM_EPSILON);
                    storeRestMoments(adam_rest, s0, gid, max_splats, float2(m, max(v, FUSED_SH_V_FLOOR)), rng);
                }
                if (has1 && (mv1.x != 0.0 || mv1.y != 0.0))
                {
                    float m = sh_b1 * mv1.x;
                    float v = sh_b2 * mv1.y;
                    p_out[1] -= cfg.lr_rest * (m * sh_ibc1) / (sqrt(v * sh_ibc2) + FUSED_ADAM_EPSILON);
                    storeRestMoments(adam_rest, s1, gid, max_splats, float2(m, max(v, FUSED_SH_V_FLOOR)), rng);
                }
                features_rest[pbase + u] = packHalf2x(p_out[0], p_out[1]);
            }
        }
        else
        {
            float sh_om_b1 = 1.0 - sh_b1;
            float sh_om_b2 = 1.0 - sh_b2;
            [ForceUnroll]
            for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
            {
                if (u >= fu_active) break;
                float2 p_pair = unpackHalf2x(features_rest[pbase + u]);
                float2 acc_pair = unpackHalf2x(sh_accum[pbase + u]);
                float p_out[2] = { p_pair.x, p_pair.y };
                [unroll]
                for (uint lane = 0u; lane < 2u; ++lane)
                {
                    uint s = u * 2u + lane;
                    if (s >= active) break;
                    float g_val = ((lane == 0u) ? acc_pair.x : acc_pair.y) * cfg.sh_inv_accum_pixels;
                    if (isnan(g_val) || isinf(g_val)) continue;
                    float2 mv = loadRestMoments(adam_rest, s, gid, max_splats);
                    float m = sh_b1 * mv.x + sh_om_b1 * g_val;
                    float v = sh_b2 * mv.y + sh_om_b2 * g_val * g_val;
                    p_out[lane] = ((lane == 0u) ? p_pair.x : p_pair.y)
                                - cfg.lr_rest * (m * sh_ibc1) / (sqrt(v * sh_ibc2) + FUSED_ADAM_EPSILON);
                    storeRestMoments(adam_rest, s, gid, max_splats, float2(m, max(v, FUSED_SH_V_FLOOR)), rng);
                }
                features_rest[pbase + u] = packHalf2x(p_out[0], p_out[1]);
            }
        }
    }

    // Main Adam update (exact dense momentum, matching adam.slang).
    {
        float inv_px = cfg.inv_pixels;
        float3 gm = g_mean * inv_px;
        float3 gs = g_log_scale * inv_px;
        float4 gr = g_rot * inv_px;
        float go = g_op * inv_px;
        float3 gc = g_color * inv_px;

        bool any_bad = any(isnan(gm)) || any(isinf(gm))
                    || any(isnan(gs)) || any(isinf(gs))
                    || any(isnan(gr)) || any(isinf(gr))
                    || isnan(go) || isinf(go)
                    || any(isnan(gc)) || any(isinf(gc));
        if (!any_bad)
        {
            AdamMoments s = loadAdamMoments(adam_state[gid]);
            g.mean = fused_adam_vec3(g.mean, gm, s.mean_m, s.mean_v, cfg.lr_mean, cfg.inv_bc1, cfg.inv_bc2);
            g.log_scale = fused_adam_vec3(g.log_scale, gs, s.log_scale_m, s.log_scale_v, cfg.lr_scale, cfg.inv_bc1, cfg.inv_bc2);
            g.rot_quat = fused_adam_vec4(g.rot_quat, gr, s.rot_m, s.rot_v, cfg.lr_rot, cfg.inv_bc1, cfg.inv_bc2);
            normalizeGaussian3D(g);
            g.opacity = fused_adam_scalar(g.opacity, go, s.opacity_m, s.opacity_v, cfg.lr_opacity, cfg.inv_bc1, cfg.inv_bc2);
            g.sh0 = fused_adam_vec3(g.sh0, gc, s.color_m, s.color_v, cfg.lr_color, cfg.inv_bc1, cfg.inv_bc2);
            gaussians[gid] = g;
            adam_state[gid] = storeAdamMoments(s, rng);
        }
    }
}
