// Fused view-dependent SH derivative and Adam step. Use the clamp mask
// from the forward pass and treat view direction as constant in the fit.
// The generic backward remains available for isolated gradient probes.
#include "../common/types.slang"
#include "../primitives/gaussian/sh.slang"
#include "common/execution.slang"

[shader("compute")]
[numthreads(128, 1, 1)]
void shUpdate(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<BlendData> blend_data,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    StructuredBuffer<uint> cluster_visible,
    uniform float inv_pixels,
    uniform float lr,
    uniform float inv_bc2,
    uniform uint step,
    uniform uint active_sh_degree,
    uniform uint rest_floats,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= num_gaussians_counter[0] || i >= max_splats) return;
    if (cluster_visible[i / CLUSTER_SIZE] == 0u) return;
    fixed_t r = grad_color_r[i], g = grad_color_g[i], b = grad_color_b[i];
    if ((r | g | b) == fixed_t(0)) return;
    float3 color = blend_data[i].color;
    if (color.x <= 0) { r = 0; grad_color_r[i] = 0; }
    if (color.y <= 0) { g = 0; grad_color_g[i] = 0; }
    if (color.z <= 0) { b = 0; grad_color_b[i] = 0; }

    float3 dc = float3(fromFixed(r), fromFixed(g), fromFixed(b)) * (inv_pixels / SH_C0);
    float3 dir = normalize(gaussians[i].mean - cameraCenterWorld(camera[0].view_matrix));
    // SH is linear in its coefficients. Its gradient needs only the direction.
    float3 empty[SH_REST_COEFFS];
    [ForceUnroll] for (uint k = 0u; k < SH_REST_COEFFS; ++k) empty[k] = float3(0.0);
    var dp = diffPair(empty);
    var direction = diffPair(dir);
    bwd_diff(evalSHColor)(float3(0.0), dp, direction, int(active_sh_degree), dc);
    uint active = min(3u * (active_sh_degree * (2u + active_sh_degree)), rest_floats);
    uint base = i * halfFeatUints(rest_floats);
    uint rng = adamRoundingSeed(i, step);
    [ForceUnroll]
    for (uint u = 0u; u < SH_FEAT_UINTS_MAX; ++u)
    {
        if (2u * u < active)
        {
            float2 coef = unpackHalf2x(features_rest[base + u]);
            [ForceUnroll]
            for (uint lane = 0u; lane < 2u; ++lane)
            {
                uint j = u * 2u + lane;
                if (j < active)
                {
                    float grad = dp.d[min(j / 3u, 14u)][j % 3u];
                    float2 mv = loadRestMoments(adam_rest, j, i, max_splats);
                    mv.x = 0.9 * mv.x + 0.1 * grad;
                    mv.y = 0.999 * mv.y + 0.001 * grad * grad;
                    coef[lane] -= lr * mv.x / (sqrt(mv.y * inv_bc2) + 1e-8);
                    storeRestMoments(adam_rest, j, i, max_splats, mv, rng);
                }
            }
            features_rest[base + u] = packHalf2x(coef.x, coef.y);
        }
    }
}
