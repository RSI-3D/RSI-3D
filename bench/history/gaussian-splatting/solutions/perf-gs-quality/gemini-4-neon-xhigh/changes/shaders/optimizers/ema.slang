// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Stochastic Weight Averaging (SWA) / EMA over live Gaussians and SH rest coefficients
// during the final fixed-topology fine-tuning window.

#include "../common/types.slang"
#include "../common/half_pack.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void emaUpdateMain(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<Gaussian3D> ema_gaussians,
    uniform uint count,
    uniform float weight,
    uniform uint init_mode)
{
    uint i = dtid.x;
    if (i >= count) return;

    Gaussian3D cur = gaussians[i];
    if (init_mode != 0u)
    {
        ema_gaussians[i] = cur;
        return;
    }

    Gaussian3D e = ema_gaussians[i];
    e.mean = lerp(e.mean, cur.mean, weight);
    e.log_scale = lerp(e.log_scale, cur.log_scale, weight);
    e.opacity = lerp(e.opacity, cur.opacity, weight);
    e.sh0 = lerp(e.sh0, cur.sh0, weight);
    float4 q = cur.rot_quat;
    if (dot(e.rot_quat, q) < 0.0)
        q = -q;
    float4 q_blend = lerp(e.rot_quat, q, weight);
    float q_len = length(q_blend);
    e.rot_quat = q_len > 1e-8 ? (q_blend / q_len) : cur.rot_quat;
    ema_gaussians[i] = e;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void emaUpdateRest(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> features_rest,
    RWStructuredBuffer<float> ema_rest,
    uniform uint count,
    uniform uint rest_floats,
    uniform uint max_splats,
    uniform float weight,
    uniform uint init_mode)
{
    uint i = dtid.x;
    if (i >= count) return;

    uint fu = halfFeatUints(rest_floats);

    for (uint u = 0u; u < fu; ++u)
    {
        float2 vals = unpackHalf2x(features_rest[u * max_splats + i]);
        uint s0 = u * 2u;
        uint s1 = s0 + 1u;
        if (init_mode != 0u)
        {
            ema_rest[s0 * count + i] = vals.x;
            if (s1 < rest_floats)
                ema_rest[s1 * count + i] = vals.y;
        }
        else
        {
            ema_rest[s0 * count + i] = lerp(ema_rest[s0 * count + i], vals.x, weight);
            if (s1 < rest_floats)
                ema_rest[s1 * count + i] = lerp(ema_rest[s1 * count + i], vals.y, weight);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void emaCommitMain(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> ema_gaussians,
    RWStructuredBuffer<Gaussian3D> gaussians,
    uniform uint count)
{
    uint i = dtid.x;
    if (i >= count) return;
    gaussians[i] = ema_gaussians[i];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void emaCommitRest(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float> ema_rest,
    RWStructuredBuffer<uint> features_rest,
    uniform uint count,
    uniform uint rest_floats,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= count) return;

    uint fu = halfFeatUints(rest_floats);

    for (uint u = 0u; u < fu; ++u)
    {
        uint s0 = u * 2u;
        uint s1 = s0 + 1u;
        float a = ema_rest[s0 * count + i];
        float b = (s1 < rest_floats) ? ema_rest[s1 * count + i] : 0.0;
        features_rest[u * max_splats + i] = packHalf2x(a, b);
    }
}
