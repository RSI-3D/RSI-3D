// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Final-window exponential moving average (EMA / Polyak averaging) over live Gaussian parameters
// and SH rest coefficients. Averages out single-camera SGD noise right before export.

#include "../common/types.slang"
#include "../common/half_pack.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void emaUpdate(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<Gaussian3D> ema_gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    uniform float decay,
    uniform uint mode,   // 0 = init, 1 = update, 2 = finalize (write back)
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= max_splats) return;
    if (i >= num_gaussians_counter[0]) return;

    if (mode == 0u)
    {
        ema_gaussians[i] = gaussians[i];
        return;
    }
    if (mode == 2u)
    {
        Gaussian3D e = ema_gaussians[i];
        e.rot_quat = normalize(e.rot_quat);
        gaussians[i] = e;
        return;
    }
    Gaussian3D g = gaussians[i];
    Gaussian3D e = ema_gaussians[i];
    float w = 1.0 - decay;
    e.mean = decay * e.mean + w * g.mean;
    e.log_scale = decay * e.log_scale + w * g.log_scale;
    float4 q = (dot(e.rot_quat, g.rot_quat) < 0.0) ? -g.rot_quat : g.rot_quat;
    e.rot_quat = normalize(decay * e.rot_quat + w * q);
    e.opacity = decay * e.opacity + w * g.opacity;
    e.sh0 = decay * e.sh0 + w * g.sh0;
    ema_gaussians[i] = e;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void emaUpdateRest(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<float> ema_rest,
    StructuredBuffer<uint> num_gaussians_counter,
    uniform float decay,
    uniform uint rest_floats,
    uniform uint mode,   // 0 = init, 1 = update, 2 = finalize (write back)
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= max_splats) return;
    if (i >= num_gaussians_counter[0]) return;

    uint fu = halfFeatUints(rest_floats);
    uint pbase = i * fu;
    float w = 1.0 - decay;
    for (uint u = 0u; u < fu; ++u)
    {
        uint s0 = u * 2u;
        uint s1 = s0 + 1u;
        if (mode == 0u)
        {
            float2 p = unpackHalf2x(features_rest[pbase + u]);
            ema_rest[s0 * max_splats + i] = p.x;
            if (s1 < rest_floats) ema_rest[s1 * max_splats + i] = p.y;
        }
        else if (mode == 1u)
        {
            float2 p = unpackHalf2x(features_rest[pbase + u]);
            float e0 = decay * ema_rest[s0 * max_splats + i] + w * p.x;
            ema_rest[s0 * max_splats + i] = e0;
            if (s1 < rest_floats)
            {
                float e1 = decay * ema_rest[s1 * max_splats + i] + w * p.y;
                ema_rest[s1 * max_splats + i] = e1;
            }
        }
        else
        {
            float e0 = ema_rest[s0 * max_splats + i];
            float e1 = (s1 < rest_floats) ? ema_rest[s1 * max_splats + i] : 0.0;
            features_rest[pbase + u] = packHalf2x(e0, e1);
        }
    }
}
