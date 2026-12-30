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
    StructuredBuffer<BlendData> blend_data,
    RWStructuredBuffer<uint> features_rest_grad,
    // Accumulated color gradient (read; clamped channels zeroed for the DC term).
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    StructuredBuffer<uint> cluster_visible,
    uniform uint active_sh_degree,
    uniform uint rest_floats,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    if (gid >= max_splats) return;
    if (gid >= num_gaussians_counter[0]) return;
    // Culled clusters get no grad_color and the rest-Adam skips them too, so stale grads stay unread.
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;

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

    float3 rgb = blend_data[gid].color;
    float3 mask = float3(rgb.x > 0.0, rgb.y > 0.0, rgb.z > 0.0);
    float3 seed = gaussianColor * mask / SH_C0;

    // The color basis is linear in each coefficient. Geometry gets its
    // gradient through projection, holding the viewing direction fixed here.
    float3 dir = normalize(gaussians[gid].mean - cameraCenterWorld(camera[0].view_matrix));
    float x = dir.x, y = dir.y, z = dir.z;
    float xx = x*x, yy = y*y, zz = z*z;
    float basis[15] = {
        -SH_C1*y, SH_C1*z, -SH_C1*x,
        SH_C2_0*x*y, SH_C2_1*y*z, SH_C2_2*(2.0*zz-xx-yy), SH_C2_3*x*z, SH_C2_4*(xx-yy),
        SH_C3_0*y*(3.0*xx-yy), SH_C3_1*x*y*z, SH_C3_2*y*(4.0*zz-xx-yy),
        SH_C3_3*z*(2.0*zz-3.0*xx-3.0*yy), SH_C3_4*x*(4.0*zz-xx-yy),
        SH_C3_5*z*(xx-yy), SH_C3_6*x*(xx-3.0*yy)};
    uint active = 3u * ((active_sh_degree+1u)*(active_sh_degree+1u)-1u);
    [ForceUnroll]
    for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
    {
        uint s0 = 2u*u, s1 = s0+1u;
        if (s0 >= active) continue;
        float a = basis[s0/3u] * seed[s0%3u];
        float b = s1 < active ? basis[min(s1/3u,14u)] * seed[s1%3u] : 0.0;
        features_rest_grad[gbase + u] = packHalf2x(a,b);
    }

    // DC gradient is grad_color for unclamped channels; zero the clamped ones.
    if (mask.x == 0.0) grad_color_r[gid] = fixed_t(0);
    if (mask.y == 0.0) grad_color_g[gid] = fixed_t(0);
    if (mask.z == 0.0) grad_color_b[gid] = fixed_t(0);

}
