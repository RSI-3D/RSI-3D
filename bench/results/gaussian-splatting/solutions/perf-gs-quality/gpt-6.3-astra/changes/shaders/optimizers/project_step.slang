// Consume the screen-space seeds directly in Adam. This saves ten
// buffers' worth of per-step 64-bit stores, loads and clears.
#include "adam.slang"
#include "../rasterize/tile_binned/projection_backward.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void projectStep(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<float> filter_3D,
    StructuredBuffer<uint> cluster_visible,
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
    uniform uint mip_enabled,
    uniform float kernel_size,
    uniform float extent,
    uniform AdamConfig cfg,
    uniform float pixels_per_step)
{
    uint i = dtid.x;
    if (i >= num_gaussians_counter[0]) return;
    if (cluster_visible[i / CLUSTER_SIZE] == 0u) return;

    fixed_t x = grad_mean2d_x[i], y = grad_mean2d_y[i];
    fixed_t a = grad_conic_a[i], b = grad_conic_b[i], c = grad_conic_c[i];
    fixed_t amp = grad_amplitude[i];
    float3 color = float3(fromFixed(grad_color_r[i]), fromFixed(grad_color_g[i]),
                          fromFixed(grad_color_b[i]));
    float op = fromFixed(grad_opacity[i]);
    grad_color_r[i] = 0;
    grad_color_g[i] = 0;
    grad_color_b[i] = 0;
    grad_opacity[i] = 0;

    Gaussian3D g = gaussians[i];
    float3 mean_grad = float3(0.0), scale_grad = float3(0.0);
    float4 rot_grad = float4(0.0);
    if ((x | y | a | b | c | amp) != fixed_t(0))
    {
        grad_mean2d_x[i] = 0; grad_mean2d_y[i] = 0;
        grad_conic_a[i] = 0; grad_conic_b[i] = 0; grad_conic_c[i] = 0;
        grad_amplitude[i] = 0;
        float opacity_grad;
        float f3d = mip_enabled != 0u ? filter_3D[i] : 0.0;
        let grad = projectionGradient(g, camera[0], f3d, kernel_size, mip_enabled,
            float2(fromFixed(x), fromFixed(y)), float3(fromFixed(a), fromFixed(b), fromFixed(c)),
            fromFixed(amp), opacity_grad);
        op += opacity_grad;
        mean_grad = grad.mean;
        scale_grad = grad.log_scale;
        rot_grad = grad.rot_quat;
        if (!all(isfinite(mean_grad)) || !all(isfinite(scale_grad)) ||
            !all(isfinite(rot_grad)) || !isfinite(op)) return;
    }
    float inv = 1.0 / pixels_per_step;
    AdamMoments moments = loadAdamMoments(adam_state[i]);
    // The mip filter estimates the world-space footprint of a pixel at
    // the closest training view. Keep movement small for nearby details
    // while letting distant primitives cover a larger world-space distance.
    float footprint = mip_enabled != 0u ? filter_3D[i] : 0.0;
    AdamConfig local_cfg = cfg;
    if (footprint > 0.0)
        local_cfg.lr_mean *= clamp(pow(footprint / (0.000343 * extent), 0.68), 0.5, 3.0);
    updateGaussian(g, moments, local_cfg, mean_grad * inv, scale_grad * inv,
                   rot_grad * inv, op * inv, color * inv);
    gaussians[i] = g;
    adam_state[i] = storeAdamMoments(moments, adamRoundingSeed(i, cfg.step));
}
