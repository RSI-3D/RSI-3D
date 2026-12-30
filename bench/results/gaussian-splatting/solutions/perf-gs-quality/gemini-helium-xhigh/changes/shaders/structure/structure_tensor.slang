// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

static const float ST_EPS = 1e-8;
static const int ST_MAX_TILED_RADIUS = 48;

// Tiled separable horizontal Gaussian blur: 32x4 threads, up to 32 + 2*48 = 128 pixels per row.
groupshared float gs_st_w[ST_MAX_TILED_RADIUS + 1];
groupshared float3 gs_blur_h[4][128];

[shader("compute")]
[numthreads(32, 4, 1)]
void blurH(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    Texture2D<float4> src,
    RWTexture2D<float4> dst,
    uniform uint2 dim,
    uniform float sigma,
    uniform int radius)
{
    uint t = gtid.y * 32u + gtid.x;
    int W = int(dim.x);
    int H = int(dim.y);
    int row = int(gid.y * 4u + gtid.y);
    int x0 = int(gid.x * 32u);

    if (radius <= ST_MAX_TILED_RADIUS)
    {
        float inv2s2 = 1.0 / (2.0 * sigma * sigma);
        if (t <= uint(radius))
            gs_st_w[t] = exp(-float(t * t) * inv2s2);
        // Load apron into LDS: 4 rows x (32 + 2*radius) columns, 1 row per gtid.y.
        int span = 32 + 2 * radius;
        int cy = clamp(row, 0, H - 1);
        for (int lx = int(gtid.x); lx < span; lx += 32)
        {
            int cx = clamp(x0 - radius + lx, 0, W - 1);
            gs_blur_h[gtid.y][lx] = src[uint2(uint(cx), uint(cy))].xyz;
        }
        GroupMemoryBarrierWithGroupSync();

        int x = x0 + int(gtid.x);
        if (x >= W || row >= H) return;
        int center = int(gtid.x) + radius;
        float w0 = gs_st_w[0];
        float3 acc = w0 * gs_blur_h[gtid.y][center];
        float wsum = w0;
        for (int i = 1; i <= radius; ++i)
        {
            float w = gs_st_w[i];
            acc += w * (gs_blur_h[gtid.y][center - i] + gs_blur_h[gtid.y][center + i]);
            wsum += 2.0 * w;
        }
        dst[uint2(uint(x), uint(row))] = float4(acc / wsum, 0.0);
        return;
    }

    int x = x0 + int(gtid.x);
    if (x >= W || row >= H) return;
    float inv2s2 = 1.0 / (2.0 * sigma * sigma);
    float3 acc = float3(0.0);
    float wsum = 0.0;
    for (int i = -radius; i <= radius; ++i)
    {
        int cx = clamp(x + i, 0, W - 1);
        float w = exp(-float(i * i) * inv2s2);
        acc += w * src[uint2(uint(cx), uint(row))].xyz;
        wsum += w;
    }
    dst[uint2(uint(x), uint(row))] = float4(acc / wsum, 0.0);
}

// Tiled separable vertical Gaussian blur: 16x8 threads, up to 8 + 2*48 = 104 rows x 16 cols.
groupshared float3 gs_blur_v[104][16];

[shader("compute")]
[numthreads(16, 8, 1)]
void blurV(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    Texture2D<float4> src,
    RWTexture2D<float4> dst,
    uniform uint2 dim,
    uniform float sigma,
    uniform int radius)
{
    uint t = gtid.y * 16u + gtid.x;
    int W = int(dim.x);
    int H = int(dim.y);
    int x = int(gid.x * 16u + gtid.x);
    int y0 = int(gid.y * 8u);

    if (radius <= ST_MAX_TILED_RADIUS)
    {
        float inv2s2 = 1.0 / (2.0 * sigma * sigma);
        if (t <= uint(radius))
            gs_st_w[t] = exp(-float(t * t) * inv2s2);
        int span = 8 + 2 * radius;
        int cx = clamp(x, 0, W - 1);
        for (int ly = int(gtid.y); ly < span; ly += 8)
        {
            int cy = clamp(y0 - radius + ly, 0, H - 1);
            gs_blur_v[ly][gtid.x] = src[uint2(uint(cx), uint(cy))].xyz;
        }
        GroupMemoryBarrierWithGroupSync();

        int y = y0 + int(gtid.y);
        if (x >= W || y >= H) return;
        int center = int(gtid.y) + radius;
        float w0 = gs_st_w[0];
        float3 acc = w0 * gs_blur_v[center][gtid.x];
        float wsum = w0;
        for (int i = 1; i <= radius; ++i)
        {
            float w = gs_st_w[i];
            acc += w * (gs_blur_v[center - i][gtid.x] + gs_blur_v[center + i][gtid.x]);
            wsum += 2.0 * w;
        }
        dst[uint2(uint(x), uint(y))] = float4(acc / wsum, 0.0);
        return;
    }

    int y = y0 + int(gtid.y);
    if (x >= W || y >= H) return;
    float inv2s2 = 1.0 / (2.0 * sigma * sigma);
    float3 acc = float3(0.0);
    float wsum = 0.0;
    for (int i = -radius; i <= radius; ++i)
    {
        int cy = clamp(y + i, 0, H - 1);
        float w = exp(-float(i * i) * inv2s2);
        acc += w * src[uint2(uint(x), uint(cy))].xyz;
        wsum += w;
    }
    dst[uint2(uint(x), uint(y))] = float4(acc / wsum, 0.0);
}

// Di Zenzo multi-channel structure tensor of the pre-smoothed image: edge-clamped 3x3 Sobel
// per channel, summed over RGB.
[shader("compute")]
[numthreads(16, 16, 1)]
void sobelTensor(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> smoothed,
    RWTexture2D<float4> tensorOut,   // (Sxx, Sxy, Syy, 0)
    uniform uint2 dim)
{
    uint2 p = dtid.xy;
    if (p.x >= dim.x || p.y >= dim.y) return;

    int W = int(dim.x), H = int(dim.y);
    int xm = clamp(int(p.x) - 1, 0, W - 1);
    int xp = clamp(int(p.x) + 1, 0, W - 1);
    int ym = clamp(int(p.y) - 1, 0, H - 1);
    int yp = clamp(int(p.y) + 1, 0, H - 1);
    int xc = int(p.x), yc = int(p.y);

    float3 tl = smoothed[uint2(uint(xm), uint(ym))].xyz;
    float3 tm = smoothed[uint2(uint(xc), uint(ym))].xyz;
    float3 tr = smoothed[uint2(uint(xp), uint(ym))].xyz;
    float3 ml = smoothed[uint2(uint(xm), uint(yc))].xyz;
    float3 mr = smoothed[uint2(uint(xp), uint(yc))].xyz;
    float3 bl = smoothed[uint2(uint(xm), uint(yp))].xyz;
    float3 bm = smoothed[uint2(uint(xc), uint(yp))].xyz;
    float3 br = smoothed[uint2(uint(xp), uint(yp))].xyz;

    // Sobel_x = [[-1,0,1],[-2,0,2],[-1,0,1]] (right - left).
    float3 ix = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
    // Sobel_y = [[-1,-2,-1],[0,0,0],[1,2,1]] (bottom - top).
    float3 iy = (bl + 2.0 * bm + br) - (tl + 2.0 * tm + tr);

    tensorOut[p] = float4(dot(ix, ix), dot(ix, iy), dot(iy, iy), 0.0);
}

// Max-of-trace reduction; trace >= 0, so InterlockedMax on its IEEE bits (asuint) is the true max.
[shader("compute")]
[numthreads(1, 1, 1)]
void clearMaxTrace(uint3 dtid: SV_DispatchThreadID, RWStructuredBuffer<uint> maxTrace)
{
    if (dtid.x == 0u) maxTrace[0] = 0u;
}

groupshared uint gs_max_trace[16];

[shader("compute")]
[numthreads(16, 16, 1)]
void reduceMaxTrace(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gtid: SV_GroupThreadID,
    Texture2D<float4> tensorIn,
    RWStructuredBuffer<uint> maxTrace,
    uniform uint2 dim)
{
    uint2 p = dtid.xy;
    uint t = gtid.y * 16u + gtid.x;
    uint lane = WaveGetLaneIndex();
    uint wave_id = t / WaveGetLaneCount();
    uint num_waves = 256u / WaveGetLaneCount();

    float tr = (p.x < dim.x && p.y < dim.y) ? max(tensorIn[p].x + tensorIn[p].z, 0.0) : 0.0;
    uint wm = WaveActiveMax(asuint(tr));
    if (lane == 0u) gs_max_trace[wave_id] = wm;
    GroupMemoryBarrierWithGroupSync();
    if (t == 0u)
    {
        uint gm = 0u;
        for (uint w = 0u; w < num_waves; ++w)
            gm = max(gm, gs_max_trace[w]);
        uint prev;
        InterlockedMax(maxTrace[0], gm, prev);
    }
}

// SADGS batch-max normalization of the base tensor, in place.
[shader("compute")]
[numthreads(16, 16, 1)]
void normalizeBase(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> tensor,
    RWStructuredBuffer<uint> maxTrace,
    uniform uint2 dim)
{
    uint2 p = dtid.xy;
    if (p.x >= dim.x || p.y >= dim.y) return;
    float maxt = asfloat(maxTrace[0]) + 1e-6;
    float4 v = tensor[p];
    tensor[p] = float4(v.xyz / maxt, 0.0);
}

// DoG band response: L2 norm over channels of (current_smooth - next_smooth).
[shader("compute")]
[numthreads(16, 16, 1)]
void dogBand(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> cur,
    RWTexture2D<float4> nxt,
    RWTexture2D<float4> bandOut,   // response in .x
    uniform uint2 dim)
{
    uint2 p = dtid.xy;
    if (p.x >= dim.x || p.y >= dim.y) return;
    float3 d = cur[p].xyz - nxt[p].xyz;
    bandOut[p] = float4(sqrt(dot(d, d)), 0.0, 0.0, 0.0);
}

// Per-level accumulation (SADGS Eq. 5): num.xyz += band^gamma * freq_sq * the trace-normalized
// base tensor re-integrated by rho_l; den.w += band^gamma.
[shader("compute")]
[numthreads(16, 16, 1)]
void clearAccum(uint3 dtid: SV_DispatchThreadID, RWTexture2D<float4> accum, uniform uint2 dim)
{
    uint2 p = dtid.xy;
    if (p.x >= dim.x || p.y >= dim.y) return;
    accum[p] = float4(0.0);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void accumulateLevel(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> band,
    RWTexture2D<float4> intTensor,
    RWTexture2D<float4> accum,     // (num.xyz, den.w)
    uniform uint2 dim,
    uniform float gamma,
    uniform float freq_sq)
{
    uint2 p = dtid.xy;
    if (p.x >= dim.x || p.y >= dim.y) return;

    float3 t = intTensor[p].xyz;             // (Sxx_i, Sxy_i, Syy_i)
    float tr = t.x + t.z + ST_EPS;
    float3 n = t / tr;                        // trace-normalized orientation
    float weight = pow(band[p].x, gamma);     // E_l^gamma

    float4 a = accum[p];
    a.xyz += n * (weight * freq_sq);
    a.w += weight;                            // denominator: no freq factor
    accum[p] = a;
}

// Final aggregation: S-bar = num / (den + MIN_ENERGY).
[shader("compute")]
[numthreads(16, 16, 1)]
void finalize(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> accum,
    RWTexture2D<float4> fieldOut,
    uniform uint2 dim,
    uniform float min_energy)
{
    uint2 p = dtid.xy;
    if (p.x >= dim.x || p.y >= dim.y) return;
    float4 a = accum[p];
    fieldOut[p] = float4(a.xyz / (a.w + min_energy), 0.0);
}
