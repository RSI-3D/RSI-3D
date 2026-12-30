// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Transposed (per-splat) backward: each warp owns a bucket and each lane a splat, accumulating its
// gradient over the tile's pixels; T_i is rebuilt from forward checkpoints by wave prefix scans.

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../primitives/gaussian/project.slang"
#include "../../primitives/gaussian/eval.slang"
#include "../../primitives/gaussian/blend.slang"
#include "../../core/compositor.slang"
#include "../../common/stbn.slang"
#include "checkpoint.slang"

#include "common/execution.slang"
// Pixel-in-tile index is row-major with row stride TILE_WIDTH (tiles may be non-square).
static const uint NUM_WARPS = TILE_AREA / RASTER_BUCKET_SIZE;  // 32-splat buckets per group

// A native wave may hold two independent buckets. Shuffle sources are native lane indices.
uint bucketWaveLane(uint bucket_lane)
{
    return (WaveGetLaneIndex() & ~(RASTER_BUCKET_SIZE - 1u)) + bucket_lane;
}

static const float ALPHA_MAX = 0.99;
static const float ALPHA_MIN_TRACK = 1.0 / 255.0;

// Equivalent gradients: 0 = fused affine-map scan (blendPrefixExclusive), 1 = separate wave scans for A/B.
#ifndef BACKWARD_BLEND_SCAN_MODE
#define BACKWARD_BLEND_SCAN_MODE 0
#endif

#if BACKWARD_BLEND_SCAN_MODE != 0
// On a 64-lane wave make the lower bucket contribute the identity to the upper bucket's prefix.
float bucketPrefixProduct(float x)
{
    float prefix = WavePrefixProduct(x);
    if (WaveGetLaneCount() > RASTER_BUCKET_SIZE)
    {
        bool upper = WaveGetLaneIndex() >= RASTER_BUCKET_SIZE;
        float upper_prefix = WavePrefixProduct(upper ? x : 1.0);
        return upper ? upper_prefix : prefix;
    }
    return prefix;
}

float3 bucketPrefixSum(float3 x)
{
    float3 prefix = WavePrefixSum(x);
    if (WaveGetLaneCount() > RASTER_BUCKET_SIZE)
    {
        bool upper = WaveGetLaneIndex() >= RASTER_BUCKET_SIZE;
        float3 upper_prefix = WavePrefixSum(upper ? x : float3(0.0));
        return upper ? upper_prefix : prefix;
    }
    return prefix;
}
#endif

// Exclusive bucket scan of the affine maps T -> T * T_step, S -> S + dLdC_weight * T, where
// (a1, b1) then (a2, b2) composes to (a1*a2, b1 + a1*b2): one Hillis-Steele pass yields both prefixes.
// Each of the N components scans one pixel; their shuffle chains are independent and interleave.
void blendPrefixExclusive<let N : int>(vector<float, N> T_step, vector<float, N> dLdC_weight, uint lane,
                                       out vector<float, N> T_prefix,
                                       out vector<float, N> dLdC_C_in_front_prefix)
{
    // Inclusive scan: lane i holds the composed map over splats [0..i].
    vector<float, N> a = T_step;
    vector<float, N> b = dLdC_weight;
    [unroll]
    for (uint d = 1u; d < RASTER_BUCKET_SIZE; d <<= 1u)
    {
        // Clamped source is unused when lane < d; all 32 lanes are active (warp-uniform region).
        uint src = bucketWaveLane((lane >= d) ? (lane - d) : 0u);
        vector<float, N> a_lo = WaveReadLaneAt(a, src);
        vector<float, N> b_lo = WaveReadLaneAt(b, src);
        if (lane >= d)
        {
            b = b_lo + a_lo * b;   // b1 + a1*b2  (before overwriting a)
            a = a_lo * a;          // a1 * a2
        }
    }
#if COMPOSITOR_HARDNESS_ONE
    // Exclusive = inclusive with this lane's own step taken out, saving a dependent shuffle round:
    // T_step = 1 - alpha >= 1 - ALPHA_MAX, so the division is well conditioned.
    T_prefix = a / T_step;
    dLdC_C_in_front_prefix = b - T_prefix * dLdC_weight;
#else
    // Hardened extinction can drive T_step toward 0, so shift by a lane instead of dividing.
    uint prev = bucketWaveLane((lane >= 1u) ? (lane - 1u) : 0u);
    vector<float, N> a_prev = WaveReadLaneAt(a, prev);
    vector<float, N> b_prev = WaveReadLaneAt(b, prev);
    T_prefix        = (lane >= 1u) ? a_prev : vector<float, N>(1.0);
    dLdC_C_in_front_prefix = (lane >= 1u) ? b_prev : vector<float, N>(0.0);
#endif
}

void blendPrefixExclusive(float T_step, float dLdC_weight, uint lane,
                          out float T_prefix, out float dLdC_C_in_front_prefix)
{
    vector<float, 1> t, s;
    blendPrefixExclusive<1>(vector<float, 1>(T_step), vector<float, 1>(dLdC_weight), lane, t, s);
    T_prefix = t.x;
    dLdC_C_in_front_prefix = s.x;
}

// Stochastic pixel subsampling: visit 1/STRIDE of the pixels and scale grads by STRIDE; the host
// rotates pixel_phase so the estimate stays unbiased. STRIDE 1 is the exact backward.
#ifndef BACKWARD_PIXEL_STRIDE
#define BACKWARD_PIXEL_STRIDE 1u
#endif

// Mirrors the host check (config_types.validate_training_config) against a stale define pair.
#if STBN_ENABLED && (BACKWARD_PIXEL_STRIDE > 1u)
#error "STBN_ENABLED and BACKWARD_PIXEL_STRIDE > 1 both subsample the backward's pixels; enable only one."
#endif

// STBN walks a compacted list of the k sampled pixels (trip count k); otherwise all TILE_AREA pixels.
#if STBN_ENABLED
static const uint STBN_VISIT_CAPACITY = STBN_MAX_TILE_PIXELS;
// Visit slot -> pixel-in-tile, per warp: flat-backward warps can own different tiles (per-tile kernel uses row 0).
groupshared uint gs_stbn_visit[NUM_WARPS][STBN_VISIT_CAPACITY];
#endif


#if !STBN_ENABLED && (BACKWARD_PIXEL_STRIDE == 1u) && (SPLAT_KERNEL == 0) && COMPOSITOR_HARDNESS_ONE
#ifndef FLAT_WARPS_OVERRIDE
#define FLAT_WARPS_OVERRIDE 4u
#endif
// Register-lean 1-pixel fast path: zero shared memory, zero barriers, analytical backward, high occupancy.
[shader("compute")]
[numthreads(RASTER_BUCKET_SIZE * FLAT_WARPS_OVERRIDE, 1, 1)]
void backwardRasterizePerBucket(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<uint> bucket_offsets,
    StructuredBuffer<uint2> live_buckets,
    StructuredBuffer<uint> live_bucket_total,
    StructuredBuffer<uint2> raster_checkpoints,
    StructuredBuffer<CameraData> camera,
    Texture2D<float4> output_image,
    Texture2D<uint> gaussian_count_per_pixel,
    Texture2D<float4> dL_dC_texture,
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
    RWStructuredBuffer<fixed_t> grad_2d_x_iter,
    RWStructuredBuffer<fixed_t> grad_2d_y_iter,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    uniform uint track_blend_weight,
    uniform uint track_screen_grad,
    uniform uint pixel_phase,
    uniform uint pixel_stride,
    uniform float extinction_hardness)
{
    uint lane = WaveGetLaneIndex() % RASTER_BUCKET_SIZE;
    uint warp_idx = gtid.x / RASTER_BUCKET_SIZE;
    uint slot = (gid.x + gid.y * LINEAR_DISPATCH_WIDTH) * FLAT_WARPS_OVERRIDE + warp_idx;
    if (slot >= live_bucket_total[0]) return;

    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint num_tiles_x = (frame_dim_px.x + TILE_WIDTH - 1u) / TILE_WIDTH;

    uint2 lb = live_buckets[slot];
    uint tile_idx = lb.x;
    uint local_bucket = lb.y;
    uint tile_origin_x = (tile_idx % num_tiles_x) * TILE_WIDTH;
    uint tile_origin_y = (tile_idx / num_tiles_x) * TILE_HEIGHT;
    uint t_start = tile_start[tile_idx];
    uint tile_count = tile_end[tile_idx] - t_start;
    if (tile_end[tile_idx] <= t_start) return;
    uint bucket_first_splat = local_bucket * RASTER_BUCKET_SIZE;

    uint2 p0_xy = uint2(tile_origin_x + (lane & 7u), tile_origin_y + (lane >> 3u));
    uint2 p1_xy = p0_xy + uint2(0u, 4u);
    bool cb_keep = (pixel_stride != 2u) || (((p0_xy.x ^ p0_xy.y) & 1u) == (pixel_phase & 1u));
    uint proc0 = (cb_keep && p0_xy.x < frame_dim_px.x && p0_xy.y < frame_dim_px.y) ? gaussian_count_per_pixel[p0_xy] : 0u;
    uint proc1 = (cb_keep && p1_xy.x < frame_dim_px.x && p1_xy.y < frame_dim_px.y) ? gaussian_count_per_pixel[p1_xy] : 0u;
    bool act0 = proc0 > bucket_first_splat;
    bool act1 = proc1 > bucket_first_splat;
    uint4 b0 = WaveActiveBallot(act0);
    uint4 b1 = WaveActiveBallot(act1);
    uint lane_offset = WaveGetLaneIndex() & ~(RASTER_BUCKET_SIZE - 1u);
    bool upper_wave = (WaveGetLaneCount() > RASTER_BUCKET_SIZE) && (lane_offset != 0u);
    uint mask0 = upper_wave ? b0.y : b0.x;
    uint mask1 = upper_wave ? b1.y : b1.x;
    if ((mask0 | mask1) == 0u) return;

    uint cp_base = checkpointIndex(bucket_offsets[tile_idx] + local_bucket, 0u);
    uint2 cp0_reg = act0 ? raster_checkpoints[cp_base + lane] : uint2(0u);
    uint2 cp1_reg = act1 ? raster_checkpoints[cp_base + lane + 32u] : uint2(0u);
    float gain0 = act0 ? camera[0].lensGain(p0_xy) : 0.0;
    float gain1 = act1 ? camera[0].lensGain(p1_xy) : 0.0;

    uint local_splat = bucket_first_splat + lane;
    bool splat_valid = (local_splat < tile_count);
    uint g_idx = 0u;
    float2 s_mean = float2(0.0);
    float3 s_conic = float3(0.0);
    float s_amp = 0.0;
    float3 s_color = float3(0.0);
    float s_max_m = -1.0;
    if (splat_valid)
    {
        g_idx = sorted_gaussian_ids[t_start + local_splat];
        BlendData bd = blend_data[g_idx];
        s_mean = bd.mean;
        s_conic = bd.conic;
        s_amp = bd.amplitude;
        s_color = bd.color;
#if !defined(SPLAT_PROFILE_POWER)
        s_max_m = bd.opacity;
#else
        s_max_m = (s_amp >= ALPHA_MIN_TRACK) ? (log(s_amp * 255.0) + 1e-3) : -1.0;
#endif
    }

    float2 acc_mean2d = float2(0.0);
    float3 acc_conic  = float3(0.0);
    float  acc_amplitude = 0.0;
    float3 acc_color  = float3(0.0);
    float  acc_absx = 0.0;
    float  acc_absy = 0.0;
    float  acc_weight = 0.0;

    [loop]
    for (uint half_idx = 0u; half_idx < 2u; ++half_idx)
    {
        uint mask = (half_idx == 0u) ? mask0 : mask1;
        uint y_base = tile_origin_y + half_idx * 4u;
        [loop]
        while (mask != 0u)
        {
            uint lj = firstbitlow(mask);
            mask &= (mask - 1u);
            uint src_lane = lane_offset + lj;
            uint proc_j = WaveReadLaneAt((half_idx == 0u) ? proc0 : proc1, src_lane);
            uint2 px = uint2(tile_origin_x + (lj & 7u), y_base + (lj >> 3u));
            float2 dj = (float2(px) + 0.5) - s_mean;
            float m = 0.5 * (s_conic.x * dj.x * dj.x + 2.0 * s_conic.y * dj.x * dj.y + s_conic.z * dj.y * dj.y);
            bool hit = splat_valid && (local_splat < proc_j) && (m <= s_max_m);
            uint4 hb = WaveActiveBallot(hit);
            uint hit_bits = upper_wave ? hb.y : hb.x;
            if (hit_bits == 0u)
                continue;

            uint2 cp_raw = WaveReadLaneAt((half_idx == 0u) ? cp0_reg : cp1_reg, src_lane);
            float T_cp; float3 C_cp;
            unpackCheckpoint(cp_raw, T_cp, C_cp);
            float gain = WaveReadLaneAt((half_idx == 0u) ? gain0 : gain1, src_lane);
            float4 dL_raw = dL_dC_texture[px];
            float4 C_tot = output_image[px];
            float3 dLdC = dL_raw.rgb * gain;
            float dLdA_Tfin = dL_raw.a * (1.0 - C_tot.a);
            float dLdC_Crem = dot(dL_raw.rgb, C_tot.rgb - gain * C_cp);

            float alpha = 0.0, alpha_raw = 0.0, g_exp = 0.0, dLdC_c = 0.0;
            bool unclamped = false;
            if (hit)
            {
                float e = exp(-m);
                float ar = s_amp * e;
                if (ar >= ALPHA_MIN_TRACK)
                {
                    g_exp = e; alpha_raw = ar; alpha = min(ar, ALPHA_MAX);
                    unclamped = (ar <= ALPHA_MAX);
                    dLdC_c = dot(dLdC, s_color);
                }
            }
            float a = 1.0 - alpha;
            float inv_ts = (alpha > 0.0) ? (1.0 / a) : 1.0;
            float b = dLdC_c * alpha;
            uint span = firstbithigh(hit_bits) - firstbitlow(hit_bits);
            if (span != 0u)
            {
                [unroll]
                for (uint d = 1u; d < RASTER_BUCKET_SIZE; d <<= 1u)
                {
                    if (d <= span)
                    {
                        uint src = lane_offset + ((lane >= d) ? (lane - d) : 0u);
                        float a_lo = WaveReadLaneAt(a, src);
                        float b_lo = WaveReadLaneAt(b, src);
                        if (lane >= d) { b = b_lo + a_lo * b; a = a_lo * a; }
                    }
                }
            }
            if (alpha > 0.0)
            {
                float T_i = T_cp * (a * inv_ts);
                float alpha_T = alpha * T_i;
                acc_color += dLdC * alpha_T;
                acc_weight += alpha_T;
                float dL_dalpha = dLdC_c * T_i + (dLdA_Tfin - (dLdC_Crem - T_cp * b)) * inv_ts;
                float g_a = unclamped ? dL_dalpha : 0.0;
                float g_m = g_a * alpha_raw;
                float half_gm = -0.5 * g_m;
                float2 dm = g_m * float2(s_conic.x * dj.x + s_conic.y * dj.y,
                                         s_conic.y * dj.x + s_conic.z * dj.y);
                acc_amplitude += g_a * g_exp;
                acc_mean2d += dm;
                acc_conic.x += half_gm * (dj.x * dj.x);
                acc_conic.y += (-g_m) * (dj.x * dj.y);
                acc_conic.z += half_gm * (dj.y * dj.y);
                acc_absx += abs(dm.x);
                acc_absy += abs(dm.y);
            }
        }
    }

    if (splat_valid && acc_weight != 0.0)
    {
        acc_color *= SH_C0;
        if (track_blend_weight != 0u)
            InterlockedAdd(blend_weight_accum[g_idx], toFixed(acc_weight * float(pixel_stride)));
        InterlockedAdd(grad_mean2d_x[g_idx], toFixed(acc_mean2d.x));
        InterlockedAdd(grad_mean2d_y[g_idx], toFixed(acc_mean2d.y));
        InterlockedAdd(grad_conic_a[g_idx], toFixed(acc_conic.x));
        InterlockedAdd(grad_conic_b[g_idx], toFixed(acc_conic.y));
        InterlockedAdd(grad_conic_c[g_idx], toFixed(acc_conic.z));
        InterlockedAdd(grad_amplitude[g_idx], toFixed(acc_amplitude));
        InterlockedAdd(grad_color_r[g_idx], toFixed(acc_color.x));
        InterlockedAdd(grad_color_g[g_idx], toFixed(acc_color.y));
        InterlockedAdd(grad_color_b[g_idx], toFixed(acc_color.z));
        if (track_screen_grad != 0u)
        {
            InterlockedAdd(grad_2d_x_iter[g_idx], toFixed(acc_absx));
            InterlockedAdd(grad_2d_y_iter[g_idx], toFixed(acc_absy));
        }
    }
}
#else
// Per-pixel constants staged in LDS once per tile rather than re-read every bucket.
groupshared float4 gs_dLdC[TILE_AREA];   // rgb = dL_dC, a = dL_dA
groupshared float  gs_Tfinal[TILE_AREA];
groupshared float3 gs_Ctotal[TILE_AREA];
groupshared uint   gs_processed[TILE_AREA];
groupshared uint   gs_max_processed;     // deepest splat any pixel processed

// Per-warp LDS stage of the bucket's checkpoints for visited pixels only: slot k = (p - phase) / STRIDE.
#if STBN_ENABLED
static const uint STAGED_PIXELS = STBN_VISIT_CAPACITY;
#else
static const uint STAGED_PIXELS = TILE_AREA / BACKWARD_PIXEL_STRIDE;
#endif

groupshared uint2  gs_checkpoints[NUM_WARPS][STAGED_PIXELS]; // (T,RGB) as fp16

// Pixels the per-bucket backward advances together (independent scans that overlap their latency).
static const int PIXELS_PER_STEP = 2;
typealias PixelStepVector = vector<float, PIXELS_PER_STEP>;

[shader("compute")]
[numthreads(TILE_AREA, 1, 1)]
void backwardRasterizePerSplat(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    // Compact blend record packed by bin_count: the random (sorted-order) gather reads only what it uses.
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<uint> bucket_offsets,
    StructuredBuffer<uint2> raster_checkpoints,
    StructuredBuffer<CameraData> camera,
    Texture2D<float4> output_image,
    Texture2D<uint> gaussian_count_per_pixel,
    Texture2D<float4> dL_dC_texture,
    // Tile-summed BlendData seeds for projection_backward.slang; the color grads below are final.
    RWStructuredBuffer<fixed_t> grad_mean2d_x,
    RWStructuredBuffer<fixed_t> grad_mean2d_y,
    RWStructuredBuffer<fixed_t> grad_conic_a,
    RWStructuredBuffer<fixed_t> grad_conic_b,
    RWStructuredBuffer<fixed_t> grad_conic_c,
    RWStructuredBuffer<fixed_t> grad_amplitude,
    RWStructuredBuffer<fixed_t> grad_opacity,   // opaque_core's direct falloff term only
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    RWStructuredBuffer<fixed_t> grad_2d_x_iter,
    RWStructuredBuffer<fixed_t> grad_2d_y_iter,
    // Densify-window sum of each splat's blend weight alpha * T; written only when track_blend_weight != 0.
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    uniform uint track_blend_weight,
    // Screen-gradient tracking for densification (grad_2d_*_iter); off once densification ends.
    uniform uint track_screen_grad,
    // Visited pixel subset in [0, BACKWARD_PIXEL_STRIDE); the host rotates it per iteration.
    uniform uint pixel_phase,
#if STBN_ENABLED
    // stbn_slice is the image's visit count + phase (not the iteration), walking the mask's temporal axis.
    StructuredBuffer<uint> stbn_table,
    uniform uint2 stbn_dims,
    uniform uint stbn_slice,
    uniform uint stbn_tile_pixels,
#endif
    // Compositor extinction hardness k (1 = alpha-over). See core/compositor.slang.
    uniform float extinction_hardness)
{
    uint tid = gtid.x;
    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 num_tiles = (frame_dim_px + uint2(TILE_WIDTH, TILE_HEIGHT) - 1u)
                      / uint2(TILE_WIDTH, TILE_HEIGHT);
    // 1D dispatch: gid.x is the linear tile index, unlike the per-pixel backward's 2D grid.
    uint tile_idx = gid.x;
    uint tile_x = tile_idx % num_tiles.x;
    uint tile_y = tile_idx / num_tiles.x;
    if (tile_y >= num_tiles.y) return;

    uint t_start = tile_start[tile_idx];
    uint t_end   = tile_end[tile_idx];
    uint tile_count = (t_end > t_start) ? (t_end - t_start) : 0u;
    if (tile_count == 0u) return;

    uint tile_bucket_base = bucket_offsets[tile_idx];

    float4x4 world_to_view = camera[0].view_matrix;
    float4x4 view_to_clip  = camera[0].proj_matrix;
    float2 frame_dim = camera[0].image_size;

    uint tile_origin_x = tile_x * TILE_WIDTH;
    uint tile_origin_y = tile_y * TILE_HEIGHT;
    uint2 my_pixel = uint2(tile_origin_x + (tid % TILE_WIDTH),
                           tile_origin_y + (tid / TILE_WIDTH));
    bool my_pixel_valid = (my_pixel.x < frame_dim_px.x && my_pixel.y < frame_dim_px.y);
#if STBN_ENABLED
    // Tile-uniform: the workgroup shares one mask block; slot j is the j-th sampled pixel.
    uint stbn_base = stbnBlockBase(uint2(tile_origin_x, tile_origin_y),
                                   stbn_dims, stbn_slice);
    // Mask on: the table's per-tile count (it varies under a global slice threshold), not the uniform.
    // Mask off: never the table (the loss weights every pixel); the list permutes the whole tile.
    uint visit_count = stbnActive(stbn_tile_pixels)
        ? min(stbnTileCount(stbn_table, stbn_base), STBN_VISIT_CAPACITY)
        : TILE_AREA;
    if (tid < visit_count)
        gs_stbn_visit[0][tid] = stbnPixelAtSlot(stbn_table, stbn_base, tid);
#else
    uint visit_count = TILE_AREA;
#endif
    if (my_pixel_valid)
    {
        float gain = camera[0].lensGain(my_pixel);
        gs_dLdC[tid]      = dL_dC_texture[my_pixel] * float4(gain.xxx, 1.0);
        // T_final = 1 - alpha (forward wrote output_image.a = 1-T).
        float4 out_px     = output_image[my_pixel];
        gs_Tfinal[tid]    = 1.0 - out_px.a;
        gs_Ctotal[tid]    = out_px.rgb / gain;
        gs_processed[tid] = gaussian_count_per_pixel[my_pixel];
    }
    else
    {
        gs_dLdC[tid]      = float4(0.0);
        gs_Tfinal[tid]    = 1.0;
        gs_Ctotal[tid]    = float3(0.0);
        gs_processed[tid] = 0u;   // no splat contributes to an OOB pixel
    }
    GroupMemoryBarrierWithGroupSync();

    // Saturation early-out: buckets past ceil(max_processed / P) have no contributing pixel.
    if (tid == 0u) gs_max_processed = 0u;
    GroupMemoryBarrierWithGroupSync();
#if STBN_ENABLED
    // Sampled pixels only: an unsampled deeper ray would keep zero-contribution buckets alive.
    if (stbnSelected(stbn_table, my_pixel, stbn_dims, stbn_slice, stbn_tile_pixels))
        InterlockedMax(gs_max_processed, gs_processed[tid]);
#else
    InterlockedMax(gs_max_processed, gs_processed[tid]);
#endif
    GroupMemoryBarrierWithGroupSync();
    uint max_processed = gs_max_processed;

    uint lane = WaveGetLaneIndex() % RASTER_BUCKET_SIZE;
    uint warp_idx = tid / RASTER_BUCKET_SIZE;
    // Truncate to the buckets some pixel actually reached (vs. tile_count).
    uint num_buckets = (max_processed + RASTER_BUCKET_SIZE - 1u) / RASTER_BUCKET_SIZE;

    [loop]
    for (uint base_bucket = 0u; base_bucket < num_buckets; base_bucket += NUM_WARPS)
    {
        uint bucket = base_bucket + warp_idx;
        bool bucket_valid = (bucket < num_buckets);

        uint local_splat = bucket * RASTER_BUCKET_SIZE + lane;
        bool splat_valid = bucket_valid && (local_splat < tile_count);

        // Masked lanes hold junk but never write; they are scan identities via alpha = 0.
        uint g_idx = 0u;
        BlendData blend_only_data;
        if (splat_valid)
        {
            g_idx = sorted_gaussian_ids[t_start + local_splat];
            blend_only_data = blend_data[g_idx];
        }

        float2 acc_mean2d = float2(0.0);
        float3 acc_conic  = float3(0.0);
        float  acc_amplitude = 0.0;
        float  acc_opacity = 0.0;
        float3 acc_color  = float3(0.0);
        float  acc_absx = 0.0;
        float  acc_absy = 0.0;
        float  acc_weight = 0.0;

        // Same GaussianPrimitive as the forward; masked lanes get a finite zero prim.
        GaussianPrimitive prim = splat_valid ? GaussianPrimitive.make(blend_only_data)
                                             : GaussianPrimitive.none();
        float3 c_i = prim.color();

        uint cp_bucket = tile_bucket_base + bucket;
        uint bucket_first_splat = bucket * RASTER_BUCKET_SIZE;

        // Barriers are legal here (block-uniform trip count): WAR against the previous iteration's
        // reads, then RAW after staging because the pixel loop reads entries staged by other lanes.
        GroupMemoryBarrierWithGroupSync();
        if (bucket_valid)
        {
            uint cp_base = checkpointIndex(cp_bucket, 0u);
#if STBN_ENABLED
            // Slot k holds the k-th sampled pixel's checkpoint, indexed by visit slot below.
            for (uint k = lane; k < visit_count; k += RASTER_BUCKET_SIZE)
                gs_checkpoints[warp_idx][k] =
                    raster_checkpoints[cp_base + gs_stbn_visit[0][k]];
#else
            uint phase = pixel_phase % BACKWARD_PIXEL_STRIDE;  // 0 at STRIDE=1
            // Slot k holds pixel p = phase + k * STRIDE, exactly the pixels the loop visits.
            for (uint k = lane; k < STAGED_PIXELS; k += RASTER_BUCKET_SIZE)
                gs_checkpoints[warp_idx][k] = raster_checkpoints[cp_base + phase + k * BACKWARD_PIXEL_STRIDE];
#endif
        }
        GroupMemoryBarrierWithGroupSync();

        // All 32 lanes iterate in lockstep for the wave scans; v is the visit slot (the pixel without STBN).
        [loop]
        for (uint v = 0u; v < visit_count; ++v)
        {
#if STBN_ENABLED
            // Warp-uniform (tile-uniform list); slot v is also the checkpoint slot.
            uint p = gs_stbn_visit[0][v];
            uint checkpoint_slot = v;
#else
            uint p = v;
#endif
            // Saturation skip (ray ended before this bucket); warp-uniform, so the wave scans stay in sync.
            uint processed = gs_processed[p];
            if (processed <= bucket_first_splat)
                continue;

#if !STBN_ENABLED
            // Stride subsampling; warp-uniform (p, pixel_phase), so the wave scans stay valid.
            if (BACKWARD_PIXEL_STRIDE > 1u &&
                (p % BACKWARD_PIXEL_STRIDE) != (pixel_phase % BACKWARD_PIXEL_STRIDE))
                continue;
#endif

            // Lanes past the pixel's early break get alpha = 0: a scan identity (T_step = 1, c*alpha*T = 0).
            bool contributes = splat_valid && (local_splat < processed);

#if !STBN_ENABLED
            // Visited pixels are compacted to slot (p - phase) / STRIDE.
            uint checkpoint_slot = (p - (pixel_phase % BACKWARD_PIXEL_STRIDE))
                                   / BACKWARD_PIXEL_STRIDE;
#endif
            float T_checkpoint; float3 C_checkpoint;
            unpackCheckpoint(gs_checkpoints[warp_idx][checkpoint_slot], T_checkpoint, C_checkpoint);

            float2 pixel_center = float2(tile_origin_x + (p % TILE_WIDTH),
                                         tile_origin_y + (p / TILE_WIDTH)) + 0.5;

            float alpha = 0.0;
            float alpha_grad_scale = 0.0;
            if (contributes)
            {
                float alpha_raw = prim.coverage(pixel_center);
                alpha = min(alpha_raw, ALPHA_MAX);
                alpha_grad_scale = (alpha_raw <= ALPHA_MAX) ? 1.0 : 0.0;
                // Must match the forward's alpha-min skip, or the T reconstruction diverges from it.
                if (alpha < ALPHA_MIN_TRACK)
                {
                    alpha = 0.0;
                    alpha_grad_scale = 0.0;
                }
            }

            // hardness 1 = alpha-over, k > 1 sharpens extinction (core/compositor.slang).
            Compositor comp;
            comp.hardness = extinction_hardness;
            float T_step = comp.transmittance(alpha);

            float3 dL_dC = gs_dLdC[p].rgb;

#if BACKWARD_BLEND_SCAN_MODE == 0
            // dL_dC is warp-uniform, so dot(dL_dC, .) commutes through the prefix sum: a scalar scan suffices.
            float dLdC_weight = dot(dL_dC, c_i) * comp.weight(alpha);   // 0 when masked
            float T_prefix, dLdC_C_in_front_prefix;
            blendPrefixExclusive(T_step, dLdC_weight, lane, T_prefix, dLdC_C_in_front_prefix);
            float T_i     = T_checkpoint * T_prefix;                   // pre-splat transmittance
            float alpha_T = comp.weight(alpha) * T_i;          // this splat's blend weight
            // dot(dL_dC, c_i * alpha * T_i): this splat's share of dot(dL_dC, C_in_front_incl).
            float dLdC_contrib = dLdC_weight * T_i;
            // dot(dL_dC, C_in_front_excl(i)) = dot(dL_dC, C_checkpoint) + prefixsum.
            float dLdC_C_in_front = dot(dL_dC, C_checkpoint) + T_checkpoint * dLdC_C_in_front_prefix;   // exclusive
#else
            float T_prefix = bucketPrefixProduct(T_step);
            float T_i     = T_checkpoint * T_prefix;
            float alpha_T = comp.weight(alpha) * T_i;          // this splat's blend weight
            float3 contrib = c_i * alpha_T;                    // 0 when masked
            // C_in_front(i) = C_checkpoint + sum of contrib for lower lanes.
            float3 C_in_front = C_checkpoint + bucketPrefixSum(contrib);
#endif

            if (contributes)
            {
                float  dL_dA = gs_dLdC[p].a;
                float  T_final = gs_Tfinal[p];
                float3 C_total = gs_Ctotal[p];

                float oneMinusAlpha = 1.0 - alpha;

                // shDC is affine, so the color seed is summed here and scaled by SH_C0 after the loop.
                acc_color += dL_dC * alpha_T;
                acc_weight += alpha_T;

#if BACKWARD_BLEND_SCAN_MODE == 0
                // dot(dL_dC, C_behind) with C_behind = C_total - C_in_front(i) - c_i * alpha_i * T_i.
                float dLdC_Cbehind = dot(dL_dC, C_total) - dLdC_C_in_front - dLdC_contrib;
                // The compositor owns the alpha-over vs hardened-extinction math.
                float dL_dalpha = comp.coverageGrad(alpha, dot(dL_dC, c_i), T_i,
                                                    dLdC_Cbehind, dL_dA, T_final);
#else
                // C_behind(i) = sum_{j>i, j<processed} c_j * alpha_j * T_j.
                float3 C_behind = C_total - C_in_front - contrib;
                // Same Compositor as the fused path, so both scan modes honor extinction_hardness.
                float dL_dalpha = comp.coverageGrad(alpha, dot(dL_dC, c_i), T_i,
                                                    dot(dL_dC, C_behind), dL_dA, T_final);
#endif
                float dL_d_alpha_raw = dL_dalpha * alpha_grad_scale;

                var dp_prim = diffPair(prim);

                bwd_diff(primitiveCoverage<GaussianPrimitive>)(dp_prim, pixel_center, dL_d_alpha_raw);

                acc_mean2d += dp_prim.d.mean;
                acc_conic  += dp_prim.d.conic;
                acc_amplitude += dp_prim.d.amplitude;
                acc_opacity += dp_prim.d.opacity;

                if (alpha >= ALPHA_MIN_TRACK)
                {
                    acc_absx += abs(dp_prim.d.mean.x);
                    acc_absy += abs(dp_prim.d.mean.y);
                }
            }
        }

        if (splat_valid)
        {
            // shDC = 0.5 + SH_C0 * sh0, so dL/dsh0 = SH_C0 * the accumulated seed.
            acc_color *= SH_C0;

            // Scale all sums by STRIDE (unbiased); STBN's TILE_AREA/k compensation already rides in dL_dC.
            if (BACKWARD_PIXEL_STRIDE > 1u)
            {
                float s = float(BACKWARD_PIXEL_STRIDE);
                acc_mean2d *= s;
                acc_conic  *= s;
                acc_amplitude *= s;
                acc_opacity *= s;
                acc_color  *= s;
                acc_absx *= s;
                acc_absy *= s;
                acc_weight *= s;
            }
            if (track_blend_weight != 0u)
            {
                // STBN visited visit_count of the tile's pixels; scale to all.
                float coverage = float(TILE_AREA) / float(max(visit_count, 1u));
                InterlockedAdd(blend_weight_accum[g_idx], toFixed(acc_weight * coverage));
            }

            // projection_backward.slang applies J^T once per gaussian to these tile sums.
            InterlockedAdd(grad_mean2d_x[g_idx], toFixed(acc_mean2d.x));
            InterlockedAdd(grad_mean2d_y[g_idx], toFixed(acc_mean2d.y));
            InterlockedAdd(grad_conic_a[g_idx], toFixed(acc_conic.x));
            InterlockedAdd(grad_conic_b[g_idx], toFixed(acc_conic.y));
            InterlockedAdd(grad_conic_c[g_idx], toFixed(acc_conic.z));
            InterlockedAdd(grad_amplitude[g_idx], toFixed(acc_amplitude));
#if SPLAT_KERNEL == 3
            InterlockedAdd(grad_opacity[g_idx], toFixed(acc_opacity));
#endif
            InterlockedAdd(grad_color_r[g_idx], toFixed(acc_color.x));
            InterlockedAdd(grad_color_g[g_idx], toFixed(acc_color.y));
            InterlockedAdd(grad_color_b[g_idx], toFixed(acc_color.z));
            if (track_screen_grad != 0u)
            {
                InterlockedAdd(grad_2d_x_iter[g_idx], toFixed(acc_absx));
                InterlockedAdd(grad_2d_y_iter[g_idx], toFixed(acc_absy));
            }
        }

        // No barrier here: each warp's scans are self-contained and the per-pixel LDS is read-only.
    }
}


// The backward in use: flat, one warp per live bucket (see live_buckets.slang).
[shader("compute")]
[numthreads(TILE_AREA, 1, 1)]
void backwardRasterizePerBucket(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<uint> bucket_offsets,
    StructuredBuffer<uint2> live_buckets,        // (tile, local_bucket) per slot
    StructuredBuffer<uint> live_bucket_total,    // [1]: number of live buckets
    StructuredBuffer<uint2> raster_checkpoints,
    StructuredBuffer<CameraData> camera,
    Texture2D<float4> output_image,
    Texture2D<uint> gaussian_count_per_pixel,
    Texture2D<float4> dL_dC_texture,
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
    RWStructuredBuffer<fixed_t> grad_2d_x_iter,
    RWStructuredBuffer<fixed_t> grad_2d_y_iter,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    uniform uint track_blend_weight,
    uniform uint track_screen_grad,
    uniform uint pixel_phase,
#if STBN_ENABLED
    StructuredBuffer<uint> stbn_table,
    uniform uint2 stbn_dims,
    uniform uint stbn_slice,
    uniform uint stbn_tile_pixels,
#endif
    uniform float extinction_hardness)
{
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex() % RASTER_BUCKET_SIZE;
    uint warp_idx = tid / RASTER_BUCKET_SIZE;

    // Tail warps (slot >= live_total) must still reach the staging barrier, so they return after it.
    uint live_total = live_bucket_total[0];
    uint group = gid.x + gid.y * LINEAR_DISPATCH_WIDTH;
    // Skip whole padded groups before the staging barrier; a partial group must still reach it.
    if (live_total == 0u || group > (live_total - 1u) / NUM_WARPS) return;
    uint slot = group * NUM_WARPS + warp_idx;
    bool bucket_valid = (slot < live_total);

    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 grid_tiles = (frame_dim_px + uint2(TILE_WIDTH, TILE_HEIGHT) - 1u)
                       / uint2(TILE_WIDTH, TILE_HEIGHT);

    uint tile_idx = 0u, local_bucket = 0u;
    uint t_start = 0u, tile_count = 0u;
    uint tile_origin_x = 0u, tile_origin_y = 0u;
    uint cp_bucket = 0u, bucket_first_splat = 0u;
    if (bucket_valid)
    {
        uint2 lb = live_buckets[slot];
        tile_idx = lb.x;
        local_bucket = lb.y;
        uint tile_x = tile_idx % grid_tiles.x;
        uint tile_y = tile_idx / grid_tiles.x;
        tile_origin_x = tile_x * TILE_WIDTH;
        tile_origin_y = tile_y * TILE_HEIGHT;
        t_start = tile_start[tile_idx];
        uint t_end = tile_end[tile_idx];
        tile_count = (t_end > t_start) ? (t_end - t_start) : 0u;
        cp_bucket = bucket_offsets[tile_idx] + local_bucket;
        bucket_first_splat = local_bucket * RASTER_BUCKET_SIZE;
    }

    uint phase = pixel_phase % BACKWARD_PIXEL_STRIDE;   // 0 at STRIDE=1
#if STBN_ENABLED
    // Per-warp visit list: warps in one workgroup can own buckets of different tiles.
    uint visit_count = 0u;
    if (bucket_valid)
    {
        uint stbn_base = stbnBlockBase(uint2(tile_origin_x, tile_origin_y),
                                       stbn_dims, stbn_slice);
        // Table count when the mask is on, the full tile when off (see backwardRasterizePerSplat).
        visit_count = stbnActive(stbn_tile_pixels)
            ? min(stbnTileCount(stbn_table, stbn_base), STBN_VISIT_CAPACITY)
            : TILE_AREA;
        uint cp_base = checkpointIndex(cp_bucket, 0u);
        for (uint k = lane; k < visit_count; k += RASTER_BUCKET_SIZE)
        {
            uint p = stbnPixelAtSlot(stbn_table, stbn_base, k);
            gs_stbn_visit[warp_idx][k] = p;
            gs_checkpoints[warp_idx][k] = raster_checkpoints[cp_base + p];
        }
    }
#else
    uint visit_count = TILE_AREA;
    if (bucket_valid)
    {
        uint cp_base = checkpointIndex(cp_bucket, 0u);
        for (uint k = lane; k < STAGED_PIXELS; k += RASTER_BUCKET_SIZE)
            gs_checkpoints[warp_idx][k] = raster_checkpoints[cp_base + phase + k * BACKWARD_PIXEL_STRIDE];
    }
#endif
    // RAW: the pixel loop reads checkpoints staged by other lanes; every warp must arrive first.
    GroupMemoryBarrierWithGroupSync();
    if (!bucket_valid) return;

    uint local_splat = local_bucket * RASTER_BUCKET_SIZE + lane;
    bool splat_valid = (local_splat < tile_count);
    uint g_idx = 0u;
    BlendData blend_only_data;
    if (splat_valid)
    {
        g_idx = sorted_gaussian_ids[t_start + local_splat];
        blend_only_data = blend_data[g_idx];
    }

    float2 acc_mean2d = float2(0.0);
    float3 acc_conic  = float3(0.0);
    float  acc_amplitude = 0.0;
    float  acc_opacity = 0.0;
    float3 acc_color  = float3(0.0);
    float  acc_absx = 0.0;
    float  acc_absy = 0.0;
    float  acc_weight = 0.0;

    GaussianPrimitive prim = splat_valid ? GaussianPrimitive.make(blend_only_data)
                                         : GaussianPrimitive.none();
    float3 c_i = prim.color();

    // hardness 1 = alpha-over, k > 1 sharpens extinction (core/compositor.slang).
    Compositor comp;
    comp.hardness = extinction_hardness;

    // The warp shares this 8x8 tile. Compute two gains per lane and reuse them for every visit.
    uint2 origin = uint2(tile_origin_x, tile_origin_y);
    uint2 first = origin + uint2(lane % TILE_WIDTH, lane / TILE_WIDTH);
    float2 gainPair = float2(camera[0].lensGain(first),
                             camera[0].lensGain(first + uint2(0u, RASTER_BUCKET_SIZE / TILE_WIDTH)));

    // Visit slot k is pixel phase + k * STRIDE (or the k-th STBN sample) and checkpoint k. PIXELS_PER_STEP
    // slots per iteration: their loads and wave scans are independent, so they hide each other's latency.
#if STBN_ENABLED
    uint slot_count = visit_count;
#else
    uint slot_count = STAGED_PIXELS; //unless we have the stochastic stride on, this is == TILE_AREA
#endif
    [loop]
    for (uint v = 0u; v < slot_count; v += PIXELS_PER_STEP)
    {
        uint slot[PIXELS_PER_STEP];
        uint2 pixel[PIXELS_PER_STEP];
        uint processed[PIXELS_PER_STEP];
        uint max_processed = 0u;
        [unroll]
        for (uint j = 0u; j < PIXELS_PER_STEP; ++j)
        {
            slot[j] = min(v + j, slot_count - 1u);
#if STBN_ENABLED
            uint p = gs_stbn_visit[warp_idx][slot[j]];
#else
            uint p = phase + slot[j] * BACKWARD_PIXEL_STRIDE;
#endif
            pixel[j] = uint2(tile_origin_x + (p % TILE_WIDTH), tile_origin_y + (p / TILE_WIDTH));
            bool visited = (v + j < slot_count)
                && pixel[j].x < frame_dim_px.x && pixel[j].y < frame_dim_px.y;
            processed[j] = visited ? gaussian_count_per_pixel[pixel[j]] : 0u;
            max_processed = max(max_processed, processed[j]);
            // An unvisited partner still loads (in bounds) but contributes nothing.
            pixel[j] = min(pixel[j], frame_dim_px - 1u);
        }
        // Saturation skip: every ray ended before this bucket. Warp-uniform, so the scans stay in lockstep.
        if (max_processed <= bucket_first_splat)
            continue;

        // Lanes past a pixel's early break get alpha = 0: a scan identity (T_step = 1, c*alpha*T = 0).
        bool contributes[PIXELS_PER_STEP];
        float2 pixel_center[PIXELS_PER_STEP];
        float alpha[PIXELS_PER_STEP];
        bool alpha_unclamped[PIXELS_PER_STEP];
        float T_checkpoint[PIXELS_PER_STEP];
        float3 C_checkpoint[PIXELS_PER_STEP];
        float dLdC_c[PIXELS_PER_STEP];
        float dLdC_C_checkpoint[PIXELS_PER_STEP];
        float4 dLdC4[PIXELS_PER_STEP];
        float4 C_total[PIXELS_PER_STEP];
        PixelStepVector T_step;
        PixelStepVector dLdC_weight;
        [unroll]
        for (uint j = 0u; j < PIXELS_PER_STEP; ++j)
        {
            contributes[j] = splat_valid && (local_splat < processed[j]);
            pixel_center[j] = float2(pixel[j]) + 0.5;
            unpackCheckpoint(gs_checkpoints[warp_idx][slot[j]], T_checkpoint[j], C_checkpoint[j]);
            dLdC4[j] = dL_dC_texture[pixel[j]];
            C_total[j] = output_image[pixel[j]];
            uint2 local = pixel[j] - origin;
            uint index = local.y * TILE_WIDTH + local.x;
            float gain = WaveReadLaneAt(index < RASTER_BUCKET_SIZE ? gainPair.x : gainPair.y,
                                        bucketWaveLane(index % RASTER_BUCKET_SIZE));
            dLdC4[j].rgb *= gain;
            C_total[j].rgb /= gain;  // Checkpoints and splat colors are in scene space.
            dLdC_c[j] = dot(dLdC4[j].rgb, c_i);
            dLdC_C_checkpoint[j] = dot(dLdC4[j].rgb, C_checkpoint[j]);

            alpha[j] = 0.0;
            alpha_unclamped[j] = false;
            if (contributes[j])
            {
                float alpha_raw = prim.coverage(pixel_center[j]);
                alpha[j] = min(alpha_raw, ALPHA_MAX);
                alpha_unclamped[j] = (alpha_raw <= ALPHA_MAX);
                if (alpha[j] < ALPHA_MIN_TRACK)
                {
                    alpha[j] = 0.0;
                    alpha_unclamped[j] = false;
                }
            }
            T_step[j] = comp.transmittance(alpha[j]);
            dLdC_weight[j] = dLdC_c[j] * comp.weight(alpha[j]);
        }

#if BACKWARD_BLEND_SCAN_MODE == 0
        PixelStepVector T_prefix, dLdC_C_in_front_prefix;
        blendPrefixExclusive(T_step, dLdC_weight, lane, T_prefix, dLdC_C_in_front_prefix);
#else
        PixelStepVector T_prefix;
        [unroll]
        for (uint j = 0u; j < PIXELS_PER_STEP; ++j)
            T_prefix[j] = bucketPrefixProduct(T_step[j]);
#endif

        [unroll]
        for (uint j = 0u; j < PIXELS_PER_STEP; ++j)
        {
            float T_i     = T_checkpoint[j] * T_prefix[j];
            float alpha_T = comp.weight(alpha[j]) * T_i;
#if BACKWARD_BLEND_SCAN_MODE == 0
            float dLdC_contrib = dLdC_weight[j] * T_i;
            float dLdC_C_in_front = dLdC_C_checkpoint[j] + T_checkpoint[j] * dLdC_C_in_front_prefix[j];
#else
            float3 contrib = c_i * alpha_T;
            float3 C_in_front = C_checkpoint[j] + bucketPrefixSum(contrib);
#endif

            if (contributes[j])
            {
                float  T_final = 1.0 - C_total[j].a;

                acc_color += dLdC4[j].rgb * alpha_T;
                acc_weight += alpha_T;

#if BACKWARD_BLEND_SCAN_MODE == 0
                float dLdC_Cbehind = dot(dLdC4[j].rgb, C_total[j].rgb) - dLdC_C_in_front - dLdC_contrib;
                float dL_dalpha = comp.coverageGrad(alpha[j], dLdC_c[j], T_i, dLdC_Cbehind, dLdC4[j].a,
                                                    T_final);
#else
                // C_total = C_in_front + contrib + C_behind.
                float3 C_behind = C_total[j].rgb - C_in_front - contrib;
                float dL_dalpha = comp.coverageGrad(alpha[j], dLdC_c[j], T_i,
                                                    dot(dLdC4[j].rgb, C_behind), dLdC4[j].a, T_final);
#endif
                var dp_prim = diffPair(prim);
                bwd_diff(primitiveCoverage<GaussianPrimitive>)(
                    dp_prim, pixel_center[j], alpha_unclamped[j] ? dL_dalpha : 0.0);

                acc_mean2d += dp_prim.d.mean;
                acc_conic  += dp_prim.d.conic;
                acc_amplitude += dp_prim.d.amplitude;
                acc_opacity += dp_prim.d.opacity;

                if (alpha[j] >= ALPHA_MIN_TRACK)
                {
                    acc_absx += abs(dp_prim.d.mean.x);
                    acc_absy += abs(dp_prim.d.mean.y);
                }
            }
        }
    }

    if (splat_valid)
    {
        // shDC = 0.5 + SH_C0 * sh0, so dL/dsh0 = SH_C0 * the accumulated seed.
        acc_color *= SH_C0;

        if (BACKWARD_PIXEL_STRIDE > 1u)
        {
            float s = float(BACKWARD_PIXEL_STRIDE);
            acc_mean2d *= s;
            acc_conic  *= s;
            acc_amplitude *= s;
            acc_opacity *= s;
            acc_color  *= s;
            acc_absx *= s;
            acc_absy *= s;
            acc_weight *= s;
        }
        if (track_blend_weight != 0u)
        {
            float coverage = float(TILE_AREA) / float(max(visit_count, 1u));
            InterlockedAdd(blend_weight_accum[g_idx], toFixed(acc_weight * coverage));
        }
        InterlockedAdd(grad_mean2d_x[g_idx], toFixed(acc_mean2d.x));
        InterlockedAdd(grad_mean2d_y[g_idx], toFixed(acc_mean2d.y));
        InterlockedAdd(grad_conic_a[g_idx], toFixed(acc_conic.x));
        InterlockedAdd(grad_conic_b[g_idx], toFixed(acc_conic.y));
        InterlockedAdd(grad_conic_c[g_idx], toFixed(acc_conic.z));
        InterlockedAdd(grad_amplitude[g_idx], toFixed(acc_amplitude));
#if SPLAT_KERNEL == 3
        InterlockedAdd(grad_opacity[g_idx], toFixed(acc_opacity));
#endif
        InterlockedAdd(grad_color_r[g_idx], toFixed(acc_color.x));
        InterlockedAdd(grad_color_g[g_idx], toFixed(acc_color.y));
        InterlockedAdd(grad_color_b[g_idx], toFixed(acc_color.z));
        if (track_screen_grad != 0u)
        {
            InterlockedAdd(grad_2d_x_iter[g_idx], toFixed(acc_absx));
            InterlockedAdd(grad_2d_y_iter[g_idx], toFixed(acc_absy));
        }
    }
}

#endif
