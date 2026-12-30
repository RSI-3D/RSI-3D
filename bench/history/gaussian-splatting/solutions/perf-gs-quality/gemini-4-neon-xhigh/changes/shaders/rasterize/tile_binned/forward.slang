// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Tile-binned forward rasterizer, front to back: one warp per tile with two pixels per lane (rows r and
// r + TILE_HEIGHT / 2), so each splat load serves two pixels; a workgroup holds two vertically adjacent
// tiles. Writes each pixel's early-break stop index so the backward replays the same entries.

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../primitives/gaussian/eval.slang"
#include "../../primitives/gaussian/blend.slang"
#include "blend_forward.slang"
#include "common/execution.slang"

static const uint PIXELS_PER_THREAD = 2u;
static const uint TILE_ROWS_PER_PASS = TILE_HEIGHT / PIXELS_PER_THREAD;
static const uint TILES_PER_GROUP = 2u;

[shader("compute")]
[numthreads(TILE_WIDTH, TILE_ROWS_PER_PASS * TILES_PER_GROUP, 1)]
void forwardRasterize(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    // Compact blend record packed by bin_count, gathered identically by the backward.
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,   // the value array after sort
    StructuredBuffer<CameraData> camera,
    // Ragged (CSR) (T, C_in_front) checkpoints, one per RASTER_BUCKET_SIZE splats, for the per-splat backward.
    StructuredBuffer<uint> bucket_offsets,
    RWStructuredBuffer<uint2> raster_checkpoints,
    RWTexture2D<float4> output_image,
    RWTexture2D<uint> gaussian_count_per_pixel,
    uniform float extinction_hardness)
{
    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 tile_dim = uint2(TILE_WIDTH, TILE_HEIGHT);
    uint2 num_tiles = (frame_dim_px + tile_dim - 1u) / tile_dim;
    uint2 tile = uint2(gid.x, gid.y * TILES_PER_GROUP + gtid.y / TILE_ROWS_PER_PASS);
    if (tile.y >= num_tiles.y) return;

    uint tile_idx = tile.y * num_tiles.x + tile.x;
    uint t_start = tile_start[tile_idx];
    uint t_end   = tile_end[tile_idx];
    uint tile_count = (t_end > t_start) ? (t_end - t_start) : 0;
    uint tile_bucket_base = bucket_offsets[tile_idx];

    uint2 pixel[PIXELS_PER_THREAD];
    float2 pixel_center[PIXELS_PER_THREAD];
    bool valid_pixel[PIXELS_PER_THREAD];
    uint pixel_in_tile[PIXELS_PER_THREAD];   // row-major slot in each bucket's checkpoint block
    [unroll]
    for (uint j = 0u; j < PIXELS_PER_THREAD; ++j)
    {
        uint2 in_tile = uint2(gtid.x, gtid.y % TILE_ROWS_PER_PASS + j * TILE_ROWS_PER_PASS);
        pixel[j] = tile * tile_dim + in_tile;
        pixel_center[j] = float2(pixel[j]) + 0.5;
        valid_pixel[j] = pixel[j].x < frame_dim_px.x && pixel[j].y < frame_dim_px.y;
        pixel_in_tile[j] = in_tile.y * TILE_WIDTH + in_tile.x;
    }

    float3 C[PIXELS_PER_THREAD];
    float T[PIXELS_PER_THREAD];
    uint processed[PIXELS_PER_THREAD];

#if (SPLAT_KERNEL == 0) && !defined(SPLAT_PROFILE_POWER) && COMPOSITOR_HARDNESS_ONE
    // Warp-cooperative 32-splat batch load: all 32 lanes gather 32 splats in parallel,
    // hiding DRAM latency, then broadcast each splat via register shuffle (zero LDS/barriers).
    uint lane = WaveGetLaneIndex() & 31u;
    uint warp_base = WaveGetLaneIndex() & ~31u;
    bool active[PIXELS_PER_THREAD];
    [unroll]
    for (uint j = 0u; j < PIXELS_PER_THREAD; ++j)
    {
        C[j] = float3(0.0);
        T[j] = 1.0;
        processed[j] = 0u;
        active[j] = valid_pixel[j];
    }

    for (uint b_start = 0u; b_start < tile_count; b_start += RASTER_BUCKET_SIZE)
    {
        if (!WaveActiveAnyTrue(active[0] || active[1]))
            break;

        uint bucket = tile_bucket_base + (b_start >> 5u);
        [unroll]
        for (uint j = 0u; j < PIXELS_PER_THREAD; ++j)
        {
            if (active[j])
                raster_checkpoints[checkpointIndex(bucket, pixel_in_tile[j])] =
                    packCheckpoint(T[j], C[j]);
        }

        uint load_idx = b_start + lane;
        float2 l_mean = float2(0.0);
        float3 l_conic = float3(0.0);
        float  l_amp = 0.0;
        float3 l_color = float3(0.0);
        float  l_max_m = -1.0;
        if (load_idx < tile_count)
        {
            BlendData bd = blend_data[sorted_gaussian_ids[t_start + load_idx]];
            l_mean = bd.mean;
            l_conic = bd.conic;
            l_amp = bd.amplitude;
            l_color = bd.color;
            l_max_m = log(max(l_amp * 255.0, 1e-30)) + 1e-4;
        }

        uint count = min(RASTER_BUCKET_SIZE, tile_count - b_start);
        for (uint k = 0u; k < count; ++k)
        {
            uint src_lane = warp_base + k;
            float2 s_mean  = WaveReadLaneAt(l_mean, src_lane);
            float3 s_conic = WaveReadLaneAt(l_conic, src_lane);
            float  s_amp   = WaveReadLaneAt(l_amp, src_lane);
            float3 s_color = WaveReadLaneAt(l_color, src_lane);
            float  s_max_m = WaveReadLaneAt(l_max_m, src_lane);

            uint local_index = b_start + k;
            [unroll]
            for (uint j = 0u; j < PIXELS_PER_THREAD; ++j)
            {
                if (!active[j])
                    continue;
                float2 d = pixel_center[j] - s_mean;
                float m = 0.5 * (s_conic.x * d.x * d.x + 2.0 * s_conic.y * d.x * d.y + s_conic.z * d.y * d.y);
                if (m <= s_max_m)
                {
                    float alpha = min(s_amp * exp(-m), BLEND_ALPHA_MAX);
                    if (alpha >= BLEND_ALPHA_MIN)
                    {
                        C[j] += s_color * (alpha * T[j]);
                        T[j] *= (1.0 - alpha);
                        processed[j] = local_index + 1u;
                        active[j] = T[j] >= BLEND_T_EARLY_BREAK;
                    }
                }
            }
        }
    }
#else
    GaussianSource src;
    src.blend_data = blend_data;

    blendForward<GaussianSource, PIXELS_PER_THREAD>(
        src, t_start, tile_count, pixel_center, valid_pixel,
        pixel_in_tile, tile_bucket_base, sorted_gaussian_ids,
        raster_checkpoints, extinction_hardness, C, T, processed);
#endif

    [unroll]
    for (uint j = 0u; j < PIXELS_PER_THREAD; ++j)
    {
        if (!valid_pixel[j])
            continue;
        // The backward recovers final transmittance as T = 1 - output_image.a.
        output_image[pixel[j]] = float4(C[j] * camera[0].lensGain(pixel[j]), 1.0 - T[j]);
        gaussian_count_per_pixel[pixel[j]] = processed[j];
    }
}
