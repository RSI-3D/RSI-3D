// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Emit each splat's tile intersections into its scanned depth-ordered range.
// A stable sort on tile ID then preserves the depth order within each tile.

#include "../../common/types.slang"
#include "splat_tiles.slang"

static const uint COOPERATIVE_THRESHOLD = 64u;

void emitStrips<let Rows : bool>(SplatTiles tiles, uint splat, uint first, uint end,
                                uint num_tiles_x, uint lane, uint lanes,
                                RWStructuredBuffer<uint> tile_keys, RWStructuredBuffer<uint> values)
{
    uint start_strip = Rows ? tiles.tile_min.y : tiles.tile_min.x;
    uint end_strip = Rows ? tiles.tile_max.y : tiles.tile_max.x;
    uint pair = first;
    for (uint strip = start_strip; strip <= end_strip && pair < end; ++strip)
    {
        uint lo, hi;
        if (!tiles.stripBounds<Rows>(strip, lo, hi))
            continue;
        uint count = min(end - pair, hi - lo + 1u);
        for (uint i = lane; i < count; i += lanes)
        {
            uint x = Rows ? lo + i : strip;
            uint y = Rows ? strip : lo + i;
            tile_keys[pair + i] = y * num_tiles_x + x;
            values[pair + i] = splat;
        }
        pair += count;
    }
}

void emitSplat(BlendData blend, float2 size, uint num_tiles_x, uint splat, uint first, uint count,
               uint lane, uint lanes, RWStructuredBuffer<uint> tile_keys,
               RWStructuredBuffer<uint> values)
{
    SplatTiles tiles;
    if (!SplatTiles.make(blend, size, tiles)) return;
    if (accuTileIterateRows(tiles.tile_min, tiles.tile_max))
        emitStrips<true>(tiles, splat, first, first + count, num_tiles_x, lane, lanes, tile_keys, values);
    else
        emitStrips<false>(tiles, splat, first, first + count, num_tiles_x, lane, lanes, tile_keys, values);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void binEmit(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> depth_sorted_ids,
    StructuredBuffer<uint> depth_count,
    StructuredBuffer<uint> tile_count_per_gaussian,
    StructuredBuffer<uint> pair_offset_by_depth,
    RWStructuredBuffer<uint> tile_keys,
    RWStructuredBuffer<uint> values,
    uniform uint max_sort_pairs)
{
    uint splat = 0u, first = max_sort_pairs, count = 0u;
    if (tid.x < depth_count[0])
    {
        splat = depth_sorted_ids[tid.x];
        first = min(pair_offset_by_depth[tid.x], max_sort_pairs);
        count = min(tile_count_per_gaussian[splat], max_sort_pairs - first);
    }

    float2 size = camera[0].image_size;
    uint num_tiles_x = (uint(size.x) + TILE_WIDTH - 1u) / TILE_WIDTH;
    bool large = count >= COOPERATIVE_THRESHOLD;
    if (count != 0u && !large)
        emitSplat(blend_data[splat], size, num_tiles_x, splat, first, count, 0u, 1u, tile_keys, values);

    // A wide footprint can have hundreds of pairs. Share its emit across the wave.
    uint lane = WaveGetLaneIndex();
    while (WaveActiveAnyTrue(large))
    {
        uint leader = WaveActiveMin(large ? lane : 0xffffffffu);
        uint leader_splat = WaveReadLaneAt(splat, leader);
        emitSplat(blend_data[leader_splat], size, num_tiles_x, leader_splat,
                  WaveReadLaneAt(first, leader), WaveReadLaneAt(count, leader),
                  lane, WaveGetLaneCount(), tile_keys, values);
        large = large && lane != leader;
    }
}
