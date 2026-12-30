// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Post-sort per-tile [tile_start, tile_end) ranges in the sorted pair array; empty tiles have
// start == end, so the caller must clear both before identifyTileRanges.

#include "common/execution.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void clearTileRanges(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> tile_start,
    RWStructuredBuffer<uint> tile_end,
    RWStructuredBuffer<uint> depth_count,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<uint> active_dispatch_args,
    uniform uint num_tiles,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i == 0u)
    {
        depth_count[0] = 0u;
        uint live = min(num_gaussians_counter[0], max_splats);
        uint g256 = max((live + 255u) / 256u, 1u);
        uint g128 = max((live + (CLUSTER_SIZE - 1u)) / CLUSTER_SIZE, 1u);
        uint gcull = max((g128 + 63u) / 64u, 1u);
        active_dispatch_args[0] = g256;
        active_dispatch_args[1] = 1u;
        active_dispatch_args[2] = 1u;
        active_dispatch_args[3] = g128;
        active_dispatch_args[4] = 1u;
        active_dispatch_args[5] = 1u;
        active_dispatch_args[6] = gcull;
        active_dispatch_args[7] = 1u;
        active_dispatch_args[8] = 1u;
    }
    if (i >= num_tiles) return;
    tile_start[i] = 0;
    tile_end[i] = 0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void identifyTileRanges(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> tile_keys,    // sorted
    RWStructuredBuffer<uint> tile_start,
    RWStructuredBuffer<uint> tile_end,
    // n = scan_total[0], read on the GPU to avoid a per-frame readback.
    StructuredBuffer<uint> n_buf,
    uniform uint num_tiles)
{
    uint i = linearThreadIndex256(dtid);
    uint n = n_buf[0];
    if (i >= n) return;

    uint t = tile_keys[i];
    if (t >= num_tiles) return;

    if (i == 0)
    {
        tile_start[t] = 0;
    }
    else
    {
        uint t_prev = tile_keys[i - 1];
        if (t_prev != t)
        {
            tile_start[t] = i;
            if (t_prev < num_tiles)
                tile_end[t_prev] = i;
        }
    }
    if (i == n - 1)
    {
        tile_end[t] = n;
    }
}
