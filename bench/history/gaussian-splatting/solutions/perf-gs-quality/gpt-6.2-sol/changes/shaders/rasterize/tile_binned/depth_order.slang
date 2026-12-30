// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Each splat's tile count at its front-to-back rank, so the exclusive scan yields bin_emit's
// depth-ordered write offsets.

[shader("compute")]
[numthreads(256, 1, 1)]
void compactDepthKeys(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<uint> tile_count_per_gaussian,
    StructuredBuffer<uint> visible_offsets,
    StructuredBuffer<uint> input_depth_keys,
    RWStructuredBuffer<uint> depth_keys,
    RWStructuredBuffer<uint> depth_ids,
    uniform uint work_size)
{
    uint i = tid.x;
    if (i >= work_size || tile_count_per_gaussian[i] == 0u) return;
    uint dst = visible_offsets[i];
    depth_keys[dst] = input_depth_keys[i];
    depth_ids[dst] = i;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gatherTileCountsByDepth(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> depth_sorted_ids,
    StructuredBuffer<uint> depth_count,
    StructuredBuffer<uint> tile_count_per_gaussian,
    RWStructuredBuffer<uint> tile_count_by_depth,
    uniform uint max_splats)
{
    uint rank = dtid.x;
    if (rank >= max_splats) return;
    // The scan covers max_splats entries, so ranks past the sorted count must read zero.
    tile_count_by_depth[rank] = (rank < depth_count[0])
        ? tile_count_per_gaussian[depth_sorted_ids[rank]] : 0u;
}
