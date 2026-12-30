// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Exclusive prefix scan of a uint buffer (out[0] = 0) that also writes the total sum.
// Level-agnostic: the host chains 2 levels (n <= SCAN_BLOCK_SIZE^2) or 3 (n <= SCAN_BLOCK_SIZE^3).

#ifndef TRAINER_SCAN_SLANG
#define TRAINER_SCAN_SLANG

#include "common/execution.slang"
// scanBlockSums is a single workgroup, so it scans at most SCAN_BLOCK_SIZE block sums.
static const uint SCAN_MAX_BLOCKS = 1024;
static const uint SCAN_MAX_WARPS = SCAN_BLOCK_SIZE / 16u;

groupshared uint _scan_warp_sums[SCAN_MAX_WARPS];
groupshared uint _scan_block_total;

// Warp-level exclusive block scan (2 barriers instead of 24); returns the block total.
uint _scan_block_exclusive(uint lid, uint val, out uint excl_out)
{
    uint wave_size = WaveGetLaneCount();
    uint lane = WaveGetLaneIndex();
    uint warp_id = lid / wave_size;
    uint num_warps = (SCAN_BLOCK_SIZE + wave_size - 1u) / wave_size;

    uint w_excl = WavePrefixSum(val);
    uint w_total = WaveActiveSum(val);
    if (lane == 0u)
        _scan_warp_sums[warp_id] = w_total;
    GroupMemoryBarrierWithGroupSync();

    if (num_warps <= wave_size)
    {
        if (lid < wave_size)
        {
            uint ws = (lid < num_warps) ? _scan_warp_sums[lid] : 0u;
            uint ws_excl = WavePrefixSum(ws);
            uint total = WaveActiveSum(ws);
            if (lid < num_warps)
                _scan_warp_sums[lid] = ws_excl;
            if (lid == 0u)
                _scan_block_total = total;
        }
    }
    else if (lid == 0u)
    {
        uint running = 0u;
        for (uint w = 0u; w < num_warps; ++w)
        {
            uint ws = _scan_warp_sums[w];
            _scan_warp_sums[w] = running;
            running += ws;
        }
        _scan_block_total = running;
    }
    GroupMemoryBarrierWithGroupSync();

    excl_out = _scan_warp_sums[warp_id] + w_excl;
    return _scan_block_total;
}

[shader("compute")]
[numthreads(SCAN_BLOCK_SIZE, 1, 1)]
void scanBlock(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> in_buf,
    RWStructuredBuffer<uint> out_buf,
    RWStructuredBuffer<uint> block_sums,
    uniform uint n)
{
    uint global_idx = gid.x * SCAN_BLOCK_SIZE + lid;
    uint val = (global_idx < n) ? in_buf[global_idx] : 0u;

    uint excl;
    uint total = _scan_block_exclusive(lid, val, excl);

    if (global_idx < n) out_buf[global_idx] = excl;
    if (lid == 0u) block_sums[gid.x] = total;
}

// Single workgroup: scans num_blocks <= SCAN_MAX_BLOCKS block sums in place.
[shader("compute")]
[numthreads(SCAN_BLOCK_SIZE, 1, 1)]
void scanBlockSums(
    uint3 dtid: SV_DispatchThreadID,
    uint lid: SV_GroupIndex,
    RWStructuredBuffer<uint> block_sums,
    RWStructuredBuffer<uint> total_out,
    uniform uint num_blocks)
{
    uint val = (lid < num_blocks) ? block_sums[lid] : 0u;
    uint excl;
    uint total = _scan_block_exclusive(lid, val, excl);
    if (lid < num_blocks) block_sums[lid] = excl;
    if (lid == 0u) total_out[0] = total;
}

[shader("compute")]
[numthreads(SCAN_BLOCK_SIZE, 1, 1)]
void addBlockOffsets(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    RWStructuredBuffer<uint> out_buf,
    StructuredBuffer<uint> block_sums,
    uniform uint n)
{
    uint global_idx = gid.x * SCAN_BLOCK_SIZE + lid;
    if (global_idx >= n) return;
    out_buf[global_idx] += block_sums[gid.x];
}

#endif // TRAINER_SCAN_SLANG
