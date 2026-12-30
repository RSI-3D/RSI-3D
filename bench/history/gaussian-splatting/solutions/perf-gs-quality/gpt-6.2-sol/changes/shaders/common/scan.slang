// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Exclusive prefix scan of a uint buffer (out[0] = 0) that also writes the total sum.
// Level-agnostic: the host chains 2 levels (n <= SCAN_BLOCK_SIZE^2) or 3 (n <= SCAN_BLOCK_SIZE^3).

#ifndef TRAINER_SCAN_SLANG
#define TRAINER_SCAN_SLANG

#include "common/execution.slang"
// scanBlockSums is a single workgroup, so it scans at most SCAN_BLOCK_SIZE block sums.
static const uint SCAN_MAX_BLOCKS = 1024;

groupshared uint _wave_offsets[SCAN_BLOCK_SIZE];
groupshared uint _scan_total;

uint scanGroup(uint lid, uint value, out uint total)
{
    uint lanes = WaveGetLaneCount();
    uint wave = lid / lanes;
    uint wave_count = (SCAN_BLOCK_SIZE + lanes - 1u) / lanes;
    uint local_offset = WavePrefixSum(value);
    uint wave_sum = WaveActiveSum(value);
    if (WaveIsFirstLane())
        _wave_offsets[wave] = wave_sum;
    GroupMemoryBarrierWithGroupSync();

    if (wave_count <= lanes)
    {
        if (wave == 0u)
        {
            uint subtotal = lid < wave_count ? _wave_offsets[lid] : 0u;
            uint base = WavePrefixSum(subtotal);
            uint sum = WaveActiveSum(subtotal);
            if (lid < wave_count)
                _wave_offsets[lid] = base;
            if (lid == 0u)
                _scan_total = sum;
        }
    }
    else if (lid == 0u)
    {
        uint sum = 0u;
        for (uint w = 0u; w < wave_count; ++w)
        {
            uint subtotal = _wave_offsets[w];
            _wave_offsets[w] = sum;
            sum += subtotal;
        }
        _scan_total = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    total = _scan_total;
    return local_offset + _wave_offsets[wave];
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
    uniform uint n,
    uniform uint count_nonzero)
{
    uint global_idx = gid.x * SCAN_BLOCK_SIZE + lid;
    uint value = global_idx < n ? in_buf[global_idx] : 0u;
    if (count_nonzero != 0u) value = value != 0u ? 1u : 0u;
    uint total;
    uint offset = scanGroup(lid, value, total);
    if (global_idx < n) out_buf[global_idx] = offset;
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
    uint value = lid < num_blocks ? block_sums[lid] : 0u;
    uint total;
    uint offset = scanGroup(lid, value, total);
    if (lid < num_blocks) block_sums[lid] = offset;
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
