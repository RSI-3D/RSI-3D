// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Pack a contiguous slice [start, start + chunk_count) of live Gaussians into a compact
// transfer record: float32 geometry/DC/filter fields + raw float16 channel-major f_rest bits.
// Keeping f_rest in FP16 cuts GPU->CPU readback bandwidth by ~40% at SH3 while staying bit-exact.

#include "../common/types.slang"

uint readHalfBitsSoA(StructuredBuffer<uint> buf, uint gid, uint max_splats, uint scalar_idx)
{
    uint word = buf[(scalar_idx >> 1u) * max_splats + gid];
    return (scalar_idx & 1u) != 0u ? (word >> 16u) : (word & 0xFFFFu);
}

// Map channel-major PLY f_rest index p in [0, rest_floats) to coeff-major scalar index.
uint plyToCoeffMajorScalar(uint p, uint coeffs)
{
    uint ch = p / coeffs;
    uint k = p - ch * coeffs;
    return k * 3u + ch;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void packPlyVertices(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> features_rest,
    StructuredBuffer<float> filter_3d,
    RWStructuredBuffer<uint> out_words,
    uniform uint start,
    uniform uint chunk_count,
    uniform uint rest_floats,
    uniform uint max_splats,
    uniform uint has_filter_3d,
    uniform uint stride_words)
{
    uint local_i = dtid.x;
    if (local_i >= chunk_count) return;
    uint i = start + local_i;

    Gaussian3D g = gaussians[i];
    uint dst = local_i * stride_words;

    out_words[dst + 0u]  = asuint(g.mean.x);
    out_words[dst + 1u]  = asuint(g.mean.y);
    out_words[dst + 2u]  = asuint(g.mean.z);
    out_words[dst + 3u]  = asuint(g.sh0.x);
    out_words[dst + 4u]  = asuint(g.sh0.y);
    out_words[dst + 5u]  = asuint(g.sh0.z);
    out_words[dst + 6u]  = asuint(g.opacity);
    out_words[dst + 7u]  = asuint(g.log_scale.x);
    out_words[dst + 8u]  = asuint(g.log_scale.y);
    out_words[dst + 9u]  = asuint(g.log_scale.z);
    out_words[dst + 10u] = asuint(g.rot_quat.x);
    out_words[dst + 11u] = asuint(g.rot_quat.y);
    out_words[dst + 12u] = asuint(g.rot_quat.z);
    out_words[dst + 13u] = asuint(g.rot_quat.w);

    uint base = 14u;
    if (has_filter_3d != 0u)
    {
        out_words[dst + 14u] = asuint(filter_3d[i]);
        base = 15u;
    }

    if (rest_floats > 0u)
    {
        uint coeffs = rest_floats / 3u;
        uint rest_words = (rest_floats + 1u) >> 1u;
        for (uint w = 0u; w < rest_words; ++w)
        {
            uint p0 = w * 2u;
            uint lo = readHalfBitsSoA(features_rest, i, max_splats, plyToCoeffMajorScalar(p0, coeffs));
            uint hi = 0u;
            if (p0 + 1u < rest_floats)
                hi = readHalfBitsSoA(features_rest, i, max_splats, plyToCoeffMajorScalar(p0 + 1u, coeffs));
            out_words[dst + base + w] = lo | (hi << 16u);
        }
    }
}
