// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Direct float32 GPU PLY chunk packer: packs [base_idx, base_idx + chunk_count) live Gaussians
// directly into binary_little_endian float32 PLY vertex rows (`out_cols` floats per vertex),
// eliminating all host-side fp16->fp32 conversion and strided array copies.

#include "../../common/types.slang"
#include "../../common/half_pack.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void packPlyCompactChunk(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> features_rest,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<float> out_floats,
    uniform uint base_idx,
    uniform uint chunk_count,
    uniform uint rest_floats,
    uniform uint has_filter_3d,
    uniform uint out_cols)
{
    uint local_id = dtid.x;
    if (local_id >= chunk_count) return;
    uint gid = base_idx + local_id;

    Gaussian3D g = gaussians[gid];
    uint dst = local_id * out_cols;

    out_floats[dst + 0u] = g.mean.x;
    out_floats[dst + 1u] = g.mean.y;
    out_floats[dst + 2u] = g.mean.z;
    out_floats[dst + 3u] = g.sh0.x;
    out_floats[dst + 4u] = g.sh0.y;
    out_floats[dst + 5u] = g.sh0.z;

    if (rest_floats > 0u)
    {
        uint coeffs = rest_floats / 3u;
        uint rest_words = (rest_floats + 1u) / 2u;
        uint fbase = gid * rest_words;
        for (uint k = 0u; k < coeffs; ++k)
        {
            uint base_c = k * 3u;
            out_floats[dst + 6u + k] = readHalfScalar(features_rest, fbase, base_c + 0u);
            out_floats[dst + 6u + coeffs + k] = readHalfScalar(features_rest, fbase, base_c + 1u);
            out_floats[dst + 6u + 2u * coeffs + k] = readHalfScalar(features_rest, fbase, base_c + 2u);
        }
    }

    uint tail = dst + 6u + rest_floats;
    out_floats[tail + 0u] = g.opacity;
    out_floats[tail + 1u] = g.log_scale.x;
    out_floats[tail + 2u] = g.log_scale.y;
    out_floats[tail + 3u] = g.log_scale.z;
    out_floats[tail + 4u] = g.rot_quat.x;
    out_floats[tail + 5u] = g.rot_quat.y;
    out_floats[tail + 6u] = g.rot_quat.z;
    out_floats[tail + 7u] = g.rot_quat.w;
    if (has_filter_3d != 0u)
        out_floats[tail + 8u] = filter_3D[gid];
}
