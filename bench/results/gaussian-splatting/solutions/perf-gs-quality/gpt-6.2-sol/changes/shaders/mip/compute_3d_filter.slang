// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "../common/types.slang"
#include "../primitives/gaussian/project.slang"

// A wave handles one Gaussian. Several waves share each workgroup so the GPU can
// keep more view tests in flight within its workgroup residency limit.
static const uint THREADS_PER_SPLAT = 32;
static const uint SPLATS_PER_GROUP = 4;
static const uint MIP_DISPATCH_WIDTH = 65535u;

[shader("compute")]
[numthreads(1, 1, 1)]
void prepareMipFilterArgs(
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<uint> dispatch_args,
    RWStructuredBuffer<uint> previous_count,
    uniform uint max_splats)
{
    uint count = min(num_gaussians_counter[0], max_splats);
    uint old_count = previous_count[0];
    previous_count[0] = count;
    previous_count[1] = max(old_count, count);
    uint groups = max((count + SPLATS_PER_GROUP - 1u) / SPLATS_PER_GROUP, 1u);
    dispatch_args[0] = min(groups, MIP_DISPATCH_WIDTH);
    dispatch_args[1] = (groups + MIP_DISPATCH_WIDTH - 1u) / MIP_DISPATCH_WIDTH;
    dispatch_args[2] = 1u;
    uint clear_count = old_count > count ? old_count - count : 0u;
    uint clear_groups = max((clear_count + 255u) / 256u, 1u);
    dispatch_args[3] = min(clear_groups, MIP_DISPATCH_WIDTH);
    dispatch_args[4] = (clear_groups + MIP_DISPATCH_WIDTH - 1u) / MIP_DISPATCH_WIDTH;
    dispatch_args[5] = 1u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clearMipFilterTail(
    uint3 group_id: SV_GroupID,
    uint3 thread_id: SV_GroupThreadID,
    StructuredBuffer<uint> previous_count,
    RWStructuredBuffer<float> filter_3D)
{
    uint i = previous_count[0] + (group_id.x + group_id.y * MIP_DISPATCH_WIDTH)
             * 256u + thread_id.x;
    if (i < previous_count[1]) filter_3D[i] = 0.0;
}

groupshared float s_min_z[SPLATS_PER_GROUP][THREADS_PER_SPLAT];

[shader("compute")]
[numthreads(THREADS_PER_SPLAT, SPLATS_PER_GROUP, 1)]
void computeMip3DFilter(
    uint3 group_id: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> cameras,
    RWStructuredBuffer<float> filter_3D,     // [max_splats], output
    uniform uint num_cameras,
    uniform float filter_coef,               // sqrt(0.2) / max_focal
    uniform uint max_splats)
{
    uint gid = (group_id.x + group_id.y * MIP_DISPATCH_WIDTH) * SPLATS_PER_GROUP + gtid.y;
    uint lane = gtid.x;
    bool live = gid < min(num_gaussians_counter[0], max_splats);
    float min_z = 1e30;
    if (live)
    {
        float3 mean = gaussians[gid].mean;
        for (uint c = lane; c < num_cameras; c += THREADS_PER_SPLAT)
        {
            CameraData cam = cameras[c];
            float3 vs;
            float2 px;
            float clip_w;
            projectMeanToPixel(mean, cam.view_matrix, cam.proj_matrix, cam.image_size, vs, px, clip_w);
            if (vs.z <= 0.2)
                continue;

            // In-screen test with Mip-Splatting's 1.15x margin.
            float W = cam.image_size.x;
            float H = cam.image_size.y;
            if (px.x >= -0.15 * W && px.x <= 1.15 * W &&
                px.y >= -0.15 * H && px.y <= 1.15 * H)
                min_z = min(min_z, vs.z);
        }
    }

    if (WaveGetLaneCount() == THREADS_PER_SPLAT)
        min_z = WaveActiveMin(min_z);
    else
    {
        s_min_z[gtid.y][lane] = min_z;
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0)
            for (uint i = 1u; i < THREADS_PER_SPLAT; ++i)
                min_z = min(min_z, s_min_z[gtid.y][i]);
    }

    if (live && lane == 0)
    {
        // A gaussian seen by no view needs no low-pass (and is a prune candidate).
        filter_3D[gid] = min_z < 1e30 ? min_z * filter_coef : 0.0;
    }
}
