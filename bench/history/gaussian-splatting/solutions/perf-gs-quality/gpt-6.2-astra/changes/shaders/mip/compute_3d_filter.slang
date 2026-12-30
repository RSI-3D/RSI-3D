// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "../common/types.slang"
#include "../primitives/gaussian/project.slang"

// One group of THREADS_PER_SPLAT lanes per gaussian, each striding over cameras for a min
// view-space depth; this cuts per-splat latency when few live gaussians under-occupy the device.
static const uint THREADS_PER_SPLAT = 32;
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
    uint groups = max((count + 127u) / 128u, 1u);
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

struct CameraPlanes
{
    float4 clip_x;
    float4 clip_y;
    float4 clip_w;
    float4 view_z;
};

// Adjacent lanes process adjacent splats against the same camera planes.
[shader("compute")]
[numthreads(128, 1, 1)]
void computeMip3DFilter(
    uint3 group_id: SV_GroupID,
    uint3 tid: SV_GroupThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraPlanes> cameras,
    RWStructuredBuffer<float> filter_3D,
    uniform uint num_cameras,
    uniform float filter_coef,
    uniform uint max_splats)
{
    uint gid = (group_id.x + group_id.y * MIP_DISPATCH_WIDTH) * 128u + tid.x;
    if (gid >= min(max_splats, num_gaussians_counter[0])) return;
    float4 pos = float4(gaussians[gid].mean, 1.0);
    float nearest = 1e30;
    for (uint i = 0u; i < num_cameras; ++i)
    {
        CameraPlanes cam = cameras[i];
        float z = dot(cam.view_z, pos);
        if (z <= 0.2 || z >= nearest) continue;
        float limit = 1.3 * abs(dot(cam.clip_w, pos));
        if (abs(dot(cam.clip_x, pos)) <= limit && abs(dot(cam.clip_y, pos)) <= limit)
            nearest = z;
    }
    filter_3D[gid] = nearest < 1e30 ? nearest * filter_coef : 0.0;
}
