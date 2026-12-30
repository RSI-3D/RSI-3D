// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Binning phase 1: project each live gaussian, count the tiles its ellipse touches (AccuTile) and
// key it by depth for the front-to-back splat sort that orders bin_emit's pairs.

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../primitives/gaussian/project.slang"
#include "splat_tiles.slang"

// TODO: try merging this and bin_emit.slang into a single kernel.

#include "common/execution.slang"

// Splats that touch no tile sort after every real depth and emit nothing.
static const uint UNBINNED_DEPTH_KEY = 0xFFFFFFFFu;

// Order-preserving uint key; valid because the bin cull guarantees depth > z_near > 0.
uint depthToSortable(float depth)
{
    return asuint(depth) ^ 0x80000000u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void binCount(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<Projected2DGaussian> projected_2d,
    RWStructuredBuffer<BlendData> blend_data,          // [max_splats], compact blend gather record
    RWStructuredBuffer<uint> tile_count_per_gaussian,  // [max_splats]
    RWStructuredBuffer<uint> depth_keys,               // [max_splats], sorted with depth_ids
    RWStructuredBuffer<uint> depth_ids,                // [max_splats]
    RWStructuredBuffer<uint> depth_count,              // [1] visible splats the depth sort orders
    StructuredBuffer<uint> cluster_visible,            // [ceil(max_splats/128)]
    StructuredBuffer<float> filter_3D,                 // [max_splats], mip 3D size (0=off)
    uniform uint mip_enabled,
    uniform float kernel_size,                         // 2D dilation (0.3 vanilla / 0.1 mip)
    uniform float z_near,
    uniform uint max_splats,
    uniform uint clamp_dc_color,
    uniform uint write_projected_2d)
{
    uint gid = dtid.x;
    uint live = min(num_gaussians_counter[0], max_splats);
    if (gid < max_splats)
        tile_count_per_gaussian[gid] = 0u;

    uint count = 0u;
    float depth_vs = 0.0;

    if (gid < live && cluster_visible[gid / CLUSTER_SIZE] != 0u)
    {
        Gaussian3D g = gaussians[gid];

        float2 mean_2d;
        float3 cov2d;
        float cov2d_det;

        // Mip-Splatting 3D filter and opacity compensation (1.0 when off); f3d = 0, kernel_size = 0.3 is vanilla.
        float f3d = (mip_enabled != 0u) ? filter_3D[gid] : 0.0;
        float comp;

        GaussianModel model;
        model.mean = g.mean;
        model.log_scale = g.log_scale;
        model.rot_quat = g.rot_quat;
        model.projectInto(camera[0], f3d, kernel_size, mip_enabled,
                          mean_2d, cov2d, depth_vs, cov2d_det, comp);

        if (write_projected_2d != 0u)
        {
            Projected2DGaussian proj;
            proj.mean = mean_2d;
            proj.cov2d = cov2d;
            proj.depth_vs = depth_vs;
            proj.opacity_compensation = comp;
            projected_2d[gid] = proj;
        }

        // Compact record the blend passes gather instead of gaussians + projected_2d.
        BlendData bd;
        bd.mean = mean_2d;
        bd.conic = conicFromCov(cov2d);
        bd.amplitude = splatAmplitude(g.opacity, comp);
        float3 dc = shDC(g.sh0);
        bd.color = (clamp_dc_color != 0u) ? max(dc, float3(0.0)) : dc;
        bd.opacity = g.opacity;
        blend_data[gid] = bd;

        if (depth_vs >= z_near)
        {
            SplatTiles tiles;
            if (SplatTiles.make(bd, camera[0].image_size, tiles))
            {
                uint2 unused_tile;
                count = tiles.walk(0xFFFFFFFFu, unused_tile);
                tile_count_per_gaussian[gid] = count;
            }
        }
    }

    // Compact only visible splats (count > 0) so depth_sort orders ~15-30% instead of all live slots.
    bool visible = (count > 0u);
    uint wave_count = WaveActiveCountBits(visible);
    if (wave_count > 0u)
    {
        uint wave_offset = WavePrefixCountBits(visible);
        uint base = 0u;
        if (WaveIsFirstLane())
            InterlockedAdd(depth_count[0], wave_count, base);
        base = WaveReadLaneFirst(base);
        if (visible)
        {
            uint slot = base + wave_offset;
            depth_keys[slot] = depthToSortable(depth_vs);
            depth_ids[slot] = gid;
        }
    }
}
