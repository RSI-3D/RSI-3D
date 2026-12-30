#pragma once

#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

namespace {

struct ClusterBounds {
    float3 lower;
    float3 upper;
    float extent;
    float filter;
};

struct Cluster {
    float4 center_extent;
    float4 half_filter;
};

struct MergeBounds {
    __device__ ClusterBounds operator()(const ClusterBounds& a, const ClusterBounds& b) const
    {
        return {{fminf(a.lower.x, b.lower.x), fminf(a.lower.y, b.lower.y), fminf(a.lower.z, b.lower.z)},
                {fmaxf(a.upper.x, b.upper.x), fmaxf(a.upper.y, b.upper.y), fmaxf(a.upper.z, b.upper.z)},
                fmaxf(a.extent, b.extent), fmaxf(a.filter, b.filter)};
    }
};

template <int threads, class ModelGaussian>
__global__ void build_clusters(int count, const ModelGaussian* gaussians, Cluster* clusters)
{
    const int i = blockIdx.x * threads + threadIdx.x;
    ClusterBounds bounds{{CUDART_INF_F, CUDART_INF_F, CUDART_INF_F},
                         {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F}, 0.0f, 0.0f};
    if (i < count) {
        const float4 p = gaussians[i].position_opacity;
        if (p.w >= 1.0f / 255.0f) {
            const float4 extras = gaussians[i].covariance_1;
            bounds = {{p.x, p.y, p.z}, {p.x, p.y, p.z},
                      extras.w, sqrtf(fmaxf(0.0f, extras.z))};
        }
    }
    using Reduce = cub::BlockReduce<ClusterBounds, threads>;
    __shared__ typename Reduce::TempStorage scratch;
    bounds = Reduce(scratch).Reduce(bounds, MergeBounds{});
    if (!threadIdx.x) {
        if (bounds.lower.x > bounds.upper.x) {
            clusters[blockIdx.x] = {{0, 0, 0, -1}, {0, 0, 0, 0}};
        } else {
            clusters[blockIdx.x] = {
                {(bounds.lower.x + bounds.upper.x) * 0.5f,
                 (bounds.lower.y + bounds.upper.y) * 0.5f,
                 (bounds.lower.z + bounds.upper.z) * 0.5f, bounds.extent},
                {(bounds.upper.x - bounds.lower.x) * 0.5f,
                 (bounds.upper.y - bounds.lower.y) * 0.5f,
                 (bounds.upper.z - bounds.lower.z) * 0.5f, bounds.filter},
            };
        }
    }
}

__device__ __forceinline__ float4 coordinate(CameraMatrix matrix, int row)
{
    return {matrix[row], matrix[row + 4], matrix[row + 8], matrix[row + 12]};
}

__device__ __forceinline__ float4 combine(float4 a, float scale, float4 b)
{
    return {fmaf(scale, b.x, a.x), fmaf(scale, b.y, a.y),
            fmaf(scale, b.z, a.z), fmaf(scale, b.w, a.w)};
}

__device__ __forceinline__ float upper_bound(const Cluster& c, float4 plane)
{
    const float4 m = c.center_extent;
    const float4 h = c.half_filter;
    return plane.x * m.x + plane.y * m.y + plane.z * m.z + plane.w
        + fabsf(plane.x) * h.x + fabsf(plane.y) * h.y + fabsf(plane.z) * h.z;
}

__device__ __forceinline__ bool nearly_scaled(float4 a, float4 b, float factor)
{
    const float4 error = combine(a, -factor, b);
    const float scale = fmaxf(1.0f, fmaxf(fabsf(a.x), fmaxf(fabsf(a.y), fmaxf(fabsf(a.z), fabsf(a.w)))));
    return fabsf(error.x) <= scale * 2.0e-6f && fabsf(error.y) <= scale * 2.0e-6f
        && fabsf(error.z) <= scale * 2.0e-6f && fabsf(error.w) <= scale * 2.0e-6f;
}

__global__ void cull_clusters(int count, const Cluster* clusters,
                              CameraMatrix view, CameraMatrix projection, float inv_tan_x, float inv_tan_y,
                              float support_x, float support_y, float filter_scale,
                              int width, int height, dim3 grid, bool* active, bool* centered)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    if (!i) {
        *centered = nearly_scaled(coordinate(projection, 3), coordinate(view, 2), 1.0f)
                 && nearly_scaled(coordinate(projection, 0), coordinate(view, 0), inv_tan_x)
                 && nearly_scaled(coordinate(projection, 1), coordinate(view, 1), inv_tan_y);
    }

    const Cluster c = clusters[i];
    if (c.center_extent.w < 0) {
        active[i] = false;
        return;
    }
    const float4 depth = coordinate(view, 2);
    if (upper_bound(c, depth) < 0.199f) {
        active[i] = false;
        return;
    }

    const float4 w = coordinate(projection, 3);
    const float4 x = coordinate(projection, 0);
    const float4 y = coordinate(projection, 1);
    const float w_hi = upper_bound(c, w) + 1.0e-7f;
    const float w_lo = -upper_bound(c, combine(make_float4(0, 0, 0, 0), -1.0f, w));
    if (w_lo <= 0.0f) {
        // A cluster crossing the camera plane may include valid splats.
        active[i] = true;
        return;
    }
    const float depth_ratio = 1.0f + 5.0f * fmaxf(0.0f, upper_bound(c, combine(w, -1.0f, depth)));
    const float radius = c.center_extent.w * depth_ratio;
    const float blur = (c.half_filter.w * filter_scale + 1.0f) * w_hi;
    const float margin_x = radius * support_x + 2.0f * blur / width + 0.001f;
    const float margin_y = radius * support_y + 2.0f * blur / height + 0.001f;
    const float right = (2.0f * grid.x * BLOCK_X + 1.0f) / width - 1.0f;
    const float bottom = (2.0f * grid.y * BLOCK_Y + 1.0f) / height - 1.0f;
    const float4 neg_x = {-x.x, -x.y, -x.z, -x.w};
    const float4 neg_y = {-y.x, -y.y, -y.z, -y.w};
    active[i] = upper_bound(c, combine(x, 1.0f, w)) + margin_x >= 0.0f
             && upper_bound(c, combine(y, 1.0f, w)) + margin_y >= 0.0f
             && upper_bound(c, combine(neg_x, right, w)) + margin_x >= 0.0f
             && upper_bound(c, combine(neg_y, bottom, w)) + margin_y >= 0.0f;
}

}  // namespace
