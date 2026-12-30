// Pack standard little-endian 3DGS PLY vertices in bounded batches.
#include "common/types.slang"
#include "common/half_pack.slang"

[shader("compute")]
[numthreads(128,1,1)]
void packVertices(uint3 tid: SV_DispatchThreadID, StructuredBuffer<Gaussian3D> gaussians,
                  StructuredBuffer<uint> features, StructuredBuffer<float> filter_3d,
                  RWStructuredBuffer<float> vertices, uniform uint columns,
                  uniform uint count, uniform uint start, uniform uint rest_floats,
                  uniform uint has_filter)
{
    uint row = tid.x;
    if (row >= count) return;
    uint i = start+row, dst = row*columns;
    Gaussian3D g = gaussians[i];
    [unroll] for (uint c=0; c<3u; ++c)
    {
        vertices[dst+c] = g.mean[c];
        vertices[dst+3u+c] = 0.0;
        vertices[dst+6u+c] = g.sh0[c];
    }
    uint base = i*((rest_floats+1u)/2u), bands = rest_floats/3u;
    for (uint k=0; k<rest_floats; k+=2u)
    {
        float2 pair = unpackHalf2x(features[base+k/2u]);
        vertices[dst+9u+(k%3u)*bands+k/3u] = pair.x;
        uint q = k+1u;
        if (q < rest_floats) vertices[dst+9u+(q%3u)*bands+q/3u] = pair.y;
    }
    uint tail = dst+9u+rest_floats;
    vertices[tail] = g.opacity;
    [unroll] for (uint c=0; c<3u; ++c) vertices[tail+1u+c] = g.log_scale[c];
    [unroll] for (uint c=0; c<4u; ++c) vertices[tail+4u+c] = g.rot_quat[c];
    if (has_filter != 0u) vertices[tail+8u] = filter_3d[i];
}
