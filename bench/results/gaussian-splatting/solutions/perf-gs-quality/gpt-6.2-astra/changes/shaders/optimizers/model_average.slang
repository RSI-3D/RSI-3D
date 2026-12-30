// Exponential averaging after the population has settled. Consecutive model
// samples have the same splat ordering and share the native SH representation.
#include "common/types.slang"
#include "common/half_pack.slang"

[shader("compute")]
[numthreads(256,1,1)]
void averageModel(uint3 tid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> live, RWStructuredBuffer<Gaussian3D> average,
    RWStructuredBuffer<uint> features, RWStructuredBuffer<uint> mean_features,
    uniform uint count, uniform uint words, uniform float fraction, uniform uint fresh, uniform uint publish)
{
    uint i = tid.x;
    if (i >= count) return;
    Gaussian3D g = live[i];
    if (fresh == 0u)
    {
        Gaussian3D prev = average[i];
        g.mean = lerp(prev.mean, g.mean, fraction);
        g.sh0 = lerp(prev.sh0, g.sh0, fraction);
        g.log_scale = lerp(prev.log_scale, g.log_scale, fraction);
        g.opacity = lerp(prev.opacity, g.opacity, fraction);
        float side = dot(prev.rot_quat, g.rot_quat) >= 0.0 ? 1.0 : -1.0;
        g.rot_quat = normalize(lerp(prev.rot_quat, side*g.rot_quat, fraction));
    }
    average[i] = g;
    if (publish != 0u) live[i] = g;
    for (uint j=0u; j<words; ++j)
    {
        uint index=i*words+j;
        uint value=features[index];
        if (fresh == 0u)
        {
            float2 pair=lerp(unpackHalf2x(mean_features[index]), unpackHalf2x(value), fraction);
            value=packHalf2x(pair.x, pair.y);
        }
        mean_features[index]=value;
        if (publish != 0u) features[index]=value;
    }
}
