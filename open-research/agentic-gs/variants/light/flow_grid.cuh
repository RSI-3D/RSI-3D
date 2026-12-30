#pragma once

// Smooth residual displacement, in native pixels. Knots sit at the centers
// of a regular partition of the normalized sensor rectangle.
namespace flow {
constexpr int cols=8, rows=6, count=cols*rows;
__device__ __forceinline__ float2 lerp2(float2 a,float2 b,float w) {
    return {a.x+w*(b.x-a.x), a.y+w*(b.y-a.y)};
}
__device__ __forceinline__ float2 sample(const float2 *grid,float u,float v) {
    float a=fminf(cols-1.001f,fmaxf(0.f,(u+1.f)*(.5f*cols)-.5f));
    float b=fminf(rows-1.001f,fmaxf(0.f,(v+1.f)*(.5f*rows)-.5f));
    int x=int(a), y=int(b);
    const float2 *p=grid+x+y*cols;
    return lerp2(lerp2(p[0],p[1],a-x),lerp2(p[cols],p[cols+1],a-x),b-y);
}
}
