#pragma once
#include "flow_grid.cuh"
// Orthogonal quadratic terms complement the two perspective terms
// on the centered image rectangle. For each additional group, x and y
// are the Jacobians of the screen displacement in full image pixels.
struct OpticalMode {
    float4 x,y;

    __device__ __forceinline__ float2 apply(float4 w) const {
        return {x.x*w.x+x.y*w.y+x.z*w.z+x.w*w.w,
                y.x*w.x+y.y*w.y+y.z*w.z+y.w*w.w};
    }

    __device__ __forceinline__ float4 derivative(float gx, float gy) const {
        return {x.x*gx+y.x*gy,x.y*gx+y.y*gy,x.z*gx+y.z*gy,x.w*gx+y.w*gy};
    }
};

__device__ __forceinline__ OpticalMode quadratic(float u, float v, float aspect) {
    float a=u*u-1.f/3.f, b=u*v, c=v*v-aspect*aspect/3.f;
    return {{c/(aspect*aspect),0,a*aspect,-.8f*b*aspect},
            {0,a,-.8f*b/aspect,c/aspect}};
}

// Odd powers and cross terms model independent radial and
// tangential changes in the lens without changing the affine terms.
__device__ __forceinline__ OpticalMode oddModes(float u, float v, float aspect) {
    v/=aspect;
    return {{u*(u*u-.60f),u*(v*v-1.f/3.f),0,0},
            {0,0,v*(u*u-1.f/3.f),v*(v*v-.60f)}};
}

// Remaining odd modes, including changes in horizontal displacement
// as a function of the scanline and vice versa.
__device__ __forceinline__ OpticalMode crossOdd(float u,float v,float aspect) {
    OpticalMode a=oddModes(u,v,aspect);
    return {a.y,a.x};
}

// Softly bounded inverse-depth difference in units of scene radius.
__device__ __forceinline__ float depthBasis(float relative) {
    return 2.f*(1.f-relative)/(1.f+relative);
}

// Allow displacements that depend on both position and depth, including
// differential roll and shear. The last three modes distinguish opposite
// signs of parallax from changes in the strength of the motion at the
// near and far extremes of the scene.
__device__ __forceinline__ float2 depthMotion(float u,float v,float aspect,float d,
                                              float4 p,float4 q,float4 r) {
    float h=q.z*u+q.w*v;
    float x=p.x+(p.z+q.x)*u+(q.y-p.w)*v+u*h-q.z*(1.f/3.f);
    float y=p.y+(p.z-q.x)*v+(p.w+q.y)*u+v*h-q.w*(aspect*aspect/3.f);
    float a=.5f*d*d;
    return {d*x+a*(r.x+r.z*u),d*y+a*(r.y+r.z*v)};
}
