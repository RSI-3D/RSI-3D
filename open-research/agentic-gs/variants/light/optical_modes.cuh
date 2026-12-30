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

// Apply the common calibration in camera pixel coordinates. Both
// point projection and the residual basis use this same displacement.
__device__ __forceinline__ float2 alignPoint(float2 p,int width,int height,const float4 *warp,float pixel,float depth) {
    float4 move=*warp;
    float a=(2.f*p.x+1.f-width)/width,b=(2.f*p.y+1.f-height)/width;
    float aspect=float(height)/width;
    a=fminf(1.04f,fmaxf(-1.04f,a));
    b=fminf(1.04f*aspect,fmaxf(-1.04f*aspect,b));
    p.x+=pixel*(move.x+move.z*a-move.w*b);
    p.y+=pixel*(move.y+move.z*b+move.w*a);
    // Remaining affine terms plus the linearization of a
    // projective warp with its mean translation removed.
    float4 q=warp[1];
    float d=q.z*a+q.w*b;
    p.x+=pixel*(q.x*a+q.y*b+a*d-q.z*(1.f/3.f));
    p.y+=pixel*(q.y*a-q.x*b+b*d-q.w*(aspect*aspect/3.f));
    float2 odd=oddModes(a,b,aspect).apply(warp[3]);
    p.x+=pixel*odd.x;
    p.y+=pixel*odd.y;
    float2 quad=quadratic(a,b,aspect).apply(warp[2]);
    p.x+=pixel*quad.x;
    p.y+=pixel*quad.y;
    float2 crossOddDelta=crossOdd(a,b,aspect).apply(warp[4]);
    p.x+=pixel*crossOddDelta.x;
    p.y+=pixel*crossOddDelta.y;
    float2 local=flow::sample(reinterpret_cast<const float2*>(warp+8),a,b/aspect);
    p.x+=pixel*local.x;
    p.y+=pixel*local.y;
    float2 shift=depthMotion(a,b,aspect,depth,warp[5],warp[6],warp[7]);
    p.x+=pixel*shift.x;
    p.y+=pixel*shift.y;
    return p;
}

