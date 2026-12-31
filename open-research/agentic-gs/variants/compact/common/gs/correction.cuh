#pragma once
#include "quant.cuh"

// A 48-bit enhancement code refers to one previously decoded Gaussian.
// Normalize the Cholesky columns of the finer covariance in the decoded
// eigenbasis. Triangular reconstruction keeps every ellipse positive.
namespace rd::detail {
__device__ inline float3 add(float3 a,float3 b){
    return {a.x+b.x,a.y+b.y,a.z+b.z};
}
__device__ inline float3 mul(float3 a,float t){
    return {a.x*t,a.y*t,a.z*t};
}
__device__ inline float inner(float3 a,float3 b){
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
__device__ inline float3 shearStep(Parameters p,int d,int a,int b){
    int u,v;
    width::select(p.extra,d,a,b,u,v);
    float axis=u?fminf(.055f,.81f*exp2f(-.5f*u)):.044f;
    float roll=v?fminf(.077f,1.17f*exp2f(-float(v))):.050f;
    return a>=b?float3{axis,axis,roll}:float3{roll,axis,axis};
}
__device__ inline int quant(float x,int maxcode){
    return min(maxcode,max(0,__float2int_rn(x+.5f*maxcode)));
}
__device__ inline int quant0(float x,int radius){
    return min(2*radius,max(0,radius+__float2int_rn(x)));
}
__device__ inline float mid(int i,int bits){
    return float(i&((1<<bits)-1))-.5f*((1<<bits)-1);
}
__device__ inline void apply(const Byte *code,Parameters p,int d,int a,int b,
                             float3 &x,float &loga,Axes &r){
    p.step*=1<<width::spacing(p.extra,d,a,b);
    float3 old=x;
    int q=code[0];
    const float g=.63f;
    auto shift=[&](float v,float c,int key){
        return v+g*mid(key,2)*.286f*p.step*sqrtf(p.unit*p.unit+(v-c)*(v-c));
    };
    x={shift(old.x,p.cx,q),shift(old.y,p.cy,q>>2),shift(old.z,p.cz,q>>4)};
    loga+=g*mid(q>>6,2)*.088f;
    int m=code[1],h=code[2];
    float3 s=shearStep(p,d,a,b);
    float ex=__expf(g*.041f*((m&7)-3));
    float ey=__expf(g*.053f*(((m>>3)&7)-3));
    float ez=__expf(g*.153f*((m>>6)-1));
    float u=g*s.x*((h&7)-3),v=g*s.y*(((h>>3)&7)-3),w=g*s.z*1.55f*((h>>6)-1);
    r.x=add(add(mul(r.x,ex),mul(r.y,u)),mul(r.z,v));
    r.y=add(mul(r.y,ey),mul(r.z,w));
    r.z=mul(r.z,ez);
}
__device__ inline float3 color(const Byte *q){
    int code=int(q[4])+(int(q[5])<<8);
    float y=sinhf(float((code&63)-31)/9.f)*.0106f;
    float u=sinhf(float(((code>>6)&31)-15)/5.f)*.0078f;
    float v=sinhf(float((code>>11)-15)/5.f)*.0078f;
    return {y+u-v,y+v,y-u-v};
}
}
