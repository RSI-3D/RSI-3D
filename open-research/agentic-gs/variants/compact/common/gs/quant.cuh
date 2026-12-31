#pragma once
#include "quantwidth.h"
// Shared by the training-time projection onto the quantization lattice and
// the client's field builder. Axis lengths are log distances below the
// radial reference length. Rotations use a principal axis and a roll.
namespace rd {
using Key = unsigned long long;
using Byte = unsigned char;
struct Parameters {
    float cx,cy,cz,unit,step,delta,lens,ys,cs,levels,peak;
    int extra,cap;
};
#define RD __device__ __forceinline__
RD Key spread(Key x) {
    x=(x | (x<<32)) & 0x1f00000000ffffULL;
    x=(x | (x<<16)) & 0x1f0000ff0000ffULL;
    x=(x | (x<<8)) & 0x100f00f00f00f00fULL;
    x=(x | (x<<4)) & 0x10c30c30c30c30c3ULL;
    return (x | (x<<2)) & 0x1249249249249249ULL;
}
RD int recover(Key x){
    x=x&0x1249249249249249ULL;
    x=(x^(x>>2))&0x10c30c30c30c30c3ULL;
    x=(x^(x>>4))&0x100f00f00f00f00fULL;
    x=(x^(x>>8))&0x1f0000ff0000ffULL;
    x=(x^(x>>16))&0x1f00000000ffffULL;
    return int((x^(x>>32))&0x7ffffULL)-262144;
}
RD Key quantize(float x,float c,Parameters p) {
    int a=__float2int_rn(asinhf((x-c)/p.unit)/p.step);
    return spread(262144+min(262143,max(-262144,a)));
}
RD float3 center(Key key,Parameters p) {
    return {sinhf(p.step*recover(key))*p.unit+p.cx,
            sinhf(p.step*recover(key>>1))*p.unit+p.cy,
            sinhf(p.step*recover(key>>2))*p.unit+p.cz};
}
RD float radius(float3 x,Parameters p) {
    float a=x.x-p.cx,b=x.y-p.cy,c=x.z-p.cz;
    return .5f*__logf(a*a+b*b+c*c+p.unit*p.unit);
}
RD float opacity(int code,Parameters p){
    int l=int(p.levels);
    float v=float(code)/(l>0?l:(-l)&255);
    if(l<0)v*=l<-255?v:sqrtf(v);
    return fminf(v,.9995f);
}
RD float3 lengths(float r,int base,int a,int b,Parameters p) {
    if(a==p.cap)a+=p.cap*2/3;
    if(b==p.cap)b+=p.cap*2/3;
    return {r-(base-32)*p.delta,r-(base-32+a)*p.delta,r-(base-32+a+b)*p.delta};
}
RD float3 perp(float3 a,float3 b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
RD float3 cycle(float3 a,int face){
    return face==0?a:face==1?float3{a.z,a.x,a.y}:float3{a.y,a.z,a.x};
}
struct Axes {float3 x,y,z;};
RD Axes rotation(unsigned data, int base, int a,int b,Parameters p){
    int n,r;
    width::select(p.extra,base,a,b,n,r);
    int idx=data&((1<<n)-1);
    int g=max(1,int(sqrtf(float((1<<n)/3))));
    int face=idx/(g*g);
    float x=(2*(idx/g%g)+1.f)/g-1.f,y=(2*(idx%g)+1.f)/g-1.f;
    float lu=rsqrtf(1.f+x*x+y*y),lv=rsqrtf(1.f+x*x);
    float3 u=cycle({lu,x*lu,y*lu},face),v=cycle({-x*lv,lv,0.f},face),w=perp(u,v);
    float s,c;
    __sincosf(float(data>>n)*(3.14159265359f/(1<<r)),&s,&c);
    float3 o={c*v.x+s*w.x,c*v.y+s*w.y,c*v.z+s*w.z};
    return a>=b?Axes{u,perp(o,u),o}:Axes{o,perp(u,o),u};
}
RD float4 asQuaternion(Axes axes) {
    float3 u=axes.x,v=axes.y,w=axes.z;
    float a=u.x,e=v.y,i=w.z;
    float4 q;
    if(a+e+i>0.f) q={1+a+e+i,v.z-w.y,w.x-u.z,u.y-v.x};
    else if(a>e && a>i)q={v.z-w.y,1+a-e-i,v.x+u.y,w.x+u.z};
    else if(e>i)q={w.x-u.z,v.x+u.y,1-a+e-i,w.y+v.z};
    else q={u.y-v.x,w.x+u.z,w.y+v.z,1-a-e+i};
    float f=rsqrtf(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w);
    return {q.x*f,q.y*f,q.z*f,q.w*f};
}
RD float harmonic(int code){
    return sinhf((code-128)*.025f)*.03125f;
}
#undef RD
}
