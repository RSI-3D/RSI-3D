#pragma once
namespace display {
constexpr int terms=36;
__device__ __forceinline__ float luminance(const float *x){
    return .3f*x[0]+.55f*x[1]+.15f*x[2];
}

__device__ __forceinline__ void features(float *out,int x,int y,int w,int h,const float *p,
                        const float *hp,const float *lap,const float *band,const float *dx,const float *dy) {
    float a=(2*x+1.f-w)/w,b=(2*y+1.f-h)/w;
    float r=a*a+b*b-.48f;
    float l=luminance(p)-.45f;
    float gx=luminance(dx),gy=luminance(dy),yl=luminance(lap);
    float t=rsqrtf(1.f+290.f*(gx*gx+gy*gy+yl*yl));
    float rad=a*gx+b*gy;
    float f[terms]={
        .009f,.025f*(p[0]-.45f),.025f*(p[1]-.45f),.025f*(p[2]-.45f),
        .045f*l*l,.085f*l*l*l,.014f*r,.013f*r*r,.048f*r*l,.009f*a,.009f*b,
        .21f*gx,.21f*gy,.36f*rad,.38f*rad*r,.19f*(a*gy-b*gx),.16f*(a*gx-b*gy),.16f*(a*gy+b*gx),
        .51f*hp[0],.51f*hp[1],.51f*hp[2],.43f*lap[0],.43f*lap[1],.43f*lap[2],
        .32f*band[0],.32f*band[1],.32f*band[2],
        .61f*lap[0]*t,.61f*lap[1]*t,.61f*lap[2]*t,.53f*band[0]*t,.53f*band[1]*t,.53f*band[2]*t,
        .52f*yl*t*t,.46f*yl*r,.37f*yl*l};
    #pragma unroll
    for(int j=0;j<terms;j++)out[j]=f[j];
}
}
