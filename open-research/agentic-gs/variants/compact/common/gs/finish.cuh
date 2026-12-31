#pragma once
// Evaluate a small fitted linear transform of color, radius, derivatives,
// detail and local contrast. Input here is the initial displayed RGB.
#include "photo_basis.cuh"
namespace display {

struct Pixel {
    const float* p;
    int x,y,w,h;
    DEV float get(int a,int b)const{
        int col=min(w-1,max(0,x+a)),row=min(h-1,max(0,y+b));
        return p[col+w*row];
    }
};
// Every lane uses the same row. A by-value kernel argument gives
// warp-wide constant loads without a global table or a scene switch.
struct Matrix { float3 weights[terms]; };
static_assert(sizeof(Matrix)==3*terms*sizeof(float));
__global__ void finish(int w,int h,const float *__restrict__ src,float *__restrict__ out,Matrix matrix){
    int x=blockIdx.x*32+threadIdx.x,y=blockIdx.y*8+threadIdx.y;
    if(x>=w||y>=h)return;
    int idx=y*w+x;
    float p[3],lap[3],band[3],dx[3],dy[3],hp[3];
    #pragma unroll
    for(int c=0;c<3;c++){
        Pixel a={src+w*h*c,x,y,w,h};
        float l=a.get(-1,0),r=a.get(1,0),d=a.get(0,1),u=a.get(0,-1);
        float corners=a.get(1,1)+a.get(-1,1)+a.get(1,-1)+a.get(-1,-1);
        p[c]=a.get(0,0);
        hp[c]=p[c]-.25f*(l+r+d+u);
        lap[c]=p[c]-.125f*(l+r+d+u+corners);
        band[c]=p[c]-.25f*(a.get(2,0)+a.get(-2,0)+a.get(0,2)+a.get(0,-2));
        dx[c]=.5f*(r-l);
        dy[c]=.5f*(d-u);
    }
    float f[terms];
    features(f,x,y,w,h,p,hp,lap,band,dx,dy);
    float3 d={};
    #pragma unroll
    for(int j=0;j<terms;j++){
        float3 coeff=matrix.weights[j];
        d.x+=f[j]*coeff.x;d.y+=f[j]*coeff.y;d.z+=f[j]*coeff.z;
    }
    out[idx]=__saturatef(p[0]+fminf(.16f,fmaxf(-.16f,d.x)));
    out[idx+w*h]=__saturatef(p[1]+fminf(.16f,fmaxf(-.16f,d.y)));
    out[idx+2*w*h]=__saturatef(p[2]+fminf(.16f,fmaxf(-.16f,d.z)));
}
}
