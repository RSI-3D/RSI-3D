#pragma once
// Evaluate a small fitted linear transform of color, radius, derivatives,
// detail and local contrast. Input here is the initial displayed RGB.
namespace display {
constexpr int terms=36;

struct Pixel {
    const float* p;
    int x,y,w,h;
    DEV float get(int a,int b)const{
        int col=min(w-1,max(0,x+a)),row=min(h-1,max(0,y+b));
        return p[col+w*row];
    }
};
DEV float luminance(const float *x){
    return .3f*x[0]+.55f*x[1]+.15f*x[2];
}

__global__ void finish(int w,int h,const float *src,float *out,const float *weights){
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
    float3 d={};
    #pragma unroll
    for(int j=0;j<terms;j++){
        float3 coeff=reinterpret_cast<const float3*>(weights)[j];
        d.x+=f[j]*coeff.x;d.y+=f[j]*coeff.y;d.z+=f[j]*coeff.z;
    }
    out[idx]=__saturatef(p[0]+fminf(.16f,fmaxf(-.16f,d.x)));
    out[idx+w*h]=__saturatef(p[1]+fminf(.16f,fmaxf(-.16f,d.y)));
    out[idx+2*w*h]=__saturatef(p[2]+fminf(.16f,fmaxf(-.16f,d.z)));
}
}
