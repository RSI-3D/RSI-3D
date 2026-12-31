#include "common.h"
#include <cuda_fp16.h>
#include "patch.cuh"

__global__ void grayRGB(const unsigned char *rgb, unsigned char *gray, int area) {
    int k = blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=area) return;
    rgb += (3*blockIdx.y)*area + k;
    gray[blockIdx.y*area+k] = (19595*rgb[0]+38470*rgb[area]+7471*rgb[2*area]+32768)>>16;
}
API void luminance(const unsigned char *rgb,unsigned char *gray,int n,int area){
    grayRGB<<<dim3((area+255)/256,n),256>>>(rgb,gray,area);
}

// Linear, center-preserving sampling between two image lattices.
__global__ void resizeGray(const unsigned char *__restrict__ src,int w,int h,
                           unsigned char *__restrict__ dst,int nw,int nh){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=nw*nh)return;
    int y=j/nw,x=j-y*nw;
    float a=(x+.5f)*(float(w)/nw)-.5f,b=(y+.5f)*(float(h)/nh)-.5f;
    a=fmaxf(0.f,fminf(w-1.0001f,a));b=fmaxf(0.f,fminf(h-1.0001f,b));
    int ix=min(w-2,int(a)),iy=min(h-2,int(b));
    src+=blockIdx.y*w*h+iy*w+ix;
    float top=src[0]+(a-ix)*(float(src[1])-src[0]);
    float bottom=src[w]+(a-ix)*(float(src[w+1])-src[w]);
    dst[blockIdx.y*nw*nh+j]=__float2int_rn(top+(b-iy)*(bottom-top));
}
API void fs_resample(const unsigned char *image,int n,int w,int h,unsigned char *out,int nw,int nh){
    resizeGray<<<dim3((nw*nh+255)/256,n),256>>>(image,w,h,out,nw,nh);
}

API void fs_patch(int n,int *ref,int *pt,int *cam,float2 *xy,float *sig,float3 *X,View *poses,
                  unsigned char *gray,int W,int H,int steps,float2 *shift,float *score) {
    patch<<<(n+3)/4,128>>>(n,ref,pt,cam,xy,sig,X,poses,gray,W,H,1.f,0.f,0.f,steps,shift,score);
}

// Convert RGB and lay out the four pixel lattices and half-size image together.
// A thread reads four sensor values in one channel.
__global__ void channels(const unsigned char *__restrict__ rgb, int w,int h,
                         half *full, half *low, half *p0,half *p1,half *p2,half *p3) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,b=blockIdx.z;
    int x0=2*x,y0=2*y;
    if(x0>=w||y0>=h)return;
    int wr=w/2,hr=h/2,ws=w-wr,hs=h-hr;
    int off=b*w*h+(y0*w+x0);
    constexpr float d=1.f/255.f;
    float a=rgb[off],u=x<wr?rgb[off+1]:a,v=y<hr?rgb[off+w]:a,z=(x<wr&&y<hr)?rgb[off+w+1]:v;
    half A=__float2half(d*a),B=__float2half(d*u),C=__float2half(d*v),D=__float2half(d*z);
    p0[(b*hs+y)*ws+x]=A;full[off]=A;
    if(x<wr){p1[(b*hs+y)*wr+x]=B;full[off+1]=B;}
    if(y<hr){p2[(b*hr+y)*ws+x]=C;full[off+w]=C;}
    if(x<wr&&y<hr){
        p3[(b*hr+y)*wr+x]=D;full[off+w+1]=D;
        float dx=.5f+(w&1)*(x+.5f)/wr,dy=.5f+(h&1)*(y+.5f)/hr;
        if(dx>1.f||dy>1.f){
            int shift=(int)dx+(int)dy*w;
            dx-=int(dx);dy-=int(dy);
            off+=shift;
            a=rgb[off];u=rgb[off+1];v=rgb[off+w];z=rgb[off+w+1];
        }
        low[(b*hr+y)*wr+x]=__float2half(d*((1-dy)*(a+(u-a)*dx)+dy*(v+(z-v)*dx)));
    }
}
API void make_images(unsigned char *rgb,int n,int w,int h,half *full,half *low,half *a,half *b,half *c,half *d) {
    channels<<<dim3((w+63)/64,(h+15)/16,n*3),dim3(32,8)>>>(rgb,w,h,full,low,a,b,c,d);
}
__global__ void track_rgb(const unsigned char *__restrict__ rgb,int w,int h,int n,
                          const int *__restrict__ ids,const float2 *__restrict__ xy,
                          const int *__restrict__ view,float4 *out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    int i=ids[k],j=view[k];
    float x=fminf(w-1.001f,fmaxf(0.f,xy[k].x-.5f)),y=fminf(h-1.001f,fmaxf(0.f,xy[k].y-.5f));
    rgb += 3*j*w*h + (int)y*w+(int)x;
    x-=int(x);y-=int(y);
    #pragma unroll
    for(int c=0;c<3;c++) {
        float a=rgb[0]+x*(rgb[1]-rgb[0]),b=rgb[w]+x*(rgb[w+1]-rgb[w]);
        atomicAdd((float*)(out+i)+c,a+y*(b-a));
        rgb+=w*h;
    }
    atomicAdd(&out[i].w,1.f);
}
API void average_rgb(unsigned char *rgb,int w,int h,int n,int *ids,float2 *xy,int *view,float4 *out) {
    track_rgb<<<(n+255)/256,256>>>(rgb,w,h,n,ids,xy,view,out);
}
