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

// Reproduce the same two rounding steps as grayRGB then resizeGray.
// At the low working resolutions only the four contributing RGB pixels
// per output sample have to be fetched from the host-uploaded tensor.
__global__ void resizeRGB(const unsigned char *__restrict__ src,int w,int h,
                          unsigned char *__restrict__ dst,int nw,int nh){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=nw*nh)return;
    int y=j/nw,x=j-y*nw,area=w*h;
    float a=(x+.5f)*(float(w)/nw)-.5f,b=(y+.5f)*(float(h)/nh)-.5f;
    a=fmaxf(0.f,fminf(w-1.0001f,a));b=fmaxf(0.f,fminf(h-1.0001f,b));
    int ix=min(w-2,int(a)),iy=min(h-2,int(b));
    src+=blockIdx.y*3*area+iy*w+ix;
    auto gray=[&](int i){return float((19595*src[i]+38470*src[area+i]+7471*src[2*area+i]+32768)>>16);};
    float l=gray(0),r=gray(1),d=gray(w),e=gray(w+1);
    float top=l+(a-ix)*(r-l);
    float bottom=d+(a-ix)*(e-d);
    dst[blockIdx.y*nw*nh+j]=__float2int_rn(top+(b-iy)*(bottom-top));
}
API void fs_rgb_small(const unsigned char *image,int n,int w,int h,unsigned char *out,int nw,int nh){
    resizeRGB<<<dim3((nw*nh+255)/256,n),256>>>(image,w,h,out,nw,nh);
}

API void fs_patch(int n,int *ref,int *pt,int *cam,float2 *xy,float *sig,float3 *X,View *poses,
                  unsigned char *gray,int W,int H,int steps,float2 *shift,float *score) {
    patch<<<(n+3)/4,128>>>(n,ref,pt,cam,xy,sig,X,poses,gray,W,H,1.f,0.f,0.f,steps,shift,score);
}

// Convert RGB and lay out the four pixel lattices and half-size image together.
// A thread reads four sensor values in one channel.
template <typename Sample, bool packed>
__global__ void channels(const unsigned char *__restrict__ rgb, int w,int h,
                         half *full, half *low, Sample *p0,Sample *p1,Sample *p2,Sample *p3) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,b=blockIdx.z;
    int x0=2*x,y0=2*y;
    if(x0>=w||y0>=h)return;
    int wr=w/2,hr=h/2,ws=w-wr,hs=h-hr;
    int off=b*w*h+(y0*w+x0);
    constexpr float d=1.f/255.f;
    float a=rgb[off],u=x<wr?rgb[off+1]:a,v=y<hr?rgb[off+w]:a,z=(x<wr&&y<hr)?rgb[off+w+1]:v;
    if constexpr(packed){
        // Keep the native full image and its four lattices in byte form.
        p0[(b*hs+y)*ws+x]=rgb[off];
        if(x<wr)p1[(b*hs+y)*wr+x]=rgb[off+1];
        if(y<hr)p2[(b*hr+y)*ws+x]=rgb[off+w];
        if(x<wr&&y<hr)p3[(b*hr+y)*wr+x]=rgb[off+w+1];
    }else{
        half A=__float2half(d*a),B=__float2half(d*u),C=__float2half(d*v),D=__float2half(d*z);
        p0[(b*hs+y)*ws+x]=A;full[off]=A;
        if(x<wr){p1[(b*hs+y)*wr+x]=B;full[off+1]=B;}
        if(y<hr){p2[(b*hr+y)*ws+x]=C;full[off+w]=C;}
        if(x<wr&&y<hr){p3[(b*hr+y)*wr+x]=D;full[off+w+1]=D;}
    }
    if(x<wr&&y<hr){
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
    channels<half,false><<<dim3((w+63)/64,(h+15)/16,n*3),dim3(32,8)>>>(rgb,w,h,full,low,a,b,c,d);
}
API void make_bytes(unsigned char *rgb,int n,int w,int h,half *low,
                    unsigned char *a,unsigned char *b,unsigned char *c,unsigned char *d) {
    channels<unsigned char,true><<<dim3((w+63)/64,(h+15)/16,n*3),dim3(32,8)>>>(rgb,w,h,nullptr,low,a,b,c,d);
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

// Center-preserving box filter used by the short-budget stereo initializer.
// Keep only a half-resolution target in addition to the supplied RGB8.
__global__ void low256(const unsigned char* __restrict__ rgb,int area,int w,int outw,int outh,half *low){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=outw*outh)return;
    const unsigned char* p=rgb+area*blockIdx.y+2*(j/outw*w+j%outw);
    low[blockIdx.y*outw*outh+j]=__float2half((p[0]+p[1]+p[w]+p[w+1])*(1.f/1020.f));
}
API void make_low(unsigned char *rgb,int n,int w,int h,half *low){
    int len=(w/2)*(h/2);
    low256<<<dim3((len+255)/256,n*3),256>>>(rgb,w*h,w,w/2,h/2,low);
}

// A low-frequency color sample for the unsupported part of each ray.
// Training frames are the only source of RGB entering this kernel.
__global__ void coarseRGB(const unsigned char* __restrict__ rgb,int w,int h,
                          int gw,int gh,unsigned char *out){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=gw*gh)return;
    int i=k%gw,j=k/gw,im=blockIdx.y;
    const unsigned char *p=rgb+3*im*w*h;
    int r=0,g=0,b=0;
    #pragma unroll 4
    for(int v=0;v<4;v++){
        int y=(8*j+2*v+1)*h/(8*gh);
        #pragma unroll
        for(int u=0;u<4;u++){
            int x=(8*i+2*u+1)*w/(8*gw);
            int id=y*w+x;
            r+=p[id];g+=p[id+w*h];b+=p[id+2*w*h];
        }
    }
    auto a=out+3*(im*gw*gh+k);
    a[0]=(r+8)/16;a[1]=(g+8)/16;a[2]=(b+8)/16;
}
API void coarse_rgb(const unsigned char* rgb,int n,int w,int h,int gw,int gh,unsigned char *out){
    coarseRGB<<<dim3((gw*gh+127)/128,n),128>>>(rgb,w,h,gw,gh,out);
}

// Adler-32 over the envelope prefix followed by the encoded scene. The
// four-byte checksum slot itself is skipped. Keep the packet on the device
// until the single IPC delivery. Compute both sums before reducing modulo P.
namespace packet {
using U64=unsigned long long;
__device__ void combine(U64& a,U64& b){
    #pragma unroll
    for(int j=16;j>0;j/=2) {
        a+=__shfl_down_sync(0xffffffff,a,j);
        b+=__shfl_down_sync(0xffffffff,b,j);
    }
}
constexpr int blocks=128;
__global__ void sums(const unsigned char *data,int n,U64 *work){
    U64 a=0,b=0;
    for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=blocks*256){
        unsigned c=data[i+(i<20?0:4)];
        a+=c;b+=U64(n-i)*c;
    }
    combine(a,b);
    __shared__ U64 x[8],y[8];
    if(threadIdx.x%32==0)x[threadIdx.x>>5]=a,y[threadIdx.x>>5]=b;
    __syncthreads();
    if(threadIdx.x<32){
        a=threadIdx.x<8?x[threadIdx.x]:0;
        b=threadIdx.x<8?y[threadIdx.x]:0;
        combine(a,b);
        if(!threadIdx.x)work[blockIdx.x]=a,work[blockIdx.x+blocks]=b;
    }
}
__global__ void writeChecksum(unsigned char *data,int n,const U64 *work){
    U64 a=0,b=0;
    for(int i=threadIdx.x;i<blocks;i+=32) a+=work[i],b+=work[i+blocks];
    combine(a,b);
    if(!threadIdx.x){
        a=(a+1)%65521;
        b=(b+n)%65521;
        reinterpret_cast<unsigned*>(data)[5]=unsigned(a+(b<<16));
    }
}
}
API void scene_adler(unsigned char *data,int size,unsigned long long *work){
    packet::sums<<<packet::blocks,256>>>(data,size-4,work);
    packet::writeChecksum<<<1,32>>>(data,size-4,work);
}

#include "ratio.cuh"
#include "bright.cuh"
#include "dense.cuh"
