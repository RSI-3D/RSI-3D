#pragma once
#include "photo_basis.cuh"
// Estimate the display coefficients from the high resolution training
// iterations. Each anchor supplies one absolute residual and two gradients.
namespace display {
constexpr int groups=2048,n=3*groups,dim=48;
__global__ void anchors(Camera cam,Workspace w,Lens lens,Schedule s){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    int a=id%groups,k=id/groups,W=cam.width,H=cam.height,num=W*H;
    unsigned int pos=(a*2654435761u+unsigned(s.iteration)*761319u)%((W-5)*(H-5));
    int x=2+(pos%(W-5))+(k==1);
    int y=2+(pos/(W-5))+(k==2);
    int index=y*W+x;
    float4 adj=*cam.offset;
    float u=(x-.5f*(W-1))/W,v=(y-.5f*(H-1))/W;
    float r=u*u+v*v;
    float g=lens.a*(.119f-r)+lens.b*(.022f-r*r);
    // Assume small variation of the radial response within a 5x5 patch.
    auto read=[&](int j){
        float3 z=xyz(w.colors[j]);
        z=z-(xyz(adj)+(z-float3{.45f,.45f,.45f})*adj.w)*.90f;
        z=z+lens.shift(z)*g;
        return float3{__saturatef(z.x),__saturatef(z.y),__saturatef(z.z)};
    };
    float3 p=read(index),l=read(index-1),q=read(index+1),d=read(index+W),t=read(index-W);
    float3 corners=read(index-1-W)+read(index-1+W)+read(index+1-W)+read(index+1+W);
    float3 hp=p-(l+q+d+t)*.25f;
    float3 lap=p-(l+q+d+t+corners)*.125f;
    float3 band=p-(read(index-2)+read(index+2)+read(index-2*W)+read(index+2*W))*.25f;
    float3 dx=(q-l)*.5f,dy=(d-t)*.5f;
    float f[dim]={};
    features(f,x,y,W,H,&p.x,&hp.x,&lap.x,&band.x,&dx.x,&dy.x);
    f[36]=float(cam.pixel(index))-p.x;
    f[37]=float(cam.pixel(index+num))-p.y;
    f[38]=float(cam.pixel(index+2*num))-p.z;
    #pragma unroll
    for(int j=0;j<dim;j++)s.samples[id+n*j]=__float2half(f[j]);
}
__global__ void differences(half *data) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    float w[3];
    #pragma unroll
    for(int j=0;j<3;j++){
        float r=0.f;
        #pragma unroll
        for(int c=36;c<39;c++){
            float v=__half2float(data[i+j*groups+n*c]);r+=v*v;
        }
        w[j]=sqrtf(rsqrtf(1.f+135.f*r))*(j?.60f:1.f);
    }
    #pragma unroll 4
    for(int c=0;c<39;c++) {
        half *p=data+i+c*n;
        float a=__half2float(p[0]);
        p[0]=__float2half(w[0]*a);
        p[groups]=__float2half(w[1]*(__half2float(p[groups])-a));
        p[2*groups]=__float2half(w[2]*(__half2float(p[2*groups])-a));
    }
}
__global__ void covariance(const half *a,float *out) {
    namespace mma=nvcuda::wmma;
    int x=blockIdx.x*16,y=blockIdx.y*16,lane=threadIdx.x;
    if(x<y)return;
    mma::fragment<mma::accumulator,16,16,16,float> c;
    mma::fill_fragment(c,0.f);
    for(int base=blockIdx.z*128;base<(blockIdx.z+1)*128;base+=16){
        mma::fragment<mma::matrix_a,16,16,16,half,mma::row_major> A;
        mma::fragment<mma::matrix_b,16,16,16,half,mma::col_major> B;
        mma::load_matrix_sync(A,a+y*n+base,n);
        mma::load_matrix_sync(B,a+x*n+base,n);
        mma::mma_sync(c,A,B,c);
    }
    __shared__ __align__(32) float tmp[256];
    mma::store_matrix_sync(tmp,c,16,mma::mem_row_major);
    __syncwarp();
    #pragma unroll
    for(int j=lane;j<256;j+=32)
        atomicAdd(out+x+j%16+(y+j/16)*dim,tmp[j]);
}
void accumulate(Camera cam,Workspace w,Lens lens,Schedule s){
    anchors<<<n/128,128>>>(cam,w,lens,s);
    differences<<<groups/128,128>>>(s.samples);
    covariance<<<dim3(3,3,n/128),32>>>(s.samples,s.gram);
}
}
