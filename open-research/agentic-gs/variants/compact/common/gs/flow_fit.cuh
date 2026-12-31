#pragma once

namespace flow {
constexpr int fields=5;
constexpr int blocks=sampleWarps/4;

__device__ __forceinline__ float* temporary(Workspace w){
    return reinterpret_cast<float*>(w.keys+65536);
}

// Estimate a local two-dimensional normal system around each knot in the
// same pass as global registration. Blend the updates with earlier visits
// to avoid a large response from one high-contrast edge.
__device__ __forceinline__ void collect(Workspace w,float gx,float gy,float u,float v,
                                        float e,float weight) {
    __shared__ float hist[fields*count];
    #pragma unroll
    for(int i=threadIdx.x;i<fields*count;i+=128) hist[i]=0;
    __syncthreads();
    int x=min(cols-1,int((u+1.f)*(.5f*cols)));
    int y=min(rows-1,int((v+1.f)*(.5f*rows)));
    int k=x+y*cols;
    float a=weight*gx,b=weight*gy;
    atomicAdd(hist+k,a*e);
    atomicAdd(hist+k+count,b*e);
    atomicAdd(hist+k+2*count,a*gx);
    atomicAdd(hist+k+3*count,b*gy);
    atomicAdd(hist+k+4*count,a*gy);
    __syncthreads();
    float *dest=temporary(w)+blockIdx.x*fields*count;
    #pragma unroll
    for(int i=threadIdx.x;i<fields*count;i+=128)dest[i]=hist[i];
}

__device__ __forceinline__ void update(Workspace w,float2 *grid,float rate){
    __shared__ float sum[fields*count];
    int k=threadIdx.x;
    float *src=temporary(w);
    if(k<fields*count){
        float q=0;
        #pragma unroll
        for(int i=0;i<blocks;i++)q+=src[i*fields*count+k];
        sum[k]=q;
    }
    __syncthreads();
    if(k>=count)return;
    float x=sum[k],y=sum[k+count];
    float a=.024f+sum[k+2*count];
    float b=.024f+sum[k+3*count];
    float h=.84f*sum[k+4*count], inv=1.f/(a*b-h*h);
    float du=(b*x-h*y)*inv,dv=(a*y-h*x)*inv;
    float2 o=grid[k];
    auto adjust=[](float v,float d,float r) {
        float step=fminf(.6f,fmaxf(-.6f,d))-.115f*v;
        return fmaxf(-1.f,fminf(1.f,v+.41f*r*step));
    };
    grid[k]={adjust(o.x,du,rate),adjust(o.y,dv,rate)};
}
}
