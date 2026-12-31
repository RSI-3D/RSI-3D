#pragma once
// Three-neighbor spacing on the Morton permutation also used by initPlanes.
// An upper bound from nearby points rejects whole AABBs. Every box with
// a chance of improving the estimate is checked, including at cell edges.
namespace seed_spacing {
constexpr int B=64;
struct Bounds {float3 low,high;};
__global__ void bounds(int n,const float4* pos,const int* order, Bounds *out){
    int slot=blockIdx.x;
    int i=slot*B+threadIdx.x;
    float3 lo=xyz(pos[order[min(i,n-1)]]);
    float3 hi=lo;
    if(i+32<n){
        float3 v=xyz(pos[order[i+32]]);
        lo={fminf(lo.x,v.x),fminf(lo.y,v.y),fminf(lo.z,v.z)};
        hi={fmaxf(hi.x,v.x),fmaxf(hi.y,v.y),fmaxf(hi.z,v.z)};
    }
    #pragma unroll
    for(int delta=16;delta>0;delta>>=1){
        #pragma unroll
        for(int k=0;k<3;k++){
            float &a=reinterpret_cast<float*>(&lo)[k],&b=reinterpret_cast<float*>(&hi)[k];
            a=fminf(a,__shfl_xor_sync(0xffffffff,a,delta));
            b=fmaxf(b,__shfl_xor_sync(0xffffffff,b,delta));
        }
    }
    if(!threadIdx.x)out[slot]={lo,hi};
}
struct Top3 {
    float a,b,c;
    __device__ __forceinline__ void consume(float d){
        float u=fmaxf(a,d);
        c=fminf(c,fmaxf(b,u));
        b=fminf(b,u);
        a=fminf(a,d);
    }
};
__device__ __forceinline__ float axis(float x,float a,float b){
    return fmaxf(0.f,fmaxf(a-x,x-b));
}
__global__ void sizes(int n,const float4* pos,const int* order,const Bounds *cells,float4 *scales){
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=n)return;
    int id=order[row];
    float3 x=xyz(pos[id]);
    Top3 best{1.e16f,1.e16f,1.e16f};
    int self=row/B;
    for(int j=self*B;j<min(n,(self+1)*B);j++){
        float3 d=xyz(pos[order[j]])-x;
        if(row!=j)best.consume(dot(d,d));
    }
    for(int m=0;m<(n+B-1)/B;m++){
        Bounds p=cells[m];
        float3 gap={axis(x.x,p.low.x,p.high.x),axis(x.y,p.low.y,p.high.y),axis(x.z,p.low.z,p.high.z)};
        if(m==self||dot(gap,gap)>best.c)continue;
        int stop=min(n,(m+1)*B);
        #pragma unroll 4
        for(int j=m*B;j<stop;j++){
            float3 d=xyz(pos[order[j]])-x;
            best.consume(dot(d,d));
        }
    }
    float v=.5f*__logf(fmaxf(1.e-7f,(best.a+best.b+best.c)*(1.f/3.f)));
    scales[id]={v,v,v,0.f};
}
}
extern "C" int estimateSpacing(int n,const float4 *pos,const int *ids,float4 *scale, seed_spacing::Bounds *scratch){
    constexpr int B=seed_spacing::B;
    seed_spacing::bounds<<<(n+B-1)/B,32>>>(n,pos,ids,scratch);
    seed_spacing::sizes<<<(n+127)/128,128>>>(n,pos,ids,scratch,scale);
    return int(cudaGetLastError());
}
