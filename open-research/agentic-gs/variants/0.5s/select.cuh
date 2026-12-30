#pragma once
#include <cub/block/block_scan.cuh>

// Approximate a weighted quantile using the exponent and seven most
// significant bits of the significand. Within the boundary bin, use the
// first samples in input order. Keep the output in spatial order.
namespace selection {
constexpr int buckets=8192, block=256;
struct State {
    int counts[buckets];
    int cutoff, ties, total, survivors;
};
__device__ __forceinline__ int bin(float x) {
    int b=(__float_as_int(x)>>16)-((127-48)<<7);
    return x>0.f?max(1,min(buckets-1,b)):0;
}
template<int stride>
__global__ void histogram(const float *src,int n,State *s) {
    int i=blockIdx.x*block+threadIdx.x;
    if (i<n) {
        int b=bin(src[i*stride]);
        if (b) atomicAdd(&s->counts[b],1);
    }
}
__global__ void boundary(State *s,int wanted) {
    using Scan=cub::BlockScan<int,block>;
    __shared__ typename Scan::TempStorage temp;
    int sum=0;
    #pragma unroll 1
    for(int j=buckets-1;j>=0;j-=block){
        int k=j-threadIdx.x;
        int v=s->counts[k];
        int off,amount;
        Scan(temp).ExclusiveSum(v,off,amount);
        if(sum+off<=wanted && sum+off+v>wanted){
            s->cutoff=k;
            s->ties=wanted-(sum+off);
        }
        sum+=amount;
        __syncthreads();
        if(sum>wanted)break;
    }
    if(threadIdx.x==0) {
        s->total=min(sum,wanted);
        if(sum<=wanted){s->cutoff=0;s->ties=0;}
    }
}
template<int stride>
__global__ void classify(const float *src,int n,const State *s,int3 *parts) {
    int i=blockIdx.x*block+threadIdx.x;
    int count=0, ties=0, kept=0;
    if(i<n){
        float v=src[i*stride];
        int b=bin(v);
        count=b>s->cutoff;
        ties=b && b==s->cutoff;
        kept=v>=0.f;
    }
    __shared__ int3 sums[block/32];
    int lane=threadIdx.x&31;
    int a=__popc(__ballot_sync(~0u,count)),b=__popc(__ballot_sync(~0u,ties)),c=__popc(__ballot_sync(~0u,kept));
    if(lane==0)sums[threadIdx.x/32]={a,b,c};
    __syncthreads();
    if(!threadIdx.x){
        int3 accu={};
        #pragma unroll
        for(int k=0;k<block/32;k++){
            accu.x+=sums[k].x;accu.y+=sums[k].y;accu.z+=sums[k].z;
        }
        parts[blockIdx.x]=accu;
    }
}
struct Sum3 {
    __device__ __forceinline__ int3 operator()(int3 a,int3 b) const {return {a.x+b.x,a.y+b.y,a.z+b.z};}
};
__global__ void scan(int n,State *s,int3 *parts){
    using Scan=cub::BlockScan<int3,512>;
    __shared__ typename Scan::TempStorage temp;
    int3 sum={};
    for(int j=0;j<n;j+=512){
        int k=j+threadIdx.x;
        int3 v=k<n?parts[k]:int3{};
        int3 off,amt;
        Scan(temp).ExclusiveScan(v,off,int3{},Sum3{},amt);
        if(k<n)parts[k]=Sum3{}(off,sum);
        sum=Sum3{}(sum,amt);
        __syncthreads();
    }
    if(!threadIdx.x)s->survivors=sum.z-s->total;
}
template<int stride>
__global__ void emit(const float *src,int n,const State *s,const int3 *parts,int *out) {
    int i=blockIdx.x*block+threadIdx.x;
    float v=i<n?src[i*stride]:-1.f;
    int b=bin(v);
    int good=b>s->cutoff, tied=b && b==s->cutoff;
    int3 accum=parts[blockIdx.x];
    using Scan=cub::BlockScan<int3,block>;
    __shared__ typename Scan::TempStorage temp;
    int3 off;
    Scan(temp).ExclusiveScan(int3{good,tied,v>=0.f},off,accum,Sum3{});
    if(v<0.f)return;
    int before=off.x+min(off.y,s->ties);
    if(good || (tied && off.y<s->ties)) {
        if constexpr(stride==1){
            out[s->survivors+before]=i;
            out[s->survivors+s->total+before]=i;
        }else out[before]=i;
    }else if constexpr(stride==1) out[off.z-before]=i;
}
template<int stride>
void select(const float *score,int n,int k,int *out,State *s){
    int blocks=(n+block-1)/block;
    int3 *parts=(int3*)(s+1);
    cudaMemsetAsync(s->counts,0,sizeof(s->counts));
    histogram<stride><<<blocks,block>>>(score,n,s);
    boundary<<<1,block>>>(s,k);
    classify<stride><<<blocks,block>>>(score,n,s,parts);
    scan<<<1,512>>>(blocks,s,parts);
    emit<stride><<<blocks,block>>>(score,n,s,parts,out);
}
}
extern "C" int choose(const float *data,int n,int k,int *out,selection::State *s,int *result,int seeds) {
    if(seeds)selection::select<4>(data+3,n,k,out,s);
    else selection::select<1>(data,n,k,out,s);
    return int(cudaMemcpy(result,&s->total,2*sizeof(int),cudaMemcpyDeviceToHost));
}
