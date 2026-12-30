#pragma once
#include <cub/block/block_merge_sort.cuh>
// Warp sorting network and block merge based on the forward renderer.
// Compact each sorted tile directly to the work list used by training.
namespace bins {
using Key=DepthID;
#define DEV __device__ __forceinline__
struct Less {
    DEV bool operator()(Key a,Key b) const { return a<b; }
};

// The quantized positive depth is the high word of a key. Its low word is
// unique, so the result never depends on atomic insertion order.
template<int I>
DEV void network(Key (&v)[I]) {
    const int lane=threadIdx.x%32;
    #pragma unroll
    for(int k=2;k<=32*I;k*=2) {
        #pragma unroll
        for(int delta=k/2;delta;delta/=2) {
            #pragma unroll
            for(int j=0;j<I;++j) {
                if(delta>=I) {
                    Key alt=__shfl_xor_sync(0xffffffffu,v[j],delta/I);
                    bool descending=((lane*I&k)!=0)^((lane*I&delta)!=0);
                    v[j]=((v[j]<alt)^descending)?v[j]:alt;
                } else if ((j&delta)==0) {
                    Key a=v[j],b=v[j+delta];
                    bool flip=(a>b)^(((lane*I+j)&k)!=0);
                    v[j]=flip?b:a;
                    v[j+delta]=flip?a:b;
                }
            }
        }
    }
}

// For longer lists, merge contiguous warp runs with merge path.
template<int T,int I,bool keepDepth=false>
DEV void order_keys(Key *base,int n,uint32_t *output) {
    extern __shared__ Key space[];
    int tx=threadIdx.x%T;
    Key v[I];
    #pragma unroll
    for(int j=0;j<I;++j) v[j]=tx+j*T<n?base[tx+j*T]:~Key(0);
    network(v);
    #pragma unroll
    for(int stride=32;stride<T;stride*=2) {
        if(stride>32) __syncthreads();
        #pragma unroll
        for(int j=0;j<I;++j) space[tx*I+j]=v[j];
        __syncthreads();
        const int size=stride*I;
        int start=(tx*I)&(-size*2);
        int diag=tx*I-start;
        int off=cub::MergePath<Key>(space+start,space+start+size,size,size,diag,Less{});
        int loc1=start+off;
        int loc2=start+size+diag-off;
        int unused[I];
        cub::SerialMerge(space,loc1,loc2,size-off,size-diag+off,v,unused,Less{});
    }
    #pragma unroll
    for(int k=0;k<I;k++){
        int q=tx*I+k;
        if constexpr(keepDepth)base[q]=v[k];
        else if(q<n)output[q]=uint32_t(v[k]);
    }
}
#undef DEV

constexpr int groups=256,threads=512;

// Merge two sorted runs in place in the tile buffer. Only the compact
// point indices go to idsOut, in the same order as a single large sort.
__device__ __noinline__ void sortWide(Key* base,int count,uint32_t* out){
    constexpr int run=4096;
    order_keys<threads,8,true>(base,run,nullptr);
    __syncthreads();
    order_keys<threads,8,true>(base+run,count-run,nullptr);
    __syncthreads();
    for(int d=4*threadIdx.x; d<count; d+=4*threads){
        int a=cub::MergePath<Key>(base,base+run,run,count-run,d,Less{});
        int b=run+d-a;
        #pragma unroll
        for(int k=0;k<4;k++){
            Key left=a<run?base[a]:~Key(0);
            Key right=b<count?base[b]:~Key(0);
            if(d+k<count)out[d+k]=uint32_t(left<right?left:right);
            a+=left<right;
            b+=right<=left;
        }
    }
}
__global__ void __launch_bounds__(threads,2) sort(Workspace w,int nt){
    int group=blockIdx.x/3;
    int kind=blockIdx.x%3;
    Key* keys=reinterpret_cast<Key*>(w.keys);
    if(kind<2) {
        constexpr int W=threads/32;
        for(int tile=(group*2+kind)*W+threadIdx.x/32;tile<nt;tile+=W*2*groups) {
            int size=w.ids[tile];
            if(size>256)continue;
            int off=0;
            if(!(threadIdx.x&31)){
                if(size)off=atomicAdd(w.count,(size+31)&~31);
                w.ranges[tile]={off,off+size};
            }
            off=__shfl_sync(0xffffffff,off,0);
            if(!size || off<0 || off+size>w.capacity)continue;
            Key *p=keys+tile*binCapacity;
            uint32_t *out=w.idsOut+off;
            if(size<=32)order_keys<32,1>(p,size,out);
            else if(size<=64)order_keys<32,2>(p,size,out);
            else if(size<=128)order_keys<32,4>(p,size,out);
            else order_keys<32,8>(p,size,out);
        }
    } else {
        __shared__ int sharedOffset;
        int jobs=w.ids[queueAt];
        for(int i=group;i<jobs;i+=groups){
            int tile=w.ids[queueAt+1+i];
            int size=w.ids[tile];
            if(size>binCapacity){
                if(!threadIdx.x)atomicOr((uint32_t*)w.count,0x80000000u);
                continue;
            }
            if(!threadIdx.x){
                int off=atomicAdd(w.count,(size+31)&~31);
                sharedOffset=off;
                w.ranges[tile]={off,off+size};
            }
            __syncthreads();
            int value=sharedOffset;
            if(value>=0 && value+size<=w.capacity) {
                Key *p=keys+tile*binCapacity;
                uint32_t *out=w.idsOut+value;
                if(size<=512)order_keys<threads,1>(p,size,out);
                else if(size<=1024)order_keys<threads,2>(p,size,out);
                else if(size<=2048)order_keys<threads,4>(p,size,out);
                else if(size<=4096)order_keys<threads,8>(p,size,out);
                else sortWide(p,size,out);
            }
            __syncthreads();
        }
    }
}
}
