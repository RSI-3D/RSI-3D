#pragma once
#include "prefix_tables.cuh"

// Independent 256-symbol streams with one directory word each.
// Each warp writes one stream. Within each lane the eight symbols
// come from the same column of an 8 by 32 tile.
namespace prefix {
constexpr int CHUNK=256;
constexpr int WARPS=4;
constexpr int BITS=11;
constexpr int WORDS=BITS*CHUNK/32;
__device__ int group(int plane){
    return (plane>=4)+(plane>=6)+(plane>=10);
}

template<bool emit> __global__ void encode(const unsigned char* input,int total,int area,
                                           int* offsets,unsigned* payload,int quant) {
    int lane=threadIdx.x%32;
    int id=blockIdx.x*WARPS+threadIdx.x/32;
    if(id*CHUNK>=total)return;
    __shared__ unsigned tile[emit?WARPS*WORDS:1];
    unsigned* scratch=tile+(emit ? WORDS*(threadIdx.x/32):0);
    if constexpr(emit){
        #pragma unroll
        for(int i=lane;i<WORDS;i+=32) scratch[i]=0;
    }
    unsigned long long blocks[2]={};
    int length[2]={};
    #pragma unroll
    for(int k=0;k<8;k++){
        int at=id*CHUNK+k*32+lane;
        int band=at/area,view=band/14,plane=band-view*14;
        int b=group(plane);
        int raw=at+(view)*area;
        unsigned value=at<total?input[raw]:0;
        if(quant)value=__ldg(&remap[b*256+value]);
        unsigned code=__ldg(&forward[quant*1024+b*256+value]);
        if constexpr(emit) blocks[k/4]|=static_cast<unsigned long long>(code&2047)<<length[k/4];
        length[k/4]+=code>>11;
    }
    int sum=length[0]+length[1];
    if constexpr(!emit){
        #pragma unroll
        for(int k=16;k;k>>=1) sum+=__shfl_xor_sync(0xffffffff,sum,k);
        if(!lane)offsets[id]=(sum+31)>>5;
    }
    if constexpr(emit){
        #pragma unroll
        for(int k=1;k<32;k*=2){
            int a=__shfl_up_sync(0xffffffff,sum,k);
            if(lane>=k)sum+=a;
        }
        int pos=sum-length[0]-length[1];
        __syncwarp();
        #pragma unroll
        for(int k=0;k<2;k++){
            int idx=pos/32,bit=pos%32;
            unsigned long long a=blocks[k];
            atomicOr(scratch+idx,unsigned(a)<<bit);
            if(bit+length[k]>32)atomicOr(scratch+idx+1,unsigned(a>>(32-bit)));
            if(bit+length[k]>64)atomicOr(scratch+idx+2,unsigned((a>>32)>>(32-bit)));
            pos+=length[k];
        }
        __syncwarp();
        int first=id?offsets[id-1]:0;
        int n=offsets[id]-first;
        for(int j=lane;j<n;j+=32)payload[first+j]=scratch[j];
    }
}

// A spare word at the end allows the last decode to read ahead.
// There is no uncharged tail and no state outside the package.
__global__ void decode(const unsigned* payload,const int* offsets,
                       unsigned char* output,int total,int area,int quant) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id*CHUNK>=total)return;
    int first=id?offsets[id-1]:0;
    int pos=0;
    #pragma unroll 4
    for(int j=0;j<CHUNK;j++){
        int at=id*CHUNK+j/8+(j%8)*32;
        int plane=(at/area)%14;
        unsigned a=__ldg(payload+first+(pos>>5));
        unsigned b=__ldg(payload+first+(pos>>5)+1);
        unsigned code=__funnelshift_r(a,b,pos&31)&2047u;
        unsigned item=__ldg(&inverse[quant*8192+2048*group(plane)+code]);
        if(at<total)output[at]=item;
        pos+=item>>8;
    }
}
}
extern "C" void packPrefix(const unsigned char* data,int area,int total,int* offsets,
                           unsigned* payload,int quant) {
    int blocks=(total+prefix::CHUNK*prefix::WARPS-1)/(prefix::CHUNK*prefix::WARPS);
    if(payload)
        prefix::encode<true><<<blocks,32*prefix::WARPS>>>(data,total,area,offsets,payload,quant);
    else
        prefix::encode<false><<<blocks,32*prefix::WARPS>>>(data,total,area,offsets,payload,quant);
}
extern "C" void unpackPrefix(cudaStream_t stream,const unsigned* payload,const int* offsets,
                             unsigned char* output,int total,int area,int quant){
    int blocks=(total+prefix::CHUNK*128-1)/(prefix::CHUNK*128);
    prefix::decode<<<blocks,128,0,stream>>>(payload,offsets,output,total,area,quant);
}

// Prefix sum of stream lengths. Reduce one contiguous tile per
// thread block, scan the partial sums once, then apply the carries.
namespace prefix {
constexpr int TILE=2048;
__device__ inline int scan_warp(int value) {
    #pragma unroll
    for(int delta=1; delta<32; delta*=2){
        int a=__shfl_up_sync(0xffffffff,value,delta);
        if((threadIdx.x&31)>=delta)value+=a;
    }
    return value;
}
__global__ void scan_tile(int* data, int n, int* sums) {
    int start=TILE*blockIdx.x+8*threadIdx.x;
    int tmp[8],v=0;
    #pragma unroll
    for(int k=0;k<8;k++){
        v+=start+k<n?data[start+k]:0;
        tmp[k]=v;
    }
    __shared__ int carries[8];
    int sum=scan_warp(v),warp=threadIdx.x/32;
    if((threadIdx.x&31)==31)carries[warp]=sum;
    __syncthreads();
    if(warp==0){
        int s=scan_warp(threadIdx.x<8?carries[threadIdx.x]:0);
        if(threadIdx.x<8)carries[threadIdx.x]=s;
    }
    __syncthreads();
    int base=(sum-v)+(warp?carries[warp-1]:0);
    #pragma unroll
    for(int k=0;k<8;k++)if(start+k<n)data[start+k]=base+tmp[k];
    if(!threadIdx.x && sums)sums[blockIdx.x]=carries[7];
}
__global__ void add_carry(int* data,int n,const int* sums){
    int i=blockIdx.x*blockDim.x+threadIdx.x+TILE;
    if(i<n)data[i]+=sums[i/TILE-1];
}
}
extern "C" void scanDirectory(int* offsets,int n,int* sums) {
    int blocks=(n+prefix::TILE-1)/prefix::TILE;
    prefix::scan_tile<<<blocks,256>>>(offsets,n,sums);
    if(blocks>1){
        prefix::scan_tile<<<1,256>>>(sums,blocks,nullptr);
        prefix::add_carry<<<(n-prefix::TILE+255)/256,256>>>(offsets,n,sums);
    }
}
