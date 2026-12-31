#pragma once
#include <cub/block/block_scan.cuh>

// The wavelet analyzer emits strictly increasing indices of nonzero
// coefficients. Take a prefix of complete records. Each record has a
// variable byte index gap and one signed 4.3 floating-point value.
namespace bright {
constexpr int width=256;
using Scan=cub::BlockScan<int,width>;
struct Entry {int key; float value;};

__device__ int difference(int i,const Entry *x){
    return x[i].key-(i?x[i-1].key:-1);
}

__device__ int sizeOf(unsigned gap) {
    return (31-__clz(gap))/7+2;
}

__global__ void lengths(const Entry *x,int n,int *counts) {
    __shared__ typename Scan::TempStorage mem;
    int i=width*blockIdx.x+threadIdx.x;
    int len=i<n?sizeOf(difference(i,x)):0;
    int offset,total;
    Scan(mem).ExclusiveSum(len,offset,total);
    if(!threadIdx.x)counts[blockIdx.x]=total;
}

__global__ void offsets(int *counts,int n) {
    __shared__ typename Scan::TempStorage mem;
    int start=4;
    for(int base=0;base<n;base+=width){
        int i=base+threadIdx.x;
        int len=i<n?counts[i]:0;
        int offset,total;
        Scan(mem).ExclusiveSum(len,offset,total);
        if(i<n)counts[i]=start+offset;
        start+=total;
        __syncthreads();
    }
}

__global__ void pack(const Entry *x,int n,int volume,unsigned char *dst,int budget,
                     const int *counts,int *length) {
    __shared__ typename Scan::TempStorage mem;
    int i=width*blockIdx.x+threadIdx.x;
    unsigned gap=i<n?difference(i,x):1;
    int len=i<n?sizeOf(gap):0;
    int offset,total;
    Scan(mem).ExclusiveSum(len,offset,total);
    if(i>=n)return;
    int pos=counts[blockIdx.x]+offset;
    if(pos>budget)return;
    // Exactly one writer reaches either the final byte or the first
    // symbol straddling the packet boundary.
    if(pos+len>budget || i==n-1){
        bool fit=pos+len<=budget;
        reinterpret_cast<unsigned*>(dst)[0]=unsigned(i+int(fit))|0x80000000u;
        length[0]=pos+(fit?len:0);
    }
    if(pos+len>budget)return;
    unsigned a=__float_as_uint(x[i].value);
    unsigned sign=a>>31;
    a&=0x7fffffffu;
    if(!a || a>=0x7f800000u || !gap || gap>volume || x[i].key>=volume || x[i].key<0){
        atomicExch(length+1,1);
        return;
    }
    while(gap>=128){
        dst[pos++]=static_cast<unsigned char>((gap&127)|128);
        gap>>=7;
    }
    dst[pos++]=gap;
    int exponent=int((a+0x80000u)>>20)-117*8;
    dst[pos]=(sign<<7)|min(127,max(0,exponent));
}
}
API void compress_light(const bright::Entry *x,int n,int volume,unsigned char *dst,int budget,int *work) {
    int blocks=(n+bright::width-1)/bright::width;
    CK(cudaMemsetAsync(work,0,8));
    bright::lengths<<<blocks,bright::width>>>(x,n,work+2);
    bright::offsets<<<1,bright::width>>>(work+2,blocks);
    bright::pack<<<blocks,bright::width>>>(x,n,volume,dst,budget,work+2,work);
}
