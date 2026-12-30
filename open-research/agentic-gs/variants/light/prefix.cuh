#pragma once
#include <algorithm>
#include <cstdint>

// Independent groups of 32 consecutive 13-byte coefficients. Each group
// starts on a word boundary and can fall back to the literal 104 words.
// The alphabets cover DC+mode, opponent color, luminance detail and chroma detail.
namespace prefix {
constexpr int classes=12;
constexpr int length=12;
constexpr int tableStride=1<<length;
constexpr int span=32;
constexpr int channels=13;
constexpr int literals=span*channels/4;
using Byte=unsigned char;
using Word=unsigned;
// Use only already decoded coefficients for table selection. This
// preserves every symbol, including unused cells and extreme values.
DEV int base(int j, const Byte *p) {
    if(j==1||j==2) return p[0]&63;
    if(j==3)return ((p[1]&63)+(p[2]&63))>>1;
    return 0;
}
DEV int group(int j, const Byte *p){
    if(!j) return 0;
    if(j<4)return 1+(abs(base(j,p)-32)>9);
    int hi=max(max(p[0]&63,p[1]&63),max(p[2]&63,p[3]&63));
    int lo=min(min(p[0]&63,p[1]&63),min(p[2]&63,p[3]&63));
    int range=hi-lo;
    if(j<6)return 3+(max(hi-32,32-lo)>12);
    if(j<10)return 5+((p[j-6]>>7)?3:(range>14?2:range>5?1:0));
    int shade=abs(int((signed char)p[4]))+abs(int((signed char)p[5]));
    int v=shade+range;
    return 9+(v>28?2:v>11?1:0);
}
DEV int address(int j,const Byte *p){
    int x=p[j];
    if(j>0&&j<4)x=(x&192)|((x-base(j,p))&63);
    return group(j,p)*256+x;
}
__global__ void histogram(int n,const Byte* grid,Word* freq){
    __shared__ Word hist[classes*256];
    int lane=threadIdx.x;
    for(int j=lane;j<classes*256;j+=256)hist[j]=0;
    __syncthreads();
    for(int k=blockIdx.x*256+lane;k<n;k+=gridDim.x*256){
        #pragma unroll
        for(int j=0;j<channels;j++)atomicAdd(hist+address(j,grid+channels*k),1u);
    }
    __syncthreads();
    for(int j=lane;j<classes*256;j+=256)if(hist[j])atomicAdd(freq+j,hist[j]);
}

// Huffman's two-queue algorithm. Smooth the counts to cap the maximum
// lookup width at twelve bits, increasing the floor only if necessary.
void tree(const Word* freq,Word* out){
    std::uint64_t cost[512];
    int order[256],left[512],right[512];
    std::uint64_t total=0;
    for(int j=0;j<256;j++){order[j]=j; total+=freq[j];}
    std::sort(order,order+256,[&](int a,int b){
        return freq[a]<freq[b] || (freq[a]==freq[b] && a<b);
    });
    for(std::uint64_t eps=1+(total>>13);;eps*=2){
        for(int j=0;j<256;j++)cost[j]=freq[j]+eps;
        int a=0,b=256;
        for(int i=256;i<511;i++){
            auto pop=[&](){
                if(a<256 && (b>=i || cost[order[a]]<=cost[b]))return order[a++];
                return b++;
            };
            left[i]=pop();
            right[i]=pop();
            cost[i]=cost[left[i]]+cost[right[i]];
        }
        Word path[512]={};
        bool ok=true;
        for(int i=510;i>=256;i--){
            int len=path[i]>>16;
            if(len>=length){ok=false;break;}
            path[left[i]]=path[i]+65536;
            path[right[i]]=path[left[i]]|(1u<<len);
        }
        if(ok){
            std::copy(path,path+256,out);
            return;
        }
    }
}

__global__ void compress(int n,const Byte *grid,const Word *table,Word *index,Word *data,Word *counter) {
    int id=(blockIdx.x*blockDim.x+threadIdx.x)>>5, lane=threadIdx.x&31;
    if(id*span>=n)return;
    int k=id*span+lane;
    Word codes[channels];
    int bits=0;
    #pragma unroll
    for(int j=0;j<channels;j++){
        Word token=table[k<n?address(j,grid+channels*k):0];
        codes[j]=token;
        bits+=token>>16;
    }
    int end=bits;
    #pragma unroll
    for(int step=1;step<32;step*=2){
        int v=__shfl_up_sync(0xffffffff,end,step);
        if(lane>=step)end+=v;
    }
    unsigned words=(__shfl_sync(0xffffffff,end,31)+31)/32;
    unsigned off=0;
    if(!lane){
        off=atomicAdd(counter,min(words,unsigned(literals)));
        index[id]=off|(words>=literals?0x80000000u:0u);
    }
    off=__shfl_sync(0xffffffff,off,0);
    if(words>=literals){
        for(int j=lane;j<literals;j+=32){
            int pos=id*literals+j;
            if(pos*4+3<n*channels)data[off+j]=reinterpret_cast<const Word*>(grid)[pos];
            else{
                Word v=0;
                for(int t=0;t<4;t++)if(pos*4+t<n*channels)v|=Word(grid[pos*4+t])<<(t*8);
                data[off+j]=v;
            }
        }
        return;
    }
    int start=end-bits, used=start&31;
    Word *dst=data+off+(start>>5);
    unsigned long long tmp=0;
    #pragma unroll
    for(int j=0;j<channels;j++){
        Word c=codes[j];
        tmp|=static_cast<unsigned long long>(c&65535)<<used;
        used+=c>>16;
        if(used>=32){
            atomicOr(dst++,Word(tmp));
            used-=32;
            tmp>>=32;
        }
    }
    if(used)atomicOr(dst,Word(tmp));
}

__global__ void lookup(const Word* codes,Word *lut){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    Word token=codes[j],len=token>>16;
    for(int k=token&65535;k<tableStride;k+=1<<len)
        lut[(j>>8)*tableStride+k]=(len<<8)|(j&255);
}

__global__ void decode(int n,const Word* lut,const Word* index,const Word* data,Byte* out){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id*span>=n)return;
    Word info=index[id], off=info&0x7fffffffu;
    int bits=0;
    for(int i=0;i<span;i++) {
        int k=id*span+i;
        if(k>=n)return;
        Byte local[6];
        #pragma unroll
        for(int j=0;j<channels;j++){
            int x;
            if(info>>31)x=(reinterpret_cast<const Byte*>(data+off))[i*channels+j];
            else{
                int p=off+(bits>>5);
                unsigned head=__funnelshift_r(data[p],data[p+1],bits);
                unsigned v=lut[group(j,local)*tableStride+(head&(tableStride-1))];
                x=v&255;
                bits+=v>>8;
                if(j>0&&j<4)x=(x&192)|((x+base(j,local))&63);
                if(j<6)local[j]=x;
            }
            out[k*channels+j]=x;
        }
    }
}

extern "C" int compressCUDA(cudaStream_t stream,int n,const Byte *grid,Word *table,
                              Word *index,Word *data,Word *scratch){
    cudaMemsetAsync(scratch,0,(classes*256+1)*4,stream);
    histogram<<<1024,256,0,stream>>>(n,grid,scratch);
    Word freq[classes*256],codes[classes*256];
    cudaMemcpyAsync(freq,scratch,sizeof(freq),cudaMemcpyDeviceToHost,stream);
    cudaError_t err=cudaStreamSynchronize(stream);
    if(err!=cudaSuccess)return -int(err);
    for(int j=0;j<classes;j++)tree(freq+j*256,codes+j*256);
    cudaMemcpyAsync(table,codes,sizeof(codes),cudaMemcpyHostToDevice,stream);
    int blocks=(n+span-1)/span;
    cudaMemsetAsync(data,0,(blocks*literals+1)*4,stream);
    compress<<<(blocks+3)/4,128,0,stream>>>(n,grid,table,index,data,scratch+classes*256);
    Word count=0;
    cudaMemcpyAsync(&count,scratch+classes*256,sizeof(count),cudaMemcpyDeviceToHost,stream);
    err=cudaStreamSynchronize(stream);
    return err==cudaSuccess?int(count+1):-int(err);
}
extern "C" int decompressCUDA(cudaStream_t stream,int n,const Word *table,
                              const Word *index,const Word* data,Word* lut,Byte *grid){
    lookup<<<classes,256,0,stream>>>(table,lut);
    decode<<<(n+span*128-1)/(span*128),128,0,stream>>>(n,lut,index,data,grid);
    return int(cudaGetLastError());
}
}
