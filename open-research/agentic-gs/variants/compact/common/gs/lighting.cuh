#pragma once
#include <cub/block/block_scan.cuh>
// Compact lighting residuals. Reversible lifting up to floating point
// roundoff, with quantization in a sparse, weighted wavelet domain.
namespace photo {
struct Spec {
    int n,h,w,levels;
    float chroma,falloff;
};
struct Entry {
    int pos;
    float amp;
};
constexpr int bins=1024;
constexpr float A=-1.586134342059924f, B=-.052980118572961f, C=.882911075530934f;
constexpr float D=.443506852043971f, K=1.149604398860242f;

template<bool undo>
__global__ void rows(float *matrix,int h,int w,int stride,int area){
    __shared__ float a[256],b[256];
    int lane=threadIdx.x;
    int row=blockIdx.x;
    int cn=row/h;
    float *p=matrix+area*cn+stride*(row%h);
    int len=w/2;
    if(lane<len){
        a[lane]=undo?p[lane]/K:p[2*lane];
        b[lane]=undo?p[lane+len]*K:p[2*lane+1];
    }
    int l=max(0,lane-1),r=min(len-1,lane+1);
    __syncthreads();
    if constexpr(!undo) {
        if(lane<len)b[lane]+=A*(a[lane]+a[r]); __syncthreads();
        if(lane<len)a[lane]+=B*(b[l]+b[lane]); __syncthreads();
        if(lane<len)b[lane]+=C*(a[lane]+a[r]); __syncthreads();
        if(lane<len)a[lane]+=D*(b[l]+b[lane]);
        if(lane<len){p[lane]=a[lane]*K;p[lane+len]=b[lane]/K;}
    }else{
        if(lane<len)a[lane]-=D*(b[l]+b[lane]); __syncthreads();
        if(lane<len)b[lane]-=C*(a[lane]+a[r]); __syncthreads();
        if(lane<len)a[lane]-=B*(b[l]+b[lane]); __syncthreads();
        if(lane<len)b[lane]-=A*(a[lane]+a[r]);
        if(lane<len){p[2*lane]=a[lane];p[2*lane+1]=b[lane];}
    }
}
__global__ void transpose(const float *src,float *dst,int h,int w,int a,int b,int size) {
    __shared__ float tile[32][33];
    int ox=blockIdx.x*32,oy=blockIdx.y*32;
    int x=threadIdx.x,y=threadIdx.y;
    int base=blockIdx.z*size;
    #pragma unroll
    for(int j=0;j<32;j+=8)if(ox+x<w && oy+y+j<h)
        tile[y+j][x]=src[base+ox+x+(oy+y+j)*a];
    __syncthreads();
    #pragma unroll
    for(int j=0;j<32;j+=8)if(oy+x<h && ox+y+j<w)
        dst[base+oy+x+(ox+y+j)*b]=tile[x][y+j];
}
template<bool undo> void pyramid(cudaStream_t stream, Spec p,float *grid,float *scratch){
    int size=p.h*p.w,m=p.n*3;
    for(int i=0;i<p.levels;i++){
        int level=undo?p.levels-1-i:i;
        int w=p.w>>level,h=p.h>>level;
        int wx=(w+31)/32,hy=(h+31)/32;
        int tx=((w/2+31)/32)*32,ty=((h/2+31)/32)*32;
        if(!undo)rows<false><<<h*m,tx,0,stream>>>(grid,h,w,p.w,size);
        transpose<<<dim3(wx,hy,m),dim3(32,8),0,stream>>>(grid,scratch,h,w,p.w,p.h,size);
        rows<undo><<<w*m,ty,0,stream>>>(scratch,w,h,p.h,size);
        transpose<<<dim3(hy,wx,m),dim3(32,8),0,stream>>>(scratch,grid,w,h,p.h,p.w,size);
        if(undo)rows<true><<<h*m,tx,0,stream>>>(grid,h,w,p.w,size);
    }
}
DEV int bucket(float value){
    // 1/32 octave bins in positive floating point order.
    return min(bins-1,max(0,(__float_as_int(fabsf(value))>>18)-107*32));
}
DEV int locate(int i,Spec p,float &gain) {
    int plane=i/(p.w*p.h), u=i%p.w, v=i/p.w%p.h;
    int w=p.w,h=p.h,sub=0;
    int layer=0;
    for(;layer<p.levels;layer++){
        w>>=1;h>>=1;
        sub=(u>=w)+2*(v>=h);
        if(sub)break;
    }
    int ch=plane%3,view=plane/3;
    gain=(ch?p.chroma:1.f)*exp2f(float(layer)*p.falloff);
    u%=w;v%=h;
    int uv=u+v*w;
    if(((w|h)&3)==0)uv=(u&3)+4*(v&3)+16*(u/4+(v/4)*(w/4));
    return (((sub*3+ch)*p.n+view)*h*w)+uv;
}
DEV int unpack(int key,Spec p,float &gain){
    int w=p.w,h=p.h;
    int layer=0;
    for(;layer<p.levels;layer++){
        w>>=1;h>>=1;
        if(key>=w*h*3*p.n)break;
    }
    int size=w*h;
    int cn=key/size,view=cn%p.n;
    int ch=cn/p.n%3,sub=cn/(3*p.n);
    int uv=key%size;
    int u=uv%w,v=uv/w;
    if(((w|h)&3)==0){
        u=uv%4+4*((uv>>4)%(w/4));
        v=(uv>>2)%4+4*((uv>>4)/(w/4));
    }
    gain=(ch?p.chroma:1.f)*exp2f(float(layer)*p.falloff);
    return ((view*3+ch)*p.h+v+((sub&2)?h:0))*p.w+u+((sub&1)?w:0);
}
__global__ void statistics(Spec p,const float *grid,int *counts,float *ordered){
    __shared__ int hist[bins];
    for(int j=threadIdx.x;j<bins;j+=blockDim.x)hist[j]=0;
    __syncthreads();
    int size=p.h*p.w*3*p.n;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<size;i+=gridDim.x*blockDim.x){
        float g;
        int pos=locate(i,p,g);
        float y=grid[i]*g;
        ordered[pos]=y;
        atomicAdd(hist+bucket(y),1);
    }
    __syncthreads();
    for(int j=threadIdx.x;j<bins;j+=blockDim.x)if(hist[j])atomicAdd(counts+j,hist[j]);
}
__global__ void choose(const int *hist,int *lim,int target,int capacity){
    int k=bins-1,n=0;
    for(;k>0 && n<target;k--){
        if(n+hist[k]>capacity)break;
        n+=hist[k];
    }
    *lim=k+1;
}
// Record the weighted transform in subband order first. Compact it in
// that same order to avoid sorting hundreds of thousands of sparse
// symbols on the critical path to a high rate file.
constexpr int block=256,chunk=block*4;
__global__ void tileSizes(int n,const float *x,const int *meta,int *counts) {
    int tid=threadIdx.x,base=blockIdx.x*chunk+tid;
    int u=0;
    #pragma unroll
    for(int i=base;i<base+chunk;i+=block)
        u+=i<n && bucket(x[i])>=meta[0];
    #pragma unroll
    for(int d=16;d>=1;d>>=1)u+=__shfl_down_sync(0xffffffff,u,d);
    __shared__ int sum[8];
    if(!(tid&31))sum[tid>>5]=u;
    __syncthreads();
    if(tid==0){
        int t=0;
        #pragma unroll
        for(int i=0;i<8;i++)t+=sum[i];
        counts[blockIdx.x]=t;
    }
}
__global__ void tileStarts(int *counts,int n,int *total) {
    constexpr int threads=512;
    using Scan=cub::BlockScan<int,threads>;
    __shared__ typename Scan::TempStorage buf;
    int offset=0;
    for(int j=0;j<n;j+=threads){
        int k=threadIdx.x+j;
        int x=k<n?counts[k]:0, prefix,sum;
        Scan(buf).ExclusiveSum(x,prefix,sum);
        if(k<n)counts[k]=offset+prefix;
        offset+=sum;
        __syncthreads();
    }
    if(!threadIdx.x)*total=offset;
}
__global__ void compact(int n,const float *x,const int *meta,const int *offsets,int cap,Entry *dst) {
    int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    int base=blockIdx.x*chunk+tid,first=offsets[blockIdx.x];
    unsigned masks[4];
    int index[4];
    float value[4];
    __shared__ int offsetsInBlock[32];
    #pragma unroll
    for(int j=0;j<4;j++) {
        int k=base+j*block;
        value[j]=k<n?x[k]:0;
        unsigned flags=__ballot_sync(0xffffffff,bucket(value[j])>=meta[0]);
        masks[j]=flags;
        index[j]=__popc(flags&((1u<<lane)-1));
        if(!lane)offsetsInBlock[warp+8*j]=__popc(flags);
    }
    __syncthreads();
    if(warp==0) {
        int u=offsetsInBlock[tid];
        int a=u;
        #pragma unroll
        for(int i=1;i<32;i*=2){
            int b=__shfl_up_sync(0xffffffff,a,i);
            if(lane>=i)a+=b;
        }
        offsetsInBlock[tid]=a-u;
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;j++)if((masks[j]>>lane)&1){
        int k=first+offsetsInBlock[warp+8*j]+index[j];
        if(k<cap)dst[k]={base+j*block,value[j]};
    }
}
extern "C" int waveAnalyze(cudaStream_t stream,const Spec *cfg,float *grid,float *scratch,int *hist,
                            int target,int capacity,Entry *records){
    Spec p=*cfg;
    if(p.h>512||p.w>512)return -1;
    int size=p.h*p.w*3*p.n;
    pyramid<false>(stream,p,grid,scratch);
    cudaMemsetAsync(hist,0,(bins+2)*sizeof(int),stream);
    statistics<<<512,256,0,stream>>>(p,grid,hist,scratch);
    choose<<<1,1,0,stream>>>(hist,hist+bins,target,capacity);
    int tiles=(size+chunk-1)/chunk;
    tileSizes<<<tiles,block,0,stream>>>(size,scratch,hist+bins,hist+bins+2);
    tileStarts<<<1,512,0,stream>>>(hist+bins+2,tiles,hist+bins+1);
    compact<<<tiles,block,0,stream>>>(size,scratch,hist+bins,hist+bins+2,capacity,records);
    return cudaGetLastError();
}
__global__ void scatter(Spec p,const Entry *a,int count,float *grid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float g;
    int index=unpack(a[i].pos,p,g);
    grid[index]=a[i].amp/g;
}
extern "C" int waveSynthesize(cudaStream_t stream,const Spec *cfg,float *grid,float *scratch,
                              int count,const Entry *records){
    Spec p=*cfg;
    if(p.h>512||p.w>512)return -1;
    cudaMemsetAsync(grid,0,p.h*p.w*3*p.n*sizeof(float),stream);
    if(count)scatter<<<(count+255)/256,256,0,stream>>>(p,records,count,grid);
    pyramid<true>(stream,p,grid,scratch);
    return cudaGetLastError();
}
__global__ void sampleAtlas(Spec p,int w,int h,const float *grid,char4 *atlas) {
    int x=blockDim.x*blockIdx.x+threadIdx.x,y=blockDim.y*blockIdx.y+threadIdx.y;
    int i=blockIdx.z;
    if(x>=w || y>=h)return;
    float u=fminf(p.w-1.f,fmaxf(0.f,(x+.5f)*p.w/w-.5f));
    float v=fminf(p.h-1.f,fmaxf(0.f,(y+.5f)*p.h/h-.5f));
    int x0=int(u),y0=int(v),x1=min(x0+1,p.w-1),y1=min(y0+1,p.h-1);
    float a=u-x0,b=v-y0;
    float f[3];
    #pragma unroll
    for(int k=0;k<3;k++){
        const float *m=grid+(i*3+k)*p.w*p.h;
        float t=(1.f-a)*m[x0+y0*p.w]+a*m[x1+y0*p.w];
        float s=(1.f-a)*m[x0+y1*p.w]+a*m[x1+y1*p.w];
        f[k]=(1.f-b)*t+b*s;
    }
    auto qt=[](float x){return (signed char)max(-127,min(127,__float2int_rn(512.f*x)));};
    float green=f[0]-.30f*f[1]-.15f*f[2];
    int id=(y+(i>>4)*h)*w*16+(i&15)*w+x;
    atlas[id]=make_char4(qt(green+f[1]),qt(green),qt(green+f[2]),0);
}
extern "C" int uploadAtlas(cudaStream_t stream,const Spec *cfg,int w,int h,const float *grid,char4 *atlas) {
    sampleAtlas<<<dim3((w+31)/32,(h+7)/8,cfg->n),dim3(32,8),0,stream>>>(*cfg,w,h,grid,atlas);
    return cudaGetLastError();
}
}
#include "light_depth.cuh"
