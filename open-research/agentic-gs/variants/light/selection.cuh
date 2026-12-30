#pragma once
#include <cub/block/block_scan.cuh>

// Compact the point set in input order. A histogram of the exponent and
// leading mantissa bits estimates the k-th priority without a large sort.
namespace selection {
constexpr int histBins = 8192;
constexpr int base = (127 - 24) << 23;
constexpr int shift = 15;
constexpr int width = 256;
struct Ranking {
    float hitScale, opacityFloor, massFloor, support, gradFloor, absMix,
          hitsPower, statOffset, viewBias, opacityBias, sizeBias, cancellation;
};

__device__ inline void record(int* hist, float value) {
    if(value > 0.f) {
        int bin = min(histBins-1,max(0,(__float_as_int(value)-base)>>shift));
        atomicAdd(hist+bin,1);
    }
}

__global__ void rank(int n, Data data, Ranking opt, float* scores, int* hist) {
    int i = blockIdx.x*width+threadIdx.x;
    if(i>=n) return;
    Stats st=data.stats[i];
    float opacity=data.param.pos[i].w;
    float hits=st.hits*opt.hitScale;
    bool valid=opacity>opt.opacityFloor && (hits>opt.massFloor || st.views<5.f || opt.massFloor<=0.f);
    float score=valid ? 0.f:-1.f;
    if(valid && hits>.1f && st.views>=opt.support &&
       (st.absGrad+.5f*st.grad)>opt.gradFloor*(st.views+4.f)) {
        float3 s=xyz(data.param.scale[i]);
        float size=fmaxf(s.x,fmaxf(s.y,s.z));
        float weight=__log2f(hits)*opt.hitsPower-__log2f(st.views+opt.statOffset)*opt.viewBias
                    -__log2f(1.f+__expf(-opacity))*opt.opacityBias+size*(1.44269504f*opt.sizeBias);
        score=fmaxf(0.f,(st.absGrad+opt.absMix*st.grad)*exp2f(weight));
        // Prefer splitting unresolved features with opposing derivatives.
        if(opt.cancellation>0.f) {
            float ratio=st.grad/fmaxf(st.absGrad,1.e-8f);
            score*=powf(.08f+ratio,-opt.cancellation);
        }
        record(hist,score);
    }
    scores[i]=score;
}

// Linear interpolation within the quantile bin keeps the split count
// close to the target even for the last refinement.
__global__ void cutoff(const int* hist, int k, float* threshold) {
    constexpr int block=512, per=histBins/block;
    using Scan=cub::BlockScan<int,block>;
    __shared__ typename Scan::TempStorage temp;
    int t=threadIdx.x;
    int begin=histBins-1-per*t;
    int count=0;
    #pragma unroll
    for(int j=0;j<per;++j) count+=hist[begin-j];
    int prefix,sum;
    Scan(temp).ExclusiveSum(count,prefix,sum);
    if(k<=0 || k>=sum) {
        if(!t) *threshold=k<=0 ? 1.e30f:0.f;
    } else if(prefix<=k && k<prefix+count) {
        for(int j=0;j<per;++j) {
            int bin=begin-j, size=hist[bin];
            if(prefix+size>k) {
                int off=__float2int_rn(float(1<<shift)*float(prefix+size-k)/size);
                *threshold=__int_as_float(base+(bin<<shift)+off);
                break;
            }
            prefix+=size;
        }
    }
}
struct PairSum {
    __device__ inline int2 operator()(int2 a,int2 b)const{return {a.x+b.x,a.y+b.y};}
};
template<bool scatter, bool seeds>
__global__ void compact(int n,const float* scores,const float* threshold,int2* counts,int* ids,int parents) {
    int tx=threadIdx.x,i=blockIdx.x*width+tx;
    float v=i<n ? scores[i]:-1.f;
    bool split=!seeds && v>*threshold;
    bool keep=seeds ? v>*threshold : !split && v>=0.f;
    // Low and high half words count points kept and split within this block.
    int flags=int(keep)+(int(split)<<16);
    using Scan=cub::BlockScan<int,width>;
    __shared__ typename Scan::TempStorage temp;
    int local,total;
    Scan(temp).ExclusiveSum(flags,local,total);
    if constexpr(scatter) {
        int2 off=counts[blockIdx.x];
        if(keep) ids[off.x+(local&65535)]=i;
        if(split) {
            int idx=off.y+(local>>16);
            ids[idx]=i;
            ids[idx+parents]=i;
        }
    } else if(!tx) counts[blockIdx.x]={total&65535,total>>16};
}
__global__ void prefix(int2* counts,int blocks,int2* result) {
    constexpr int block=512;
    using Scan=cub::BlockScan<int2,block>;
    __shared__ typename Scan::TempStorage temp;
    int2 offset={};
    for(int i=threadIdx.x;i<((blocks+block-1)/block)*block;i+=block){
        int2 cur=i<blocks ? counts[i] : int2{};
        int2 before,aggregate;
        Scan(temp).ExclusiveScan(cur,before,int2{},PairSum(),aggregate);
        if(i<blocks)counts[i]=PairSum()(offset,before);
        offset=PairSum()(offset,aggregate);
        __syncthreads();
    }
    if(!threadIdx.x)*result=offset;
    for(int i=threadIdx.x;i<blocks;i+=block)counts[i].y+=offset.x;
}

__global__ void seedRank(int n,const float4* points,float* scores,int* hist) {
    int i=blockIdx.x*width+threadIdx.x;
    if(i<n) {
        float v=points[i].w;
        scores[i]=v;
        record(hist,v);
    }
}

__global__ void retainedRank(int n, Data m, float* scores, int* hist, Ranking opt) {
    int i=blockIdx.x*width+threadIdx.x;
    if(i>=n) return;
    float opacity=1.f/(1.f+__expf(-m.param.pos[i].w));
    float grad=m.param.scale[i].w;
    float val=powf(opacity,opt.opacityBias)*powf(grad+opt.statOffset,opt.hitsPower);
    scores[i]=val;
    record(hist,val);
}

template<bool seeds>
int select(int n, const Data* data, const Ranking* opt, const float4* points,
           int k,float* scratch,int* ids,int2* sizes) {
    int blocks=(n+width-1)/width;
    int* hist=reinterpret_cast<int*>(scratch);
    int2* counts=reinterpret_cast<int2*>(hist+histBins);
    int2* result=counts+blocks;
    float* threshold=reinterpret_cast<float*>(result+1);
    float* scores=threshold+1;
    cudaMemsetAsync(hist,0,histBins*sizeof(int));
    if constexpr(seeds) {
        if(points)seedRank<<<blocks,width>>>(n,points,scores,hist);
        else retainedRank<<<blocks,width>>>(n,*data,scores,hist,*opt);
    }
    else rank<<<blocks,width>>>(n,*data,*opt,scores,hist);
    cutoff<<<1,512>>>(hist,k,threshold);
    compact<false,seeds><<<blocks,width>>>(n,scores,threshold,counts,nullptr,0);
    prefix<<<1,512>>>(counts,blocks,result);
    cudaError_t err=cudaMemcpy(sizes,result,sizeof(int2),cudaMemcpyDeviceToHost);
    if(err!=cudaSuccess)return int(err);
    compact<true,seeds><<<blocks,width>>>(n,scores,threshold,counts,ids,sizes->y);
    return int(cudaGetLastError());
}

}
extern "C" int selectPoints(int n, const Data* data, const selection::Ranking* opt,
                            int k, float* scratch,int* ids,int2* sizes) {
    return selection::select<false>(n,data,opt,nullptr,k,scratch,ids,sizes);
}
extern "C" int selectSeeds(int n, const float4* points, int k, float* scratch,int* ids,int2* sizes) {
    return selection::select<true>(n,nullptr,nullptr,points,k,scratch,ids,sizes);
}

extern "C" int trimPoints(int n,const Data* data,float alpha,float grad,float eps,int k,
                            float* scratch,int* ids,int2* sizes) {
    selection::Ranking opt={};
    opt.opacityBias=alpha;
    opt.hitsPower=grad;
    opt.statOffset=eps;
    return selection::select<true>(n,data,&opt,nullptr,k,scratch,ids,sizes);
}
