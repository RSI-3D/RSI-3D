#pragma once
#include "project.cuh"

__device__ __forceinline__ float alphaAt(float2 d, float4 q) {
    float x=d.x*q.x+d.y*q.y;
    float y=d.x*q.y+d.y*q.z;
    return fminf(.99f,exp2f(q.w - .72134752f*(x*d.x + y*d.y)));
}

// End-of-fit radiance regression only needs the predicted color.
// Skip gradients, checkpoint and wavefront setup for these projections.
__global__ void finalColorCUDA(Camera cam,Workspace w,float background,Schedule sched){
    if(unsigned(*w.count)>unsigned(w.capacity))return;
    int tile=blockIdx.y*gridDim.x+blockIdx.x;
    int lane=threadIdx.x;
    int x=blockIdx.x*side+(lane%side),y=blockIdx.y*side+(lane/side);
    int2 range=w.ranges[tile];
    __shared__ Splat batch[pixels];
    float t=1.f;
    float surface=0.f;
    float3 color={};
    for(int start=range.x;start<range.y;start+=pixels) {
        if(!__syncthreads_or(t>=sched.tstop))break;
        if(start+lane<range.y){
            auto record=w.splat[w.idsOut[start+lane]];
            Splat d=record;
            d.color.w=__high2float(record.ba);
            d.shape.w=__log2f(d.shape.w);
            batch[lane]=d;
        }
        __syncthreads();
        int end=min(pixels,range.y-start);
        #pragma unroll 8
        for(int j=0;j<end;j++){
            Splat s=batch[j];
            float a=alphaAt({s.center.x-x,s.center.y-y},s.shape);
            if(a>=sched.astop && t>=sched.tstop){
                surface=t>=.123f?s.color.w:surface;
                float w=a*t;
                color=color+xyz(s.color)*w;
                t-=w;
            }
        }
    }
    if(x<cam.width && y<cam.height){
        if(t<sched.tstop && sched.unpremultiply)color=color*(1.f/(1.f-t));
        float tail=t*background;
        w.colors[y*cam.width+x]=make4(color+float3{tail,tail,tail},t<.1f ? -surface:t);
    }
}

// Blend in depth order and checkpoint each group of 32 splats. Numbering
// the groups with a gap per tile avoids an extra scan and CPU round trip.
template<bool collect, bool depth=false> __global__ void blendCUDA(Camera cam, Workspace w, float background, float2 *winners, float tstop, float astop,int unpremultiply, int *failed=nullptr, Schedule s={}) {
    if(failed && unsigned(*w.count)>unsigned(w.capacity)){
        if(!threadIdx.x && !blockIdx.x && !blockIdx.y) *failed=1;
        return;
    }
    int tile=blockIdx.y*gridDim.x+blockIdx.x;
    int lane=threadIdx.x;
    int x=blockIdx.x*side+(lane%side), y=blockIdx.y*side+(lane/side);
    int2 range=w.ranges[tile];
    int bucket=(w.keysOut ? tile:0)+(range.x>>5);
    __shared__ Splat batch[pixels];
    float t=1.f;
    float2 best={};
    float surface=1.e8f;
    float gate=s.occlude;
    float3 color={};
    for (int start=range.x; start<range.y; start+=pixels) {
        if (!__syncthreads_or(t>=tstop)) break;
        if (start+lane<range.y) {
            auto record=w.splat[w.idsOut[start+lane]];
            Splat value=record;
            if constexpr(depth)value.color.w=__high2float(record.ba);
            value.shape.w=__log2f(value.shape.w);
            batch[lane]=value;
        }
        __syncthreads();
        int end=min(range.y-start,pixels);
        for(int base=0;base<end;base+=32,++bucket) {
            if (!lane) w.buckets[bucket]={tile,start+base};
            Prefix *check=w.checkpoints+bucket*prefixStride;
            if (start+base!=range.x)
                check[lane]=Prefix::pack(color,t);
            float prior=t;
            float4 diag={};
            int until=min(end,base+32);
            #pragma unroll 8
            for (int j=base; j<until; ++j) {
                Splat s=batch[j];
                float alpha=alphaAt({s.center.x-x,s.center.y-y},s.shape);
                if (alpha>=astop && t>=tstop) {
                    if constexpr(depth)surface=t>=gate?s.color.w:surface;
                    float weight=alpha*t;
                    if constexpr(collect)
                        if(weight>best.y) best={__int_as_float(start+j),weight};
                    color=color+xyz(s.color)*weight;
                    t-=weight;
                }
                if(j-base==31-((lane&31)^((lane>>5)*4)))diag=make4(color,t);
            }
            // Each warp reports the pixels receiving light in this group.
            // Reuse the bin counters once the tile list has been sorted.
            unsigned mask=__ballot_sync(0xffffffff,prior-t>s.gradGate && x<cam.width && y<cam.height);
            if(!(lane&31))w.ids[2*bucket+(lane>>5)]=mask;
            check[pixels+lane]=Prefix::pack(xyz(diag),diag.w);
        }
    }
    float responseSupport=t;
    if constexpr(depth){
        // For opaque pixels store the per-ray depth before the
        // conservative reduction. Preserve the t<.1 test for exposure.
        if(t<.1f && surface>0.f && surface<1.e6f)responseSupport=-surface;
        // Conservative maximum depth across each sub-tile.
        surface=t>=gate?1.e8f:surface;
        surface=fmaxf(surface,__shfl_xor_sync(0xffffffff,surface,1));
        surface=fmaxf(surface,__shfl_xor_sync(0xffffffff,surface,8));
        if(s.depthGrid<2){
            surface=fmaxf(surface,__shfl_xor_sync(0xffffffff,surface,2));
            surface=fmaxf(surface,__shfl_xor_sync(0xffffffff,surface,16));
        }
        if(!s.depthGrid)surface=fmaxf(surface,__shfl_xor_sync(0xffffffff,surface,4));
        int sx=3-s.depthGrid,sy=s.depthGrid==2?1:2;
        if((x&((1<<sx)-1))==0 && (y&((1<<sy)-1))==0)
            s.zbuf[(x>>sx)+(y>>sy)*s.pitch]=surface;
    }
    if (x<cam.width && y<cam.height) {
        if constexpr(collect)winners[y*cam.width+x]=best;
        if(t<tstop && unpremultiply){
            color=color*(1.f/(1.f-t));
        }
        float tail=t*background;
        w.colors[y*cam.width+x]=make4(color+float3{tail,tail,tail},responseSupport);
    }
}

// Store pixel coordinates in a fourth shared-memory word next to
// the color derivative. Both coordinates are exact in half precision.
__device__ __forceinline__ float encodePixel(int index) {
    __half2 pair=__floats2half2_rn(float(index&7),float(index>>3));
    return *reinterpret_cast<float*>(&pair);
}
struct PixelGroup {
    float4 grad[pixels+32];
    float2 state[pixels];
};

// A warp handles one checkpoint group. A lane owns one Gaussian throughout.
// Each cycle the prefix transmittance and dot(gradient, prefix - output)
// move to the next lane. The RGB gradient itself stays in shared memory.
constexpr int warps=4;
template<bool stats> __global__ void backwardCUDA(Camera cam, Workspace w, int groups, int nx, int importance, float tstop, float astop) {
    int bucket=blockIdx.x*warps+(threadIdx.x>>5);
    if(groups<0){
        int total=*w.count;
        if(total>w.capacity) return;
        groups=total>>5;
    }
    // Limit empty warps when only a fraction of the projected point
    // buffer was used. Each warp owns its shared storage across jobs.
    for(;bucket<groups;bucket+=gridDim.x*warps) {
        __syncwarp();
        int2 item=w.buckets[bucket];
        int tile=item.x;
        if (tile<0) continue;
        unsigned lo=w.ids[2*bucket],hi=w.ids[2*bucket+1];
        // Offset paired samples by four columns as well as four rows.
        hi=((hi&0x0f0f0f0fu)<<4)|((hi&0xf0f0f0f0u)>>4);
        if(!(lo|hi))continue;
        int extra=__popc(lo&hi);
        int2 range=w.ranges[tile];
        int lane=threadIdx.x&31;
        int left=side*(tile%nx), top=side*(tile/nx);
        __shared__ PixelGroup buffer[warps];
        PixelGroup &p=buffer[threadIdx.x>>5];
        int index=item.y+lane;
        bool active=index<range.y;
        uint32_t id=active?w.idsOut[index]:0;
        Splat s=active?w.splat[id]:Splat{};
        const Prefix *checkpoints=w.checkpoints+bucket*prefixStride;
        // Choose one active pixel per lane to close a circular pipeline.
        // If both are active, insert the second pixel in front of the ring.
        unsigned bit=1u<<lane;
        int k=(hi&bit)?32+(lane^4):lane;
        float4 g=w.imageGrads[min(cam.width*cam.height-1,(top+k/8)*cam.width+left+k%8)];
        float4 diag=checkpoints[pixels+k].unpack();
        float t=((lo|hi)&bit)?diag.w:0;
        float r=dot(xyz(g),xyz(diag))+g.w;
        // Lane i seeds lane i+1 at j=0, whose pixel is slot 31-i.
        t=__shfl_xor_sync(0xffffffff,t,31);
        r=__shfl_xor_sync(0xffffffff,r,31);
        float4 check={0,0,0,1};
        if(item.y!=range.x)check=checkpoints[k].unpack();
        p.grad[lane]=p.grad[lane+32+extra]=make4(xyz(g),encodePixel(k));
        p.state[lane+extra]={((lo|hi)&bit)?check.w:0,dot(xyz(g),xyz(check))+g.w};
        if(lo&hi&bit){
            int pos=__popc((lo&hi)&(bit-1));
            k=lane;
            float4 other=w.imageGrads[(top+k/8)*cam.width+left+k%8];
            if(item.y!=range.x)check=checkpoints[k].unpack();
            p.grad[pos+32]=make4(xyz(other),encodePixel(k));
            p.state[pos]={check.w,dot(xyz(other),xyz(check))+other.w};
        }
        __syncwarp();
    
        Grad d={};
        float2 uv={s.center.x-left, s.center.y-top};
        const float logOp=active ? __log2f(s.shape.w) : -100.f;
        #pragma unroll 8
        for (int j=0; j<32+extra; j++) {
            float4 sample=p.grad[j-lane+32];
            float2 loc=__half22float2(*reinterpret_cast<__half2*>(&sample.w));
            float3 g=xyz(sample);
            float2 state=p.state[j];
            t=__shfl_up_sync(0xffffffff,t,1);
            r=__shfl_up_sync(0xffffffff,r,1);
            if (!lane) {
                t=state.x;
                r=state.y;
            }
            float2 delta={uv.x-loc.x, uv.y-loc.y};
            float u=delta.x*s.shape.x+delta.y*s.shape.y;
            float v=delta.x*s.shape.y+delta.y*s.shape.z;
            float alpha=fminf(.99f,exp2f(logOp - .72134752f*(u*delta.x+v*delta.y)));
            if (t>=tstop && alpha>=astop) {
                float gcolor=dot(xyz(s.color),g);
                float wt=t*alpha;
                float gs=alpha*(gcolor*t+r)/(1-alpha);
                r+=wt*gcolor;
                t-=wt;
                d.rgb=d.rgb+g*wt;
                float dx=-gs*delta.x, dy=-gs*delta.y;
                float gx=-gs*u, gy=-gs*v;
                d.uv.x-=gs*u;
                d.uv.y-=gs*v;
                if constexpr(stats) d.absUV.x+=fabsf(gx);
                if constexpr(stats) d.absUV.y+=fabsf(gy);
                d.shape.x+=dx*delta.x;
                d.shape.y+=dx*delta.y;
                d.shape.z+=dy*delta.y;
                d.alpha+=gs;
                if constexpr(stats) d.hits+=wt;
            }
        }
        if (active && (d.alpha!=0.f || d.uv.x!=0.f || d.rgb.x!=0.f || d.hits!=0.f)) {
            d.shape=d.shape*.5f;
            Accumulator *out=w.grad+id;
            atomicAdd(&out->uv, __floats2half2_rn(d.uv.x*2048,d.uv.y*2048));
            if constexpr(stats)atomicAdd(&out->absUV, __floats2half2_rn(d.absUV.x*2048,d.absUV.y*2048));
            float3 shape=d.shape*rescaleConic(s.shape);
            atomicAdd(&out->conic,__floats2half2_rn(shape.x,shape.y));
            atomicAdd(&out->extra,__floats2half2_rn(shape.z,d.hits*(1.f/64.f)));
            atomicAdd(&out->rg,__floats2half2_rn(d.rgb.x*2048,d.rgb.y*2048));
            atomicAdd(&out->ba,__floats2half2_rn(d.rgb.z*2048,d.alpha*2048));
        }
    }
}
