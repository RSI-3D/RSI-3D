#pragma once
#include "project.cuh"

// The circular backward sweep starts 31 pixels partway through the
// group, so their initial states include part of this group's colors.
constexpr int prefixStride=pixels+32;

__device__ __forceinline__ float alphaAt(float2 d, float4 q) {
    float x=d.x*q.x+d.y*q.y;
    float y=d.x*q.y+d.y*q.z;
    return fminf(.99f,exp2f(q.w - .72134752f*(x*d.x + y*d.y)));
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
            float4 *prefix=w.checkpoints+bucket*prefixStride;
            if (start+base!=range.x)
                prefix[lane]=make4(color,t);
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
                if(j-base==pixels-1-lane) diag=make4(color,t);
            }
            if(lane>=32)prefix[pixels+lane-32]=diag;
        }
    }
    if constexpr(depth){
        // Conservative maximum depth across each sub-tile.
        surface=t>=gate?1.e8f:surface;
        // The loss overwrites this scratch after registration. Keep a
        // full depth sample before reducing to conservative culling tiles.
        if(x<cam.width && y<cam.height)
            reinterpret_cast<float*>(w.imageGrads)[y*cam.width+x]=surface;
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
        w.colors[y*cam.width+x]=make4(color+float3{tail,tail,tail},t);
    }
}

struct PixelGroup {
    float3 grad[pixels];
    float2 state[pixels];
};

// A warp handles one checkpoint group. A lane owns one Gaussian throughout.
// Each cycle the prefix transmittance and dot(gradient, prefix - output)
// move to the next lane. The RGB gradient itself stays in shared memory.
constexpr int warps=4;
template<bool stats, bool sensitivity=false> __global__ void backwardCUDA(Camera cam, Workspace w, int groups, int nx, int importance, float tstop, float astop) {
    int bucket=blockIdx.x*warps+(threadIdx.x>>5);
    if(groups<0){
        int total=*w.count;
        if(total>w.capacity) return;
        groups=total>>5;
    }
    if (bucket>=groups) return;
    int2 item=w.buckets[bucket];
    int tile=item.x;
    if (tile<0) return;
    int2 range=w.ranges[tile];
    int lane=threadIdx.x&31;
    int left=side*(tile%nx), top=side*(tile/nx);
    __shared__ PixelGroup buffer[warps];
    PixelGroup &p=buffer[threadIdx.x>>5];
    int index=item.y+lane;
    bool active=index<range.y;
    uint32_t id=active?w.idsOut[index]:0;
    Splat s=active?w.splat[id]:Splat{};
    const float4 *prefix=w.checkpoints+bucket*prefixStride;
    float t=0, r=0;
    #pragma unroll
    for(int j=0; j<pixels; j+=32) {
        int k=pixels-1-j-lane;
        int x=left+k%side, y=top+k/side;
        bool inside=x<cam.width && y<cam.height;
        float4 check={0,0,0,1};
        if(item.y!=range.x) check=prefix[k];
        float4 g=inside?w.imageGrads[y*cam.width+x]:float4{};
        if(j==0){
            float4 partial=prefix[pixels+31-lane];
            t=inside?partial.w:0;
            r=dot(xyz(g),xyz(partial))+g.w;
        }
        p.grad[k]=xyz(g);
        p.state[k]={inside?check.w:0,dot(xyz(g),xyz(check))+g.w};
    }
    __syncwarp();

    Grad d={};
    float2 uv={s.center.x-left, s.center.y-top};
    const float logOp=active ? __log2f(s.shape.w) : -100.f;
    #pragma unroll 8
    for (int j=0; j<pixels; j++) {
        int k=j-lane;
        float3 g=p.grad[k&(pixels-1)];
        float2 state=p.state[j];
        t=__shfl_up_sync(0xffffffff,t,1);
        r=__shfl_up_sync(0xffffffff,r,1);
        if (!lane) {
            t=state.x;
            r=state.y;
        }
        float2 delta={uv.x-(k&(side-1)), uv.y-((k&(pixels-1))/side)};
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
            if constexpr(sensitivity) {
                // With the other splats fixed, the pixel is affine in this
                // opacity. gs is the loss gradient dotted with the change
                // from a zero-opacity sample. Sum magnitudes before views
                // and pixels with opposing derivatives can cancel.
                d.absUV.x+=fabsf(gs);
                d.absUV.y+=wt*(fabsf(g.x)+fabsf(g.y)+fabsf(g.z));
            } else if constexpr(stats) {
                d.absUV.x+=fabsf(gx);
                d.absUV.y+=fabsf(gy);
            }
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
