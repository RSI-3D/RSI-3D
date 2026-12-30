#pragma once
#include "project.cuh"

__device__ __forceinline__ float alphaAt(float2 d, float4 q) {
    float exponent = -.5f * (d.x*d.x*q.x + d.y*d.y*q.z) - d.x*d.y*q.y;
    return fminf(.99f, q.w * __expf(exponent));
}

// Blend in depth order and checkpoint each group of 32 splats. Numbering
// the groups with a gap per tile avoids an extra scan and CPU round trip.
__global__ void blendCUDA(Camera cam, Workspace w, float background) {
    int tile=blockIdx.y*gridDim.x+blockIdx.x;
    int lane=threadIdx.x;
    int x=blockIdx.x*side+(lane%side), y=blockIdx.y*side+(lane/side);
    int2 range=w.ranges[tile];
    int bucket=tile+(range.x>>5);
    __shared__ Splat batch[pixels];
    float t=1.f;
    float3 color={};
    for (int start=range.x; start<range.y; start+=pixels) {
        if (!__syncthreads_or(t>=.0001f)) break;
        if (start+lane<range.y)
            batch[lane]=w.splat[w.idsOut[start+lane]];
        __syncthreads();
        int end=min(range.y-start,pixels);
        for(int base=0;base<end;base+=32,++bucket) {
            if (!lane) w.buckets[bucket]={tile,start+base};
            if (start+base!=range.x)
                w.checkpoints[bucket*pixels+lane]=make4(color,t);
            int until=min(end,base+32);
            #pragma unroll 8
            for (int j=base; j<until; ++j) {
                Splat s=batch[j];
                float alpha=alphaAt({s.center.x-x,s.center.y-y},s.shape);
                if (alpha>=1.f/255 && t>=.0001f) {
                    float weight=alpha*t;
                    color=color+xyz(s.color)*weight;
                    t-=weight;
                }
            }
        }
    }
    if (x<cam.width && y<cam.height) {
        float tail=t*background;
        w.colors[y*cam.width+x]=make4(color+float3{tail,tail,tail},t);
    }
}

struct PixelGroup {
    float4 grad[pixels];
    float2 state[pixels];
};

// A warp handles one checkpoint group. A lane owns one Gaussian throughout.
// Each cycle the prefix transmittance and dot(gradient, prefix - output)
// move to the next lane. The RGB gradient itself stays in shared memory.
constexpr int warps=4;
__global__ void backwardCUDA(Camera cam, Workspace w, int groups, int nx) {
    int bucket=blockIdx.x*warps+(threadIdx.x>>5);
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
    #pragma unroll
    for(int j=0; j<pixels; j+=32) {
        int k=j+lane;
        int x=left+k%side, y=top+k/side;
        bool inside=x<cam.width && y<cam.height;
        float4 check={0,0,0,1};
        if(item.y!=range.x) check=w.checkpoints[bucket*pixels+k];
        float4 g=inside?w.imageGrads[y*cam.width+x]:float4{};
        float3 final=inside?xyz(w.colors[y*cam.width+x]):float3{};
        p.grad[k]=g;
        p.state[k]={inside?check.w:0,dot(xyz(g),xyz(check)-final)};
    }
    __syncwarp();

    Grad d={};
    float t=0, r=0;
    float2 uv={s.center.x-left, s.center.y-top};
    #pragma unroll 8
    for (int j=0; j<pixels+31; j++) {
        int k=j-lane;
        float4 g=p.grad[k&(pixels-1)];
        float2 state=j<pixels ? p.state[j] : float2{};
        t=__shfl_up_sync(0xffffffff,t,1);
        r=__shfl_up_sync(0xffffffff,r,1);
        if (!lane) {
            t=state.x;
            r=state.y;
        }
        float2 delta={uv.x-(k&(side-1)), uv.y-((k&(pixels-1))/side)};
        float alpha=alphaAt(delta,s.shape);
        if (t>=.0001f && alpha>=1.f/255) {
            float gcolor=dot(xyz(s.color),xyz(g));
            float wt=t*alpha;
            float gs=alpha*(gcolor*t+r)/(1-alpha);
            r+=wt*gcolor;
            t-=wt;
            d.rgb=d.rgb+xyz(g)*wt;
            float dx=-gs*delta.x, dy=-gs*delta.y;
            float gx=dx*s.shape.x+dy*s.shape.y;
            float gy=dx*s.shape.y+dy*s.shape.z;
            d.uv.x+=gx;
            d.uv.y+=gy;
            d.absUV.x+=fabsf(gx);
            d.absUV.y+=fabsf(gy);
            d.shape.x+=dx*delta.x;
            d.shape.y+=dx*delta.y;
            d.shape.z+=dy*delta.y;
            d.alpha+=gs;
            d.hits+=g.w;
        }
    }
    if (active && (d.alpha!=0 || d.hits!=0 || d.rgb.x!=0 || d.rgb.y!=0 || d.rgb.z!=0)) {
        d.shape=d.shape*.5f;
        Accumulator *out=w.grad+id;
        atomicAdd(&out->uv, __floats2half2_rn(d.uv.x*2048,d.uv.y*2048));
        atomicAdd(&out->absUV, __floats2half2_rn(d.absUV.x*2048,d.absUV.y*2048));
        float3 shape=d.shape*rescaleConic(s.shape);
        atomicAdd(&out->conic,__floats2half2_rn(shape.x,shape.y));
        atomicAdd(&out->extra,__floats2half2_rn(shape.z,d.hits*(1.f/64.f)));
        atomicAdd(&out->rg,__floats2half2_rn(d.rgb.x*2048,d.rgb.y*2048));
        atomicAdd(&out->ba,__floats2half2_rn(d.rgb.z*2048,d.alpha*2048));
    }
}
