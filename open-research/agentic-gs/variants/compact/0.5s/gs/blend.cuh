#pragma once
#include "project.cuh"

__device__ __forceinline__ float alphaAt(float2 d, float4 q) {
    float x=d.x*q.x+d.y*q.y;
    float y=d.x*q.y+d.y*q.z;
    return fminf(.99f,exp2f(q.w - .72134752f*(x*d.x + y*d.y)));
}

// Blend in depth order and checkpoint each group of 32 splats. Numbering
// the groups with a gap per tile avoids an extra scan and CPU round trip.
template<bool collect, bool depth=false, bool checkpoint=true> __global__ void blendCUDA(Camera cam, Workspace w, float background, float2 *winners, float tstop, float astop,int unpremultiply, int *failed=nullptr, Schedule s={}) {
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
        // Every pixel starts at full transmittance. Only later batches
        // need a test across both warps and a barrier before reuse.
        if (start!=range.x && !__syncthreads_or(t>=tstop)) {
            // Mark the unvisited suffix of this tile as inactive.
            if(checkpoint && !w.keysOut)for(int k=(start>>5)+lane;k<((range.y+31)>>5);k+=pixels)
                w.buckets[k]={-1,0};
            break;
        }
        if (start+lane<range.y) {
            auto record=w.splat[w.idsOut[start+lane]];
            Splat value=record;
            if constexpr(depth)value.color.w=__high2float(record.ba);
            value.shape.w=__log2f(value.shape.w);
            // Scale the inverse covariance once per shared record
            // so the inner loop evaluates the exponent with two FMAs.
            value.shape.x*=-.72134752f;
            value.shape.y*=-.72134752f;
            value.shape.z*=-.72134752f;
            batch[lane]=value;
        }
        __syncthreads();
        int end=min(range.y-start,pixels);
        for(int base=0;base<end;base+=32,++bucket) {
            if (checkpoint && !lane) w.buckets[bucket]={tile,start+base};
            Prefix *check=w.checkpoints+bucket*prefixStride;
            if (checkpoint && start+base!=range.x)
                check[lane]=Prefix::pack(color,t);
            float prior=t;
            float4 diag={};
            int until=min(end,base+32);
            #pragma unroll 16
            for (int j=base; j<until; ++j) {
                Splat s=batch[j];
                float dx=s.center.x-x, dy=s.center.y-y;
                float u=dx*s.shape.x+dy*s.shape.y;
                float v=dx*s.shape.y+dy*s.shape.z;
                float alpha=fminf(.99f,exp2f(fmaf(dx,u,fmaf(dy,v,s.shape.w))));
                if (alpha>=astop && t>=tstop) {
                    if constexpr(depth)surface=t>=gate?s.color.w:surface;
                    float weight=alpha*t;
                    if constexpr(collect)
                        if(weight>best.y) best={__int_as_float(start+j),weight};
                    color=color+xyz(s.color)*weight;
                    t-=weight;
                }
                if(checkpoint && j-base==31-(lane&31))diag=make4(color,t);
            }
            if constexpr(!checkpoint)continue;
            // Each warp reports the pixels receiving light in this group.
            // Reuse the bin counters once the tile list has been sorted.
            unsigned mask=__ballot_sync(0xffffffff,prior-t>s.gradGate && x<cam.width && y<cam.height);
            if(!(lane&31))w.ids[2*bucket+(lane>>5)]=mask;
            check[pixels+lane]=Prefix::pack(xyz(diag),diag.w);
        }
    }
    if constexpr(depth){
        // Conservative maximum depth across each sub-tile.
        surface=t>=gate?1.e8f:surface;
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
        }else if(s.fill){
            color=color*(1.f/(1.f-t*s.fill));
        }
        float tail=t*background;
        w.colors[y*cam.width+x]=make4(color+float3{tail,tail,tail},t);
    }
}

struct PixelGroup {
    float4 grad[pixels+32];
    float2 state[pixels];
};

// A warp handles one checkpoint group. A lane owns one Gaussian throughout.
// Each cycle the prefix transmittance and dot(gradient, prefix - output)
// move to the next lane. The RGB gradient itself stays in shared memory.
constexpr int warps=4;
template<bool stats,bool effect=false,bool rgb=false,bool base=false> __global__ void backwardCUDA(Camera cam, Workspace w, int groups, int nx, int importance, float tstop, float astop,float4 *changes=nullptr) {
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
        if(!(lo|hi))continue;
        int extra=__popc(lo&hi);
        int2 range=w.ranges[tile];
        int lane=threadIdx.x&31;
        int left=side*(tile%nx), top=side*(tile/nx);
        __shared__ PixelGroup buffer[warps];
        // The vector path transports the RGB difference between
        // the current prefix and the complete pixel. Each pixel starts
        // from the same checkpoint as its transmittance.
        __shared__ float3 diff0[rgb?warps:1][rgb?pixels:1];
        int team=threadIdx.x>>5;
        PixelGroup &p=buffer[threadIdx.x>>5];
        int index=item.y+lane;
        bool active=index<range.y;
        uint32_t id=active?w.idsOut[index]:0;
        Splat s=active?w.splat[id]:Splat{};
        const Prefix *checkpoints=w.checkpoints+bucket*prefixStride;
        // Choose one active pixel per lane to close a circular pipeline.
        // If both are active, insert the second pixel in front of the ring.
        unsigned bit=1u<<lane;
        int k=lane+((hi&bit)?32:0);
        float4 g=w.imageGrads[min(cam.width*cam.height-1,(top+k/8)*cam.width+left+k%8)];
        float4 diag=checkpoints[pixels+k].unpack();
        float3 prefix={},out={};
        if constexpr(rgb){
            out=xyz(w.colors[min(cam.width*cam.height-1,(top+k/8)*cam.width+left+k%8)]);
            prefix=xyz(diag)-out;
            prefix.x=__shfl_xor_sync(0xffffffff,prefix.x,31);
            prefix.y=__shfl_xor_sync(0xffffffff,prefix.y,31);
            prefix.z=__shfl_xor_sync(0xffffffff,prefix.z,31);
        }
        float t=((lo|hi)&bit)?diag.w:0;
        float r=rgb?g.w:dot(xyz(g),xyz(diag))+g.w;
        // Lane i seeds lane i+1 at j=0, whose pixel is slot 31-i.
        t=__shfl_xor_sync(0xffffffff,t,31);
        r=__shfl_xor_sync(0xffffffff,r,31);
        float4 check={0,0,0,1};
        if(item.y!=range.x)check=checkpoints[k].unpack();
        // Carry the six-bit pixel index in the unused lane as raw bits.
        // Read with the inverse bit cast to avoid per-splat conversions.
        p.grad[lane]=p.grad[lane+32+extra]=make4(xyz(g),__int_as_float(k));
        p.state[lane+extra]={((lo|hi)&bit)?check.w:0,rgb?g.w:dot(xyz(g),xyz(check))+g.w};
        if constexpr(rgb)diff0[team][lane+extra]=xyz(check)-out;
        if(lo&hi&bit){
            int pos=__popc((lo&hi)&(bit-1));
            k=lane;
            float4 other=w.imageGrads[(top+k/8)*cam.width+left+k%8];
            if(item.y!=range.x)check=checkpoints[k].unpack();
            p.grad[pos+32]=make4(xyz(other),__int_as_float(k));
            p.state[pos]={check.w,rgb?other.w:dot(xyz(other),xyz(check))+other.w};
            if constexpr(rgb)
                diff0[team][pos]=xyz(check)-xyz(w.colors[(top+k/8)*cam.width+left+k%8]);
        }
        __syncwarp();
    
        Grad d={};
        float4 sensitivity={};
        float2 uv={s.center.x-left, s.center.y-top};
        const float logOp=active ? __log2f(s.shape.w) : -100.f;
        #pragma unroll 4
        for (int j=0; j<32+extra; j++) {
            float4 sample=p.grad[j-lane+32];
            int k=__float_as_int(sample.w);
            float3 g=xyz(sample);
            float2 state=p.state[j];
            t=__shfl_up_sync(0xffffffff,t,1);
            r=__shfl_up_sync(0xffffffff,r,1);
            if constexpr(rgb){
                prefix.x=__shfl_up_sync(0xffffffff,prefix.x,1);
                prefix.y=__shfl_up_sync(0xffffffff,prefix.y,1);
                prefix.z=__shfl_up_sync(0xffffffff,prefix.z,1);
                if(!lane)prefix=diff0[team][j];
            }
            if (!lane) {
                t=state.x;
                r=state.y;
            }
            float2 delta={uv.x-(k&(side-1)), uv.y-(k>>3)};
            float u=delta.x*s.shape.x+delta.y*s.shape.y;
            float v=delta.x*s.shape.y+delta.y*s.shape.z;
            float alpha=fminf(.99f,exp2f(logOp - .72134752f*(u*delta.x+v*delta.y)));
            if (t>=tstop && alpha>=astop) {
                if constexpr(base){
                    float wt=t*alpha;
                    d.rgb=d.rgb+g*wt;
                    t-=wt;
                    continue;
                }
                float gcolor=dot(xyz(s.color),g);
                float wt=t*alpha;
                float gs=alpha*(gcolor*t+r)/(1-alpha);
                if constexpr(rgb){
                    float3 dc=(prefix+xyz(s.color)*t)*(alpha/(1.f-alpha));
                    prefix=prefix+xyz(s.color)*wt;
                    gs=dot(dc,g);
                    float d2=fminf(1.2f*wt*wt,dot(dc,dc)*(1.f/3.f));
                    sensitivity.x+=wt*wt;
                    sensitivity.y+=r*sqrtf(d2);
                    sensitivity.z+=r*d2;
                    sensitivity.w+=gs;
                }else if constexpr(effect){
                    // Before clamping the opacity gradient, gs is precisely
                    // the dot product of the image gradient and the color
                    // change on deletion. Use its projection energy to avoid
                    // replaying the tile list during this pruning pass.
                    float d2=fminf(1.2f*wt*wt,.354f*gs*gs/(dot(g,g)+1.e-15f));
                    sensitivity.x+=wt*wt;
                    sensitivity.y+=sqrtf(d2);
                    sensitivity.z+=d2;
                }
                if(alpha>=.99f && s.shape.w>1.f)gs=0.f;
                if constexpr(!rgb)r+=wt*gcolor;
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
                // Angular moments still need mass during reranking, after
                // the splitting pass no longer needs absolute UV gradients.
                if constexpr(stats || effect) d.hits+=wt;
            }
        }
        if constexpr(base){
            if(active && (d.rgb.x!=0 || d.rgb.y!=0 || d.rgb.z!=0)){
                Accumulator *out=w.grad+id;
                atomicAdd(&out->rg,__floats2half2_rn(d.rgb.x*2048,d.rgb.y*2048));
                atomicAdd(&out->ba,__floats2half2_rn(d.rgb.z*2048,0.f));
            }
            continue;
        }
        if (active && (d.alpha!=0.f || d.uv.x!=0.f || d.rgb.x!=0.f || d.hits!=0.f)) {
            if constexpr(effect){
                atomicAdd(&changes[id].x,sensitivity.x);
                atomicAdd(&changes[id].y,sensitivity.y);
                atomicAdd(&changes[id].z,sensitivity.z);
                if constexpr(rgb)atomicAdd(&changes[id].w,sensitivity.w*(cam.width*cam.height));
            }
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
