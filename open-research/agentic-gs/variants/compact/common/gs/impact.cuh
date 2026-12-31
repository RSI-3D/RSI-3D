#pragma once
#include "blend.cuh"

// Compute the change from deleting a single Gaussian while leaving the
// foreground and background layers alone. With T the incoming transmittance,
// P the current color prefix and C the full image, the color difference is
// (P + T*c - C) * alpha / (1-alpha). Replaying the forward order lets us
// evaluate every deletion in a single pass without unblending from the back.
__device__ __forceinline__ float sumLanes(float value) {
    #pragma unroll
    for(int offset=16;offset>0;offset/=2)value+=__shfl_down_sync(0xffffffff,value,offset);
    return value;
}

__global__ void deletionEffects(Camera cam,Workspace w,Schedule s) {
    if(s.failed && unsigned(*w.count)>unsigned(w.capacity))return;
    int tile=blockIdx.y*gridDim.x+blockIdx.x;
    int lane=threadIdx.x;
    int x=blockIdx.x*side+(lane%side), y=blockIdx.y*side+(lane/side);
    bool inside=x<cam.width && y<cam.height;
    int j=y*cam.width+x;
    float4 out=inside?w.colors[j]:float4{};
    float3 color=xyz(out);
    float3 derivative=inside ? xyz(w.imageGrads[j])*float(cam.width*cam.height) : float3{};
    float4 err=(inside && s.residual)?s.residual[j]:float4{};
    int2 range=w.ranges[tile];
    __shared__ Splat batch[pixels];
    __shared__ uint32_t ids[pixels];
    float t=inside?1.f:0.f;
    float3 prefix={};
    for(int start=range.x;start<range.y;start+=pixels){
        if(!__syncthreads_or(t>=s.tstop))break;
        if(start+lane<range.y){
            int id=w.idsOut[start+lane];
            Splat value=w.splat[id];
            value.shape.w=__log2f(value.shape.w);
            batch[lane]=value;
            ids[lane]=id;
        }
        __syncthreads();
        int length=min(pixels,range.y-start);
        #pragma unroll 1
        for(int i=0;i<length;i++){
            Splat a=batch[i];
            float alpha=alphaAt({a.center.x-x,a.center.y-y},a.shape);
            float w2=0.f,delta=0.f,sq=0.f,loss=0.f;
            float signed2=0.f,l1=0.f;
            if(alpha>=s.astop && t>=s.tstop){
                float mass=t*alpha;
                float3 rgb=xyz(a.color);
                float3 diff=(prefix+rgb*t-color)*(alpha/(1.f-alpha));
                // Trim numerical and opaque-tail errors at very low T.
                float d2=fminf(dot(diff,diff)*(1.f/3),1.2f*mass*mass);
                delta=sqrtf(d2);
                sq=d2;
                loss=fminf(delta*10.f,fabsf(dot(diff,derivative)));
                if(s.changes){
                    // For a pixel error e=target-render and change
                    // delta=render-render_without, deleting this point
                    // changes MSE by |delta|^2 + 2 dot(e,delta).
                    signed2=(2.f/3.f)*dot(xyz(err),diff);
                    float3 next=xyz(err)+diff;
                    l1=(fabsf(next.x)+fabsf(next.y)+fabsf(next.z)
                         -fabsf(err.x)-fabsf(err.y)-fabsf(err.z))*(1.f/3);
                }
                w2=mass*mass;
                prefix=prefix+rgb*mass;
                t-=mass;
            }
            if(!__any_sync(0xffffffff,w2>0.f))continue;
            float u=sumLanes(w2);
            float v=sumLanes(delta);
            float r=sumLanes(sq);
            float l=sumLanes(loss);
            if(s.changes){
                float z0=sumLanes(sq*err.w);
                float z1=sumLanes(signed2);
                float z2=sumLanes(signed2*err.w);
                float z3=sumLanes(l1);
                if(!(lane&31)){
                    float4* q=s.changes+ids[i];
                    atomicAdd(&q->x,z0);
                    atomicAdd(&q->y,z1);
                    atomicAdd(&q->z,z2);
                    atomicAdd(&q->w,z3);
                }
            }
            if(!(lane&31)){
                float4* p=s.effect+ids[i];
                atomicAdd(&p->x,u);
                atomicAdd(&p->y,v);
                atomicAdd(&p->z,r);
                atomicAdd(&p->w,l);
            }
        }
    }
}
