#pragma once
#include "response.h"
#include "impact.cuh"
namespace response {
// In the coordinates W d where W^T W is the projected conic, all
// active pixels lie inside a radius of four. Bounded monomials avoid
// severe cancellation for thin ellipses in fourth-order statistics.
__device__ __forceinline__ float3 whitening(float4 q){
    float a=sqrtf(q.x),b=q.y/a;
    return {a,b,sqrtf(fmaxf(1.e-14f,q.z-b*b))};
}
// Reuse the derivative of the composited pixel with respect to the
// log amplitude. A change in Gaussian center, covariance or amplitude
// multiplies this derivative by a quadratic polynomial in W*(x-mean).
__global__ void gather(Camera cam,Workspace w,Schedule s) {
    if(s.failed && unsigned(*w.count)>unsigned(w.capacity))return;
    int tile=blockIdx.y*gridDim.x+blockIdx.x;
    int lane=threadIdx.x;
    int x=blockIdx.x*side+lane%side, y=blockIdx.y*side+lane/side;
    bool inside=x<cam.width && y<cam.height;
    int j=y*cam.width+x;
    float4 err=inside?s.residual[j]:float4{};
    float3 e=xyz(err),original=inside?xyz(w.colors[j]):float3{};
    float weight=fminf(1.f,s.bound*rsqrtf(dot(e,e)*(1.f/3.f)+1.e-8f));
    weight*=(1.f-s.irregular)+.06f*err.w*s.irregular;
    int2 range=w.ranges[tile];
    __shared__ Splat batch[pixels];
    __shared__ uint32_t ids[pixels];
    __shared__ float3 factor[pixels];
    float t=inside?1.f:0.f;
    float3 prefix={};
    for(int start=range.x;start<range.y;start+=pixels){
        if(!__syncthreads_or(t>=s.tstop))break;
        if(start+lane<range.y){
            int id=w.idsOut[start+lane];
            Splat value=w.splat[id];
            value.shape.w=__log2f(value.shape.w);
            batch[lane]=value;
            factor[lane]=whitening(value.shape);
            ids[lane]=id;
        }
        __syncthreads();
        int length=min(pixels,range.y-start);
        #pragma unroll 1
        for(int i=0;i<length;i++){
            Splat a=batch[i];
            float2 d={x-a.center.x,y-a.center.y};
            float alpha=alphaAt(d,a.shape);
            float h=0.f,g=0.f;
            if(alpha>=s.astop && t>=s.tstop){
                float mass=t*alpha;
                float3 c=xyz(a.color);
                if(alpha<.99f || a.shape.w<=0.f){
                    float3 diff=(prefix+c*t-original)*(alpha/(1.f-alpha));
                    float norm=dot(diff,diff);
                    float factor=weight*(1.f/3.f)*fminf(1.f,(3.6f*mass*mass)/fmaxf(norm,1.e-15f));
                    h=norm*factor;
                    g=dot(diff,e)*factor;
                }
                prefix=prefix+c*mass;
                t-=mass;
            }
            if(!__any_sync(0xffffffff,h>0.f))continue;
            float3 z=factor[i];
            float u=d.x*z.x+d.y*z.y;
            float v=d.y*z.z;
            if(!(h>0.f))u=v=0.f;
            float x2=u*u,y2=v*v,xy=u*v;
            float m[15]={1.f,u,v,x2,xy,y2,x2*u,x2*v,y2*u,y2*v,x2*x2,x2*xy,x2*y2,y2*xy,y2*y2};
            float* dst=s.moments+21*ids[i];
            #pragma unroll
            for(int k=0;k<21;k++){
                float z=sumLanes(k<6?g*m[k]:h*m[k-6]);
                if(!(lane&31))atomicAdd(dst+k,z);
            }
        }
    }
}

__global__ void project(int n,Camera cam,Data data,Workspace w,Schedule s){
    if(s.failed && unsigned(*w.count)>unsigned(w.capacity))return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n||!w.visible[i])return;
    float *m=s.moments+21*i;
    if(!(m[6]>1.e-14f))return;
    Projection p;
    p.evaluate(i,xyz(data.param.pos[i]),cam,data.param);
    float3 W=whitening(w.splat[i].shape);
    float d=cam.filter*s.compensation;
    float a=1.f-d*(W.x*W.x+W.y*W.y),b=-d*W.y*W.z,c=1.f-d*W.z*W.z;
    float inv=1.f/fmaxf(1.e-8f,a*c-b*b);
    float correction[3]={c*inv-1.f,-b*inv,a*inv-1.f};
    float3 x=p.jx*W.x+p.jy*W.y,y=p.jy*W.z;
    float3 u=p.u*W.x+p.v*W.y,v=p.v*W.z;
    Metric result;
    result.project(m,&x.x,&y.x,&u.x,&v.x,correction);
    result.write(n,i,s.response);
}

__global__ void select(int n,const float *metric,const float *axes,const int *input,int *output,
                      int levels,int extra,int cap,int flags,float step,float strength,float damping,float price) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)optimize(i,n,metric,axes,input,output,levels,extra,cap,flags,step,strength,damping,price);
}
}
extern "C" int selectChanges(cudaStream_t stream,int n,const float *metric,const float *axes,const int *input,int *output,
                            int levels,int extra,int cap,int flags,float step,float strength,float damping,float price) {
    response::select<<<(n+127)/128,128,0,stream>>>(n,metric,axes,input,output,levels,extra,cap,flags,step,strength,damping,price);
    return int(cudaGetLastError());
}
