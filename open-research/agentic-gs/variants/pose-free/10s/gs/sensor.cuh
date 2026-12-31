#include "optical_modes.cuh"
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace registration {
constexpr int K=6;

struct Frame {float4 x,y,z,eye,flow,quad,odd,crossOdd,parallax,slant,bend;};
struct Field {
    Frame* frames;
    Frame* neighbors;
    cudaTextureObject_t texture;
    int n,w,h;
    float2 *motion;
    cudaTextureObject_t depth;
    int dx,dy;
    float sx,sy;
};
DEV float3 triple(float4 x){return {x.x,x.y,x.z};}
DEV float3 sub(float4 x,float4 y){return {x.x-y.x,x.y-y.y,x.z-y.z};}
DEV float sq(float3 p){return dot(p,p);}
DEV float3 normalized(float3 p){
    float m=rsqrtf(sq(p)+1.e-15f);
    return {p.x*m,p.y*m,p.z*m};
}
// Local ordinary kriging. For variogram g, query distances d and
// pairwise distances D, solve H w = 1 and normalize w, where
// H_ij = g(d_i)+g(d_j)-g(D_ij) + nugget I_ij. Diagonal
// regularization prevents large extrapolations at coincident poses.
template<int N,bool displacement>
DEV float solve(const Field& f,const int *ids,const float *value,int i,Tune t) {
    constexpr unsigned mask=(1u<<N)-1;
    Frame c=f.frames[ids[i]];
    auto gamma=[](float ds){
        if constexpr(displacement)return powf(ds,.70f);
        else return sqrtf(ds);
    };
    float ridge;
    if constexpr(displacement)ridge=.32f*gamma(value[0])+1.e-6f;
    else ridge=(.012f+.155f*__saturatef((4.1f-t.balance)*.65f))*gamma(fmaxf(1.e-7f,value[0]));
    float r=gamma(value[i]),h[N];
    #pragma unroll
    for(int j=0;j<N;j++){
        Frame p=f.frames[ids[j]];
        float pos=c.z.w*sq(sub(c.eye,p.eye)),angular=sq(sub(c.z,p.z));
        float ds=displacement ? pos+.18f*angular+.09f*sq(sub(c.x,p.x)) :
                                pos+t.axis*angular;
        h[j]=r+gamma(value[j])-gamma(ds)+(i==j?ridge:0.f);
    }
    float x=1.f;
    #pragma unroll
    for(int k=0;k<N;k++){
        float pivot=__shfl_sync(mask,h[k],k);
        float inv=1.f/fmaxf(pivot,1.e-10f);
        float ratio=h[k]*inv;
        #pragma unroll
        for(int j=k+1;j<N;j++){
            float a=__shfl_sync(mask,h[j],k);
            h[j]= i==k ? a*inv : h[j]-ratio*a;
        }
        float v=__shfl_sync(mask,x,k);
        x=i==k ? v*inv : x-ratio*v;
    }
    if constexpr(displacement)return x;
    else return fmaxf(0.f,x);
}

// Color and displacement have different angular coherence. Restrict
// appearance retrieval to the six closest projections. The displacement
// is smoother and can use signed weights and a wider camera neighborhood.
constexpr int J=12;
constexpr int parameters=(sizeof(Frame)/sizeof(float))-12;
static_assert(parameters<=32 && parameters%4==0);

// Select nearby basis planes by pose. Perform all
// selection and normalization on the current CUDA stream.
__global__ __launch_bounds__(512) void neighbors(Field f,const float* eye, const float* view,Tune t){
    int i=threadIdx.x;
    float4 center={eye[0],eye[1],eye[2],0},axis={view[2],view[6],view[10],0};
    // Keep color and motion supports separate. Each half block tracks
    // two candidate views per lane. Include the image right-vector in
    // the motion metric to distinguish otherwise similar camera rolls.
    float4 right={view[0],view[4],view[8],0};
    __shared__ float values[2][J], bestValue[16];
    __shared__ int indices[2][J], bestIndex[16];
    int group=i>>8, u=i&255;
    float dist[2]={1.e20f,1.e20f};
    #pragma unroll
    for(int k=0;k<2;k++){
        int j=u+256*k;
        if(j<f.n) {
            Frame c=f.frames[j];
            float angular=sq(sub(axis,c.z));
            float pos=sq(sub(center,c.eye))*c.z.w;
            dist[k]=group ? pos+.18f*angular+.09f*sq(sub(right,c.x)) :
                            pos+t.axis*angular;
        }
    }
    #pragma unroll
    for(int k=0;k<J;++k){
        if(group || k<K){
            int j=u+(dist[1]<dist[0]?256:0);
            float d=fminf(dist[0],dist[1]);
            #pragma unroll
            for(int r=16;r>0;r>>=1){
                float a=__shfl_xor_sync(~0u,d,r);
                int b=__shfl_xor_sync(~0u,j,r);
                if(a<d || (a==d && b<j)){ d=a;j=b; }
            }
            if(!(i&31)){
                bestIndex[i>>5]=j;
                bestValue[i>>5]=d;
            }
        }
        __syncthreads();
        if(u<32 && (group || k<K)){
            int slot=group*8+(i&7);
            float d=bestValue[slot];
            int j=bestIndex[slot];
            #pragma unroll
            for(int r=4;r>0;r>>=1){
                float a=__shfl_xor_sync(~0u,d,r);
                int b=__shfl_xor_sync(~0u,j,r);
                if(a<d || (a==d && b<j)){d=a;j=b;}
            }
            if(!u) {
                values[group][k]=d;
                indices[group][k]=j;
            }
        }
        __syncthreads();
        if(group || k<K){
            int id=indices[group][k];
            if(id==u)dist[0]=1.e30f;
            if(id==u+256)dist[1]=1.e30f;
        }
    }
    const int *ids=indices[0],*cameraIds=indices[1];
    const float *value=values[0];
    __shared__ float camera[J],color[K];
    if(i<J)camera[i]=(f.n>=J ? solve<J,true>(f,cameraIds,values[1],i,t) :
                     powf(values[1][i]+t.biasdist,-t.distance));
    if(i>=32 && i<32+K)
        color[i-32]=(f.n>=K ? solve<K,false>(f,ids,value,i-32,t) :
                     powf(value[i-32]+t.biasdist,-t.distance));
    __syncthreads();
    if(i<parameters){
        float sum=0.f,y=0.f;
        #pragma unroll
        for(int k=0;k<J;k++){
            const Frame &p=f.frames[cameraIds[k]%f.n];
            float z;
            if(i<4){
                uint32_t q=__float_as_uint(i<2 ? p.eye.w : p.bend.w);
                z=(int((q>>(13*(i&1)))&8191u)-4096)*(1.f/1024.f);
            }else{
                z=reinterpret_cast<const float*>(&p)[i+12];
            }
            float v=camera[k];
            y+=v*z;
            sum+=v;
        }
        float gain=i<2 ? t.translate : i==2 ? t.zoom : i==3 ? t.roll :
                   (i==6 || i==7) ? t.perspective : t.affine;
        float u=gain*y/fmaxf(sum,1.e-10f);
        if(i==parameters-1)u=sqrtf(f.frames[0].z.w);
        reinterpret_cast<float*>(f.neighbors+K)[i<4?i:i+12]=u;
    }
    if(i>=32 && i<32+K){
        float sum=0.f;
        #pragma unroll
        for(int j=0;j<K;j++)sum+=color[j];
        int k=i-32,id=ids[k];
        Frame c=f.frames[id%f.n];
        c.z.w=id;
        c.eye.w=color[k]/fmaxf(sum,1.e-10f);
        f.neighbors[k]=c;
    }
    if(i<flow::count){
        float2 sum={};
        float total=0;
        #pragma unroll
        for(int j=0;j<J;j++){
            float2 d=f.motion[(cameraIds[j]%f.n)*flow::count+i];
            float a=camera[j];
            total+=a; sum.x+=a*d.x; sum.y+=a*d.y;
        }
        float s=t.affine/fmaxf(total,1.e-12f);
        f.motion[f.n*flow::count+i]={s*sum.x,s*sum.y};
    }
    __syncthreads();

}


// Distortion is measured in native pixels. During fitting, sample the
// observed sensor at the corrected pixel of the pinhole model. At render
// time evaluate a predicted warp at each splat and invert it on rays
// that travel to the unwarped texture coordinates of the residual field.
DEV float2 offset(float x,float y,int w,int h,float depth,
        float4 move,const float4* rest,const float2* grid){
    float u=(2.f*x+1.f-w)/w,v=(2.f*y+1.f-h)/w;
    float aspect=float(h)/w;
    float4 a=rest[0];
    float tilt=a.z*u+a.w*v;
    float2 d=oddModes(u,v,aspect).apply(rest[2]);
    float2 q=quadratic(u,v,aspect).apply(rest[1]);
    float2 c=crossOdd(u,v,aspect).apply(rest[3]);
    float2 p=depthMotion(u,v,aspect,depthBasis(depth),rest[4],rest[5],rest[6]);
    float2 r=flow::sample(grid,u,v/aspect);
    float tx=move.x+move.z*u-move.w*v+a.x*u+a.y*v+u*tilt-a.z*(1.f/3.f);
    float ty=move.y+move.z*v+move.w*u+a.y*u-a.x*v+v*tilt-a.w*(aspect*aspect/3.f);
    return {tx+d.x+q.x+c.x+p.x+r.x,ty+d.y+q.y+c.y+p.y+r.y};
}
DEV float2 queryOffset(int w,int h,float x,float y,float z,const Frame* param,const float2* grid,int n){
    const auto& v=param[K];
    return offset(x,y,w,h,z*v.bend.w,v.x,&v.flow,grid+n*flow::count);
}
}  // namespace registration
