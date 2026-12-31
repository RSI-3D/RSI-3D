#pragma once
// Recover a shared radial response and optional per-view exposure using
// observations of reprojected landmarks. All arrays live in training scratch.
namespace calibration {
using stereo::Grid;
constexpr int samples=12288;
constexpr float init=.26f;
struct Tables {
    float4 *obs, *points;
    float2 *terms, *columns;
    float *slope, *exposure;
    float linear,quartic,pedestal;
};
__global__ void observe(Grid g,Model model,int n,Tables t) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
    if(i>=samples)return;
    int point=(uint64_t(i)*n)/samples;
    float3 pos=xyz(model.pos[point]);
    Camera cam=g.cams[j];
    float3 p=stereo::rotate(cam,pos-cam.center);
    float4 m={};
    if(p.z>.2f){
        float2 uv=stereo::project(cam,p);
        float x=uv.x,y=uv.y;
        int a=__float2int_rd((x+.5f)/g.step);
        int b=__float2int_rd((y+.5f)/g.step);
        if(x>=3 && y>=3 && x<cam.width-4 && y<cam.height-4 && a<g.w && b<g.h) {
            int k=b*g.w+a;
            float4 d=g.depth[j*g.cells()+k];
            float2 cp=g.coord(k);
            float disparity=d.x+d.y*((x-cp.x)/cam.fx)+d.z*((y-cp.y)/cam.fy);
            float error=fabsf(p.z*disparity-1.f);
            if(error<.13f) {
                float v=g.sample(j,x,y).w;
                float l=g.sample(j,x-1.55f,y).w,r=g.sample(j,x+1.55f,y).w;
                float u=g.sample(j,x,y-1.55f).w,h=g.sample(j,x,y+1.55f).w;
                float avg=.125f*(4*v+l+r+u+h);
                float spread=fabsf(l-v)+fabsf(r-v)+fabsf(u-v)+fabsf(h-v);
                float u0=(x-.5f*(cam.width-1))/cam.width;
                float v0=(y-.5f*(cam.height-1))/cam.width;
                float r2=u0*u0+v0*v0;
                float feature=t.linear*(.119f-r2)+t.quartic*(.022f-r2*r2);
                float weight=1.f/(1.f+7.f*spread*spread+error*error*800.f);
                weight*=__saturatef(9.f*avg)*__saturatef(10.f*(.99f-avg));
                m={feature,__logf(avg+t.pedestal),weight,0.f};
            }
        }
    }
    t.obs[i*g.ncams+j]=m;
}

__device__ inline float sum(float x) {
    #pragma unroll
    for(int d=16;d;d>>=1)x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}
__global__ void moments(Grid g,Tables t,int it) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5,lane=threadIdx.x&31;
    if(i>=samples)return;
    float k=it ? *t.slope:init;
    float base=it?t.points[i].x:0;
    float w=0,x=0,y=0,xx=0,xy=0;
    float tau=it<=1 ? 8.f : it<=3 ? 17.f : 29.f;
    for(int j=lane;j<g.ncams;j+=32){
        float4 obs=t.obs[i*g.ncams+j];
        float l=obs.y-t.exposure[j];
        float e=(l-base-k*obs.x)*tau;
        float wt=it ? obs.z/(1.f+e*e):obs.z;
        w+=wt;x+=obs.x*wt;y+=l*wt;
        xx+=wt*obs.x*obs.x;xy+=wt*obs.x*l;
    }
    w=sum(w);x=sum(x);y=sum(y);xx=sum(xx);xy=sum(xy);
    if(!lane) {
        float a=1.f/fmaxf(w,1.e-7f);
        t.points[i]={(y-k*x)*a,x*a,y*a,w};
        // Eliminate the unknown log radiance separately for each point.
        float rel=__saturatef((w-1.5f)*.4f);
        t.terms[i]={(xx-x*x*a)*rel,(xy-x*y*a)*rel};
    }
}
__global__ void regress(Tables t){
    int lane=threadIdx.x;
    float xx=0,xy=0;
    for(int i=lane;i<samples;i+=256){
        float2 v=t.terms[i];
        xx+=v.x;xy+=v.y;
    }
    __shared__ float2 part[8];
    xx=sum(xx);xy=sum(xy);
    if(!(lane&31))part[lane/32]={xx,xy};
    __syncthreads();
    if(!lane){
        for(int k=1;k<8;k++){
            xx+=part[k].x;xy+=part[k].y;
        }
        *t.slope=fmaxf(-.12f,fminf(1.1f,(xy+1.f*init)/(xx+1.f)));
    }
}
__global__ void columns(Grid g,Tables t,int it) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=g.ncams)return;
    float w=0,y=0;
    float k=*t.slope;
    float tau=it<=1?8.f:it<=3?17.f:29.f;
    #pragma unroll 4
    for(int q=0;q<64;q++){
        int i=blockIdx.y*64+q;
        float4 pt=t.points[i],obs=t.obs[i*g.ncams+j];
        float d=obs.y-pt.z-k*(obs.x-pt.y);
        float e=(d-t.exposure[j])*tau;
        float wt=obs.z*__saturatef((pt.w-1.4f)*.42f)/(1.f+e*e);
        w+=wt;y+=wt*d;
    }
    atomicAdd(&t.columns[j].x,w);
    atomicAdd(&t.columns[j].y,y);
}
__global__ void expose(Grid g,Tables t){
    int j=threadIdx.x;
    if(j>=g.ncams)return;
    float2 a=t.columns[j];
    t.exposure[j]=fminf(.12f,fmaxf(-.12f,a.y/(a.x+35.f)));
}
inline void fit(Grid g,Model model,int n,void *scratch,float *result,float a,float b,float pedestal) {
    Tables t={};
    t.obs=(float4*)scratch;
    t.points=t.obs+samples*g.ncams;
    t.terms=(float2*)(t.points+samples);
    t.columns=t.terms+samples;
    t.slope=result;
    t.exposure=result+1;
    t.linear=a;t.quartic=b;t.pedestal=pedestal;
    cudaMemsetAsync(result,0,sizeof(float)*(g.ncams+1));
    observe<<<dim3(samples/128,g.ncams),128>>>(g,model,n,t);
    for(int q=0;q<7;q++){
        moments<<<samples/8,256>>>(g,t,q);
        regress<<<1,256>>>(t);
        cudaMemsetAsync(t.columns,0,g.ncams*sizeof(float2));
        columns<<<dim3((g.ncams+63)/64,samples/64),64>>>(g,t,q);
        expose<<<1,512>>>(g,t);
    }
}
}
