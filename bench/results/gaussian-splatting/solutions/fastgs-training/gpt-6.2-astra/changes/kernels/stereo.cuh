// Evaluate plane-induced patch reprojections against nearby training images.
#include <cuda_runtime.h>

namespace {
struct StereoCamera {
    const float* image;
    float rotation[9], translation[3], fx, fy;
    int w, h;
};
struct Neighbors { StereoCamera cameras[3]; int count; };

__device__ float3 stereo_pixel(const StereoCamera& cam, float u, float v) {
    const int x = int(u), y = int(v), pitch=cam.w, pixels=pitch*cam.h;
    float ax=u-x, ay=v-y, color[3];
    for(int c=0;c<3;++c) {
        const float* base=cam.image+c*pixels+y*pitch+x;
        float top=fmaf(ax,base[1]-base[0],base[0]);
        float bottom=fmaf(ax,base[pitch+1]-base[pitch],base[pitch]);
        color[c]=fmaf(ay,bottom-top,top);
    }
    return make_float3(color[0],color[1],color[2]);
}

__global__ void match_patches(int n,int w,int h,float fx,float fy,
        const float* reference,const long long* us,const long long* vs,
        const float* rendered,const float* anchor,const float2* slope,Neighbors neighbors,float* output) {
    const int lane=threadIdx.x%32, g=blockIdx.x*4+threadIdx.x/32;
    if(g>=n) return;
    constexpr float factors[9]={.84f,.91f,.955f,.98f,1.f,1.02f,1.045f,1.09f,1.18f};
    constexpr int du[5]={0,2,-2,0,0}, dv[5]={0,0,0,2,-2};
    const int u=us[g],v=vs[g],hidx=lane%9;
    const float base=lane<9?rendered[g]:anchor[g];
    float depth=base*factors[hidx], cost=4.f;
    if(lane<18 && depth>0.f) {
        float lowest=2.f,second=2.f;
        bool tilted=anchor[g]>0.f && fabsf(base/anchor[g]-1.f)<.06f;
        for(int i=0;i<neighbors.count;++i) {
            const StereoCamera& c=neighbors.cameras[i];
            float raw=0.f, detail=0.f;
            float3 center{};
            bool inside=true;
            for(int j=0;j<5;++j) {
                float px=(u+du[j]-.5f*(w-1))/fx, py=(v+dv[j]-.5f*(h-1))/fy;
                float z=depth;
                if(tilted) z/=fmaxf(.9f,fminf(1.1f,1.f+depth*(slope[g].x*du[j]+slope[g].y*dv[j])));
                const float* a=c.rotation;
                float xx=z*(a[0]*px+a[3]*py+a[6])+c.translation[0];
                float yy=z*(a[1]*px+a[4]*py+a[7])+c.translation[1];
                float zz=z*(a[2]*px+a[5]*py+a[8])+c.translation[2];
                float x=c.fx*xx/zz+.5f*(c.w-1),y=c.fy*yy/zz+.5f*(c.h-1);
                if(!(zz>.2f && x>=1 && y>=1 && x<c.w-2 && y<c.h-2)) {inside=false; break;}
                float3 sample=stereo_pixel(c,x,y);
                const int k=(v+dv[j])*w+u+du[j];
                float3 d={sample.x-reference[k], sample.y-reference[k+w*h], sample.z-reference[k+2*w*h]};
                raw+=fabsf(d.x)+fabsf(d.y)+fabsf(d.z);
                if(!j) center=d;
                else detail+=fabsf(d.x-center.x)+fabsf(d.y-center.y)+fabsf(d.z-center.z);
            }
            float err=inside ? .70f/15.f*raw+.30f/12.f*detail : 2.f;
            second=fminf(second,fmaxf(lowest,err));
            lowest=fminf(lowest,err);
        }
        cost=.5f*(lowest+second)+.012f*fminf(.5f,fabsf(depth/rendered[g]-1.f));
    }
    float left=__shfl_up_sync(0xffffffff,cost,1);
    float right=__shfl_down_sync(0xffffffff,cost,1);
    if(lane<18 && hidx>0 && hidx<8 && cost<=left && cost<=right) {
        float offset=.5f*(left-right)/fmaxf(1.e-7f,left+right-2.f*cost);
        depth+=base*(offset<0.f ? factors[hidx]-factors[hidx-1] : factors[hidx+1]-factors[hidx])*offset;
    }
    for(int d=16;d;d/=2) {
        float other=__shfl_down_sync(0xffffffff,cost,d);
        float proposed=__shfl_down_sync(0xffffffff,depth,d);
        if(lane+d<32 && other<cost) {cost=other; depth=proposed;}
    }
    if(lane==0) output[g]=cost<.079f ? depth : 0.f;
}
}
extern "C" void stereo_match(int n,int w,int h,float fx,float fy,const float* rgb,
         const long long* u,const long long* v,const float* rendered,const float* anchor,
         const float2* slope,const Neighbors* host,float* depth,cudaStream_t stream) {
    match_patches<<<(n+3)/4,128,0,stream>>>(n,w,h,fx,fy,rgb,u,v,rendered,anchor,slope,*host,depth);
}
