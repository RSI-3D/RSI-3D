#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace field {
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

DEV float3 shade(float4 point,const float* eye,Field f,Tune t,float3 rgb){
    float3 query=normalized(sub(point,{eye[0],eye[1],eye[2],0}));
    float r=0,g=0,b=0,w=0,energy=0;
    #pragma unroll 2
    for(int k=0;k<K;k++){
        Frame p=f.neighbors[k];
        float3 v=sub(point,p.eye);
        float z=dot(triple(p.z),v);
        float x=.5f+dot(triple(p.x),v)*(p.x.w/z);
        float y=.5f+dot(triple(p.y),v)*(p.y.w/z);
        if(x>=0 && x<1 && y>=0 && y<1 && z>.1f){
            int frame=int(p.z.w);
            float u=(frame&15)*f.w+fminf(f.w-.5f,fmaxf(.5f,x*f.w));
            float h=(frame>>4)*f.h+fminf(f.h-.5f,fmaxf(.5f,y*f.h));
            float4 a=tex2D<float4>(f.texture,u,h);
            float d=fmaxf(0.f,2.f-2.f*dot(normalized(v),query));
            // A splat far behind a surface in a supporting camera
            // is unlikely to share its appearance error.
            float vx=(frame&15)*f.dx+fminf(f.dx-.5f,fmaxf(.5f,x*f.sx));
            float vy=(frame>>4)*f.dy+fminf(f.dy-.5f,fmaxf(.5f,y*f.sy));
            float surface=4.f*tex2D<float>(f.depth,vx,vy)-2.f;
            float dz=fmaxf(0.f,surface-depthBasis(z*f.neighbors[K].bend.w)-.05f);
            float weight=p.eye.w*a.w/((1.f+t.falloff*d)*(1.f+148.f*dz*dz));
            r+=a.x*weight;
            g+=a.y*weight;
            b+=a.z*weight;
            energy+=sq(triple(a))*weight;
            w+=weight;
        }
    }
    float coherence=(1.e-6f+r*r+g*g+b*b)/(1.e-6f+energy*w);
    float amp=t.amount*(1.f+t.agree*(coherence-.6f))/(w+t.prior);
    return {fmaxf(0.f,rgb.x+amp*r),fmaxf(0.f,rgb.y+amp*g),fmaxf(0.f,rgb.z+amp*b)};
}
} // namespace field

extern "C" int bindGrid(void *ptr,int w,int h,cudaTextureObject_t *texture){
    cudaResourceDesc d={};
    d.resType=cudaResourceTypePitch2D;
    auto &v=d.res.pitch2D;
    v.devPtr=ptr;
    v.desc=cudaCreateChannelDesc(16,16,16,16,cudaChannelFormatKindFloat);
    v.width=w;
    v.height=h;
    v.pitchInBytes=8*w;
    cudaTextureDesc t={};
    t.filterMode=cudaFilterModeLinear;
    t.readMode=cudaReadModeElementType;
    t.addressMode[0]=t.addressMode[1]=cudaAddressModeClamp;
    return (int)cudaCreateTextureObject(texture,&d,&t,nullptr);
}
extern "C" int bindDepth(void *ptr,int pitch,int height,cudaTextureObject_t *texture){
    cudaResourceDesc d={};
    d.resType=cudaResourceTypePitch2D;
    auto &v=d.res.pitch2D;
    v.devPtr=ptr;
    v.desc=cudaCreateChannelDesc(8,0,0,0,cudaChannelFormatKindUnsigned);
    v.width=pitch;
    v.height=height;
    v.pitchInBytes=pitch;
    cudaTextureDesc t={};
    t.filterMode=cudaFilterModeLinear;
    t.readMode=cudaReadModeNormalizedFloat;
    t.addressMode[0]=t.addressMode[1]=cudaAddressModeClamp;
    return (int)cudaCreateTextureObject(texture,&d,&t,nullptr);
}
extern "C" int unbindGrid(cudaTextureObject_t t){return (int)cudaDestroyTextureObject(t);}

DEV float uncompandGrid(int u) {
    float x=(u-128)*(1.f/127.f);
    return .5f*x*fabsf(x);
}
// Approximate inverse of the smoothing introduced by cell averaging
// and bilinear reconstruction. Do this once at texture binding so each
// Gaussian still needs just one bilinear read per neighbor at inference.
DEV float3 unpack(uchar4 code) {
    return {uncompandGrid(code.x),uncompandGrid(code.y),uncompandGrid(code.z)};
}
__global__ void decodeGrid(int n,int h,int w,const uchar4* src,half2* dst) {
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    int b=blockIdx.z;
    if(x>=w || y>=h)return;
    src+=b*h*w;
    uchar4 a=src[y*w+x];
    float3 p=unpack(a);
    constexpr int lo=1,hi=2;
    float3 mean={};
    #pragma unroll
    for(int r=lo;r<=hi;r++){
        float3 l=unpack(src[y*w+max(x-r,0)]);
        float3 t=unpack(src[max(y-r,0)*w+x]);
        float3 u=unpack(src[y*w+min(x+r,w-1)]);
        float3 v=unpack(src[min(y+r,h-1)*w+x]);
        mean.x+=l.x+t.x+u.x+v.x;
        mean.y+=l.y+t.y+u.y+v.y;
        mean.z+=l.z+t.z+u.z+v.z;
    }
    constexpr float norm=.25f/(hi-lo+1);
    constexpr float gain=0.300000f;
    float red=p.x+gain*(p.x-norm*mean.x);
    float green=p.y+gain*(p.y-norm*mean.y);
    float blue=p.z+gain*(p.z-norm*mean.z);
    int i=(((b>>4)*h+y)*16+(b&15))*w+x;
    dst[2*i]=__floats2half2_rn(red,green);
    dst[2*i+1]=__floats2half2_rn(blue,a.w*(1.f/255.f));
}
extern "C" int unpackGrid(cudaStream_t stream,int n,int h,int w,const uchar4* src,half2* dst) {
    decodeGrid<<<dim3((w+63)/64,(h+3)/4,n),dim3(64,4),0,stream>>>(n,h,w,src,dst);
    return int(cudaGetLastError());
}
