// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// Causal multi-view point proposals from a single group of images.
// No precomputed correspondences, features, point positions or image priors.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace sweep {
using Tex=cudaTextureObject_t;
#define INL __device__ __forceinline__
constexpr int J=6;
struct Affine {
    float4 u,v,w;
};
struct Pair {
    Affine H;
    float j,pad1,pad2,pad3;
};
struct Rig {
    Pair pairs[J];
};
struct Source {
    int w,h,pitch;
    Tex tex;
};
struct Ctx {
    int W,H,n;
    float invScale;
    const Rig *rig;
    const Affine *unproj;
    const float *focal;
    Source coarse, fine;
};
struct Ray {
    float x,y,z;
    INL Ray(Affine A,float u,float v):
        x(A.u.x*u+A.u.y*v+A.u.z),
        y(A.v.x*u+A.v.y*v+A.v.z),
        z(A.w.x*u+A.w.y*v+A.w.z){}
    INL float3 point(const Affine &A,float d) const {
        return {d*x+A.u.w,d*y+A.v.w,d*z+A.w.w};
    }
    INL float2 project(const Affine &A,float q) const {
        float iz=1.f/fmaxf(z+A.w.w*q,1.e-5f);
        return {(x+A.u.w*q)*iz,(y+A.v.w*q)*iz};
    }
};
INL float luma(float4 s){return .25f*(s.x+s.z)+.5f*s.y;}

template<int s>
__global__ void pool(const uchar3* image,uchar4 *p,int W,int H,int w,int h,int pitch){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,c=blockIdx.z;
    if(x>=w||y>=h) return;
    int r=0,g=0,b=0;
    #pragma unroll
    for(int v=0;v<s;++v){
        #pragma unroll
        for(int u=0;u<s;++u){
            uchar3 v0=image[((c*H+y*s+v)*W)+x*s+u];
            r+=v0.x; g+=v0.y; b+=v0.z;
        }
    }
    constexpr int t=s*s;
    p[(c*h+y)*pitch+x]=make_uchar4((r+t/2)/t,(g+t/2)/t,(b+t/2)/t,0);
}

__global__ void contrast(const uchar4 *in,uchar4 *out,int w,int h,int pitch){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,c=blockIdx.z;
    if(x>=w||y>=h) return;
    int i=(c*h+y)*pitch+x;
    uchar4 mid=in[i];
    int sum=0;
    #pragma unroll
    for(int v=-1;v<=1;v++){
        #pragma unroll
        for(int u=-1;u<=1;u++){
            uchar4 p=in[(c*h+min(h-1,max(0,y+v)))*pitch+min(w-1,max(0,x+u))];
            sum+=p.x+2*p.y+p.z;
        }
    }
    int hp=(9*(mid.x+2*mid.y+mid.z)-sum)/18;
    mid.w=min(255,max(0,128+hp));
    out[i]=mid;
}

INL float4 sample(Source s,int c,float u,float v){
    return tex2D<float4>(s.tex,u,c*s.h+v);
}

INL float cost(float4 a, float4 b){
    float l=.25f*(fabsf(a.x-b.x)+fabsf(a.z-b.z))+.5f*fabsf(a.y-b.y);
    return fminf(.20f,l+.7f*fabsf(a.w-b.w));
}

// Trim two high errors. A small contribution from all valid cameras prevents
// color coincidences in just one or two pairs from dominating the volume.
INL float combine(float sum,float largest,float second){
    return sum-.88f*largest-.74f*second;
}

constexpr int PAD=2, BX=32,BY=16;
constexpr int TX=BX-2*PAD,TY=BY-2*PAD;
constexpr int PLANES=160;
constexpr float q0=.068f,dq=.017f;

__global__ void sweepVolume(Ctx f,float2 *depth){
    int dx=threadIdx.x,dy=threadIdx.y;
    int x=blockIdx.x*TX+dx-PAD,y=blockIdx.y*TY+dy-PAD;
    int w=f.coarse.w,h=f.coarse.h,c=blockIdx.z;
    int xx=min(w-1,max(0,x)), yy=min(h-1,max(0,y));
    float u=(xx+.5f)*4.f, v=(yy+.5f)*4.f;
    float4 ref=sample(f.coarse,c,xx+.5f,yy+.5f);
    __shared__ float tmp[BY][BX],row[BY][BX];
    __shared__ Rig neighbors;
    if(!dy && dx<J) neighbors.pairs[dx]=f.rig[c].pairs[dx];
    __syncthreads();
    float best=1e4f,qbest=0.f;
    bool middle=dx>=PAD && dx<BX-PAD && dy>=PAD && dy<BY-PAD && x<w && y<h;
    #pragma unroll 1
    for(int k=0;k<PLANES;k++){
        float q=(q0+k*dq)*f.invScale;
        float sum=0.f,m1=0.f,m2=0.f;
        #pragma unroll
        for(int j=0;j<J;j++){
            Pair p=neighbors.pairs[j];
            float2 pos=Ray(p.H,u,v).project(p.H,q);
            float px=pos.x*.25f,py=pos.y*.25f;
            float4 obs=sample(f.coarse,p.j,px,py);
            float err=(px>=.5f&&px<=w-.5f&&py>=.5f&&py<=h-.5f)?cost(ref,obs):.24f;
            m2=fmaxf(m2,fminf(m1,err));m1=fmaxf(m1,err);sum+=err;
        }
        tmp[dy][dx]=combine(sum,m1,m2);
        __syncthreads();
        if(dx>=PAD&&dx<BX-PAD){
            float *a=tmp[dy]+dx;
            row[dy][dx]=.125f*(a[-2]+a[2])+.25f*(a[-1]+a[1]+a[0]);
        }
        __syncthreads();
        if(middle){
            float score=.125f*(row[dy-2][dx]+row[dy+2][dx])+
                        .25f*(row[dy-1][dx]+row[dy+1][dx]+row[dy][dx]);
            score+=.24f*tmp[dy][dx];
            if(score<best){best=score;qbest=q;}
        }
        __syncthreads();
    }
    if(middle) depth[(c*h+y)*w+x]={qbest,best};
}

INL unsigned scramble(unsigned x){
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16;
    return x;
}
INL float uniform(int i){return (scramble(i)>>8)*5.960464477539063e-8f;}

// Keep a stratum of broad coverage in flat regions. Bias the rest by
// matched gradients and cross-view depth consistency.
__global__ void propose(Ctx f,const float2 *depth,float *priority,float *confidence){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int w=f.coarse.w,h=f.coarse.h;
    if(i>=w*h*f.n) return;
    int x=i%w,y=i/w%h,c=i/(w*h);
    float u=4*x+2,v=4*y+2;
    float2 d=depth[i];
    float agree=0,valid=0;
    for(int j=0;j<J;j++){
        Pair p=f.rig[c].pairs[j];
        Ray ray(p.H,u,v);
        float2 xy=ray.project(p.H,d.x);
        int xt=__float2int_rd(xy.x*.25f),yt=__float2int_rd(xy.y*.25f);
        if(xt>=0&&xt<w&&yt>=0&&yt<h){
            float pred=ray.z+d.x*p.H.w.w;
            float inv=depth[(int(p.j)*h+yt)*w+xt].x;
            float err=fabsf(inv*pred-d.x);
            agree+=__saturatef(1.f-err/(.04f*f.invScale));
            valid+=1.f;
        }
    }
    float a=(.2f+agree)/(.8f+valid);
    float qual=__saturatef((.4f+a*1.5f)/(1.f+d.y*4.f));
    confidence[i]=qual;
    float m=0.f,m2=0.f;
    #pragma unroll
    for(int dy=-1;dy<=1;dy++){
        #pragma unroll
        for(int dx=-1;dx<=1;dx++){
            float val=luma(sample(f.coarse,c,x+.5f+dx,min(h-.5f,max(.5f,y+.5f+dy))));
            m+=val; m2+=val*val;
        }
    }
    float edge=sqrtf(fmaxf(0.f,m2*(1.f/9.f)-m*m*(1.f/81.f)));
    float weight=(.005f+fminf(.22f,edge))*(.01f+qual*qual*qual);
    bool base=((x+2*c)%4==1 && (y+c)%4==1);
    priority[i]=(base && (a>.14f || valid<=1)) ? 100.f+qual : weight/(-__logf(.0000001f+.9999998f*uniform(i)));
}

__global__ void refine(Ctx f,const long long *ids,int n,const float2 *depth,
                       const float *confidence,float *params){
    int point=blockIdx.x*blockDim.x+threadIdx.x;
    if(point>=n) return;
    int i=ids[point];
    int w=f.coarse.w,h=f.coarse.h;
    int x=i%w,y=i/w%h,c=i/(w*h);
    float u=x*4+2,v=y*4+2;
    float q=depth[i].x;
    float best=1.e6f,inv=q;
    Source s=f.fine;
    constexpr int K=5;
    float4 ref[K];
    #pragma unroll
    for(int a=0;a<K;a++){
        int dx=2*((a==1)-(a==2)),dy=2*((a==3)-(a==4));
        ref[a]=sample(s,c,(u+dx)*.5f,fminf(s.h-.5f,fmaxf(.5f,(v+dy)*.5f)));
    }
    #pragma unroll 1
    for(int k=-6;k<=6;k++){
        float hypothesis=q+k*(dq/5)*f.invScale;
        float sum=0.f,m1=0.f,m2=0.f;
        #pragma unroll 1
        for(int j=0;j<J;j++){
            Pair p=f.rig[c].pairs[j];
            float err=0.f;
            #pragma unroll
            for(int a=0;a<K;a++){
                int dx=2*((a==1)-(a==2)),dy=2*((a==3)-(a==4));
                float2 xy=Ray(p.H,u+dx,v+dy).project(p.H,hypothesis);
                float px=xy.x*.5f,py=xy.y*.5f;
                float4 obs=sample(s,p.j,px,py);
                err+=(a==0?2.f:1.f)*((px>=.5f && px<=s.w-.5f && py>=.5f && py<=s.h-.5f)?cost(ref[a],obs):.24f);
            }
            m2=fmaxf(m2,fminf(m1,err));m1=fmaxf(m1,err);sum+=err;
        }
        float loss=combine(sum,m1,m2)+abs(k)*.006f;
        if(loss<best){inv=hypothesis;best=loss;}
    }
    float d=1.f/inv;
    Affine A=f.unproj[c];
    float3 xyz=Ray(A,u,v).point(A,d);
    float4 color=ref[0];
    bool base=((x+2*c)%4==1 && (y+c)%4==1);
    float scale=__logf((base?2.6f:1.28f)*d/f.focal[c]);
    float logit=-1.55f+1.45f*confidence[i];
    float *p=params+point;
    p[0]=xyz.x;p[n]=xyz.y;p[2*n]=xyz.z;
    p[6*n]=scale;p[7*n]=scale;p[8*n]=scale;
    p[9*n]=1;p[13*n]=logit;p[16*n]=1;
    // Estimate the local plane in inverse depth. Only slopes consistent
    // with the center at this scale may set the initial surface normal.
    float du=0.f,dv=0.f;
    float bound=.085f*f.invScale;
    if(x>=2 && x<w-2){
        float l=depth[i-2].x,r=depth[i+2].x;
        if(fabsf(l-q)<bound && fabsf(r-q)<bound) du=(r-l)*(1.f/16);
    }
    if(y>=2 && y<h-2){
        float l=depth[i-2*w].x,r=depth[i+2*w].x;
        if(fabsf(l-q)<bound && fabsf(r-q)<bound) dv=(r-l)*(1.f/16);
    }
    float focus=f.focal[c];
    float ax=focus*du,ay=focus*dv;
    float az=fmaxf(.2f*inv,inv-du*(u-.5f*f.W)-dv*(v-.5f*f.H));
    float a0=focus*ax+.5f*f.W*az,a1=focus*ay+.5f*f.H*az;
    float nx=A.u.x*a0+A.u.y*a1+A.u.z*az;
    float ny=A.v.x*a0+A.v.y*a1+A.v.z*az;
    float nz=A.w.x*a0+A.w.y*a1+A.w.z*az;
    float norm=rsqrtf(fmaxf(nx*nx+ny*ny+nz*nz,1.e-12f));
    nx*=norm;ny*=norm;nz*=norm;
    // Rotate local z onto the estimated normal.
    if(nz<0.f){nx=-nx;ny=-ny;nz=-nz;}
    float normq=rsqrtf(2.f*(1+nz));
    p[9*n]=(1+nz)*normq;p[10*n]=-ny*normq;p[11*n]=nx*normq;
    p[8*n]=scale+(base?-.5f:-.95f);
    p[6*n]=scale+.07f;p[7*n]=scale+.07f;
    p[17*n]=(color.x-.5f)/.28209479f;
    p[18*n]=(color.y-.5f)/.28209479f;
    p[19*n]=(color.z-.5f)/.28209479f;
}

#define TRY(call) do{ cudaError_t e=(call);if(e!=cudaSuccess)return -int(e);}while(0)
int bindSource(Source& s, uchar4 *buffer){
    cudaResourceDesc res{};
    res.resType=cudaResourceTypePitch2D;
    res.res.pitch2D.devPtr=buffer;
    res.res.pitch2D.desc=cudaCreateChannelDesc<uchar4>();
    res.res.pitch2D.width=s.w;
    res.res.pitch2D.height=s.h;
    res.res.pitch2D.pitchInBytes=s.pitch*sizeof(uchar4);
    cudaTextureDesc tex{};
    tex.addressMode[0]=cudaAddressModeClamp;
    tex.addressMode[1]=cudaAddressModeClamp;
    tex.filterMode=cudaFilterModeLinear;
    tex.readMode=cudaReadModeNormalizedFloat;
    tex.normalizedCoords=0;
    TRY(cudaCreateTextureObject(&s.tex,&res,&tex,nullptr));
    return 0;
}

template<int D>
int build(Source &s,const uchar3 *rgb,uchar4 *buf,uchar4 *tmp,int n,int W,int H,int pitch){
    int w=W/D,h=H/D;
    dim3 grid((w+31)/32,(h+7)/8,n),threads(32,8);
    pool<D><<<grid,threads>>>(rgb,tmp,W,H,w,h,pitch);
    contrast<<<grid,threads>>>(tmp,buf,w,h,pitch);
    TRY(cudaGetLastError());
    s={w,h*n,pitch,0};
    int status=bindSource(s,buf);
    s.h=h;
    return status;
}

// The tensors are kept alive by the caller until all kernels have completed.
// Texture bindings are local to the call.
extern "C" int stereo(int W,int H,int n,float invScale,const Rig *rig,
                     const Affine *unproj,const float *focal,const uchar3 *rgb,
                     uchar4 *buf,uchar4 *tmp,int pitch,float2 *depth,
                     float *priority,float *confidence,const long long *ids,
                     int points,float *params){
    Ctx f{W,H,n,invScale,rig,unproj,focal};
    int size=(W/4)*(H/4)*n;
    if(!ids){
        int status=build<4>(f.coarse,rgb,buf,tmp,n,W,H,pitch);
        if(status) return status;
        dim3 grid((f.coarse.w+TX-1)/TX,(f.coarse.h+TY-1)/TY,n);
        sweepVolume<<<grid,dim3(BX,BY)>>>(f,depth);
        propose<<<(size+255)/256,256>>>(f,depth,priority,confidence);
        TRY(cudaGetLastError());
        TRY(cudaStreamSynchronize(nullptr));
        TRY(cudaDestroyTextureObject(f.coarse.tex));
    }else{
        f.coarse={W/4,H/4,0,0};
        int status=build<2>(f.fine,rgb,buf,tmp,n,W,H,pitch);
        if(status) return status;
        refine<<<(points+127)/128,128>>>(f,ids,points,depth,confidence,params);
        TRY(cudaGetLastError());
        TRY(cudaStreamSynchronize(nullptr));
        TRY(cudaDestroyTextureObject(f.fine.tex));
    }
    return 0;
}
} // namespace sweep
