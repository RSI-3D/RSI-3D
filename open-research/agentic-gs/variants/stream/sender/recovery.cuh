// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// DC recovery after rounding. This is an encoder-only projection of the
// outgoing lattice. The solver's floating state and moments are untouched.
namespace recovery {
struct Settings {
    float step,decay,fastStep,fastDecay,limit,ridge,robust,diagonal,trust,detail;
};
struct Lattice {float lower[3],step[3];};
D float clip(float x,float a,float b){return fminf(b,fmaxf(a,x));}
D float motion(float v){return __saturatef(v*.22f);}
D float lerp1(float x,float y,float t){return x+t*(y-x);}
__global__ void stage(int n, const float *p,float *q,const float *activity,float4 *history,
                      float4 *stats,Lattice grid,Settings s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const float *src=p+i;
    float *dst=q+i;
    float4 a=history[i];
    float m=fmaxf(motion(activity[i]),a.w*.64f);
    float d=lerp1(s.decay,s.fastDecay,m);
    a={a.x*d,a.y*d,a.z*d,m};
    history[i]=a;
    stats[i]={};
    #pragma unroll
    for(int j=0;j<3;j++){
        dst[j*n]=grid.lower[j]+grid.step[j]*clip(rintf((src[j*n]-grid.lower[j])/grid.step[j]),0,65535);
        dst[(6+j)*n]=clip(rintf(src[(6+j)*n]*12.f),-156.f,99.f)/12.f;
        float v=src[(17+j)*n]+(j==0?a.x:j==1?a.y:a.z)/Y00;
        dst[(17+j)*n]=clip(rintf(fmaxf(-.5f/Y00,v)*56.f),-128.f,127.f)/56.f;
    }
    float mag=0.f;
    #pragma unroll
    for(int j=9;j<=12;j++)mag+=src[j*n]*src[j*n];
    float scale=127.f*rsqrtf(fmaxf(1.e-18f,mag));
    #pragma unroll
    for(int j=9;j<=12;j++)dst[j*n]=rintf(src[j*n]*scale);
    dst[13*n]=clip(rintf(src[13*n]*8.f),-128.f,127.f)/8.f;
    dst[14*n]=fixed8(src[14*n])*(1.f/127);
    dst[15*n]=fixed8(src[15*n])*(1.f/127);
}
extern "C" int dcStage(int n,const float *p,float *q,const float *activity,float4 *history,
                        float4 *stats,const Lattice *grid,const Settings *s){
    stage<<<(n+255)/256,256>>>(n,p,q,activity,history,stats,*grid,*s);
    CHECK(cudaGetLastError());
    return 0;
}
// Convert a rendered residual to normal-equation terms. Reject inconsistent
// edges, account for partial opacity, and trust fresh data near motion.
__global__ void residual(Frame f,const uchar4 *tex,int pitch,const float *activity,
                         float viewWeight,Settings s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int n=f.w*f.h;
    if(i>=n)return;
    float3 rgb=get3(f.image,n,i),target=get3(f.target,n,i);
    float moving=0.f;
    if(f.cam<f.cams){
        int x=f.dx+f.stride*(i%f.w),y=f.dy+f.stride*(i/f.w);
        int k=(f.cam*f.rows+y/16)*f.cols+x/16;
        moving=activity[k];
        uchar4 a=tex[(f.cam*2*f.h+y)*pitch+x];
        float3 stable=(1.f/255)*make_float3(a.x,a.y,a.z);
        target=target+(s.trust*(1.f-moving))*(stable-target);
        if(s.detail>0.f && x>0 && y>0 && x+1<f.sourceW && y+1<2*f.h){
            const uchar4 *o=tex+((f.cam*2*f.h+y)*pitch+x);
            float3 avg=(.25f/255.f)*(transfer::read(o[-pitch])+transfer::read(o[pitch])
                              +transfer::read(o[-1])+transfer::read(o[1]));
            float3 diff=stable-avg;
            float y0=.25f*(diff.x+diff.z)+.5f*diff.y;
            float lift=s.detail*y0*rsqrtf(1.f+750.f*y0*y0);
            target=target+make_float3(lift,lift,lift);
        }
    }
    float3 err=target-rgb;
    float coverage=f.surface[i].y;
    float trust=__saturatef((coverage-.02f)*3.6f);
    float w=trust*viewWeight*rsqrtf(1.f+s.robust*mix3(err,err)/(1.f+moving*4.f));
    f.imageGrad[i]=rgba(w*err,w);
}
// Replay transmittance in the forward order. Lane k owns one Gaussian
// in a bucket. The saved 32-splat boundary prefixes include occluders.
__global__ void collect(Frame f,int buckets,Settings s){
    int lane=threadIdx.x%32,warp=threadIdx.x/32,bi=blockIdx.x*4+warp;
    if(bi>=buckets)return;
    unsigned tag=f.bucketTile[bi];
    if(tag==0xffffffffu)return;
    int tile=tag&0x7fffffff;
    int base=f.tileStart[tile];
    int id=base+(bi-base/32-tile)*32+lane;
    bool valid=id<f.tileEnd[tile];
    int inst=valid?f.sortedOrder[id]:0;
    float4 *out=reinterpret_cast<float4*>(f.partialColor);
    if(tag>>31){
        if(valid)out[inst]={};
        return;
    }
    Blob b=valid?f.blobs[f.ids[inst]]:Blob{};
    float u=b.xyab.x-(tile%f.cols)*DX, v=b.xyab.y-(tile/f.cols)*DY;
    __shared__ float4 data[4][AREA];
    __shared__ float inv[4][AREA];
    __shared__ float before[4][AREA+32];
    before[warp][AREA+lane]=0.f;
    #pragma unroll
    for(int j=lane;j<AREA;j+=32){
        int pix=pixel(f,tile,j);
        float t=bi==base/32+tile?1.f:loadPrefix(f.prefix[AREA*bi+j]).w;
        data[warp][j]=pix<0?float4{}:f.imageGrad[pix];
        inv[warp][j]=pix<0?0.f:1.f/fmaxf(.02f,f.surface[pix].y);
        before[warp][j]=pix<0?0.f:t;
    }
    __syncwarp();
    float T=0.f,S=0.f;
    float3 e={};
    #pragma unroll 4
    for(int k=0;k<AREA+31;k++){
        int px=(k-lane)&(AREA-1);
        float a=weight(b,u-px%DX,v-px/DX);
        float incoming=__shfl_up_sync(MASK,T,1);
        float old=lane?incoming:before[warp][k];
        T=a>=minA?old*(1.f-a):old;
        float m=(a>=minA&&T>=transCutoff)?old*a*inv[warp][px]:0.f;
        float4 r=data[warp][px];
        e=e+m*xyz(r);
        S+=r.w*m*lerp1(1.f,m,s.diagonal);
    }
    if(valid)out[inst]=rgba(e,S);
}
__global__ void reduce(Frame f,float4 *stats){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.n)return;
    int start=i?f.offset[i-1]:0,stop=f.offset[i];
    float4 a=stats[i];
    const float4 *part=reinterpret_cast<const float4*>(f.partialColor);
    for(int j=start;j<stop;j++){
        float4 b=part[j];
        a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w;
    }
    stats[i]=a;
}
extern "C" int dcCollect(const Options *opts,const View *v,const Buffers *b,float4 *stats,
                          const uchar4 *tex,int pitch,const float *activity,float viewWeight,const Settings *s){
    Frame f(*opts,*v,*b);
    residual<<<(f.w*f.h+255)/256,256>>>(f,tex,pitch,activity,viewWeight,*s);
    int buckets=f.rows*f.cols+(f.count+31)/32;
    collect<<<(buckets+3)/4,128>>>(f,buckets,*s);
    reduce<<<(f.n+255)/256,256>>>(f,stats);
    CHECK(cudaGetLastError());
    return 0;
}
__global__ void finish(int n,const float *p,float *q,const float2 *cost,float4 *history,
                       const float4 *stats,Settings s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float4 a=history[i],b=stats[i];
    float gain=lerp1(s.step,s.fastStep,a.w)/(b.w+s.ridge+.16f*cost[i].x);
    float limit=s.limit;
    float3 val={clip(a.x+b.x*gain,-limit,limit),clip(a.y+b.y*gain,-limit,limit),clip(a.z+b.z*gain,-limit,limit)};
    history[i]=rgba(val,a.w);
    q[17*n+i]=p[17*n+i]+val.x/Y00;
    q[18*n+i]=p[18*n+i]+val.y/Y00;
    q[19*n+i]=p[19*n+i]+val.z/Y00;
}
extern "C" int dcFinish(int n,const float *p,float *q,const float2 *cost,float4 *history,
                         const float4 *stats,const Settings *s){
    finish<<<(n+255)/256,256>>>(n,p,q,cost,history,stats,*s);
    CHECK(cudaGetLastError());
    return 0;
}
}
