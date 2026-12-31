// Read-only playback ABI. One preallocated arena. No fitting, input images or training state.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <cstring>
#include <utility>
#include <cmath>
#include <cstdio>

using U=unsigned int;
using B=unsigned char;
constexpr int W=1352,H=1014, N=400000, R=2097152, MAX_BODY=12<<20;
constexpr int T=16, COLS=(W+T-1)/T, ROWS=(H+T-1)/T, NT=COLS*ROWS;
constexpr size_t ARENA=96ull<<20;
struct Point { float4 rot; float3 pos; float logit; float3 logs; char4 feat; float3 rgb; };
struct Blob { float4 xyab, copr; float2 gb; ushort4 box; };
struct Params { U n,flags,na,nd,nv,nf,nc; float lo[3],step[3],unit,scale,cc[12],net[91]; };
struct Camera {float m[12],fx,fy,cx,cy;};
struct Buffers {
    Point *p; Blob *b; U *seen,*scan,*error,*keys,*ids,*skey,*sid; uint2 *bounds;
    float *image; B *bytes; void *tmp; size_t scratch;
};
static Buffers d{};
static Params cfg{};
static B *arena=nullptr;
static size_t used=0;
static int frame=-1;
#define CHECK(call) do {cudaError_t e=(call); if(e!=cudaSuccess){fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(e));return -__LINE__;}}while(0)
template<typename V> void slice(V *&dst,size_t count){
    dst=reinterpret_cast<V*>(arena+used); used=(used+sizeof(V)*count+255)&~size_t(255);
}
__device__ inline U idx(const B *v){return v[0]+256u*v[1]+65536u*v[2];}
__device__ inline int s8(B x){return (int)(signed char)x;}
__device__ inline float dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline float3 local(float3 v,float3 a,float3 b,float3 c){
    return {v.x*a.x+v.y*b.x+v.z*c.x,v.x*a.y+v.y*b.y+v.z*c.y,v.x*a.z+v.y*b.z+v.z*c.z};
}
// An ID can be touched once in the union of absolute and residual sections,
// and once in the separate feature section. Reject malformed records before use.
__global__ void update(Buffers d, Params q, bool features){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(features?q.nf:q.na+q.nd+q.nv))return;
    const B *book=d.bytes,*a=book+7*q.nc,*b=a+20*q.na,*c=b+10*q.nd,*f=c+4*q.nv;
    const B *v=features ? f+7*i : i<q.na?a+20*i:i<q.na+q.nd?b+10*(i-q.na):c+4*(i-q.na-q.nd);
    U id=idx(v);
    if(id>=q.n || atomicOr(d.seen+id, features?2u:1u)&(features?2u:1u)){
        atomicExch(d.error,1u);return;
    }
    Point &p=d.p[id];
    if(features){
        p.feat=make_char4(s8(v[3]),s8(v[4]),s8(v[5]),s8(v[6]));return;
    }
    if(i<q.na){
        p.pos={q.lo[0]+q.step[0]*(v[3]+256*v[6]),q.lo[1]+q.step[1]*(v[4]+256*v[7]),
               q.lo[2]+q.step[2]*(v[5]+256*v[8])};
        p.logs={(v[9]-156)/12.f,(v[10]-156)/12.f,(v[11]-156)/12.f};
        float w=v[12]-128,x=v[13]-128,y=v[14]-128,z=v[15]-128;
        float inv=rsqrtf(fmaxf(w*w+x*x+y*y+z*z,1.f));
        p.rot={w*inv,x*inv,y*inv,z*inv};p.logit=(v[16]-128)*.125f;
        p.rgb={.5f+(v[17]-128)*(.282094792f/56),.5f+(v[18]-128)*(.282094792f/56),.5f+(v[19]-128)*(.282094792f/56)};
    }else{
        if(!p.rot.x&&!p.rot.y&&!p.rot.z&&!p.rot.w){atomicExch(d.error,2u);return;}
        if(i>=q.na+q.nd && v[3]>=q.nc){atomicExch(d.error,3u);return;}
        const B *r=i<q.na+q.nd?v+3:book+7*v[3];
        p.pos.x+=s8(r[0])*q.unit;p.pos.y+=s8(r[1])*q.unit;p.pos.z+=s8(r[2])*q.unit;
        p.rgb.x+=s8(r[3])/255.f;p.rgb.y+=s8(r[4])/255.f;p.rgb.z+=s8(r[5])/255.f;
        p.logit=fminf(16.f,fmaxf(-16.f,p.logit+s8(r[6])*.125f));
    }
}
__global__ void project(Buffers d, Params q, Camera cam){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=q.n)return;
    d.scan[i]=0;
    const Point &p=d.p[i];
    if((!p.rot.x&&!p.rot.y&&!p.rot.z&&!p.rot.w)||p.logit < -5.55f)return;
    const float *m=cam.m;
    float3 a={m[0],m[1],m[2]},b={m[4],m[5],m[6]},c={m[8],m[9],m[10]};
    float z=dot3(c,p.pos)+m[11];
    if(!(z>.2f))return;
    float nx=(dot3(a,p.pos)+m[3])/z,ny=(dot3(b,p.pos)+m[7])/z;
    float u=cam.fx*nx+cam.cx-.5f,v=cam.fy*ny+cam.cy-.5f;
    if(!(u>=-80 && u<W+80 && v>=-80 && v<H+80))return;
    float3 gx={(a.x-nx*c.x)*cam.fx/z,(a.y-nx*c.y)*cam.fx/z,(a.z-nx*c.z)*cam.fx/z};
    float3 gy={(b.x-ny*c.x)*cam.fy/z,(b.y-ny*c.y)*cam.fy/z,(b.z-ny*c.z)*cam.fy/z};
    float w=p.rot.x,x=p.rot.y,y=p.rot.z,r=p.rot.w;
    float3 l={1-2*(y*y+r*r),2*(x*y-w*r),2*(x*r+w*y)};
    float3 j={2*(x*y+w*r),1-2*(x*x+r*r),2*(y*r-w*x)};
    float3 k={2*(x*r-w*y),2*(y*r+w*x),1-2*(x*x+y*y)};
    float3 dx=local(gx,l,j,k),dy=local(gy,l,j,k);
    float3 s={__expf(p.logs.x)*q.scale,__expf(p.logs.y)*q.scale,__expf(p.logs.z)*q.scale};
    dx={dx.x*s.x,dx.y*s.y,dx.z*s.z};dy={dy.x*s.x,dy.y*s.y,dy.z*s.z};
    float A=dot3(dx,dx)+.24f,C=dot3(dy,dy)+.24f,Bxy=dot3(dx,dy);
    float det=A*C-Bxy*Bxy;
    if(!(det>0 && A+C<1e7f))return;
    float opacity=1.f/(1.f+__expf(-p.logit)), cutoff=2.f*__logf(255.f*opacity);
    float rx=fminf(72.f,sqrtf(A*cutoff)),ry=fminf(72.f,sqrtf(C*cutoff));
    if(u+rx<0||v+ry<0||u-rx>W-1||v-ry>H-1)return;
    int x0=max(0,int(u-rx)/T),x1=min(COLS-1,int(u+rx)/T);
    int y0=max(0,int(v-ry)/T),y1=min(ROWS-1,int(v+ry)/T);
    if(x1<x0||y1<y0)return;
    float3 col=p.rgb;
    if(q.flags&2){
        float inv=rsqrtf(1+nx*nx+ny*ny);
        float f[7]={p.feat.x/127.f,p.feat.y/127.f,p.feat.z/127.f,p.feat.w/127.f,
                    (a.x*nx+b.x*ny+c.x)*inv,(a.y*nx+b.y*ny+c.y)*inv,(a.z*nx+b.z*ny+c.z)*inv};
        col.x+=q.net[88];col.y+=q.net[89];col.z+=q.net[90];
        #pragma unroll
        for(int h=0;h<8;h++){
            float s=q.net[8*h+7];
            #pragma unroll
            for(int e=0;e<7;e++)s+=f[e]*q.net[8*h+e];
            s=fmaxf(s,0.f);col.x+=q.net[64+h]*s;col.y+=q.net[72+h]*s;col.z+=q.net[80+h]*s;
        }
    }
    Blob o={{u,v,C/det,-Bxy/det},{A/det,opacity,col.x,z},{col.y,col.z},
            make_ushort4(x0,y0,x1,y1)};
    d.b[i]=o;d.scan[i]=(x1-x0+1)*(y1-y0+1);
}
__global__ void emit(Buffers d, U n){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    U start=i?d.scan[i-1]:0;
    if(start==d.scan[i])return;
    Blob b=d.b[i];
    for(int y=b.box.y;y<=b.box.w;y++)for(int x=b.box.x;x<=b.box.z;x++){
        d.keys[start]=((y*COLS+x)<<19)|((__float_as_uint(b.copr.w)>>13)&524287u);
        d.ids[start++]=i;
    }
}
__global__ void ranges(Buffers d,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned tile=d.skey[i]>>19;
    if(!i || d.skey[i-1]>>19!=tile)d.bounds[tile].x=i;
    if(i==n-1 || d.skey[i+1]>>19!=tile)d.bounds[tile].y=i+1;
}
__global__ void draw(Buffers d, Params q, float *out){
    int tile=blockIdx.x, lane=threadIdx.x;
    int x=(tile%COLS)*T+lane%T, y=(tile/COLS)*T+lane/T;
    uint2 range=d.bounds[tile];
    if(range.y-range.x>8192){if(!lane)atomicExch(d.error,4u);return;}
    float r=0,g=0,b=0,left=1;
    bool done=x>=W||y>=H;
    __shared__ float4 xyab[256],copr[256];
    __shared__ float2 gb[256];
    for(U start=range.x;start<range.y;start+=256){
        if(__syncthreads_count(!done)==0)break;
        if(start+lane<range.y){
            Blob t=d.b[d.sid[start+lane]];
            xyab[lane]=t.xyab;copr[lane]=t.copr;gb[lane]=t.gb;
        }
        __syncthreads();
        int limit=min(256u,range.y-start);
        for(int i=0;i<limit&&!done;++i){
            float4 h=xyab[i];float2 e=gb[i];float4 p=copr[i];
            float dx=x-h.x,dy=y-h.y;
            float a=p.y*__expf(-.5f*((h.z*dx+2*h.w*dy)*dx+p.x*dy*dy));
            if(a<1.f/255)continue;
            a=fminf(a,.999f);
            float wt=a*left; r+=wt*p.z;g+=wt*e.x;b+=wt*e.y;
            left*=1-a;done=left<.0001f;
        }
    }
    if(x>=W||y>=H)return;
    float inv=1.f/(1.f-.98f*left);
    int id=y*W+x;
    for(int j=0;j<3;j++){
        float color=inv*((q.cc[j]+(j==0))*r+(q.cc[3+j]+(j==1))*g+(q.cc[6+j]+(j==2))*b)+q.cc[9+j];
        out[j*W*H+id]=__saturatef(color);
    }
}
__global__ void lowpass(const float *src,float *out,float amount){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=W*H*3)return;
    int x=i%W,y=i/W%H;
    float v=0.f;
    #pragma unroll
    for(int j=-2;j<=2;j++)for(int k=-2;k<=2;k++){
        int dx=min(W-1,max(0,x+j))-x,dy=min(H-1,max(0,y+k))-y;
        v+=src[i+dy*W+dx];
    }
    out[i]=src[i]+amount*(v*.04f-src[i]);
}
extern "C" int init_player(){
    if(arena)return -1;
    CHECK(cudaSetDevice(0));CHECK(cudaMalloc(&arena,ARENA));
    slice(d.p,N);slice(d.b,N);slice(d.seen,N);slice(d.scan,N);slice(d.error,1);
    slice(d.keys,R);slice(d.ids,R);slice(d.skey,R);slice(d.sid,R);slice(d.bounds,NT);
    // Packet, radix scratch and post-filter image are never live together.
    d.image=reinterpret_cast<float*>(arena+used);
    d.bytes=arena+used;
    if(used>=ARENA)return -2;
    d.tmp=arena+used;d.scratch=ARENA-used;
    size_t scan=0,sort=0;
    CHECK(cub::DeviceScan::InclusiveSum(nullptr,scan,d.scan,d.scan,N));
    cub::DoubleBuffer<U> keys(d.keys,d.skey), vals(d.ids,d.sid);
    CHECK(cub::DeviceRadixSort::SortPairs(nullptr,sort,keys,vals,R));
    if(d.scratch<3*H*W*sizeof(float)||d.scratch<MAX_BODY)return -9;
    if(d.scratch<scan||d.scratch<sort)return -3;
    CHECK(cudaMemset(arena,0,ARENA));CHECK(cudaDeviceSynchronize());
    return ARENA;
}
extern "C" int push(int t,const void *meta,const void *data,int length){
    if(t!=frame+1||length<0||length>MAX_BODY)return -4;
    Params q;memcpy(&q,meta,sizeof(q));
    if(!q.n||q.n>N||(t&&q.n!=cfg.n)||q.na+q.nd+q.nv>q.n||q.nf>q.n||q.nc>256)return -5;
    if(length!=7*q.nc+20*q.na+10*q.nd+4*q.nv+7*q.nf)return -6;
    CHECK(cudaMemset(d.error,0,4));CHECK(cudaMemset(d.seen,0,q.n*4));
    if(length)CHECK(cudaMemcpy(d.bytes,data,length,cudaMemcpyHostToDevice));
    if(q.na+q.nd+q.nv)update<<<(q.na+q.nd+q.nv+255)/256,256>>>(d,q,false);
    if(q.nf)update<<<(q.nf+255)/256,256>>>(d,q,true);
    U err;CHECK(cudaMemcpy(&err,d.error,4,cudaMemcpyDeviceToHost));
    if(err)return 10+err;
    cfg=q;frame=t;return 0;
}
extern "C" int render(const void *pose,float *out){
    Camera c;memcpy(&c,pose,sizeof(c));
    if(frame<0||!out)return -7;
    U n=cfg.n;
    project<<<(n+255)/256,256>>>(d,cfg,c);
    size_t size=d.scratch;
    CHECK(cub::DeviceScan::InclusiveSum(d.tmp,size,d.scan,d.scan,n));
    U count;CHECK(cudaMemcpy(&count,d.scan+n-1,4,cudaMemcpyDeviceToHost));
    if(count>R)return -8;
    CHECK(cudaMemset(d.bounds,0,NT*sizeof(uint2)));
    if(count){
        emit<<<(n+255)/256,256>>>(d,n);
        size=d.scratch;
        cub::DoubleBuffer<U> keys(d.keys,d.skey), vals(d.ids,d.sid);
        CHECK(cub::DeviceRadixSort::SortPairs(d.tmp,size,keys,vals,count));
        if(keys.Current()!=d.skey)std::swap(d.keys,d.skey);
        if(vals.Current()!=d.sid)std::swap(d.ids,d.sid);
        ranges<<<(count+255)/256,256>>>(d,count);
    }
    float blur=((cfg.flags>>8)&255)/255.f;
    draw<<<NT,256>>>(d,cfg,blur?d.image:out);
    if(blur)lowpass<<<(W*H*3+255)/256,256>>>(d.image,out,blur);
    U err;CHECK(cudaMemcpy(&err,d.error,4,cudaMemcpyDeviceToHost));
    CHECK(cudaDeviceSynchronize());
    return err?10+err:0;
}
