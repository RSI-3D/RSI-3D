// Forward rendering for fixed Scaffold-GS models. All scratch allocations
// belong to the Python model instance and are reused on the render stream.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cmath>

using uint = unsigned int;
using u64 = unsigned long long;
#define DEV __device__ __forceinline__

struct Camera {
    const float *view, *proj, *center, *bg;
    float tx, ty, fx, fy, scale;
    int width, height, nx, ny;
};

DEV float dot(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
DEV float3 mul(float3 x, float a) {
    return {x.x*a, x.y*a, x.z*a};
}
DEV float3 sub(float3 x, float3 y) {
    return {x.x-y.x, x.y-y.y, x.z-y.z};
}
DEV float transform(const float *m, float3 p) {
    return m[0]*p.x + m[4]*p.y + m[8]*p.z + m[12];
}

DEV float2 project(Camera c, float3 p) {
    float iw = 1.f / (transform(c.proj+3,p) + 1.e-7f);
    return {(transform(c.proj,p)*iw + 1.f)*(.5f*c.width) - .5f,
            (transform(c.proj+1,p)*iw + 1.f)*(.5f*c.height) - .5f};
}
DEV float clip(float x, float limit) {
    return fminf(limit, fmaxf(-limit,x));
}

// Screen-space covariance is the Gram matrix of the two rows of
// J_camera * R_view * R_gaussian * S. This avoids forming Sigma_3D.
DEV float3 covariance(Camera c, float3 p, float depth, float3 s, float4 q) {
    float r=q.x, x=q.y, y=q.z, z=q.w;
    float3 u = {1-2*(y*y+z*z), 2*(x*y+r*z), 2*(x*z-r*y)};
    float3 v = {2*(x*y-r*z), 1-2*(x*x+z*z), 2*(y*z+r*x)};
    float3 w = {2*(x*z+r*y), 2*(y*z-r*x), 1-2*(x*x+y*y)};
    const float* m=c.view;
    float iz=1.f/depth;
    float a=clip(transform(m,p)*iz,1.3f*c.tx);
    float b=clip(transform(m+1,p)*iz,1.3f*c.ty);
    float3 dx={m[0]-a*m[2],m[4]-a*m[6],m[8]-a*m[10]};
    float3 dy={m[1]-b*m[2],m[5]-b*m[6],m[9]-b*m[10]};
    float3 sx=mul({dot(dx,u)*s.x,dot(dx,v)*s.y,dot(dx,w)*s.z},c.fx*c.scale*iz);
    float3 sy=mul({dot(dy,u)*s.x,dot(dy,v)*s.y,dot(dy,w)*s.z},c.fy*c.scale*iz);
    return {dot(sx,sx)+0.3f, dot(sx,sy), dot(sy,sy)+0.3f};
}
DEV float calcRadius(float3 cov, float det) {
    float mid=.5f*(cov.x+cov.z);
    return ceilf(3.f*sqrtf(mid+sqrtf(fmaxf(.1f,mid*mid-det))));
}

struct __align__(16) Anchor {
    float3 p;
    float extent;
};
// Geometry for ten offsets. The local coordinates use a shared
// scale so the three 16-bit offsets have uniform absolute precision.
struct Geometry {
    float4 origin;
    float4 scale;
    short dx[32];
};
struct Model {
    const Anchor *anchors;
    const Geometry *geometry;
    const float3 *scale;
    const float4 *rot;
    const uint4 *features;
    const uint4 *layer0;
    const uint4 *weight;
    const float2 *shift;
    int n;
};

constexpr uint ALL = 0xffffffffu;
constexpr float ALPHA_MIN = .016f;
constexpr float T_END = .012f;
constexpr int TX=16, TY=16;
constexpr int NNET=128;

struct __align__(16) Visible {
    int id;
    float3 dir;
};
struct __align__(16) Primitive {
    uint id;
    float alpha;
    half2 rg, bs;
    half2 st, rw;
    half2 yz;
};
struct __align__(16) Splat {
    float4 pos; // x,y,log2(opacity),blue
    float4 conic; // coefficients scaled for exp2, packed red and green
};
struct BigRect {
    int x0,y0,x1,y1;
    u64 key;
};
// Each pass consumes the preceding pass's counters on the render stream.
// The tile queue reuses the footprint expansion scratch after binning.
enum Counter {
    VISIBLE=0, SHORT_TILES=1, SPILLS=2, LARGE=3, MERGES=4, GIANTS=5,
    LONG_TILES=7, SPILL_SPACE=8, TILE_BUCKETS=9
};
struct Scratch {
    int *counts;
    Visible *visible;
    uint4 *splats;
    BigRect *large;
    u64 *keys;
    u64 *sorted;
    uint2 *ranges;
    int *temp;
    int capacity;
    int storage;
};

DEV int append(uint mask,int* counter) {
    int lane=threadIdx.x%32;
    int base=0;
    if(lane==0 && mask) base=atomicAdd(counter,__popc(mask));
    return __shfl_sync(ALL,base,0)+__popc(mask & ((1u<<lane)-1));
}

DEV bool visible(Camera c, Model m,int i,Anchor a) {
    float z=transform(c.view+2,a.p);
    if(z<=.2f) return false;
    float2 xy=project(c,a.p);
    float d=fmaxf(fmaxf(1-xy.x,1-xy.y),fmaxf(xy.x-((c.width+15)&~15),xy.y-((c.height+15)&~15)));
    if(d<=0) return true;
    float limit=3.01f*sqrtf(1.f+1.69f*(c.tx*c.tx+c.ty*c.ty));
    if(d*z>4.f*z+a.extent*c.scale*fmaxf(c.fx,c.fy)*limit) return false;
    float3 cov=covariance(c,a.p,z,m.scale[i*2],m.rot[i]);
    float rad=calcRadius(cov,cov.x*cov.z-cov.y*cov.y);
    return (xy.x+rad>=1.f && xy.y+rad>=1.f && xy.x-rad<((c.width+15)&~15) && xy.y-rad<((c.height+15)&~15));
}

__global__ void filter(Camera c, Model m, Scratch s) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Anchor a={};
    if(i<m.n) a=m.anchors[i];
    bool keep=i<m.n && visible(c,m,i,a);
    uint mask=__ballot_sync(ALL,keep);
    if(!mask) return;
    int loc=append(mask,s.counts+VISIBLE);
    if(keep) {
        float3 d=sub(a.p,*(const float3*)c.center);
        s.visible[loc]={i,mul(d,rsqrtf(dot(d,d)))};
    }
}

DEV half2 decode(uint word) {
    return *reinterpret_cast<half2*>(&word);
}
DEV uint encode(half2 h) {
    return *reinterpret_cast<uint*>(&h);
}
DEV void mma(float4 &v, uint a,uint b,uint c,uint d,uint e,uint f) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
        : "r"(a),"r"(b),"r"(c),"r"(d),"r"(e),"r"(f));
}

DEV uint reluPair(float a, float b) {
    uint packed;
    asm("cvt.rn.relu.f16x2.f32 %0,%2,%1;" : "=r"(packed) : "f"(a),"f"(b));
    return packed;
}

struct Input {
    uint4 a,b;
    uint c,d;
};
DEV uint viewPair(float3 v,int t) {
    return t==0 ? encode(__floats2half2_rn(v.x,v.y)) :
        (t==1 ? encode(__floats2half2_rn(v.z,1.f)) : 0u);
}

// Network results for two groups of eight rows are coalesced in shared
// memory before switching from anchor-parallel to offset-parallel work.
template<int L,int OFFSET,int N>
DEV void predict(Model m, Input input, uint *data) {
    int lane=threadIdx.x%32, row=lane/4, t=lane%4;
    uint ra[4],rb[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
        int k=(L*4+j)*32+lane;
        uint4 weights=m.layer0[k];
        uint dir=((const uint*)(m.layer0+12*32))[k];
        float4 v={};
        mma(v,input.a.x,input.b.x,input.a.y,input.b.y,weights.x,weights.y);
        mma(v,input.a.z,input.b.z,input.a.w,input.b.w,weights.z,weights.w);
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
            : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
            : "r"(input.c),"r"(input.d),"r"(dir));
        ra[j]=reluPair(v.x,v.y);
        rb[j]=reluPair(v.z,v.w);
    }
    uint4 a={ra[0],ra[1],ra[2],ra[3]},b={rb[0],rb[1],rb[2],rb[3]};
    #pragma unroll
    for(int j=0;j<N/8;++j) {
        int k=OFFSET/8+j;
        uint4 weights=m.weight[k*32+lane];
        float2 shift=m.shift[k*4+t];
        float4 out={shift.x,shift.y,shift.x,shift.y};
        mma(out,a.x,b.x,a.y,b.y,weights.x,weights.y);
        mma(out,a.z,b.z,a.w,b.w,weights.z,weights.w);
        data[(row+0)*60+k*4+t]=encode(__floats2half2_rn(out.x,out.y));
        data[(row+8)*60+k*4+t]=encode(__floats2half2_rn(out.z,out.w));
    }
}

// Each tile uses a depth key with the original primitive index as
// deterministic tie breaker. Only the overflow path needs the tile bits.
constexpr int ID_BITS=25;
constexpr u64 ID_MASK=(1ull<<ID_BITS)-1;
constexpr int TILE_SHIFT=48;
DEV u64 depthKey(float z,uint id) {
    return (u64((__float_as_uint(z)-0x3e000000u)>>(31+ID_BITS-TILE_SHIFT))<<ID_BITS)|id;
}
DEV uint fixed10(float x) {return __float2uint_rn(x*1023.f);}
// Store center coordinates at 1/64 pixel resolution, a Cholesky
// factor of the inverse covariance, log opacity and 10-bit RGB.
// Half-float positions cover centers far outside the viewport.
DEV uint4 compress(Splat a){
    uint x=__float2int_rn(a.pos.x*64.f)+32768;
    uint y=__float2int_rn(a.pos.y*64.f)+32768;
    uint xy=(x&65535u)|(y<<16);
    uint l=min(4095u,__float2uint_rn(-512.f*a.pos.z));
    uint extra=((x>>16)&3u)|((y>>14)&12u)|(l<<4);
    if((x|y)>=262144u) {
        xy=encode(__floats2half2_rn(a.pos.x,a.pos.y));
    }
    float2 rg=__half22float2(decode(__float_as_uint(a.conic.w)));
    uint rgb=fixed10(rg.x)|(fixed10(rg.y)<<10)|(fixed10(a.pos.w)<<20);
    if((x|y)>=262144u) rgb|=0x80000000u;
    float ax=sqrtf(-a.conic.x),by=-(a.conic.y*.5f)/ax;
    float cy=sqrtf(fmaxf(0.f,-a.conic.z-by*by));
    return {xy,encode(__floats2half2_rn(ax,by)),
            extra|(uint(__half_as_ushort(__float2half(cy)))<<16),rgb};
}

DEV Splat unpack(uint4 u) {
    Splat a;
    uint x=(u.x&65535u)|((u.z&3u)<<16);
    uint y=(u.x>>16)|((u.z&12u)<<14);
    float2 xy={float(x)*(1.f/64)-512.f,float(y)*(1.f/64)-512.f};
    if(u.w&0x80000000u) xy=__half22float2(decode(u.x));
    float2 ab=__half22float2(decode(u.y));
    auto rg=__floats2half2_rn(float(u.w&1023u)*(1.f/1023),float((u.w>>10)&1023u)*(1.f/1023));
    a.pos={xy.x,xy.y,-float((u.z>>4)&4095u)*(1.f/512),float((u.w>>20)&1023u)*(1.f/1023)};
    float c=__high2float(decode(u.z));
    a.conic={-ab.x*ab.x,-2.f*ab.x*ab.y,-(ab.y*ab.y+c*c),__uint_as_float(encode(rg))};
    return a;
}

DEV float sigmoid(float x) {
    return 1.f/(1.f+__expf(-x));
}

DEV bool intersects(float4 pos, float4 con,int x,int y) {
    float px=x*TX-pos.x,py=y*TY-pos.y;
    // Closest point of an axis-aligned tile in the conic's metric. If
    // the center isn't inside, the minimum lies on one of the near edges.
    float dx=fminf(fmaxf(0.f,px),px+TX-1);
    float dy=fminf(fmaxf(0.f,py),py+TY-1);
    float vx=fminf(fmaxf(-.5f*con.y*dy/con.x,px),px+TX-1);
    float vy=fminf(fmaxf(-.5f*con.y*dx/con.z,py),py+TY-1);
    float ex=con.x*dx*dx+vy*(con.y*dx+con.z*vy);
    float ey=con.z*dy*dy+vx*(con.y*dy+con.x*vx);
    return fmaxf(ex,ey)+pos.z >= -6.62f;
}
DEV void emit(Scratch s,bool valid,u64 key) {
    if(valid) {
        int tile=key>>TILE_SHIFT;
        int idx=atomicAdd(&s.ranges[tile].x,1u);
        if(idx<s.capacity) s.keys[tile*s.capacity+idx]=key;
        else {
            int slot=atomicAdd(s.counts+SPILLS,1);
            if(slot>=s.storage) __trap();
            s.sorted[slot]=key;
        }
    }
}
DEV int floorint(float x) {return __float2int_rd(x);}

__global__ void network(Camera c, Model m, Scratch s) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int base=(blockIdx.x*(NNET/32)+warp)*16;
    int nv=s.counts[VISIBLE];
    if(base>=nv) return;
    __shared__ uint results[NNET/32][16*60];
    __shared__ int ids[NNET/32][16];
    int i=base+lane/4;
    Visible v0=s.visible[min(i,nv-1)],v1=s.visible[min(i+8,nv-1)];
    if((lane&3)==0) {
        ids[warp][lane/4]=v0.id;
        ids[warp][lane/4+8]=v1.id;
    }
    uint *r=results[warp];
    int t=lane%4;
    Input in={m.features[v0.id*4+t],m.features[v1.id*4+t],
              viewPair(v0.dir,t),viewPair(v1.dir,t)};
    predict<0,0,16>(m,in,r);
    predict<1,16,32>(m,in,r);
    predict<2,48,72>(m,in,r);
    __syncwarp();

    // Compact the surviving offsets privately within each warp.
    __shared__ unsigned short selected[NNET/32][160];
    int n=0;
    #pragma unroll
    for(int j=0;j<5;++j) {
        int index=j*32+lane;
        int a=index/10, k=index%10;
        float opacity=__half2float(((half*)(r+60*a))[k]);
        bool keep=base+a<nv && opacity>=ALPHA_MIN;
        uint mask=__ballot_sync(ALL,keep);
        int dst=n+__popc(mask & ((1u<<lane)-1));
        if(keep) selected[warp][dst]=a*16+k;
        n+=__popc(mask);
    }
    __syncwarp();
    #pragma unroll 1
    for(int j=0;j<n;j+=32) {
        int i=j+lane;
        int xmin=0,ymin=0,xmax=0,ymax=0;
        u64 key=0;
        Splat a={};
        if(i<n) {
            int index=selected[warp][i];
            int row=index/16,k=index%16;
            half *p0=(half*)(r+60*row);
            float opacity=__half2float(p0[k]);
            half *rgb=p0+16+k*3;
            half *q=p0+48+k*7;
            Primitive g;
            g.id=10*ids[warp][row]+k;
            g.alpha=tanhf(opacity);
            g.rg=__halves2half2(rgb[0],rgb[1]);
            g.bs=__halves2half2(rgb[2],q[0]);
            g.st=__halves2half2(q[1],q[2]);
            g.rw=__halves2half2(q[3],q[4]);
            g.yz=__halves2half2(q[5],q[6]);
            int id=g.id;
            const Geometry& geom=m.geometry[id/10];
            float4 origin=geom.origin;
            const short* delta=geom.dx+3*k;
            float3 p={origin.x+origin.w*delta[0],origin.y+origin.w*delta[1],origin.z+origin.w*delta[2]};
            float z=transform(c.view+2,p);
            if(z>.2f && g.alpha>=ALPHA_MIN) {
                float2 uv=project(c,p);
                float3 sc={geom.scale.x,geom.scale.y,geom.scale.z};
                float2 sx=__half22float2(g.bs),sy=__half22float2(g.st);
                sc={sc.x*sigmoid(sx.y),sc.y*sigmoid(sy.x),sc.z*sigmoid(sy.y)};
                float2 rx=__half22float2(g.rw),ry=__half22float2(g.yz);
                float inv=rsqrtf(fmaxf(1.e-24f,rx.x*rx.x+rx.y*rx.y+ry.x*ry.x+ry.y*ry.y));
                float3 cov=covariance(c,p,z,sc,{rx.x*inv,rx.y*inv,ry.x*inv,ry.y*inv});
                float det=cov.x*cov.z-cov.y*cov.y;
                float rad=calcRadius(cov,det);
                // The 8x8 support test clips more of the tail of broad
                // Gaussians. Estimate the loss using the shorter projected
                // scale and restore it as a small boost to peak opacity.
                float shortAxis=sqrtf(det/(cov.x+cov.z));
                float extra=.0007f+.004f*shortAxis/(shortAxis+9.f);
                float loga=__log2f(fminf(.99f,g.alpha+extra));
                float ext=2.f*0.69314718f*(loga+6.62f);
                float w=sqrtf(cov.x*ext), h=sqrtf(cov.z*ext);
                xmax=min(c.nx,min(floorint((uv.x+rad+TX-1)/TX),floorint((uv.x+w)/TX)+1));
                ymax=min(c.ny,min(floorint((uv.y+rad+TY-1)/TY),floorint((uv.y+h)/TY)+1));
                // Cover pixel centers at integer coordinates, including
                // splats whose first contributing pixel is the tile's last.
                xmin=max(0,max(floorint((uv.x-rad)/TX),__float2int_ru(uv.x-w)/TX));
                ymin=max(0,max(floorint((uv.y-rad)/TY),__float2int_ru(uv.y-h)/TY));
                float f=-.72134752f/det;
                float2 rg=__half22float2(g.rg);
                a.pos={uv.x,uv.y,loga,sigmoid(sx.x)};
                a.conic={cov.z*f,-2.f*cov.y*f,cov.x*f,
                         __uint_as_float(encode(__floats2half2_rn(sigmoid(rg.x),sigmoid(rg.y))))};
                key=depthKey(z,id);
                if(xmin<xmax && ymin<ymax) s.splats[id]=compress(a);
            }
        }
        int width=max(0,xmax-xmin),size=width*max(0,ymax-ymin);
        bool big=size>8;

        if(big) {
            int b=atomicAdd(s.counts+LARGE,1);
            s.large[b]={xmin,ymin,xmax,ymax,key};
            size=0;
        }
        int x=xmin,y=ymin;
        for(int k=0;__any_sync(ALL,k<size);++k) {
            bool hit=k<size && (size==1 || intersects(a.pos,a.conic,x,y));
            emit(s,hit,(u64(y*c.nx+x)<<TILE_SHIFT)|key);
            if(++x>=xmax) {x=xmin;++y;}
        }
    }
}

// Warp-sized groups rasterize the boxes in parallel. Very large boxes
// are divided across the grid to avoid serial work at the end of a frame.
__global__ void expand(Camera c,Scratch s) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int lane=threadIdx.x%32;
    for(int h=warp;h<s.counts[LARGE];h+=gridDim.x*blockDim.x/32) {
        BigRect g=s.large[h];
        int w=g.x1-g.x0,n=w*(g.y1-g.y0);
        if(n>128) {
            if(lane==0) s.temp[65536+atomicAdd(s.counts+GIANTS,1)]=h;
            continue;
        }
        Splat a=unpack(s.splats[g.key&ID_MASK]);
        float iw=1.f/w;
        for(int k=0;k<n;k+=32) {
            int j=k+lane;
            int y=int((j+.5f)*iw),x=j-y*w+g.x0;
            y+=g.y0;
            bool hit=j<n && intersects(a.pos,a.conic,x,y);
            emit(s,hit,(u64(y*c.nx+x)<<TILE_SHIFT)|g.key);
        }
    }
}
__global__ void giants(Camera c,Scratch s) {
    for(int task=blockIdx.x;task<s.counts[GIANTS]*4;task+=gridDim.x) {
        BigRect g=s.large[s.temp[65536+task/4]];
        Splat a=unpack(s.splats[g.key&ID_MASK]);
        int w=g.x1-g.x0,n=w*(g.y1-g.y0);
        float iw=1.f/w;
        for(int j=threadIdx.x+(task%4)*blockDim.x;j<n;j+=4*blockDim.x) {
            int y=int((j+.5f)*iw),x=j-y*w+g.x0;
            y+=g.y0;
            bool hit=intersects(a.pos,a.conic,x,y);
            emit(s,hit,(u64(y*c.nx+x)<<TILE_SHIFT)|g.key);
        }
    }
}

// Tiles have a direct-addressed segment, with a common pool for excess
// entries. Only overfull tiles scan the spill array. The merge scratch
// holds this array until sortTiles finishes.
DEV int spillTile(Scratch s,int tile,int ntiles,int n) {
    __shared__ int base,cursor;
    int t=threadIdx.x;
    if(t==0) {
        int offset=atomicAdd(s.counts+SPILL_SPACE,(n+31)&~31);
        base=s.capacity*ntiles+offset;
        if(base+n>s.storage) __trap();
        cursor=s.capacity;
    }
    __syncthreads();
    for(int j=t;j<s.capacity;j+=blockDim.x)
        s.keys[base+j]=s.keys[tile*s.capacity+j];
    for(int j=t;j<s.counts[SPILLS];j+=blockDim.x) {
        u64 key=s.sorted[j];
        if(int(key>>TILE_SHIFT)==tile)
            s.keys[base+atomicAdd(&cursor,1)]=key;
    }
    __syncthreads();
    return base;
}

constexpr int ROOT=128;

// Reversed comparison at the start of each merge allows all intermediate
// subsequences to remain ascending, including those spanning multiple warps.
template<int R,int P>
DEV void exchange(uint (&keys)[R], uint* shared) {
    constexpr int D=(P+1)&P ? P : (P+1)/2;
    int t=threadIdx.x;
    if constexpr(D>=ROOT) {
        #pragma unroll
        for(int j=0;j<R;j++) {
            constexpr bool reverse=(P!=D);
            if((j&(D/ROOT))==0) {
                int other=j^(P/ROOT);
                uint a=keys[j],b=keys[other];
                if constexpr(reverse) {
                    __syncthreads();
                    shared[t]=b;
                    shared[t+ROOT]=a;
                    __syncthreads();
                    uint x=shared[t^(ROOT-1)], y=shared[(t^(ROOT-1))+ROOT];
                    keys[j]=a<x?a:x;
                    keys[other]=b>y?b:y;
                } else {
                    keys[j]=a<b?a:b;
                    keys[other]=a<b?b:a;
                }
            }
        }
    } else {
        if constexpr(D>=32) {
            __syncthreads();
            #pragma unroll
            for(int j=0;j<R;j++) shared[j*ROOT+t]=keys[j];
            __syncthreads();
        }
        #pragma unroll
        for(int j=0;j<R;j++) {
            uint a=keys[j],b;
            if constexpr(D<32) b=__shfl_xor_sync(ALL,a,P);
            else b=shared[j*ROOT+(t^P)];
            keys[j]=(t&D)?max(a,b):min(a,b);
        }
    }
}

template<int R,int D>
DEV void down(uint (&a)[R],uint* shared) {
    if constexpr(D>0) {
        exchange<R,D>(a,shared);
        down<R,D/2>(a,shared);
    }
}
template<int R,int D>
DEV void ascend(uint (&a)[R],uint* shared) {
    if constexpr(D<ROOT*R) {
        exchange<R,2*D-1>(a,shared);
        down<R,D/2>(a,shared);
        ascend<R,D*2>(a,shared);
    }
}
// Use one register per sort key. Resolve ties against the original
// unique keys after sorting by the depth component.
template<int R>
DEV void sortSegment(int n,u64 *keys,uint *shared,u64 *original) {
    uint a[R];
    constexpr uint mask=R*ROOT-1;
    int t=threadIdx.x;
    #pragma unroll
    for(int i=0;i<R;++i) {
        int at=t+i*ROOT;
        u64 v=at<n ? keys[at] : ~0ull;
        original[at]=v;
        a[i]=at<n ? uint(v>>ID_BITS)*(R*ROOT)+at : ~0u;
    }
    ascend<R,1>(a,shared);
    __syncthreads();
    #pragma unroll
    for(int i=0;i<R;i++) shared[t+i*ROOT]=a[i];
    __syncthreads();
    #pragma unroll 1
    for(int i=0;i<R;i++) {
        int idx=t+i*ROOT;
        if(idx>=n) break;
        uint v=shared[idx],key=v&~mask;
        u64 mine=original[v&mask];
        int pos=idx;
        for(int j=idx-1;j>=0 && (shared[j]&~mask)==key;--j)
            pos-=original[shared[j]&mask]>mine;
        for(int j=idx+1;j<n && (shared[j]&~mask)==key;++j)
            pos+=original[shared[j]&mask]<mine;
        keys[pos]=mine;
    }
    __syncthreads();
}

constexpr int CHUNK=1024;
__global__ void sortTiles(Scratch s,int stride, int ntiles) {
    __shared__ uint shared[CHUNK];
    __shared__ u64 original[CHUNK];
    int tile=blockIdx.x;
    int n=s.ranges[tile].x;
    int begin=n>stride ? spillTile(s,tile,ntiles,n) : tile*stride;
    // Issue the longer lists first in the blending pass.
    if(threadIdx.x==0) {
        int bucket=3-min(3,n/400);
        int pos=atomicAdd(s.counts+TILE_BUCKETS+bucket,1);
        s.temp[65536*(1+bucket)+pos]=tile;
        s.ranges[tile].y=begin;
    }
    if(n>CHUNK && threadIdx.x==0) {
        int id=atomicAdd(s.counts+MERGES,1);
        s.temp[id]=tile;
    }
    for(int start=0;start<n;start+=CHUNK) {
        int size=min(CHUNK,n-start);
        u64* keys=s.keys+begin+start;
        if(size<=128) sortSegment<1>(size,keys,shared,original);
        else if(size<=256) sortSegment<2>(size,keys,shared,original);
        else if(size<=512) sortSegment<4>(size,keys,shared,original);
        else sortSegment<8>(size,keys,shared,original);
    }
}

__global__ void mergeTiles(Scratch s) {
    __shared__ u64 sorted[4*CHUNK];
    for(int k=blockIdx.x;k<s.counts[MERGES];k+=gridDim.x) {
        int tile=s.temp[k];
        int n=s.ranges[tile].x;
        u64 *src=s.keys+s.ranges[tile].y,*dst=s.sorted+s.ranges[tile].y;
        // Most dense tiles contain two to four runs. Compute each key's
        // rank across all the other runs, without global intermediate writes.
        int t=threadIdx.x;
        if(n<=4*CHUNK) {
            int end=(n+CHUNK-1)&~(CHUNK-1);
            for(int i=t;i<end;i+=blockDim.x) sorted[i]=i<n ? src[i] : ~0ull;
            __syncthreads();
            #pragma unroll 2
            for(int i=t;i<n;i+=blockDim.x) {
                u64 v=sorted[i];
                int rank=i&(CHUNK-1);
                for(int base=0;base<end;base+=CHUNK) {
                    if((i&~(CHUNK-1))==base) continue;
                    int low=0;
                    #pragma unroll
                    for(int j=CHUNK/2;j>0;j/=2)
                        if(sorted[base+low+j-1]<v) low+=j;
                    rank+=low+(sorted[base+low]<v);
                }
                src[rank]=v;
            }
            __syncthreads();
            continue;
        }
        // Larger lists continue as a conventional merge tree.
        u64 *swap;
        for(int d=CHUNK;d<n;d*=2) {
            for(int i=t;i<n;i+=blockDim.x) {
                int block=i/d;
                int lo=min(n,(block^1)*d),hi=min(n,(block^1)*d+d);
                int rank=i-(block&1)*d-lo;
                u64 v=src[i];
                while(lo<hi) {
                    int mid=(lo+hi)/2;
                    if(src[mid]<v) lo=mid+1;
                    else hi=mid;
                }
                dst[rank+lo]=v;
            }
            __syncthreads();
            swap=src;src=dst;dst=swap;
        }
        if(src!=s.keys+s.ranges[tile].y) {
            for(int i=t;i<n;i+=blockDim.x) dst[i]=src[i];
        }
    }
}

constexpr int NBLEND=128;
constexpr int BATCH=128;
__global__ void __launch_bounds__(NBLEND)
blend(Camera c, const uint2 *__restrict__ interval, const u64 *__restrict__ sorted,
      const uint4 *__restrict__ splats,float *__restrict__ image, const int *queue, const int *size) {
    int t=threadIdx.x;
    int warp=t/32;
    int index=blockIdx.x;
    int pos=index;
    int offset=0;
    #pragma unroll
    for(int j=0;j<3;++j) {
        offset+=size[j];
        if(index>=offset) pos=index-offset+65536*(j+1);
    }
    int tile=queue[pos];
    int left=(tile%c.nx)*TX,top=(tile/c.nx)*TY;
    int x=left+(warp%2)*8+(t%4)*2;
    int y=top+(warp/2)*8+(t%32/4);

    int off=interval[tile].y;
    uint2 span={unsigned(off),off+interval[tile].x};
    half2 r=__float2half2_rn(0.f),g=r,b=r,tr=__float2half2_rn(1.f);
    // Shift the conic into tile coordinates before rounding to FP16.
    __shared__ uint4 packed[BATCH];
    __shared__ uint blue[BATCH];
    half2 px=__floats2half2_rn(left+7.5f-x,left+6.5f-x);
    half2 py=__float2half2_rn(top+7.5f-y);
    __shared__ uint masks[4][BATCH/32];
    bool done=false;
    for(int base=span.x;base<span.y;base+=BATCH) {
        if(__syncthreads_and(done)) break;
        bool valid=base+t<span.y;
        Splat a={};
        if(valid) {
            int i=sorted[base+t]&ID_MASK;
            uint4 f=splats[i];
            a=unpack(f);
            float4 p=a.pos,q=a.conic;
            float dx=p.x-left-7.5f,dy=p.y-top-7.5f;
            float ax=__low2float(decode(f.y)),by=__high2float(decode(f.y)),cy=__high2float(decode(f.z));
            packed[t]={f.y,encode(__floats2half2_rn(cy,p.z)),
                       encode(__floats2half2_rn(ax*dx+by*dy,cy*dy)),__float_as_uint(q.w)};
            blue[t]=encode(__float2half2_rn(p.w));
        }
        float4 q=a.conic,p=a.pos;
        #pragma unroll
        for(int j=0;j<4;j++) {
            float px=left+8*(j&1)-p.x,py=top+8*(j/2)-p.y;
            float dx=fminf(fmaxf(0.f,px),px+7);
            float dy=fminf(fmaxf(0.f,py),py+7);
            float vx=fminf(fmaxf(-.5f*q.y*dy/q.x,px),px+7);
            float vy=fminf(fmaxf(-.5f*q.y*dx/q.z,py),py+7);
            float ex=q.x*dx*dx+vy*(q.y*dx+q.z*vy);
            float ey=q.z*dy*dy+vx*(q.y*dy+q.x*vx);
            bool hit=fmaxf(ex,ey)+p.z>=-6.62f;
            uint m=__ballot_sync(ALL,valid && hit);
            if(t%32==0) masks[j][warp]=m;
        }
        __syncthreads();
        if(!done) {
            for(int j=0;j<BATCH/32;++j) {
                uint active=masks[warp][j];
                int remaining=__popc(active);
                for(;remaining>=2;remaining-=2) {
                    #pragma unroll
                    for(int u=0;u<2;u++) {
                        int k=j*32+__ffs(active)-1;
                        active&=active-1;
                        uint4 e=packed[k];
                        half2 kx=decode(e.x),ky=decode(e.y),offset=decode(e.z);
                        half2 v=__hfma2(__low2half2(kx),px,__hfma2(__high2half2(kx),py,__low2half2(offset)));
                        half2 w=__hfma2(__low2half2(ky),py,__high2half2(offset));
                        half2 lp=__hfma2(v,__hneg2(v),__hfma2(w,__hneg2(w),__high2half2(ky)));
                        uint result;
                        asm("ex2.approx.f16x2 %0,%1;":"=r"(result):"r"(encode(lp)));
                        half2 alpha=decode(result);
                        alpha=__hmul2(alpha,__hge2(lp,__float2half2_rn(-7.75f)));
                        half2 wt=__hmul2(tr,alpha);
                        half2 rg=decode(e.w);
                        r=__hfma2(wt,__low2half2(rg),r);
                        g=__hfma2(wt,__high2half2(rg),g);
                        b=__hfma2(wt,decode(blue[k]),b);
                        tr=__hsub2(tr,wt);
                    }
                }
                if(active) {
                    int k=j*32+__ffs(active)-1;
                    active&=active-1;
                    uint4 e=packed[k];
                    half2 kx=decode(e.x),ky=decode(e.y),offset=decode(e.z);
                    half2 v=__hfma2(__low2half2(kx),px,__hfma2(__high2half2(kx),py,__low2half2(offset)));
                    half2 w=__hfma2(__low2half2(ky),py,__high2half2(offset));
                    half2 lp=__hfma2(v,__hneg2(v),__hfma2(w,__hneg2(w),__high2half2(ky)));
                    uint result;
                    asm("ex2.approx.f16x2 %0,%1;":"=r"(result):"r"(encode(lp)));
                    half2 alpha=decode(result);
                    alpha=__hmul2(alpha,__hge2(lp,__float2half2_rn(-7.75f)));
                    half2 wt=__hmul2(tr,alpha);
                    half2 rg=decode(e.w);
                    r=__hfma2(wt,__low2half2(rg),r);
                    g=__hfma2(wt,__high2half2(rg),g);
                    b=__hfma2(wt,decode(blue[k]),b);
                    tr=__hsub2(tr,wt);
                }
                if(__all_sync(ALL,__hblt2(tr,__float2half2_rn(T_END)))) {
                    done=true;
                    break;
                }
            }
        }
    }
    if(x<c.width && y<c.height) {
        int idx=y*c.width+x, stride=c.width*c.height;
        float2 c0=__half22float2(r),c1=__half22float2(g),c2=__half22float2(b),rem=__half22float2(tr);
        c0={c0.x+rem.x*c.bg[0],c0.y+rem.y*c.bg[0]};
        c1={c1.x+rem.x*c.bg[1],c1.y+rem.y*c.bg[1]};
        c2={c2.x+rem.x*c.bg[2],c2.y+rem.y*c.bg[2]};
        if(!(c.width&1)) {
            *reinterpret_cast<float2*>(image+idx)=c0;
            *reinterpret_cast<float2*>(image+idx+stride)=c1;
            *reinterpret_cast<float2*>(image+idx+stride*2)=c2;
        } else {
            image[idx]=c0.x;
            image[idx+stride]=c1.x;
            image[idx+2*stride]=c2.x;
            if(x+1<c.width) {
                image[idx+1]=c0.y;
                image[idx+stride+1]=c1.y;
                image[idx+2*stride+1]=c2.y;
            }
        }
    }
}

#define CHECK(call) do { cudaError_t err=call; if(err!=cudaSuccess) { \
    fprintf(stderr,"CUDA %s at %d\n",cudaGetErrorString(err),__LINE__); return -int(err); } } while(0)
extern "C" int render(cudaStream_t stream,void **params, void **scratch, int capacity, int n,
                      const float *view, const float *proj, const float *center, const float *bg,
                      float tx,float ty, float scale,int width,int height,float *image) {
    Model m={(Anchor*)params[0],(Geometry*)params[1],(float3*)params[2],(float4*)params[3],
             (uint4*)params[4],(uint4*)params[5],(uint4*)params[6],(float2*)params[7],n};
    Scratch s={(int*)scratch[0],(Visible*)scratch[1],(uint4*)scratch[2],
               (BigRect*)scratch[3],(u64*)scratch[4],(u64*)scratch[5],(uint2*)scratch[6],
               (int*)scratch[7],capacity,capacity};
    Camera c={view,proj,center,bg,tx,ty,width/(2*tx),height/(2*ty),scale,width,height,
              (width+TX-1)/TX,(height+TY-1)/TY};
    int ntiles=c.nx*c.ny;
    if(ntiles>65536 || ntiles<=0) return -int(cudaErrorInvalidValue);
    s.capacity=((capacity*5/8)/ntiles)&~31;
    CHECK(cudaMemsetAsync(s.counts,0,64,stream));
    CHECK(cudaMemsetAsync(s.ranges,0,ntiles*sizeof(uint2),stream));
    filter<<<(n+255)/256,256,0,stream>>>(c,m,s);
    network<<<(n*2+NNET-1)/NNET,NNET,0,stream>>>(c,m,s);

    expand<<<1024,128,0,stream>>>(c,s);
    giants<<<2048,128,0,stream>>>(c,s);
    sortTiles<<<ntiles,ROOT,0,stream>>>(s,s.capacity,ntiles);
    mergeTiles<<<512,512,0,stream>>>(s);
    blend<<<ntiles,NBLEND,0,stream>>>(c,s.ranges,s.keys,s.splats,image,s.temp+65536,s.counts+TILE_BUCKETS);
    CHECK(cudaGetLastError());
    return 0;
}

