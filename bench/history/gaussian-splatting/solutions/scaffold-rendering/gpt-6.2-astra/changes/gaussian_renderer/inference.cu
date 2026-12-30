/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <algorithm>
#include "auxiliary.h"

// Optional CUDA-event timings for development profiles.
#ifdef SCAFFOLD_PROFILE
struct Profile {
    cudaEvent_t marks[9];
    int frames=0,visible=0,pairs=0;
    double total[8]={},sum_visible=0,sum_pairs=0;
    bool recorded=false;
    Profile() { for (auto& e:marks) cudaEventCreate(&e); }
};
static Profile& profile() { static Profile p; return p; }
static void mark(int index, cudaStream_t stream) {
    auto& p=profile();
    if (index==0 && p.recorded) {
        cudaEventSynchronize(p.marks[8]);
        ++p.frames;
        for (int j=0;j<8;++j) {
            float ms=0; cudaEventElapsedTime(&ms,p.marks[j],p.marks[j+1]);
            p.total[j]+=ms;
        }
        p.sum_visible+=p.visible; p.sum_pairs+=p.pairs;
        if (p.frames%8==0) {
            printf("CUDA profile %d anchors %.0f tile pairs %.0f, ms [filter select hidden scan gaps duplicate sort blend]",p.frames,p.sum_visible/p.frames,p.sum_pairs/p.frames);
            for (double t:p.total) printf(" %.3f",t/p.frames);
            printf("\n"); fflush(stdout);
        }
    }
    cudaEventRecord(p.marks[index],stream);
    if (index==8) p.recorded=true;
}
#else
static inline void mark(int, cudaStream_t) {}
#endif

__device__ inline float dot3(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

__device__ inline void computeCov3D(float3 s, float mod, float4 q, float* cov) {
    float r=q.x, x=q.y, y=q.z, z=q.w;
    s.x *= mod; s.y *= mod; s.z *= mod;
    float3 a = {s.x*(1.f-2.f*(y*y+z*z)), s.y*2.f*(x*y-r*z), s.z*2.f*(x*z+r*y)};
    float3 b = {s.x*2.f*(x*y+r*z), s.y*(1.f-2.f*(x*x+z*z)), s.z*2.f*(y*z-r*x)};
    float3 c = {s.x*2.f*(x*z-r*y), s.y*2.f*(y*z+r*x), s.z*(1.f-2.f*(x*x+y*y))};
    cov[0]=dot3(a,a); cov[1]=dot3(a,b); cov[2]=dot3(a,c);
    cov[3]=dot3(b,b); cov[4]=dot3(b,c); cov[5]=dot3(c,c);
}

__device__ inline float3 computeCov2D(float3 mean, float fx, float fy, float tx, float ty,
                                      const float* v, const float* view) {
    float3 p = transformPoint4x3(mean, view);
    float invz = 1.f/p.z;
    float x = fminf(1.3f*tx, fmaxf(-1.3f*tx, p.x*invz));
    float y = fminf(1.3f*ty, fmaxf(-1.3f*ty, p.y*invz));
    float3 u={(view[0]-x*view[2])*fx*invz,(view[4]-x*view[6])*fx*invz,(view[8]-x*view[10])*fx*invz};
    float3 w={(view[1]-y*view[2])*fy*invz,(view[5]-y*view[6])*fy*invz,(view[9]-y*view[10])*fy*invz};
    float3 vu={v[0]*u.x+v[1]*u.y+v[2]*u.z,v[1]*u.x+v[3]*u.y+v[4]*u.z,v[2]*u.x+v[4]*u.y+v[5]*u.z};
    float3 vw={v[0]*w.x+v[1]*w.y+v[2]*w.z,v[1]*w.x+v[3]*w.y+v[4]*w.z,v[2]*w.x+v[4]*w.y+v[5]*w.z};
    return {dot3(u,vu)+.3f, dot3(u,vw), dot3(w,vw)+.3f};
}

constexpr int TILE = 8;
constexpr float LOG2_E = 1.4426950408889634f;
constexpr float ALPHA_MIN = 1.5f/255.f;
constexpr float LOG2_MIN_ALPHA = -7.40939094f;
constexpr float STOP_T = .015f;

struct RasterArgs {
    const float3 *xyz, *rgb;
    const float *opacity;
    const float3 *scale;
    const float4 *rotation;
    const float *view, *proj, *background;
    int *radii;
    float *image;
    int n, width, height;
    float tanx, tany, modifier;
    const int* group_starts;
    int *group_counts,*group_offsets;
    int groups;
    int2 *runs;
    float depth_scale;
    int2* worklist;
    int groups_prepared;
};

struct DisplaySplat {
    float4 shape; // Negative half precision-matrix coefficients in base two, and log opacity.
    float4 pos_rg; // x, y, packed half-precision red/green, blue
};

struct SharedSplat {
    float4 shape, pos_rg;
    float blue;
};

struct TileBox {
    int minx, miny, maxx, maxy;
};

template<class T> T* take(char*& buffer, size_t count) {
    auto start = (reinterpret_cast<uintptr_t>(buffer) + 127) & ~uintptr_t(127);
    buffer = reinterpret_cast<char*>(start + count * sizeof(T));
    return reinterpret_cast<T*>(start);
}

struct Geometry {
    DisplaySplat *splats;
    TileBox *bounds;
    float4 *ellipse;
    uint32_t *depth, *counts, *offsets, *source_group;
    char *scan;
    size_t scan_bytes;
    Geometry(char*& buffer, int n) {
        splats = take<DisplaySplat>(buffer, n);
        bounds = take<TileBox>(buffer, n);
        ellipse = take<float4>(buffer,n);
        depth = take<uint32_t>(buffer, n);
        source_group = take<uint32_t>(buffer,n);
        counts = take<uint32_t>(buffer, n);
        offsets = take<uint32_t>(buffer, n);
        cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, counts, offsets, n);
        scan = take<char>(buffer, scan_bytes);
    }
};

struct Bins {
    uint32_t *keys_in, *keys;
    uint32_t *ids_in, *ids;
    uint2 *ranges;
    char *temp;
    size_t sort_bytes;
    Bins(char*& buffer, int count, int tiles) {
        keys_in = take<uint32_t>(buffer, count);
        keys = take<uint32_t>(buffer, count);
        ids_in = take<uint32_t>(buffer, count);
        ids = take<uint32_t>(buffer, count);
        ranges = take<uint2>(buffer, tiles);
        cub::DoubleBuffer<uint32_t> k(keys_in,keys),v(ids_in,ids);
        cub::DeviceRadixSort::SortPairs(nullptr,sort_bytes,k,v,count);
        temp = take<char>(buffer, sort_bytes);
    }
};

extern "C" size_t geometry_size(int n) {
    char* ptr = nullptr;
    Geometry layout(ptr, n);
    return reinterpret_cast<size_t>(ptr) + 128;
}
extern "C" size_t bins_size(int count, int tiles) {
    char* ptr = nullptr;
    Bins layout(ptr, count, tiles);
    return reinterpret_cast<size_t>(ptr) + 128;
}

__device__ inline int clamp_int(int v, int lo, int hi) { return max(lo, min(v, hi)); }

struct RowPair { int2 top, bottom; int lo, hi; };

__device__ inline int2 ellipse_row(int y, TileBox box, float2 p, float4 e) {
    if (y<box.miny || y>=box.maxy) return {box.maxx,box.minx};
    float low=8.f*y-p.y-.02f, high=low+7.04f;
    float a=fminf(high,fmaxf(low,-e.w));
    float b=fminf(high,fmaxf(low,e.w));
    float qa=1.f-a*a*e.y, qb=1.f-b*b*e.y;
    if (qa<-.0001f && qb<-.0001f && low*high>0.f) return {box.maxx,box.minx};
    float l=p.x+e.x*a-e.z*sqrtf(fmaxf(0.f,qa))-.03f;
    float h=p.x+e.x*b+e.z*sqrtf(fmaxf(0.f,qb))+.03f;
    return {max(box.minx,(int)floorf(l*.125f)),min(box.maxx,(int)floorf(h*.125f)+1)};
}

__device__ inline RowPair pair_rows(int y, TileBox box, float2 p, float4 e) {
    RowPair r;
    r.top=ellipse_row(2*y,box,p,e);
    r.bottom=ellipse_row(2*y+1,box,p,e);
    r.lo=min(r.top.x,r.bottom.x)/4;
    r.hi=(max(r.top.y,r.bottom.y)+3)/4;
    r.hi=max(r.lo,r.hi);
    return r;
}

__device__ bool project(const RasterArgs& a, int i, const float3 xyz, float opacity,
                        const float3 scale, const float4 rotation, const float3 color,
                        Geometry& g, int aux_id=-1) {
    float3 eye = transformPoint4x3(xyz, a.view);
    if (eye.z <= 0.2f || opacity < 1.0f / 255.0f) return false;
    float4 clip = transformPoint4x4(xyz, a.proj);
    float invw = 1.0f / (clip.w + 1e-7f);
    float2 p = {ndc2Pix(clip.x * invw, a.width), ndc2Pix(clip.y * invw, a.height)};
    // Project the three oriented axes directly into the two screen-space
    // Jacobian rows. This avoids constructing a world-space covariance tensor.
    float invz=1.f/eye.z;
    float tx=fminf(1.3f*a.tanx,fmaxf(-1.3f*a.tanx,eye.x*invz));
    float ty=fminf(1.3f*a.tany,fmaxf(-1.3f*a.tany,eye.y*invz));
    float fx=a.width*invz/(2.f*a.tanx),fy=a.height*invz/(2.f*a.tany);
    const float* m=a.view;
    float3 u={(m[0]-tx*m[2])*fx,(m[4]-tx*m[6])*fx,(m[8]-tx*m[10])*fx};
    float3 v={(m[1]-ty*m[2])*fy,(m[5]-ty*m[6])*fy,(m[9]-ty*m[10])*fy};
    float r=rotation.x,x=rotation.y,y=rotation.z,z=rotation.w;
    float3 r0={1-2*(y*y+z*z),2*(x*y+r*z),2*(x*z-r*y)};
    float3 r1={2*(x*y-r*z),1-2*(x*x+z*z),2*(y*z+r*x)};
    float3 r2={2*(x*z+r*y),2*(y*z-r*x),1-2*(x*x+y*y)};
    float3 sc={scale.x*a.modifier,scale.y*a.modifier,scale.z*a.modifier};
    float3 pu={dot3(r0,u)*sc.x,dot3(r1,u)*sc.y,dot3(r2,u)*sc.z};
    float3 pv={dot3(r0,v)*sc.x,dot3(r1,v)*sc.y,dot3(r2,v)*sc.z};
    float3 cov={dot3(pu,pu)+.3f,dot3(pu,pv),dot3(pv,pv)+.3f};
    float det = cov.x * cov.z - cov.y * cov.y;
    if (!(det > 0.f)) return false;
    float mid = .5f * (cov.x + cov.z);
    float radius = ceilf(3.f * sqrtf(mid + sqrtf(fmaxf(.1f, mid*mid - det))));
    int bx = (a.width+TILE-1)/TILE, by = (a.height+TILE-1)/TILE;
    // Intersect the reference's coarse 16-pixel support with the alpha cutoff ellipse.
    opacity += ALPHA_MIN - 1.f/255.f;
    float bound = fmaxf(0.f, 2.f * __logf(opacity / ALPHA_MIN));
    float rx = sqrtf(bound * cov.x) + 0.01f;
    float ry = sqrtf(bound * cov.z) + 0.01f;
    TileBox box = {
        clamp_int(max((int)((p.x-rx)/TILE), (16/TILE)*(int)((p.x-radius)/16)), 0, bx),
        clamp_int(max((int)((p.y-ry)/TILE), (16/TILE)*(int)((p.y-radius)/16)), 0, by),
        clamp_int(min((int)((p.x+rx)/TILE)+1, (16/TILE)*(int)((p.x+radius+15)/16)), 0, bx),
        clamp_int(min((int)((p.y+ry)/TILE)+1, (16/TILE)*(int)((p.y+radius+15)/16)), 0, by),
    };
    if (box.minx >= box.maxx || box.miny >= box.maxy) return false;
    float invdet = LOG2_E / det;
    g.splats[i] = {{-.5f*cov.z*invdet, cov.y*invdet, -.5f*cov.x*invdet, __log2f(opacity)},
                   {p.x, p.y, __uint_as_float((unsigned(__half_as_ushort(__float2half_rn(color.x))) | (unsigned(__half_as_ushort(__float2half_rn(color.y)))<<16))), color.z}};
    g.bounds[i] = box;
    int nx=(box.maxx+3)/4-box.minx/4, ny=(box.maxy+1)/2-box.miny/2;
    int count=nx*ny;
    bool tight=count>=9 && nx>1 && ny>1;
    if (tight) {
        float4 e={cov.y/cov.z,1.f/fmaxf(1e-20f,bound*cov.z),
                  sqrtf(fmaxf(0.f,bound*det/cov.z)),cov.y*sqrtf(bound/cov.x)};
        g.ellipse[i]=e;
        count=0;
        for (int y=box.miny/2;y<(box.maxy+1)/2;++y) {
            RowPair r=pair_rows(y,box,p,e);
            count+=r.hi-r.lo;
        }
    }
    float depth_scale=a.depth_scale>0.f ? a.depth_scale : 1.f;
    unsigned code=__float2uint_rz(2147483520.f*(eye.z/(eye.z+depth_scale)));
    g.depth[i]=code | (unsigned(tight)<<31);
    g.counts[i] = count;
    a.radii[aux_id<0 ? i : aux_id] = (int)radius;
    return true;
}

__global__ void prep(RasterArgs a, Geometry g) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= a.n) return;
    g.counts[i] = 0;
    a.radii[i] = 0;
    project(a, i, a.xyz[i], a.opacity[i], a.scale[i], a.rotation[i], a.rgb[i], g);
}

// Use the available low key bits for a monotone floating-point depth code.
__device__ inline unsigned depth_code(unsigned z, int depth_bits) {
    return z>>(31-depth_bits);
}

__device__ inline unsigned span_bits(int start,int lo,int hi) {
    int left=clamp_int(lo-start,0,4),right=clamp_int(hi-start,0,4);
    return ((1u<<right)-1u) & ~((1u<<left)-1u);
}
__device__ inline unsigned children(int x,int y,TileBox box) {
    int v=2*y;
    unsigned mx=span_bits(4*x,box.minx,box.maxx);
    return ((v>=box.miny && v<box.maxy)?mx:0) | ((v+1>=box.miny && v+1<box.maxy)?mx<<4:0);
}
__device__ inline unsigned row_children(int x,RowPair r) {
    return span_bits(4*x,r.top.x,r.top.y) | (span_bits(4*x,r.bottom.x,r.bottom.y)<<4);
}
__device__ inline unsigned tile_entry(int n,unsigned idx,unsigned mask) {
    return n<=0x1000000 ? ((idx<<8)|mask) : idx;
}

template<bool Grouped>
__global__ void duplicate(RasterArgs a,int num_splats,int tiles_x,int depth_bits,Geometry g,uint32_t* keys,uint32_t* ids) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned count=i<num_splats ? g.counts[i] : 0;
    int block_start=0;
    if constexpr (Grouped) {
        if (count) {
            int group=g.source_group[i];
            block_start=a.group_offsets[group]-a.group_counts[group];
        }
    }
    TileBox box={};
    int start=0,w=0;
    unsigned z=0;
    bool tight=false;
    if (count) {
        box=g.bounds[i];
        start=block_start+g.offsets[i]-count;
        unsigned depth=g.depth[i]; tight=depth>>31;
        z=depth_code(depth & 0x7fffffffu,depth_bits);
        w=(box.maxx+3)/4-box.minx/4;
    }
    if (count<=16 && !tight) {
        int off=start;
        for (int y=box.miny/2; y<(box.maxy+1)/2; ++y)
            for (int x=box.minx/4; x<(box.maxx+3)/4; ++x) {
                keys[off]=((y*tiles_x+x)<<depth_bits)|z;
                ids[off++]=tile_entry(a.n,i,children(x,y,box));
            }
    }
    int lane=threadIdx.x&31;
    unsigned large=__ballot_sync(0xffffffff,count>16 && !tight);
    while (large) {
        int src=__ffs(large)-1;
        int length=__shfl_sync(0xffffffff,count,src);
        int base=__shfl_sync(0xffffffff,start,src);
        int width=__shfl_sync(0xffffffff,w,src);
        TileBox b={__shfl_sync(0xffffffff,box.minx,src),__shfl_sync(0xffffffff,box.miny,src),
                   __shfl_sync(0xffffffff,box.maxx,src),__shfl_sync(0xffffffff,box.maxy,src)};
        unsigned depth=__shfl_sync(0xffffffff,z,src);
        unsigned id=unsigned(__shfl_sync(0xffffffff,i,src));
        for (int j=lane;j<length;j+=32) {
            int dy=j/width, y=b.miny/2+dy, x=b.minx/4+j-dy*width;
            keys[base+j]=(unsigned(y*tiles_x+x)<<depth_bits)|depth;
            ids[base+j]=tile_entry(a.n,id,children(x,y,b));
        }
        large&=large-1;
    }
    unsigned shaped=__ballot_sync(0xffffffff,tight);
    while (shaped) {
        int src=__ffs(shaped)-1;
        int index=__shfl_sync(0xffffffff,i,src);
        TileBox b=g.bounds[index];
        float4 coeff=g.ellipse[index];
        float4 xy=g.splats[index].pos_rg;
        unsigned depth=__shfl_sync(0xffffffff,z,src);
        int off=__shfl_sync(0xffffffff,start,src);
        for (int y=b.miny/2;y<(b.maxy+1)/2;y+=32) {
            int row=y+lane;
            RowPair r={};
            if (row<(b.maxy+1)/2) r=pair_rows(row,b,{xy.x,xy.y},coeff);
            int len=r.hi-r.lo, scan=len;
            #pragma unroll
            for (int d=1;d<32;d*=2) {
                int v=__shfl_up_sync(0xffffffff,scan,d);
                if (lane>=d) scan+=v;
            }
            int dst=off+scan-len;
            for (int x=r.lo;x<r.hi;++x) {
                keys[dst]=(unsigned(row*tiles_x+x)<<depth_bits)|depth;
                ids[dst++]=tile_entry(a.n,index,row_children(x,r));
            }
            off+=__shfl_sync(0xffffffff,scan,31);
        }
        shaped&=shaped-1;
    }
}

__global__ void find_ranges(int count,int bits,const unsigned* keys,uint2* ranges,int tiles) {
    int lane=threadIdx.x&31;
    int tile=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (tile>tiles) return;
    int low=0,high=count;
    if (tile==0) high=0;
    else if (tile==tiles) low=count;
    unsigned target=unsigned(tile)<<bits;
    while (high>low) {
        int stride=(high-low+31)/32;
        int pos=low+(lane+1)*stride-1;
        bool before=pos<high && keys[pos]<target;
        unsigned mask=__ballot_sync(0xffffffff,before);
        int num=__popc(mask);
        low+=num*stride;
        if (stride==1) break;
        high=min(high,low+stride);
    }
    if (!lane) {
        if (tile>0) ranges[tile-1].y=low;
        if (tile<tiles) ranges[tile].x=low;
    }
}

__device__ inline float max_tile_power(DisplaySplat s,int x,int y) {
    // The maximum lies at the center, on an edge, or at a corner.
    float lx=s.pos_rg.x-(x+7),hx=s.pos_rg.x-x,ly=s.pos_rg.y-(y+3),hy=s.pos_rg.y-y;
    float dx=fminf(hx,fmaxf(lx,0.f)),dy=fminf(hy,fmaxf(ly,0.f));
    float ax=s.shape.x,b=s.shape.y,ay=s.shape.z;
    float yedge=fminf(hy,fmaxf(ly,-.5f*b*dx/ay)),xedge=fminf(hx,fmaxf(lx,-.5f*b*dy/ax));
    float q0=ax*dx*dx + (ay*yedge+b*dx)*yedge;
    float q1=ay*dy*dy + (ax*xedge+b*dy)*xedge;
    return fmaxf(q0,q1)+s.shape.w;
}

__global__ void blend(RasterArgs a,const DisplaySplat* __restrict__ splats,
                      const uint2* __restrict__ ranges,const uint32_t* __restrict__ ids,
                      int tiles_x,int tiles,const TileBox* bounds) {
    constexpr int WARPS=8;
    __shared__ SharedSplat batch[WARPS][32];
    int tile=blockIdx.x/2, half_row=blockIdx.x%2;
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int x0=(tile%tiles_x)*32+(warp%4)*8;
    int y0=(tile/tiles_x)*16+(warp/4)*8+half_row*4;
    int x=x0+lane%8,y=y0+lane/8;
    uint2 range=ranges[tile];
    float3 C={}; float T=1.f; bool early=false;
    for (int base=range.x;base<(int)range.y;base+=32) {
        if (__all_sync(0xffffffff,T<STOP_T)) { early=true; break; }
        unsigned entry=base+lane<range.y ? ids[base+lane] : 0;
        unsigned index=entry>>8;
        bool active=entry&(1u<<warp);
        if (a.n>0x1000000) {
            index=entry;
            active=base+lane<range.y && (children(tile%tiles_x,tile/tiles_x,bounds[index]) & (1u<<warp));
        }
        DisplaySplat packed;
        if (active) {
            packed=splats[index];
            active=max_tile_power(packed,x0,y0)>=LOG2_MIN_ALPHA-.005f;
        }
        unsigned mask=__ballot_sync(0xffffffff,active);
        if (active) {
            int rank=__popc(mask & ((1u<<lane)-1));
            unsigned raw=__float_as_uint(packed.pos_rg.z);
            float r=__half2float(__ushort_as_half(raw)),g=__half2float(__ushort_as_half(raw>>16));
            batch[warp][rank]={packed.shape,{packed.pos_rg.x,packed.pos_rg.y,r,g},packed.pos_rg.w};
        }
        __syncwarp();
        for (int j=0;j<__popc(mask);++j) {
            SharedSplat s=batch[warp][j];
            float dx=s.pos_rg.x-x,dy=s.pos_rg.y-y;
            float p=s.shape.w+s.shape.x*dx*dx+(s.shape.z*dy+s.shape.y*dx)*dy;
            float alpha=p>=LOG2_MIN_ALPHA ? fminf(.99f,exp2f(p)) : 0.f;
            float weight=alpha*T;
            C.x+=weight*s.pos_rg.z; C.y+=weight*s.pos_rg.w; C.z+=weight*s.blue;
            T-=weight;
        }
        __syncwarp();
    }
    if (x<a.width && y<a.height) {
        int dst=y*a.width+x,plane=a.width*a.height;
        float norm=early ? 1.f/(1.f-T) : 1.f;
        float bg=early ? 0.f : T;
        a.image[dst]=C.x*norm+bg*a.background[0];
        a.image[dst+plane]=C.y*norm+bg*a.background[1];
        a.image[dst+2*plane]=C.z*norm+bg*a.background[2];
    }
}

extern "C" int prepare_image(const RasterArgs* args, char* geometry, cudaStream_t stream) {
    int n = args->n;
    if (!n) return 0;
    Geometry g(geometry, n);
    prep<<<(n+127)/128,128,0,stream>>>(*args, g);
    cub::DeviceScan::InclusiveSum(g.scan, g.scan_bytes, g.counts, g.offsets, n, stream);
    int count = 0;
    cudaMemcpyAsync(&count, g.offsets+n-1, sizeof(count), cudaMemcpyDeviceToHost, stream);
    cudaError_t error = cudaStreamSynchronize(stream);
    return error == cudaSuccess ? count : -int(error);
}

static int raster_impl(const RasterArgs* args,int count,int num_splats,Geometry& g,Bins& b,cudaStream_t stream) {
    int n = args->n;
    int bx=(args->width+31)/32, by=(args->height+15)/16;
    int tiles = bx*by;
    mark(5,stream);
    cub::DoubleBuffer<uint32_t> keys(b.keys_in,b.keys), ids(b.ids_in,b.ids);
    if (count) {
        int tile_bits=1;
        while ((1u<<tile_bits)<static_cast<unsigned>(tiles)) ++tile_bits;
        int bits=min(31-tile_bits,max(14,24-tile_bits));
        if (args->groups)
            duplicate<true><<<(num_splats+127)/128,128,0,stream>>>(*args,num_splats,bx,bits,g,b.keys_in,b.ids_in);
        else
            duplicate<false><<<(n+127)/128,128,0,stream>>>(*args,n,bx,bits,g,b.keys_in,b.ids_in);
        mark(6,stream);
        size_t temp_bytes=b.sort_bytes;
        cub::DeviceRadixSort::SortPairs(b.temp,temp_bytes,keys,ids,count,0,bits+tile_bits,stream);
        find_ranges<<<(tiles+8)/8,256,0,stream>>>(count,bits,keys.Current(),b.ranges,tiles);
    } else cudaMemsetAsync(b.ranges,0,sizeof(uint2)*tiles,stream);
    mark(7,stream);
    blend<<<2*tiles,256,0,stream>>>(*args,g.splats,b.ranges,ids.Current(),bx,tiles,g.bounds);
    mark(8,stream);
    return int(cudaGetLastError());
}

extern "C" int raster_image(const RasterArgs* args,int count,char* geometry,char* bins,cudaStream_t stream) {
    int tiles=((args->width+31)/32)*((args->height+15)/16);
    Geometry g(geometry,args->n);
    Bins b(bins,count,tiles);
    return raster_impl(args,count,args->n,g,b,stream);
}

extern "C" Geometry* bind_geometry(char* buffer,int n) { return new Geometry(buffer,n); }
extern "C" Bins* bind_bins(char* buffer,int count,int tiles) { return new Bins(buffer,count,tiles); }
extern "C" void free_geometry(Geometry* g) { delete g; }
extern "C" void free_bins(Bins* b) { delete b; }

#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

struct NeuralArgs {
    const float3 *anchors;
    const float3 *centers;
    const float3 *scale;
    const half *hidden;
    const float4 *direction_weights;
    const half *output_weights;
    const float *output_bias;
    const int *indices;
    const float *eye;
    const float *appearance_bias;
    const int *anchors_in_group;
    const bool *visible;
    int num_anchors;
    const half2* direction_pairs;
};

// A block computes three two-layer heads for sixteen visible anchors. Static
// feature contributions already reside in hidden; only the view term is added.
template<bool Grouped>
__device__ void neural_group(RasterArgs a, NeuralArgs m, Geometry g,int group,unsigned group_mask) {
    constexpr int A = 16, H = 32, O = 128, K = 10;
    __shared__ __align__(32) half activation[3][A][H];
    __shared__ __align__(32) float prediction[A][O];
    __shared__ int anchor_ids[A];
    __shared__ int group_meta[A];
    __shared__ typename cub::BlockScan<int,256>::TempStorage scan_storage;
    __shared__ bool enabled[A];
    __shared__ float4 directions[A];
    int tid = threadIdx.x, warp = tid/32;
    int start = group*A;
    int visible = Grouped ? m.num_anchors : a.n/K;
    if constexpr (Grouped) {
        if (tid<A) {
            int row=start+tid;
            group_meta[tid]=row<visible ? m.anchors_in_group[row] : 0;
            enabled[tid]=(group_mask>>tid)&1;
        }
    }
    if (tid < A) {
        int id = start+tid < visible ? ((!Grouped && m.indices) ? m.indices[start+tid] : start+tid) : 0;
        anchor_ids[tid] = id;
        float3 p = m.anchors[id];
        float dx = p.x-m.eye[0], dy = p.y-m.eye[1], dz = p.z-m.eye[2];
        float inv = rsqrtf(dx*dx+dy*dy+dz*dz);
        directions[tid] = {dx*inv,dy*inv,dz*inv,1.f/inv};
    }
    __syncthreads();
    if (m.direction_pairs) {
        for (int j=tid;j<A*3*(H/2);j+=blockDim.x) {
            int row=j/(3*H/2),c=j%(3*H/2),head=c/(H/2),unit=c%(H/2);
            const half2* w=m.direction_pairs+head*3*(H/2)+unit;
            float4 d=directions[row];
            half2 v=reinterpret_cast<const half2*>(m.hidden)[anchor_ids[row]*3*(H/2)+c];
            v=__hfma2(w[0],__float2half2_rn(d.x),v);
            v=__hfma2(w[H/2],__float2half2_rn(d.y),v);
            v=__hfma2(w[H],__float2half2_rn(d.z),v);
            reinterpret_cast<half2*>(&activation[head][row][0])[unit]=__hmax2(v,__float2half2_rn(0.f));
        }
    } else {
    for (int j=tid; j<A*3*H; j+=blockDim.x) {
        int row = j/(3*H), col = j%(3*H), head=col/H;
        float4 w=m.direction_weights[col], d=directions[row];
        float s=__half2float(m.hidden[anchor_ids[row]*3*H+col]);
        if (head==1 && m.appearance_bias) s += m.appearance_bias[col%H];
        float h = s + w.x*d.x + w.y*d.y + w.z*d.z + w.w*d.w;
        activation[head][row][col%H] = __float2half_rn(fmaxf(0.f,h));
    }
    }
    __syncthreads();
    for (int tile=warp; tile<O/16; tile+=blockDim.x/32) {
        int head = tile == 0 ? 0 : (tile <= 2 ? 1 : 2);
        wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> x;
        wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> w;
        wmma::fragment<wmma::accumulator,16,16,16,float> out;
        wmma::fill_fragment(out, 0.f);
        #pragma unroll
        for (int h=0; h<H; h+=16) {
            wmma::load_matrix_sync(x, &activation[head][0][h], H);
            wmma::load_matrix_sync(w, m.output_weights + tile*16*H + h, H);
            wmma::mma_sync(out,x,w,out);
        }
        wmma::store_matrix_sync(&prediction[0][tile*16], out, O, wmma::mem_row_major);
    }
    __syncthreads();
    int j=tid, row=j/K, slot=j%K, aux=-1;
    float op=0.f;
    bool live=false;
    if (j<A*K && start+row<visible) {
        if constexpr (Grouped) {
            if (enabled[row]) aux=group_meta[row]*K+slot;
        } else aux=start*K+j;
        if (aux>=0) {
            op=tanhf(prediction[row][slot]+m.output_bias[slot]);
            a.radii[aux] = op>0 ? 0 : -1;
            live=op>=1.f/255.f;
        }
    }
    int i=aux;
    __shared__ int live_base;
    if constexpr (Grouped) {
        int prefix, total;
        cub::BlockScan<int,256>(scan_storage).InclusiveSum(int(live),prefix,total);
        if (!tid) {
            live_base=atomicAdd(&a.runs[a.groups].x,total);

        }
        __syncthreads();
        i=live_base+prefix-1;
        live=live && i<a.n;
    }
    if (live) {
        if constexpr (Grouped) g.source_group[i]=group;
        g.counts[i]=0;
        float* pred=prediction[row];
        int id = anchor_ids[row], ci=16+3*slot, vi=48+7*slot;
        float3 s=m.scale[id];
        s.x *= 1.f/(1.f+__expf(-pred[vi]-m.output_bias[vi]));
        s.y *= 1.f/(1.f+__expf(-pred[vi+1]-m.output_bias[vi+1]));
        s.z *= 1.f/(1.f+__expf(-pred[vi+2]-m.output_bias[vi+2]));
        float4 q={pred[vi+3]+m.output_bias[vi+3],pred[vi+4]+m.output_bias[vi+4],
                  pred[vi+5]+m.output_bias[vi+5],pred[vi+6]+m.output_bias[vi+6]};
        float inv=rsqrtf(fmaxf(1e-24f,q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w));
        q.x*=inv; q.y*=inv; q.z*=inv; q.w*=inv;
        float3 color={1.f/(1.f+__expf(-pred[ci]-m.output_bias[ci])),
                      1.f/(1.f+__expf(-pred[ci+1]-m.output_bias[ci+1])),
                      1.f/(1.f+__expf(-pred[ci+2]-m.output_bias[ci+2]))};
        project(a,i,m.centers[id*K+slot],op,s,q,color,g,aux);
    }
    if constexpr (Grouped) {
        int value=live ? g.counts[i] : 0, prefix,total;
        cub::BlockScan<int,256>(scan_storage).InclusiveSum(value,prefix,total);
        if (live) g.offsets[i]=prefix;
        if (!tid) a.group_counts[group]=total;
    } else if (!live && aux>=0) g.counts[aux]=0;
}

__global__ void list_groups(RasterArgs a, NeuralArgs m) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int lane=threadIdx.x&31;
    bool enabled=false;
    if (i<m.num_anchors) {
        enabled=!m.visible || m.visible[m.anchors_in_group[i]];
    }
    unsigned bits=__ballot_sync(0xffffffff,enabled);
    if ((lane&15)==0 && i<m.num_anchors) {
        unsigned mask=(bits>>lane)&0xffff;
        int group=i/16;
        a.group_counts[group]=0;
        if (mask) {
            int dst=atomicAdd(&a.worklist[a.groups].x,1);
            a.worklist[dst]={group,(int)mask};
        }
    }
}

template<bool Grouped>
__global__ void neural_project(RasterArgs a, NeuralArgs m, Geometry g) {
    if constexpr (Grouped) {
        int count=a.worklist[a.groups].x;
        for (int i=blockIdx.x;i<count;i+=gridDim.x) {
            int2 job=a.worklist[i];
            neural_group<true>(a,m,g,job.x,(unsigned)job.y);
            __syncthreads();
        }
    } else neural_group<false>(a,m,g,blockIdx.x,0xffff);
}

__global__ void store_pair_count(int2* status,const int* count) { status->y=*count; }

static long long prepare_impl(const RasterArgs* args,const NeuralArgs* model,Geometry& g,
                              int2* status,cudaStream_t stream) {
    int n = args->n;
    if (!n) return 0;
    const int* last;
    if (args->groups) {
        cudaMemsetAsync(args->runs+args->groups,0,sizeof(int2),stream);
        if (args->groups_prepared) {
            cudaMemsetAsync(args->group_counts,0,sizeof(int)*args->groups,stream);
        } else {
            cudaMemsetAsync(args->worklist+args->groups,0,sizeof(int),stream);
            list_groups<<<(model->num_anchors+255)/256,256,0,stream>>>(*args,*model);
        }
        mark(2,stream);
        neural_project<true><<<min(args->groups,2048),256,0,stream>>>(*args,*model,g);
        mark(3,stream);
        cub::DeviceScan::InclusiveSum(g.scan,g.scan_bytes,args->group_counts,args->group_offsets,args->groups,stream);
        last=args->group_offsets+args->groups-1;
    } else {
        neural_project<false><<<(n/10+15)/16,256,0,stream>>>(*args,*model,g);
        mark(3,stream);
        cub::DeviceScan::InclusiveSum(g.scan,g.scan_bytes,g.counts,g.offsets,n,stream);
        last=(int*)g.offsets+n-1;
    }
    *status={0,0};
    if (args->groups) {
        store_pair_count<<<1,1,0,stream>>>(args->runs+args->groups,last);
        cudaMemcpyAsync(status,args->runs+args->groups,sizeof(int2),cudaMemcpyDeviceToHost,stream);
    } else cudaMemcpyAsync(&status->y,last,sizeof(int),cudaMemcpyDeviceToHost,stream);
    cudaError_t err=cudaStreamSynchronize(stream);
    mark(4,stream);
#ifdef SCAFFOLD_PROFILE
    profile().visible=status->x; profile().pairs=status->y;
#endif
    return err==cudaSuccess ? ((static_cast<long long>(status->x)<<32)|unsigned(status->y)) : -int(err);
}

extern "C" long long draw_cached(const RasterArgs* a,const NeuralArgs* m,Geometry* g,Bins* b,
                                  int bin_capacity,int2* status,cudaStream_t stream) {
    long long result=prepare_impl(a,m,*g,status,stream);
    if (result>=0 && b && status->x<=a->n && status->y<=bin_capacity) {
        int error=raster_impl(a,status->y,status->x,*g,*b,stream);
        if (error) return -error;
    }
    return result;
}
extern "C" int raster_cached(const RasterArgs* a,int count,int num_splats,Geometry* g,Bins* b,cudaStream_t stream) {
    return raster_impl(a,count,num_splats,*g,*b,stream);
}

__global__ void anchor_geometry_kernel(int n, const float3* scales, const float4* rotations,
                                       float* covariances) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) computeCov3D(scales[i],1.f,rotations[i],covariances+6*i);
}

extern "C" void anchor_geometry(int n, const float3* scales, const float4* rotations,
                                float* covariances, cudaStream_t stream) {
    if (n) anchor_geometry_kernel<<<(n+255)/256,256,0,stream>>>(n,scales,rotations,covariances);
}

__device__ inline bool anchor_visible(RasterArgs a,int i,const float4* position_radius,const float* cov) {
    float4 pr = position_radius[i];
    float3 p = {pr.x,pr.y,pr.z};
    float z = a.view[2]*p.x+a.view[6]*p.y+a.view[10]*p.z+a.view[14];
    if (!(z>.2f)) return false;
    float4 clip = transformPoint4x4(p,a.proj);
    float invw = 1.f/(clip.w+1e-7f);
    float x=ndc2Pix(clip.x*invw,a.width), y=ndc2Pix(clip.y*invw,a.height);
    if (x>=0.f && x<a.width && y>=0.f && y<a.height) {
        return true;
    }
    float fx=a.width/(2*a.tanx),fy=a.height/(2*a.tany);
    float max_rad = 3.f*pr.w*fabsf(a.modifier)*fmaxf(fx,fy)/z*
                    sqrtf(1.f+1.69f*(a.tanx*a.tanx+a.tany*a.tany))+20.f;
    if (x < -max_rad || x > a.width+max_rad || y < -max_rad || y > a.height+max_rad) return false;
    float cv[6];
    #pragma unroll
    for (int j=0;j<6;++j) cv[j]=cov[i*6+j]*(a.modifier*a.modifier);
    float3 v=computeCov2D(p,fx,fy,a.tanx,a.tany,cv,a.view);
    float det=v.x*v.z-v.y*v.y;
    if (det==0.f) return false;
    float mid=.5f*(v.x+v.z);
    float radius=ceilf(3.f*sqrtf(mid+sqrtf(fmaxf(.1f,mid*mid-det))));
    uint2 lo,hi;
    getRect({x,y},(int)radius,lo,hi,{unsigned((a.width+15)/16),unsigned((a.height+15)/16),1});
    return lo.x<hi.x && lo.y<hi.y;
}
__global__ void anchor_filter_kernel(RasterArgs a,const float4* pr,const float* cov,bool* mask) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31;
    bool visible=i<a.n && anchor_visible(a,i,pr,cov);
    if (i<a.n) mask[a.group_starts[i]]=visible;
    unsigned bits=__ballot_sync(0xffffffff,visible);
    if ((lane&15)==0 && i<a.n) {
        unsigned half=(bits>>lane)&0xffff;
        if (half) {
            int dst=atomicAdd(&a.worklist[a.groups].x,1);
            a.worklist[dst]={i/16,(int)half};
        }
    }
}
extern "C" void filter_anchors(const RasterArgs* args, const float4* position_radius, const float* cov,
                               bool* mask, cudaStream_t stream) {
    mark(0,stream);
    cudaMemsetAsync(args->worklist+args->groups,0,sizeof(int),stream);
    if (args->n) anchor_filter_kernel<<<(args->n+255)/256,256,0,stream>>>(*args,position_radius,cov,mask);
    mark(1,stream);
}

extern "C" size_t select_size(int n) {
    cub::CountingInputIterator<int> all(0);
    size_t bytes=0;
    cub::DeviceSelect::Flagged(nullptr,bytes,all,(const bool*)nullptr,(int*)nullptr,(int*)nullptr,n);
    return bytes+128;
}

extern "C" int select_anchors(int n, const bool* mask, int* indices, char* temp, size_t capacity, cudaStream_t stream) {
    if (!n) return 0;
    int* count = take<int>(temp,1);
    char* scratch=take<char>(temp,capacity-128);
    size_t bytes=capacity-128;
    cub::CountingInputIterator<int> all(0);
    cub::DeviceSelect::Flagged(scratch,bytes,all,mask,indices,count,n,stream);
    int cpu=0;
    cudaMemcpyAsync(&cpu,count,sizeof(cpu),cudaMemcpyDeviceToHost,stream);
    auto err=cudaStreamSynchronize(stream);
    mark(2,stream);
    return err==cudaSuccess ? cpu : -int(err);
}
