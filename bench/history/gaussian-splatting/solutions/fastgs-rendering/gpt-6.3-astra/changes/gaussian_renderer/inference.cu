// Forward-only rendering for frozen FastGS models.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/block/block_merge_sort.cuh>

#define DEV __device__ __forceinline__
using Key = unsigned long long;
// Tile storage, projection and blending constants
constexpr int CAP = 4096;
constexpr int SMALL = 8;
constexpr int JOB = 128;
constexpr int NWORK = 4608;
constexpr int TP = 256;
constexpr int GROUP = 2;
constexpr float STOP = 0.017f;
constexpr int WARP_BATCH = 32;  // one Gaussian per lane
constexpr float LOG2E = 1.44269504089f;
constexpr float LOG255 = 7.994353437f;

// Cov stores six covariance entries and two packed half pairs.
// The projections keep center, two scale factors, two conditional
// slopes, log opacity and RGB in two aligned 16-byte loads.
struct Cov { float4 a, b; };
struct Splat { float4 xyab, clrg; };
struct Camera {
    int w,h,nx,ny;
    float tx,ty,fx,fy,mult;
    float mx,my,bx,by;
    const float *v, *p, *eye, *bg;
};
struct Bins {
    Splat *data;
    const float4 *pos;
    int4 *large;
    int *counts;
    Key *keys;
    int nt;
};
DEV float dot(float3 u, float3 v) {
    return u.x*v.x + u.y*v.y + u.z*v.z;
}
DEV float3 cmul(float3 s, float x, float y, float z) {
    return {s.x*x,s.y*y,s.z*z};
}

DEV float hpack(float x,float y) {
    half2 a=__floats2half2_rn(x,y);
    return *(float*)(&a);
}
DEV float2 hunpack(float a) {
    return __half22float2(*(half2*)(&a));
}

__global__ void pack(int n, const int *order, const float3 *pos, const float *opacities,
                     const float3 *scales, const float4 *rotations, const float3 *dc,
                     const float3 *features, float4 *positions, Cov *cov, uint4 *sh) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int j=order[i];
    float3 p=pos[j];
    float loga=__log2f(opacities[j]);

    float3 s=scales[j];
    // The largest standard deviation bounds any projected axis. Include
    // opacity here so the frustum test only needs the position record.
    float extent2 = (2.f/LOG2E)*fmaxf(0.f,LOG255+loga+.004f);
    float ext = sqrtf(extent2)*fmaxf(s.x,fmaxf(s.y,s.z));
    positions[i]={p.x,p.y,p.z,ext};
    float4 q=rotations[j];
    float r=q.x,x=q.y,y=q.z,z=q.w;
    float3 u=cmul(s,1-2*(y*y+z*z),2*(x*y-r*z),2*(x*z+r*y));
    float3 v=cmul(s,2*(x*y+r*z),1-2*(x*x+z*z),2*(y*z-r*x));
    float3 w=cmul(s,2*(x*z-r*y),2*(y*z+r*x),1-2*(x*x+y*y));
    cov[i]={{dot(u,u),dot(u,v),dot(u,w),dot(v,v)},
            {dot(v,w),dot(w,w),loga,0}};
    // Store constant color in the covariance padding and quantize the 15
    // remaining coefficients per channel with a scale local to each Gaussian.
    // The zero-weight slot of the first two dot products carries the scale.
    constexpr float c0=.2820947918f;
    float maxabs=1.e-7f;
    #pragma unroll
    for(int jh=0;jh<45;++jh) maxabs=fmaxf(maxabs,fabsf(((float*)features)[j*45+jh]));
    float3 d=dc[j];
    cov[i].b.z=hpack(loga,d.x*c0+.5f);
    cov[i].b.w=hpack(d.y*c0+.5f,d.z*c0+.5f);
    unsigned short scale=__half_as_ushort(__float2half_rn(maxabs/127.f));
    #pragma unroll
    for(int ch=0;ch<3;++ch) {
        uint4 v={(scale>>(8*ch))&255u,0,0,0};
        #pragma unroll
        for(int l=1;l<16;++l) {
            float f=((float*)features)[j*45+(l-1)*3+ch];
            ((signed char*)(&v))[l]=__float2int_rn(f*(127.f/maxabs));
        }
        sh[(i/32)*96+32*ch+i%32]=v;
    }
}


DEV float3 color(int i, const uint4 *sh, float4 p, const float *eye, float4 attr) {
    float x=p.x-eye[0],y=p.y-eye[1],z=p.z-eye[2];
    float inv=rsqrtf(x*x+y*y+z*z);
    x*=inv; y*=inv; z*=inv;
    float xx=x*x, yy=y*y, zz=z*z;
    float terms[16]={1,y,z,x,x*y,y*z,2*zz-xx-yy,x*z,xx-yy,
        y*(3*xx-yy),x*y*z,y*(4*zz-xx-yy),z*(2*zz-3*xx-3*yy),
        x*(4*zz-xx-yy),z*(xx-yy),x*(xx-3*yy)};
    float out[3];
    const float factors[16]={0.f,-.4886025119f,.4886025119f,-.4886025119f,
        1.0925484306f,-1.0925484306f,.3153915653f,-1.0925484306f,.5462742153f,
        -.5900435899f,2.8906114426f,-.4570457995f,.3731763326f,
        -.4570457995f,1.4453057213f,-.5900435899f};
    float2 gb=hunpack(attr.w);
    uint4 blocks[3];
    #pragma unroll
    for(int ch=0;ch<3;++ch) blocks[ch]=sh[(i/32)*96+32*ch+i%32];
    unsigned int bits=__byte_perm(blocks[0].x,blocks[1].x,0x0040);
    float scale=__half2float(__ushort_as_half((unsigned short)bits))*(1.f/168.f);
    // The degree-three basis is bounded by sqrt(7/(4*pi)), so a
    // factor of 168 fits each signed byte without saturation.
    float4 dc={hunpack(attr.z).y,gb.x,gb.y,scale};
    int basis4[4];
    #pragma unroll
    for(int l=0;l<4;++l) {
        int a=__float2int_rn(terms[4*l  ]*(factors[4*l  ]*168.f));
        int b=__float2int_rn(terms[4*l+1]*(factors[4*l+1]*168.f));
        int c=__float2int_rn(terms[4*l+2]*(factors[4*l+2]*168.f));
        int d=__float2int_rn(terms[4*l+3]*(factors[4*l+3]*168.f));
        int v=__byte_perm(a,b,0x0040);
        int w=__byte_perm(c,d,0x0040);
        basis4[l]=__byte_perm(v,w,0x5410);
    }
    #pragma unroll
    for(int ch=0;ch<3;++ch) {
        uint4 h=blocks[ch];
        int total=0;
        #pragma unroll
        for(int l=0;l<4;++l) total=__dp4a(basis4[l],((int*)&h)[l],total);
        out[ch]=fmaxf(((float*)&dc)[ch]+dc.w*total,0.f);
    }
    return {out[0],out[1],out[2]};
}
DEV float3 apply_cov(Cov s,float3 d) {
    return {s.a.x*d.x+s.a.y*d.y+s.a.z*d.z,
            s.a.y*d.x+s.a.w*d.y+s.b.x*d.z,
            s.a.z*d.x+s.b.x*d.y+s.b.y*d.z};
}
DEV float transform(const float *v, float4 p) {
    return v[0]*p.x+v[4]*p.y+v[8]*p.z+v[12];
}

DEV Key key_for(float z, unsigned i) {
    return (Key(__float_as_uint(z))<<32)|i;
}

DEV void queue_tile(Bins b, int tile) {
    int idx=atomicAdd(b.counts+b.nt+1,1);
    b.counts[b.nt+8+idx]=tile;
}
DEV void emit(Bins b, int tile, Key key) {
    int slot=atomicAdd(b.counts+tile,1);
    if (slot<CAP) b.keys[tile*CAP+slot]=key;
    if(slot==256) queue_tile(b,tile);
}
DEV float clamp(float v,float lo,float hi) {
    return fminf(hi,fmaxf(lo,v));
}
// Minimum quadratic form in a tile, using the edge closest to the center
// along each axis. The extremum can be in the interior of either edge.
DEV bool touches(Splat d, int x,int y, float mult) {
    float u=x*16.f-d.xyab.x, v=y*16.f-d.xyab.y;
    float a=d.xyab.z,b=d.xyab.w,c=d.clrg.x;
    float dx=clamp(0,u,u+16.f), dy=clamp(0,v,v+16.f);
    float sx=clamp(b*dy,u,u+16.f),sy=clamp(hunpack(d.clrg.w).y*dx,v,v+16.f);
    b=-b*a;
    float k=a*sx+b*sy,l=c*sy;
    float best=-(k*k+l*l);
    return best>=-mult*(d.clrg.y+LOG255);
}
__global__ void __launch_bounds__(TP,4) project(Camera cam, int n, const float4 *__restrict__ pos, const Cov *__restrict__ cov,
                        const uint4 *__restrict__ sh, Bins b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const float *v=cam.v;
    float4 p=pos[i];
    float z=transform(v+2,p);
    if(z<=.2f) return;
    if(fabsf(transform(v,p))>z*cam.mx+p.w*cam.bx ||
       fabsf(transform(v+1,p))>z*cam.my+p.w*cam.by) return;
    float invz=1.f/z;
    float fx=cam.fx*invz, fy=cam.fy*invz;
    float rx=clamp(transform(v,p)*invz,-1.3f*cam.tx,1.3f*cam.tx);
    float ry=clamp(transform(v+1,p)*invz,-1.3f*cam.ty,1.3f*cam.ty);
    float3 ux={(v[0]-v[2]*rx)*fx,(v[4]-v[6]*rx)*fx,(v[8]-v[10]*rx)*fx};
    float3 uy={(v[1]-v[2]*ry)*fy,(v[5]-v[6]*ry)*fy,(v[9]-v[10]*ry)*fy};
    Cov s=cov[i];
    p.w=hunpack(s.b.z).x;
    if(p.w<=-LOG255) return;
    float3 sx=apply_cov(s,ux),sy=apply_cov(s,uy);
    float A=dot(sx,ux)+.3f, B=dot(sx,uy), C=dot(sy,uy)+.3f;
    float invw=1.f/(transform(cam.p+3,p)+1.e-7f);
    float x=(transform(cam.p,p)*invw+1.f)*(.5f*cam.w)-.5f;
    float y=(transform(cam.p+1,p)*invw+1.f)*(.5f*cam.h)-.5f;
    // Bound the projected ellipse at the compacted opacity threshold.
    float t=(2.f/LOG2E)*cam.mult*(LOG255+p.w);
    float ex=sqrtf(A*t), ey=sqrtf(C*t);
    int x0=max(0,__float2int_rd((x-ex)*(1.f/16)));
    int y0=max(0,__float2int_rd((y-ey)*(1.f/16)));
    int x1=min(cam.nx,__float2int_rd((x+ex)*(1.f/16))+1);
    int y1=min(cam.ny,__float2int_rd((y+ey)*(1.f/16))+1);
    float det=A*C-B*B;
    if (x0>=x1 || y0>=y1 || det<=0) return;
    float scale=(-.5f*LOG2E)/det;
    float3 rgb=color(i,sh,p,cam.eye,s.b);
    // Factor the exponent once, in float. Relative to the splat center
    // its quadratic term is -ax^2 (dx - B/C dy)^2 - by^2 dy^2.
    float ax=sqrtf(-C*scale);
    float by=sqrtf((.5f*LOG2E)/C);
    Splat d={{x,y,ax,B/C},{by,p.w,hpack(rgb.x,rgb.y),hpack(rgb.z,B/A)}};
    b.data[i]=d;
    // The rare overflow handler needs to know which Gaussians were
    // projected this frame. One word per warp suffices.
    unsigned lanes=__ballot_sync(0xffffffff,true);
    if((i%32)==__ffs(lanes)-1) b.counts[3*b.nt+8+i/32]=lanes;
    if ((x1-x0)*(y1-y0)>SMALL) {
        int cells=(x1-x0)*(y1-y0);
        int jobs=min(32,(cells+JOB-1)/JOB);
        int slot=atomicAdd(b.counts+cam.nx*cam.ny,jobs);
        for(int j=0;j<jobs;++j) {
            int idx=slot+j;
            if(idx<n*2) b.large[idx]={int(unsigned(i)|(unsigned(j)<<27)),x0+(x1<<16),y0+(y1<<16),__float_as_int(z)};
            else {
                for(int k=j;k<cells;k+=jobs) {
                    int r=y0+k/(x1-x0), c=x0+k%(x1-x0);
                    if(touches(d,c,r,cam.mult)) emit(b,r*cam.nx+c,key_for(z,i));
                }
            }
        }
    } else {
        Key key=key_for(z,i);
        for(int r=y0;r<y1;++r)
            for(int c=x0;c<x1;++c)
                if(touches(d,c,r,cam.mult)) emit(b,r*cam.nx+c,key);
    }
}

// Use a full warp for footprints with many tile intersections.
__global__ void spread(Camera cam, Bins b, int n) {
    int count=min(2*n, b.counts[cam.nx*cam.ny]);
    for(int j=(blockIdx.x*blockDim.x+threadIdx.x)/32;j<count;j+=gridDim.x*blockDim.x/32) {
        int4 l=b.large[j];
        int idx=l.x&0x7ffffff;
        int job=unsigned(l.x)>>27;
        Splat d=b.data[idx];
        Key key=key_for(__int_as_float(l.w),idx);
        int x0=l.y&65535,y0=l.z&65535;
        int nx=(l.y>>16)-x0,ny=(l.z>>16)-y0;
        int jobs=min(32,(nx*ny+JOB-1)/JOB);
        for(int k=job+(threadIdx.x%32)*jobs;k<nx*ny;k+=32*jobs) {
            int dy=__float2int_rd((float)k/(float)nx + 0.0001f);
            int r=y0+dy,c=x0+k-dy*nx;
            if(touches(d,c,r,cam.mult)) emit(b,r*cam.nx+c,key);
        }
    }
}

struct Less {
    DEV bool operator()(Key a,Key b) const { return a<b; }
};

// The full positive depth is the high word of a key. Its low word is
// unique, so the result never depends on atomic insertion order.
template<int I>
DEV void network(Key (&v)[I]) {
    const int lane=threadIdx.x%32;
    #pragma unroll
    for(int k=2;k<=32*I;k*=2) {
        #pragma unroll
        for(int delta=k/2;delta;delta/=2) {
            #pragma unroll
            for(int j=0;j<I;++j) {
                if(delta>=I) {
                    Key alt=__shfl_xor_sync(0xffffffffu,v[j],delta/I);
                    bool descending=((lane*I&k)!=0)^((lane*I&delta)!=0);
                    v[j]=((v[j]<alt)^descending)?v[j]:alt;
                } else if ((j&delta)==0) {
                    Key a=v[j],b=v[j+delta];
                    bool flip=(a>b)^(((lane*I+j)&k)!=0);
                    v[j]=flip?b:a;
                    v[j+delta]=flip?a:b;
                }
            }
        }
    }
}

// For longer lists, merge contiguous warp runs with merge path.
template<int T,int I>
DEV void order_keys(Key *base,int n) {
    extern __shared__ Key space[];
    int tx=threadIdx.x%T;
    Key v[I];
    #pragma unroll
    for(int j=0;j<I;++j) v[j]=tx+j*T<n?base[tx+j*T]:~Key(0);
    network(v);
    #pragma unroll
    for(int stride=32;stride<T;stride*=2) {
        if(stride>32) __syncthreads();
        #pragma unroll
        for(int j=0;j<I;++j) space[tx*I+j]=v[j];
        __syncthreads();
        const int size=stride*I;
        int start=(tx*I)&(-size*2);
        int diag=tx*I-start;
        int off=cub::MergePath<Key>(space+start,space+start+size,size,size,diag,Less{});
        int loc1=start+off;
        int loc2=start+size+diag-off;
        int unused[I];
        cub::SerialMerge(space,loc1,loc2,size-off,size-diag+off,v,unused,Less{});
    }
    // Only the indices are needed after sorting. Write each thread's
    // contiguous run with aligned vector stores, including any tail padding.
    if constexpr (I >= 4) {
        #pragma unroll
        for(int j=0;j<I;j+=4) {
            if(tx*I+j<n) {
                reinterpret_cast<uint4*>(base)[(tx*I+j)/4]=
                    {unsigned(v[j]),unsigned(v[j+1]),unsigned(v[j+2]),unsigned(v[j+3])};
            }
        }
    } else if constexpr (I == 2) {
        if(tx*2<n) reinterpret_cast<uint2*>(base)[tx]={unsigned(v[0]),unsigned(v[1])};
    } else {
        if(tx<n) reinterpret_cast<unsigned*>(base)[tx]=unsigned(v[0]);
    }
}

// Extremely dense tiles may not fit into a static bin. Rebuild those
// independently of atomic arrival order, keeping the nearest splats.
DEV void dense_tile(Camera cam, Bins b, int total, Key *base, int tile) {
    constexpr int T=512;
    constexpr int K=1024;
    constexpr int I=2*K/T;
    using Sort=cub::BlockMergeSort<Key,T,I>;
    extern __shared__ Key space[];
    auto &tmp=*reinterpret_cast<typename Sort::TempStorage*>(space);
    Key *values=space+2*K+1;
    __shared__ int count;
    int tx=threadIdx.x;
    int x=tile%cam.nx,y=tile/cam.nx;
    if(!tx) count=0;
    __syncthreads();
    for(int start=0;start<total+T;start+=T){
        int i=start+tx;
        bool valid=i<total;
        valid=valid && ((b.counts[3*b.nt+8+i/32]>>(i%32))&1);
        float z=valid?transform(cam.v+2,b.pos[i]):0;
        if(z>0 && touches(b.data[i],x,y,cam.mult)){
            int k=atomicAdd(&count,1);
            values[k]=key_for(z,i);
        }
        __syncthreads();
        if(count>=2*K || start>=total) {
            int cnt=count;
            Key v[I];
            #pragma unroll
            for(int j=0;j<I;++j)
                v[j]=tx+j*T<cnt?values[tx+j*T]:~Key(0);
            Sort(tmp).Sort(v,Less{});
            if(tx<K/I) {
                #pragma unroll
                for(int j=0;j<I;++j) values[tx*I+j]=v[j];
            }
            if(tx+2*K<cnt) values[tx+K]=values[tx+2*K];
            __syncthreads();
            if(!tx) count=min(K,cnt)+max(0,cnt-2*K);
            __syncthreads();
        }
        __syncthreads();
    }
    for(int i=tx;i<min(K,count);i+=T) ((unsigned*)base)[i]=unsigned(values[i]);
    if(!tx) b.counts[2*b.nt+8+tile]=min(K,count);
}
constexpr int HEAVY=512;
constexpr int WORKGROUPS=384;
// Mix warp and block jobs to keep the two sorts concurrent. Every third
// block handles the queue of tiles whose occupancy crossed 256 during binning.
__global__ void __launch_bounds__(HEAVY,2) sort_tiles(Camera cam,Bins b,int total) {
    const int group=blockIdx.x/3;
    const int kind=blockIdx.x%3;
    if(kind<2) {
        constexpr int W=HEAVY/32;
        for(int k=(group*2+kind)*W+threadIdx.x/32;k<b.nt;k+=W*2*WORKGROUPS) {
            int n=b.counts[k];
            if(n>256 || !n) continue;
            Key *base=b.keys+k*CAP;
            if(n<=64) order_keys<32,2>(base,n);
            else if(n<=128) order_keys<32,4>(base,n);
            else order_keys<32,8>(base,n);
        }
    } else {
        int jobs=b.counts[b.nt+1];
        for(int j=group;j<jobs;j+=WORKGROUPS) {
            int tile=b.counts[b.nt+8+j];
            Key *base=b.keys+tile*CAP;
            int n=b.counts[tile];
            if(n<=512) order_keys<HEAVY,1>(base,n);
            else if(n<=1024) order_keys<HEAVY,2>(base,n);
            else if(n<=2048) order_keys<HEAVY,4>(base,n);
            else if(n<=CAP) order_keys<HEAVY,8>(base,n);
            else dense_tile(cam,b,total,base,tile);
            __syncthreads();
        }
    }
}

constexpr int R=128;
constexpr int P=2;
constexpr int NWARP=4;
struct Pixel {
    float r,g,b,t;
};
DEV bool intersects(Splat d, float x0,float y0) {
    float u=x0-d.xyab.x, v=y0-d.xyab.y;
    float a=d.xyab.z,b=d.xyab.w,c=d.clrg.x;
    float dx=clamp(0,u,u+7.f), dy=clamp(0,v,v+7.f);
    float sx=clamp(b*dy,u,u+7.f),sy=clamp(hunpack(d.clrg.w).y*dx,v,v+7.f);
    b=-b*a;
    float k=a*sx+b*sy,l=c*sy;
    float best=-(k*k+l*l);
    return best>=-(d.clrg.y+6.125f);
}
DEV float pairbits(float x) {
    return hpack(x,x);
}
DEV half2 as_pair(float x) {
    return *(half2*)&x;
}
__global__ void raster(Camera cam,Bins bins, float *__restrict__ out) {
    int tile=(blockIdx.x*(R/32)+threadIdx.x/32)/NWARP;
    int sub=(blockIdx.x*(R/32)+threadIdx.x/32)%NWARP;
    if(tile>=cam.nx*cam.ny) return;
    int n=bins.counts[tile];
    if(n>CAP) n=bins.counts[2*bins.nt+8+tile];
    const unsigned *ids=(unsigned*)(bins.keys+tile*CAP);
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int x0=tile%cam.nx*16+(sub%2)*8;
    int y0=tile/cam.nx*16+(sub/2)*8;
    int x=x0+lane%8, y=y0+lane/8*P;
    static_assert((GROUP & (GROUP-1))==0);
    constexpr int PADDED=((WARP_BATCH+GROUP-1)/GROUP)*GROUP;
    __shared__ float4 xyab[R/32][PADDED];
    __shared__ float blue[R/32][PADDED];
    Pixel p[P];
    half2 cr=__float2half2_rn(0.f),cg=cr,cb=cr,ct=__float2half2_rn(1.f);
    half2 px=__float2half2_rn(x-x0-3.5f), py=__floats2half2_rn(y-y0-3.5f,y-y0-2.5f);
    bool stopped=false;
    for(int base=0;base<n;base+=WARP_BATCH) {
        // Compact a depth-ordered batch within each warp. Unused entries
        // at the end of a group have zero alpha after exponentiation.
        Splat d;
        bool present=base+lane<n;
        if(present) d=bins.data[ids[base+lane]];
        present=present && intersects(d,x0,y0);
        unsigned mask=__ballot_sync(0xffffffff,present);
        int off=__popc(mask&((1u<<lane)-1u));
        if(present) {
            // Recenter before packing. This limits the coordinate range
            // in the half2 loop to the eight pixels of the patch.
            float u=x0+3.5f-d.xyab.x,v=y0+3.5f-d.xyab.y;
            float ax=d.xyab.z,ay=-d.xyab.w*ax,by=d.clrg.x;
            xyab[warp][off]={hpack(ax,ay),hpack(u*ax+v*ay,by),hpack(v*by,d.clrg.y),d.clrg.z};
            blue[warp][off]=pairbits(hunpack(d.clrg.w).x);
        }
        int pending=__popc(mask);
        if(lane<((-pending)&(GROUP-1))) {
            xyab[warp][pending+lane]={0,0,hpack(0,-100.f),0};
            blue[warp][pending+lane]=0;
        }
        __syncwarp();
        for(int offset=0;offset<pending;offset+=GROUP) {
            #pragma unroll
            for(int k=0;k<GROUP;++k) {
                float4 a=xyab[warp][offset+k];
                half2 axay=as_pair(a.x), uby=as_pair(a.y), vloga=as_pair(a.z);
                half2 u=__hfma2(__low2half2(axay),px,
                                __hfma2(__high2half2(axay),py,__low2half2(uby)));
                half2 v=__hfma2(__high2half2(uby),py,__low2half2(vloga));
                half2 power=__hfma2(__hneg2(u),u,__hfma2(__hneg2(v),v,__high2half2(vloga)));
                unsigned bits;
                asm("ex2.approx.f16x2 %0, %1;" : "=r"(bits) : "r"(*(unsigned*)(&power)));
                unsigned accepted=__hge2_mask(power,__float2half2_rn(-LOG255));
                half2 alpha=as_pair(__uint_as_float(bits & accepted));
                half2 w=__hmul2(ct,alpha);
                cr=__hfma2(w,__low2half2(as_pair(a.w)),cr);
                cg=__hfma2(w,__high2half2(as_pair(a.w)),cg);
                cb=__hfma2(w,as_pair(blue[warp][offset+k]),cb);
                ct=__hfma2(__hneg2(ct),alpha,ct);
            }
        }
        if(__all_sync(0xffffffff,__hblt2(ct,__float2half2_rn(STOP)))) {
            stopped=base+WARP_BATCH<n;
            break;
        }
        __syncwarp();
    }
    p[0]={__low2float(cr),__low2float(cg),__low2float(cb),__low2float(ct)};
    p[1]={__high2float(cr),__high2float(cg),__high2float(cb),__high2float(ct)};
    #pragma unroll
    for(int h=0;h<P;++h) if(x<cam.w&&y+h<cam.h) {
        int idx=x+cam.w*(y+h),sz=cam.w*cam.h;
        // A terminated patch approximates the unseen tail with the average
        // color accumulated so far. Complete patches retain the background.
        float gain = stopped ? 1.f/(1.f-p[h].t) : 1.f;
        if(stopped) p[h].t=0;
        out[idx]=p[h].r*gain+p[h].t*cam.bg[0];
        out[idx+sz]=p[h].g*gain+p[h].t*cam.bg[1];
        out[idx+2*sz]=p[h].b*gain+p[h].t*cam.bg[2];
    }
}

extern "C" int prepare(cudaStream_t stream, int n, const int *order, const float3 *pos, const float *op,
                       const float3 *scales, const float4 *rot, const float3 *dc, const float3 *features,
                       float4 *packed,Cov *cov,uint4 *sh) {
    pack<<<(n+255)/256,256,0,stream>>>(n,order,pos,op,scales,rot,dc,features,packed,cov,sh);
    return int(cudaGetLastError());
}
extern "C" int draw(cudaStream_t stream, int n,int w,int h,float tx,float ty,float mult,
                    const float *v,const float *p,const float *eye,const float *bg,
                    const float4 *pos,const Cov *cov,const uint4 *sh,
                    Splat *splats, int4 *large,int *counts,Key *keys,float *out) {
    float fx=w/(2*tx),fy=h/(2*ty);
    // Apply a common compact-box factor before testing ellipses.
    mult*=.95f;
    // The projection Jacobian limits the slopes to 1.3 times the FoV
    // tangents. Pad for the filter radius and partial tiles at the border.
    float bx=sqrtf(mult*(1.f+1.69f*tx*tx));
    float by=sqrtf(mult*(1.f+1.69f*ty*ty));
    Camera cam={w,h,(w+15)/16,(h+15)/16,tx,ty,fx,fy,mult,
                tx+20.f/fx,ty+20.f/fy,bx,by,v,p,eye,bg};
    int nt=cam.nx*cam.ny;
    Bins b={splats,pos,large,counts,keys,nt};
    int words=3*nt+8+(n+31)/32;
    cudaMemsetAsync(counts,0,words*sizeof(int),stream);
    project<<<(n+TP-1)/TP,TP,0,stream>>>(cam,n,pos,cov,sh,b);
    spread<<<NWORK,128,0,stream>>>(cam,b,n);
    sort_tiles<<<3*WORKGROUPS,HEAVY,(CAP+HEAVY+1)*8,stream>>>(cam,b,n);
    raster<<<(nt*NWARP+(R/32)-1)/(R/32),R,0,stream>>>(cam,b,out);
    return int(cudaGetLastError());
}
