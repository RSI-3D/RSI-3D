// Forward-only rendering for frozen FastGS models.
#include <cuda_runtime.h>
#include <cstring>
#include <cuda_fp16.h>
#include "optical_modes.cuh"
#include <cub/block/block_merge_sort.cuh>

#define DEV __device__ __forceinline__
using Key = unsigned long long;
// Tile storage, projection and blending constants
constexpr int CAP = 8192;
constexpr int SORT_BLOCK=4096;
constexpr int SMALL = 8;
constexpr int JOB = 128;
constexpr int NWORK = 4608;
constexpr int TP = 256;
constexpr int GROUP = 1;
constexpr int WARP_BATCH = 32;  // one Gaussian per lane
constexpr float LOG2E = 1.44269504089f;
constexpr float LOG255 = 7.994353437f;

// Cov stores six covariance entries and two packed half pairs.
// The projections keep center, two scale factors, two conditional
// slopes, log opacity and RGB in two aligned 16-byte loads.
struct Cov { float4 a, b; };
struct Splat { float4 xyab, clrg; };
struct Tune {
    float variance, alpha, stop, threshold, boost, contrast;
    float linear, quartic, pedestal, curve, bias, leak, gamma, chroma, slope, soft, expose, compensation;
    float shared;
};
DEV float dot(float3 u, float3 v) {
    return u.x*v.x + u.y*v.y + u.z*v.z;
}
#include "appearance.cuh"
#include "prediction.cuh"
#include "finish.cuh"
struct Camera {
    local_color::Settings field;
    Tune tune;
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
                     const float3 *features, float4 *positions, Cov *cov, uint4 *sh,int shared) {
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
    if(shared){
    const float factors[16]={0.f,-.4886025119f,.4886025119f,-.4886025119f,
        1.0925484306f,-1.0925484306f,.3153915653f,-1.0925484306f,.5462742153f,
        -.5900435899f,2.8906114426f,-.4570457995f,.3731763326f,
        -.4570457995f,1.4453057213f,-.5900435899f};
        // Pre-multiply the basis constants and store the 15 shared
        // coefficients in a pair of aligned half-precision records.
        #pragma unroll
        for(int k=0;k<2;k++){
            uint4 v={};
            #pragma unroll
            for(int l=0;l<8;l++){
                int t=k*8+l;
                float a=t?features[j*15+t-1].x*factors[t]:0.f;
                reinterpret_cast<half*>(&v)[l]=__float2half(a);
            }
            sh[(i/32)*96+32*k+i%32]=v;
        }
        // Keep first-order green and blue differences alongside the
        // shared terms. Higher orders agree across channels at export.
        uint4 chroma={};
        #pragma unroll
        for(int k=0;k<3;k++){
            float3 c=features[j*15+k];
            reinterpret_cast<half*>(&chroma)[k]=__float2half((c.y-c.x)*factors[k+1]);
            reinterpret_cast<half*>(&chroma)[k+4]=__float2half((c.z-c.x)*factors[k+1]);
        }
        sh[(i/32)*96+64+i%32]=chroma;
        return;
    }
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


DEV float3 sharedColor(int i, const uint4 *sh, float4 p, const float *eye, float4 attr) {
    float x=p.x-eye[0],y=p.y-eye[1],z=p.z-eye[2];
    float inv=rsqrtf(x*x+y*y+z*z);
    x*=inv; y*=inv; z*=inv;
    float xx=x*x, yy=y*y, zz=z*z;
    float terms[16]={1,y,z,x,x*y,y*z,2*zz-xx-yy,x*z,xx-yy,
        y*(3*xx-yy),x*y*z,y*(4*zz-xx-yy),z*(2*zz-3*xx-3*yy),
        x*(4*zz-xx-yy),z*(xx-yy),x*(xx-3*yy)};
    uint4 lo=sh[(i/32)*96+i%32],hi=sh[(i/32)*96+32+i%32];
    uint4 c=sh[(i/32)*96+64+i%32];
    float green=0.f,blue=0.f;
    #pragma unroll
    for(int j=0;j<3;j++){
        green+=terms[j+1]*__half2float(reinterpret_cast<half*>(&c)[j]);
        blue+=terms[j+1]*__half2float(reinterpret_cast<half*>(&c)[j+4]);
    }
    float u=0.f,v=0.f;
    #pragma unroll
    for(int l=0;l<8;l++) {
        if(l)u+=terms[l]*__half2float(reinterpret_cast<half*>(&lo)[l]);
        v+=terms[l+8]*__half2float(reinterpret_cast<half*>(&hi)[l]);
    }
    float y0=u+v;
    float2 gb=hunpack(attr.w);
    return {fmaxf(0.f,hunpack(attr.z).y+y0),fmaxf(0.f,gb.x+y0+green),fmaxf(0.f,gb.y+y0+blue)};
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
    float sx=clamp(b*dy,u,u+16.f),sy=clamp(hunpack(d.clrg.y).y*dx,v,v+16.f);
    b=-b*a;
    float k=a*sx+b*sy,l=c*sy;
    float best=-(k*k+l*l);
    return best>=-mult*(hunpack(d.clrg.y).x+LOG255);
}
template<bool mono> __global__ void __launch_bounds__(TP,4) project(Camera cam, int n, const float4 *__restrict__ pos, const Cov *__restrict__ cov,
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
    float amp=hunpack(s.b.z).x;
    p.w=amp>0.f?amp+cam.tune.alpha:fminf(-.0145f,amp+cam.tune.alpha);
    if(p.w<=-LOG255) return;
    float3 sx=apply_cov(s,ux),sy=apply_cov(s,uy);
    float A=dot(sx,ux)+cam.tune.variance, B=dot(sx,uy), C=dot(sy,uy)+cam.tune.variance;
    if(cam.tune.compensation>0){
        float k=cam.tune.variance*cam.tune.compensation;
        float ratio=((A-k)*(C-k)-B*B)/(A*C-B*B);
        p.w+=.5f*__log2f(fmaxf(1.e-4f,ratio));
        if(p.w<=-LOG255)return;
    }
    float invw=1.f/(transform(cam.p+3,p)+1.e-7f);
    float x=(transform(cam.p,p)*invw+1.f)*(.5f*cam.w)-.5f;
    float y=(transform(cam.p+1,p)*invw+1.f)*(.5f*cam.h)-.5f;
    if(cam.field.motion){
        auto q=alignPoint({x,y},cam.w,cam.h,cam.field.motion+32*cam.field.n,1.f,depthBasis(z*(cam.field.iradius/1.1f)));
        x=q.x;y=q.y;
    }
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
    float3 rgb=mono?sharedColor(i,sh,p,cam.eye,s.b):color(i,sh,p,cam.eye,s.b);

    // Factor the exponent once, in float. Relative to the splat center
    // its quadratic term is -ax^2 (dx - B/C dy)^2 - by^2 dy^2.
    float ax=sqrtf(-C*scale);
    float by=sqrtf((.5f*LOG2E)/C);
    // Store disparity in the projection itself to avoid a second
    // position lookup for every overlapping patch. The raster loop
    // already consumes half log-opacity and half depth.
    Splat d={{x,y,ax,B/C},{by,hpack(p.w,B/A),hpack(rgb.x,rgb.y),hpack(rgb.z,invz)}};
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
template<int T,int I,bool retain=false>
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
    if constexpr(retain){
        #pragma unroll
        for(int j=0;j<I;j++)base[tx*I+j]=v[j];
    } else if constexpr (I >= 4) {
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

// Sort two runs in place, then merge them in parallel. We only need
// the indices after the final merge so the entire output fits in the
// shared workspace used by either sort. This avoids re-projecting a
// large model when a single tile contains more than 4096 Gaussians.
__device__ __noinline__ void merge_tile(Key *base,int n){
    constexpr int T=512;
    constexpr int W=4;
    constexpr int M=SORT_BLOCK;
    extern __shared__ Key space[];
    #pragma unroll 1
    for(int i=0;i<2;i++){
        order_keys<T,M/T,true>(base+i*M,min(M,n-i*M));
        __syncthreads();
    }
    auto output=(unsigned*)space;
    for(int k=threadIdx.x*W;k<n;k+=W*T){
        int i=cub::MergePath<Key>(base,base+M,M,M,k,Less{});
        int j=k-i;
        #pragma unroll
        for(int q=0;q<W;q++){
            Key a=i<M?base[i]:~Key(0);
            Key b=j<M?base[M+j]:~Key(0);
            bool take=a<b;
            output[k+q]=unsigned(take?a:b);
            i+=take;
            j+=!take;
        }
    }
    __syncthreads();
    for(int i=threadIdx.x;i<n;i+=T)((unsigned*)base)[i]=output[i];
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
            else if(n<=SORT_BLOCK) order_keys<HEAVY,8>(base,n);
            else if(n<=CAP) merge_tile(base,n);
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
DEV bool intersects(Splat d, float x0,float y0,float threshold) {
    float u=x0-d.xyab.x, v=y0-d.xyab.y;
    float a=d.xyab.z,b=d.xyab.w,c=d.clrg.x;
    float dx=clamp(0,u,u+7.f), dy=clamp(0,v,v+7.f);
    float sx=clamp(b*dy,u,u+7.f),sy=clamp(hunpack(d.clrg.y).y*dx,v,v+7.f);
    b=-b*a;
    float k=a*sx+b*sy,l=c*sy;
    float best=-(k*k+l*l);
    return best>=-(hunpack(d.clrg.y).x+threshold);
}
DEV float pairbits(float x) {
    return hpack(x,x);
}
DEV half2 as_pair(float x) {
    return *(half2*)&x;
}
namespace local_color {
// A half warp ranks 16 candidate camera bases for one 16x16 tile.
// Approximate the reference surface with a quantile of the depth-ordered
// splats touching the tile. The per-pixel warp still uses two depths
// obtained from the ray opacity distribution.
__global__ void tileBasis(Camera cam,Bins bins){
    int tile=(blockIdx.x*blockDim.x+threadIdx.x)/16;
    if(tile>=bins.nt)return;
    int lane=threadIdx.x%16;
    unsigned mask=0xffffu<<((threadIdx.x/16%2)*16);
    const Settings& s=cam.field;
    auto shfl=[&](float f,int j){return __shfl_sync(mask,f,j,16);};
    float4 eye={cam.eye[0],cam.eye[1],cam.eye[2],0.f};
    int n=bins.counts[tile];
    if(n>CAP)n=bins.counts[2*bins.nt+8+tile];
    float z0;
    {
        const unsigned *ids=(unsigned*)(bins.keys+tile*CAP);
        float inv=0.f;
        if(lane==0 && n>0){
            int k=max(0,min(n-1,int(Support::cutoff*n)));
            Splat a=bins.data[ids[k]];
            inv=hunpack(a.clrg.w).y;
        }
        inv=shfl(inv,0);
        z0=inv>0.f?1.f/inv:1.f/s.iradius;
    }
    auto m=cam.v;
    float u=((tile%cam.nx)*16+8-cam.w*.5f)/cam.fx;
    float v=((tile/cam.nx)*16+8-cam.h*.5f)/cam.fy;
    float3 axis={m[0]*u+m[1]*v+m[2],m[4]*u+m[5]*v+m[6],m[8]*u+m[9]*v+m[10]};
    float3 ray=unit(axis);
    float2 idx=s.choice[lane];
    int j=int(idx.x);
    Basis b=s.basis[j];
    float3 off=sub(b.eye,eye);
    float3 r={axis.x*z0-off.x,axis.y*z0-off.y,axis.z*z0-off.z};
    float z=mul(b.z,r);
    float inv=1.f/fmaxf(.01f,z);
    float x=mul(b.x,r)*b.x.w*inv,y=mul(b.y,r)*b.y.w*inv;
    float delta=fmaxf(fabsf(x)-b.z.w,fabsf(y)-b.eye.w);
    float d=idx.y;
    float3 forward={m[2],m[6],m[10]};
    float3 axdiff={forward.x-b.z.x,forward.y-b.z.y,forward.z-b.z.z};
    float turn=sqrtf(dot(axdiff,axdiff));
    // Measure rotation and translation among the closest bases.
    float turn0=(shfl(turn,0)+shfl(turn,1)+shfl(turn,2))*(1.f/3.f);
    float shift=(sqrtf(shfl(d,0))+sqrtf(shfl(d,1))+sqrtf(shfl(d,2)))*(1.f/3.f);
    float evidence=turn0+Support::depend*shift;
    float ramp=__saturatef((evidence-Support::switchmin)/Support::switchdist);

    float angular=fmaxf(0.f,2.f-2.f*dot(ray,unit(r)));
    float ln=dot(off,off);
    float ax=dot(off,ray);
    d*=1.f-ramp*Support::axial*ax*ax/(1.e-7f+ln);
    d+=ramp*Support::blend*angular*(z0*s.iradius)*(z0*s.iradius);
    float near=fmaxf(1.e-7f,d);
    #pragma unroll
    for(int i=8;i>=1;i/=2){
        near=fminf(near,__shfl_xor_sync(mask,near,i,16));
    }
    float clip=__saturatef(.5f+(delta+Support::margin)/Support::smooth);
    if(z<=.05f)clip=1.f;
    d*=1.f+Support::fov*clip*clip*ramp;
    d=fmaxf(1.e-8f,d);
    // Break ties deterministically through the fixed reduction order.
    unsigned best[K];
    float least=0.f,dist=d;
    #pragma unroll
    for(int k=0;k<K;k++){
        float a=d;
        int at=lane;
        #pragma unroll
        for(int bit=8;bit;bit/=2){
            float t=__shfl_down_sync(mask,a,bit,16);
            int id=__shfl_down_sync(mask,at,bit,16);
            if(t<a) a=t,at=id;
        }
        int b0=__shfl_sync(mask,at,0,16);
        best[k]=b0;
        if(k==0)least=shfl(a,0);
        if(lane==b0)d=1.e30f;
    }
    float pf=s.power-.05f+Support::anglepow*(.5f-ramp);
    float wt=powf(least/dist,pf);
    float trust=powf(fminf(1.f,near/least),Support::damping);
    // Balance on both sides of the ray in the transverse plane.
    float proj=Support::align*ax;
    off=unit({off.x-proj*ray.x,off.y-proj*ray.y,off.z-proj*ray.z});
    int rank=-1;
    #pragma unroll
    for(int i=0;i<K;i++)if(best[i]==lane)rank=i;
    #pragma unroll
    for(int pass=0;pass<2;pass++){
        float3 avg={};
        float sum=0.f;
        #pragma unroll
        for(int i=0;i<K;i++){
            int p=best[i];
            float w=shfl(wt,p);
            avg.x+=w*shfl(off.x,p);
            avg.y+=w*shfl(off.y,p);
            avg.z+=w*shfl(off.z,p);
            sum+=w;
        }
        wt*=exp2f(-Support::balance*dot(off,avg)/sum);
    }
    float sum=0.f;
    #pragma unroll
    for(int i=0;i<K;i++) sum+=shfl(wt,best[i]);
    if(s.krig>0.f){
        // Ordinary kriging over the visible camera bases for this tile.
        // The variogram includes the directions to the current estimated
        // surface and the relative pose. Outside-frustum samples have
        // extra uncertainty. Each half warp solves one dense system.
        int tap=best[min(K-1,lane)];
        auto gather=[&](float3 a) {
            return make_float3(shfl(a.x,tap),shfl(a.y,tap),shfl(a.z,tap));
        };
        float3 viewPoint=sub(b.eye,eye);
        float parallel=dot(viewPoint,ray);
        float3 transverse=make_float3(viewPoint.x-.42f*parallel*ray.x,
                                     viewPoint.y-.42f*parallel*ray.y,
                                     viewPoint.z-.42f*parallel*ray.z);
        float is=s.iradius;
        float3 p0=gather(transverse);
        float3 z0a=gather(axdiff);
        float3 toward=unit(r);
        float3 deltaRay=make_float3(toward.x-ray.x,toward.y-ray.y,toward.z-ray.z);
        float3 da=gather(deltaRay);
        float sigma=shfl(clip,tap);
        float scaled=fminf(1.9f,fmaxf(.08f,z0*is));
        float k=s.rayMix*scaled*scaled;
        auto metric=[&](float center,float axis,float direction){
            return powf(fmaxf(0.f,is*is*center+s.turnMix*axis+k*direction),s.lightPower);
        };
        float g=metric(dot(p0,p0),dot(z0a,z0a),dot(da,da));
        float nugget=shfl(g,0)*s.lightNoise+2.e-7f;
        auto sqDiff=[&](float3 a,int at){
            float x=a.x-shfl(a.x,at),y=a.y-shfl(a.y,at),z=a.z-shfl(a.z,at);
            return x*x+y*y+z*z;
        };
        float row[K],answer=1.f;
        #pragma unroll
        for(int t=0;t<K;t++){
            float pair=metric(sqDiff(p0,t),sqDiff(z0a,t),sqDiff(da,t));
            float diag=nugget+g*Support::fov*sigma*sigma*ramp;
            row[t]=g+shfl(g,t)-pair+(lane==t?diag:0.f);
        }
        #pragma unroll
        for(int t=0;t<K;t++){
            float inv=1.f/fmaxf(1.e-11f,shfl(row[t],t)),d=row[t]*inv;
            #pragma unroll
            for(int j=t+1;j<K;j++){
                float e=shfl(row[j],t);
                row[j]=lane==t?e*inv:row[j]-e*d;
            }
            float value=shfl(answer,t);
            answer=lane==t?value*inv:answer-value*d;
        }
        answer=fmaxf(0.f,answer);
        float zsum=0.f;
        #pragma unroll
        for(int i=0;i<K;i++)zsum+=shfl(answer,i);
        float prob=shfl(answer,max(0,rank))/fmaxf(zsum,1.e-12f);
        if(zsum>1.e-12f)wt=(1.f-s.krig)*wt+s.krig*sum*prob;
    }
    if(rank>=0) s.tiles[tile].taps[rank]={{b.x.x*b.x.w,b.x.y*b.x.w,b.x.z*b.x.w,b.z.w},
                           {b.y.x*b.y.w,b.y.y*b.y.w,b.y.z*b.y.w,b.eye.w},
                           {b.z.x,b.z.y,b.z.z,float(j)},{b.eye.x,b.eye.y,b.eye.z,trust*wt/sum}};
    if(!lane)s.tiles[tile].exposure=s.active->exposure;
}
}

// Mode 0 draws a query. Mode 1 supplies uncorrected color for the
// angular solve. Mode 2 evaluates the fixed confidence texture.
// Only used with the short-clock encoding. Reproject each query ray
// into nearby training color grids with a soft image-boundary taper.
template<bool measure=false> DEV float4 rayEstimate(const Camera& cam,int x,int y,float z,float *correction=nullptr){
    auto s=cam.field;
    float u=(x-.5f*(cam.w-1))/cam.fx,v=(y-.5f*(cam.h-1))/cam.fy;
    const float *m=cam.v;
    float4 world={cam.eye[0]+z*(m[0]*u+m[1]*v+m[2]),
                  cam.eye[1]+z*(m[4]*u+m[5]*v+m[6]),
                  cam.eye[2]+z*(m[8]*u+m[9]*v+m[10]),0};
    float3 c={};
    float sum=0.f,squared=0.f,spread=0.f,prior=0.f,shift=0.f,weight=0.f;
    int w=s.backW,h=s.backH;
    #pragma unroll 1
    for(int k=0;k<4;k++){
        float2 q=s.choice[k];
        int a=(int)q.x;
        const auto pose=s.basis[a];
        float3 delta=local_color::sub(world,pose.eye);
        float depth=local_color::mul(pose.z,delta);
        float iz=1.f/fmaxf(.05f,depth);
        float xx=local_color::mul(pose.x,delta)*iz*s.backX;
        float yy=local_color::mul(pose.y,delta)*iz*s.backY;
        float edge=__saturatef(8.4f-16.f*fmaxf(fabsf(xx),fabsf(yy)));
        float f=(edge*edge+.0008f)/fmaxf(q.y,.00024f);
        float sx=fminf(w-.5f,fmaxf(.5f,(.5f+xx)*w));
        float sy=fminf(h-.5f,fmaxf(.5f,(.5f+yy)*h));
        float4 rgb=tex2D<float4>(s.background,sx,float(a*h)+sy);
        float3 col={rgb.x,rgb.y,rgb.z};
        prior+=f;
        float gap=__log2f(fmaxf(.001f,depth*s.iradius))-(255.f*rgb.w-128.f)*(1.f/22.f);
        if constexpr(measure){
            // The recorded depth belongs to the training ray. A change
            // in query distance scales its camera-axis coordinate by
            // the ratio of the two directional derivatives.
            float offset=local_color::mul(pose.z,local_color::sub(
                make_float4(cam.eye[0],cam.eye[1],cam.eye[2],0.f),pose.eye));
            float a=depth/fmaxf(.19f,depth-offset);
            float k=f/(1.f+.81f*gap*gap);
            shift-=k*gap*fminf(2.3f,fmaxf(.38f,a));
            weight+=k;
        }
        f*=.155f+.845f/(1.f+9.f*gap*gap);
        c.x+=f*col.x;
        c.y+=f*col.y;
        c.z+=f*col.z;
        squared+=f*dot(col,col);
        spread+=f*f;
        sum+=f;
    }
    float t=1.f/sum;
    c={c.x*t,c.y*t,c.z*t};
    float var=fmaxf(0.f,squared*t-dot(c,c));
    float valid=__saturatef(1.1f-spread*t*t);
    float agreement=valid/(.0031f*valid+var+1.e-6f);
    if constexpr(measure)*correction=fminf(.82f,fmaxf(-.82f,shift/fmaxf(1.e-5f,weight)));
    float reliability=sum/prior;
    return {c.x,c.y,c.z,agreement*sqrtf(agreement*valid)*(.11f+.89f*reliability*reliability)};
}

// Integrate radiance over a log-depth interval whose width shrinks on
// opaque rays. The fixed quadrature weights favor agreement across views.
DEV float3 residualColor(const Camera& cam,int x,int y,float z,float tau){
    float adjust=0.f;
    float4 a=rayEstimate<true>(cam,x,y,z,&adjust);
    float step=.465f-.333f*tau;
    float offset=adjust*(.72f-.5f*tau);
    float3 rgb={};
    float sum=0.f;
    #pragma unroll 1
    for(int i=-2;i<=2;i++) {
        if(!i)continue;
        float4 sample=rayEstimate(cam,x,y,z*exp2f(i*step+offset));
        float k=sample.w*(abs(i)==1?1.f:(.68f-.43f*tau));
        rgb.x+=k*sample.x;
        rgb.y+=k*sample.y;
        rgb.z+=k*sample.z;
        sum+=k;
    }
    float w=a.w*(1.52f+4.84f*tau)+.5f;
    float t=1.f/(sum+w);
    return {(w*a.x+rgb.x)*t,(w*a.y+rgb.y)*t,(w*a.z+rgb.z)*t};
}

template<int solveField,bool complete=false> __global__ void raster(Camera cam,Bins bins, float *__restrict__ out) {
    int tile=(blockIdx.x*(R/32)+threadIdx.x/32)/NWARP;
    int sub=(blockIdx.x*(R/32)+threadIdx.x/32)%NWARP;
    if(tile>=cam.nx*cam.ny) return;
    if constexpr(!solveField)
        if(cam.field.field)cam.field.active=cam.field.tiles+tile;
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
    half2 cr=__float2half2_rn(0.f),cg=cr,cb=cr,disparity=cr,ct=__float2half2_rn(1.f);
    half2 surface=__float2half2_rn(1.f),secondary=surface,other=cr;
    half2 px=__float2half2_rn(x-x0-3.5f), py=__floats2half2_rn(y-y0-3.5f,y-y0-2.5f);
    bool stopped=false;
    for(int base=0;base<n;base+=WARP_BATCH) {
        // Compact a depth-ordered batch within each warp. Unused entries
        // at the end of a group have zero alpha after exponentiation.
        Splat d;
        bool present=base+lane<n;
        if(present) d=bins.data[ids[base+lane]];
        present=present && intersects(d,x0,y0,cam.tune.threshold);
        unsigned mask=__ballot_sync(0xffffffff,present);
        int off=__popc(mask&((1u<<lane)-1u));
        if(present) {
            // Recenter before packing. This limits the coordinate range
            // in the half2 loop to the eight pixels of the patch.
            float u=x0+3.5f-d.xyab.x,v=y0+3.5f-d.xyab.y;
            float ax=d.xyab.z,ay=-d.xyab.w*ax,by=d.clrg.x;
            xyab[warp][off]={hpack(ax,ay),hpack(u*ax+v*ay,by),hpack(v*by,hunpack(d.clrg.y).x),d.clrg.z};
            // The fourth color channel integrates inverse depth along the
            // camera ray. Recover a harmonic depth for deferred shading.
            blue[warp][off]=d.clrg.w;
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
                half2 alpha=__hmin2(as_pair(__uint_as_float(bits & accepted)),__float2half2_rn(.99f));
                half2 w=__hmul2(ct,alpha);
                cr=__hfma2(w,__low2half2(as_pair(a.w)),cr);
                cg=__hfma2(w,__high2half2(as_pair(a.w)),cg);
                half2 bd=as_pair(blue[warp][offset+k]);
                cb=__hfma2(w,__low2half2(bd),cb);
                ct=__hfma2(__hneg2(ct),alpha,ct);
                if constexpr(solveField!=1){
                    // Reject both near floaters and far bleed-through for
                    // reprojection. Integrate two quantiles using the
                    // differences of clipped linear opacity CDFs.
                    half2 remain=__hfma2_sat(ct,__float2half2_rn(cam.field.tscale),__float2half2_rn(cam.field.tbias));
                    disparity=__hfma2(__hsub2(surface,remain),__high2half2(bd),disparity);
                    surface=remain;
                    if constexpr(!solveField){
                        half2 c=__hfma2_sat(ct,__float2half2_rn(cam.field.tscale),__float2half2_rn(cam.field.second));
                        other=__hfma2(__hsub2(secondary,c),__high2half2(bd),other);
                        secondary=c;
                    }
                }
            }
        }
        if(__all_sync(0xffffffff,__hblt2(ct,__float2half2_rn(cam.tune.stop)))) {
            stopped=base+WARP_BATCH<n;
            break;
        }
        __syncwarp();
    }
    p[0]={__low2float(cr),__low2float(cg),__low2float(cb),__low2float(ct)};
    p[1]={__high2float(cr),__high2float(cg),__high2float(cb),__high2float(ct)};
    float2 d2=__half22float2(other);
    float idepth[2]={__low2float(disparity),__high2float(disparity)};
    #pragma unroll
    for(int h=0;h<P;++h) if(x<cam.w&&y+h<cam.h) {
        int idx=x+cam.w*(y+h),sz=cam.w*cam.h;
        // A terminated patch approximates the unseen tail with the average
        // color accumulated so far. Complete patches retain the background.
        if constexpr(solveField){
            float gain=stopped?1.f/(1.f-p[h].t):1.f;
            float z=0.f;
            if constexpr(solveField==2)
                z=idepth[h]>0?__saturatef(1.f-(cam.field.tscale*p[h].t+cam.field.tbias))/idepth[h]:0.f;
            reinterpret_cast<float4*>(out)[idx]={__saturatef(gain*p[h].r),__saturatef(gain*p[h].g),
                                                  __saturatef(gain*p[h].b),z*cam.field.iradius};
            continue;
        }
        if(cam.field.field && idepth[h]>0){
            const float *m=cam.v;
            const float *eye=cam.eye;
            float tau=1.f-p[h].t;
            float z=__saturatef(1.f-(cam.field.tscale*p[h].t+cam.field.tbias))/idepth[h];
            float dx=(x-.5f*(cam.w-1))/cam.fx;
            float dy=(y+h-.5f*(cam.h-1))/cam.fy;
            float4 xyz={eye[0]+z*(m[0]*dx+m[1]*dy+m[2]),
                        eye[1]+z*(m[4]*dx+m[5]*dy+m[6]),
                        eye[2]+z*(m[8]*dx+m[9]*dy+m[10]),0};
            float3 rgb={p[h].r,p[h].g,p[h].b};
            float4 u=local_color::correct(cam.field,xyz,eye,rgb);
            float inv=h?d2.y:d2.x;
            float z1=inv>0.f?__saturatef(1.f-(cam.field.tscale*p[h].t+cam.field.second))/inv:z;
            float gap=fabsf(z1-z)/z;
            // Both depths are hypotheses for the visible surface.
            // Favor the one with stronger cross-projection support.
            if(gap>.0001f && z1>0.f){
                float4 q={eye[0]+z1*(m[0]*dx+m[1]*dy+m[2]),
                          eye[1]+z1*(m[4]*dx+m[5]*dy+m[6]),
                          eye[2]+z1*(m[8]*dx+m[9]*dy+m[10]),0};
                float4 v=local_color::correct(cam.field,q,eye,rgb);
                float a=__saturatef(cam.field.mix+.5f*tanhf(cam.field.scale*(v.w-u.w)));
                u.x+=a*(v.x-u.x);
                u.y+=a*(v.y-u.y);
                u.z+=a*(v.z-u.z);
            }
            // A partially transparent ray can still carry substantial
            // evidence about the surface. Ease the opacity attenuation.
            tau*=1.f+1.5f*p[h].t;
            p[h].r+=tau*fmaxf(-rgb.x,u.x);
            p[h].g+=tau*fmaxf(-rgb.y,u.y);
            p[h].b+=tau*fmaxf(-rgb.z,u.z);
        }
        float gain = stopped ? 1.f/(1.f-p[h].t) : 1.f;
        if(stopped) p[h].t=0;
        float u=(x-.5f*(cam.w-1))/cam.w,v=(y+h-.5f*(cam.h-1))/cam.w;
        float r=u*u+v*v;
        float lens=cam.tune.linear*(.119f-r)+cam.tune.quartic*(.022f-r*r);
        float tail=p[h].t;
        float norm=1.f/(1.f-cam.tune.leak*tail);
        if constexpr(complete){
            // Forward-model color for the visible ray at the harmonic
            // splat depth, smoothly reverting to a scene-scale plane.
            float tau=__saturatef(1.f-(cam.field.tscale*tail+cam.field.tbias));
            float distance=cam.field.farDepth;
            float z=(tau+.075f)/(.075f/distance+idepth[h]);
            float3 bg=residualColor(cam,x,y+h,z,tau);
            float a=cam.field.amount;
            float b=1.f-a*(1.f-tail);
            p[h].r=a*gain*p[h].r+b*bg.x;
            p[h].g=a*gain*p[h].g+b*bg.y;
            p[h].b=a*gain*p[h].b+b*bg.z;
            gain=1.f;
        }
        float shift=cam.tune.pedestal*lens*((1.f-tail)*norm);
        float xfer[3]={p[h].r,p[h].g,p[h].b};
        gain*=norm;
        #pragma unroll
        for(int k=0;k<3;k++) {
            float c=xfer[k]*gain;
            if(cam.field.n>0){
                float4 adj=cam.field.active->exposure;
                c+=((float*)&adj)[k]+(c-.45f)*adj.w;
            }
            float z=c*c;
            float response=c+.25f*cam.tune.curve*(c-3.92f*z*z);
            c+=response*lens+shift+tail*cam.bg[k];
            c+=cam.tune.bias + cam.tune.gamma*c*(1.f-c)+cam.tune.expose*(c-.45f);
            out[idx+sz*k]=__saturatef(c);
        }
    }
}

extern "C" int prepare(cudaStream_t stream, int n, const int *order, const float3 *pos, const float *op,
                       const float3 *scales, const float4 *rot, const float3 *dc, const float3 *features,
                       float4 *packed,Cov *cov,uint4 *sh,int shared) {
    pack<<<(n+255)/256,256,0,stream>>>(n,order,pos,op,scales,rot,dc,features,packed,cov,sh,shared);
    return int(cudaGetLastError());
}

// Compensate for the minimum image-plane footprint on fine detail.
// Attenuate sharpening at large color differences to limit ringing.
// Reconstruct the lower-frequency chroma separately. Both the edge
// contrast and the texture term use only the current rendered image.
__global__ void enhance(int w,int h,Tune tune,const float *src,float *out) {
    int x=blockIdx.x*32+threadIdx.x;
    int y=blockIdx.y*8+threadIdx.y;
    if(x>=w || y>=h)return;
    int idx=x+w*y;
    int l=x>0 ? -1:0,r=x+1<w ? 1:0;
    int a=y>0 ? -w:0,b=y+1<h ? w:0;
    float detail[3],grad[3];
    #pragma unroll
    for(int k=0;k<3;k++){
        auto p=src+idx+w*h*k;
        float center=p[0];
        float axial=p[l]+p[r]+p[a]+p[b];
        float corners=p[l+a]+p[r+a]+p[l+b]+p[r+b];
        detail[k]=.75f*center-(axial*2.f+corners)*.0625f;
        grad[k]=fabsf(p[l]-p[r])+fabsf(p[a]-p[b])+2.f*fabsf(detail[k]);
    }
    float local=.299f*grad[0]+.587f*grad[1]+.114f*grad[2];
    float luminance=.299f*detail[0]+.587f*detail[1]+.114f*detail[2];
    float amount=tune.boost*rsqrtf(1.f+tune.contrast*local*local);
    amount-=tune.soft*__saturatef(1.f-5.f*local);
    amount+=tune.slope*__saturatef(2.f*local);
    #pragma unroll
    for(int k=0;k<3;k++){
        float color=src[idx+k*w*h]+amount*luminance-tune.chroma*(detail[k]-luminance);
        out[idx+k*w*h]=__saturatef(color);
    }
}

extern "C" int drawV2(cudaStream_t stream, int n,int w,int h,float tx,float ty,float mult,Tune tune,
                    const float *v,const float *p,const float *eye,const float *bg,
                    const float4 *pos,const Cov *cov,const uint4 *sh,
                    Splat *splats, int4 *large,int *counts,Key *keys,float *out,float *temp,local_color::Settings field) {
    float fx=w/(2*tx),fy=h/(2*ty);
    // Apply a common compact-box factor before testing ellipses.
    // Support can be tuned independently of the training subsampling.
    // The projection Jacobian limits the slopes to 1.3 times the FoV
    // tangents. Pad for the filter radius and partial tiles at the border.
    float bx=sqrtf(mult*(1.f+1.69f*tx*tx));
    float by=sqrtf(mult*(1.f+1.69f*ty*ty));
    if(field.n>0)estimateView<<<field.motion?2:1,256,0,stream>>>(field,v,eye);
    Camera cam={field,tune,w,h,(w+15)/16,(h+15)/16,tx,ty,fx,fy,mult,
                tx+20.f/fx,ty+20.f/fy,bx,by,v,p,eye,bg};
    int nt=cam.nx*cam.ny;
    Bins b={splats,pos,large,counts,keys,nt};
    int words=3*nt+8+(n+31)/32;
    cudaMemsetAsync(counts,0,words*sizeof(int),stream);
    if(tune.shared)
        project<true><<<(n+TP-1)/TP,TP,0,stream>>>(cam,n,pos,cov,sh,b);
    else
        project<false><<<(n+TP-1)/TP,TP,0,stream>>>(cam,n,pos,cov,sh,b);
    spread<<<NWORK,128,0,stream>>>(cam,b,n);
    sort_tiles<<<3*WORKGROUPS,HEAVY,(SORT_BLOCK+HEAVY+1)*8,stream>>>(cam,b,n);
    bool apply=tune.boost || tune.chroma || tune.soft || tune.slope;
    if(field.n==-2){
        raster<2><<<(nt*NWARP+(R/32)-1)/(R/32),R,0,stream>>>(cam,b,out);
        return int(cudaGetLastError());
    }
    if(field.n<0){
        raster<1><<<(nt*NWARP+(R/32)-1)/(R/32),R,0,stream>>>(cam,b,out);
        return int(cudaGetLastError());
    }
    if(field.field)local_color::tileBasis<<<(nt+7)/8,128,0,stream>>>(cam,b);
    float* screen=field.display?temp:out;
    float* base=apply?(field.display?out:temp):screen;
    if(cam.field.background)
        raster<0,true><<<(nt*NWARP+(R/32)-1)/(R/32),R,0,stream>>>(cam,b,base);
    else raster<0><<<(nt*NWARP+(R/32)-1)/(R/32),R,0,stream>>>(cam,b,base);
    if(apply)
        enhance<<<dim3((w+31)/32,(h+7)/8),dim3(32,8),0,stream>>>(w,h,tune,base,screen);
    if(field.display){
        // CUDA copies by-value arguments at launch. Each frame owns its
        // coefficients, including simultaneous draws of different files.
        display::Matrix matrix;
        std::memcpy(&matrix,field.display,sizeof(matrix));
        display::finish<<<dim3((w+31)/32,(h+7)/8),dim3(32,8),0,stream>>>(w,h,screen,out,matrix);
    }
    return int(cudaGetLastError());
}

// Same luminance and chroma expansion as expandDirectional in refine.cuh.
__global__ void decodeSH(int n,const half* coeff,float *dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    #pragma unroll
    for(int k=0;k<15;k++){
        float v=__half2float(coeff[k*n+i]);
        float r=0.f,b=0.f;
        if(k<3) {
            r=__half2float(coeff[(15+k)*n+i]);
            b=__half2float(coeff[(18+k)*n+i]);
            v-=.30f*r+.15f*b;
        }
        dst[k*n+i]=v+r;
        dst[(15+k)*n+i]=v;
        dst[(30+k)*n+i]=v+b;
    }
}
extern "C" void decodeSHCUDA(cudaStream_t stream,int n,const half *coeff,float *dst){
    decodeSH<<<(n+255)/256,256,0,stream>>>(n,coeff,dst);
}

#include "solve.cuh"

#include "prefix.cuh"

// Derive reliability from the forward evaluation of the frozen
// Gaussians. Luminance is at full resolution. Estimate chroma,
// depth and contrast on a coarser grid for lower memory traffic.
__global__ void modelKey(int w,int h,int cols,int rows,int basis,const float4 *rgb,char4 *atlas,char4 *depth) {
    int u=blockIdx.x*32+threadIdx.x, v=blockIdx.y*8+threadIdx.y;
    if(u>=cols/2||v>=rows/2)return;
    auto qt=[](float x){return (signed char)max(-127,min(127,__float2int_rn(x)));};
    int bx=cols*(basis&15),by=rows*(basis>>4);
    float cr=0,cb=0,z=0,mu=0,m2=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        int x=2*u+(i&1),y=2*v+(i>>1);
        float4 p=rgb[min(h-1,y)*w+min(w-1,x)];
        float l=.3f*p.x+.55f*p.y+.15f*p.z;
        int offset=(y+by)*cols*16+x+bx;
        atlas[offset].w=qt(254.f*l-127.f);
        cr+=p.x-p.y; cb+=p.z-p.y;
        mu+=.25f*l; m2+=.25f*l*l;
        z+=p.w>0.f?__log2f(p.w):5.f;
    }
    float sigma=sqrtf(fmaxf(0.f,m2-mu*mu));
    int off=(v+(by>>1))*cols*8+u+(bx>>1);
    depth[off]=make_char4(qt(z*7.f),qt(cr*55.f),qt(cb*55.f),qt(127.f*sigma/(sigma+.025f)));
}
extern "C" void modelKeyCUDA(cudaStream_t stream,int w,int h,int cols,int rows,int n,const float4 *in,char4 *atlas,char4 *depth){
    modelKey<<<dim3((cols+63)/64,(rows+15)/16),dim3(32,8),0,stream>>>(w,h,cols,rows,n,in,atlas,depth);
}
#include "expand.cuh"
#include "lighting.cuh"
