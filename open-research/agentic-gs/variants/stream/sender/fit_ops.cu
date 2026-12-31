// Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
// CUDA training passes for explicit linear-motion Gaussian splats.
// All temporary storage and parameters are owned by the Python caller.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#if defined(BUILD_SCAN)
#include <cub/device/device_scan.cuh>
cudaError_t scanOffsets(void* tmp,size_t size,unsigned* offsets,int n){
    return cub::DeviceScan::InclusiveSum(tmp,size,offsets,offsets,n);
}
#elif defined(BUILD_SORT)
#include <cub/device/device_radix_sort.cuh>
cudaError_t sortTiles(void* tmp,size_t size,unsigned* keys,unsigned* sortedKeys,
                      unsigned* order,unsigned* sortedOrder,int n){
    return cub::DeviceRadixSort::SortPairs(tmp,size,keys,sortedKeys,order,sortedOrder,n);
}
#else
cudaError_t scanOffsets(void*,size_t,unsigned*,int);
cudaError_t sortTiles(void*,size_t,unsigned*,unsigned*,unsigned*,unsigned*,int);
#include <cmath>
#include <cstdint>

constexpr int DX = 8, DY = 8, AREA = DX*DY;
constexpr int THREADS = 128;
constexpr float ALPHA_MIN = .003922f;
constexpr float FOOTPRINT = .24f;
constexpr float minA = ALPHA_MIN, transCutoff = .0001f;
constexpr int COMPRESS_ADAM = 0;
constexpr float LOOKAHEAD = 0.f;
constexpr float RATE_SIZE = .34f;
constexpr float RATE_DEPTH = 0.f;
constexpr float EXTENT = .023f;
// C 246 estimates missing background from the accumulated radiance.
constexpr float COVERAGE = .98f;
constexpr float Y00 = .28209479177387814f;
constexpr unsigned MASK = 0xffffffffu;

struct Options {
    int n, w, h, bands, degree, capacity, count, cam, cams, step, sh_step, sh_period, sourceW, dx, dy, stride, local;
};
struct View {
    float4 view[3];
    float3 center;
    float fx, fy, cx, cy, t, duration, depthRef;
    float lr[11];
    float b1, b2, shb1, shb2, l1, smooth, regO, regS, regG, regCC, squared;
};
struct Blob {
    float4 xyab; // screen center, inverse covariance xx and xy
    float4 attr; // inverse covariance yy, packed red-green, blue, peak alpha
};
// Compact checkpoints and gradient buffers adapted from A 244.
#define HALF_PREFIX 1
#define HALF_PARTIAL 1
// Optional half precision storage for compositing checkpoints and
// partial derivatives. Reductions and optimizer arithmetic stay FP32.
#if HALF_PREFIX
using Checkpoint=uint2;
#else
using Checkpoint=float4;
#endif
#if HALF_PARTIAL
using Partial=uint2;
#else
using Partial=float4;
#endif
#include "angular.cuh"
struct Buffers {
    float *p, *m, *v, *shgrad, *cc, *ccm, *ccv;
    bool *fixed;
    float *gradSum, *observations;
    Blob *blobs;
    int4 *boxes;
    float *depth;
    unsigned *offset, *tileStart, *tileEnd;
    unsigned *keys, *order, *ids, *sortedKeys, *sortedOrder, *bucketTile;
    Checkpoint *prefix;
    Partial *partialColor, *partialShape;
    float *partialAlpha;
    float *image, *target;
    float4 *imageGrad;
    float *colorGrad;
    void *scratch;
    unsigned *large;
    uint4 *appearance;
    float4 *calibration;
    unsigned char *selection;
    float *activity;
    float4 *surface;
    float *lens;
    float *support;
    float2 *impact, *rayStats;
    const Angular *angular;
    float *visible;
};
struct Frame : Options, View, Buffers {
    int cols, rows, tilebits;
    Frame(const Options& opts, const View& view, const Buffers& buf)
        : Options(opts), View(view), Buffers(buf) {
        cols = (w+DX-1)/DX;
        rows = (h+DY-1)/DY;
        tilebits = 1;
        while ((1u << tilebits) < cols*rows) ++tilebits;
    }
};

#define D __device__ __forceinline__
D float mix3(float3 x, float3 y){return x.x*y.x+x.y*y.y+x.z*y.z;}
D float3 xyz(float4 x){return {x.x,x.y,x.z};}
D float3 operator+(float3 x, float3 y){return {x.x+y.x,x.y+y.y,x.z+y.z};}
D float3 operator-(float3 x, float3 y){return {x.x-y.x,x.y-y.y,x.z-y.z};}
D float3 operator*(float a, float3 x){return {a*x.x,a*x.y,a*x.z};}
D float3 mul(float3 x, float3 y){return {x.x*y.x,x.y*y.y,x.z*y.z};}
D float sigmoid(float x){return 1.f/(1.f+__expf(-x));}
D float3 get3(const float* p, int n, int i){return {p[i],p[i+n],p[i+2*n]};}
D float3 unit(float3 d){return rsqrtf(fmaxf(1.e-12f, mix3(d,d)))*d;}
D float4 rgba(float3 val, float a){return {val.x,val.y,val.z,a};}
D float3 color(Blob b){
    float2 rg=__half22float2(*reinterpret_cast<__half2*>(&b.attr.y));
    return {rg.x,rg.y,b.attr.z};
}
D float packed(float r,float g){
    __half2 rg = __floats2half2_rn(r,g);
    return *reinterpret_cast<float*>(&rg);
}

D float4 unpack4(uint2 p,float scale){
    float2 a=__half22float2(*reinterpret_cast<__half2*>(&p.x));
    float2 b=__half22float2(*reinterpret_cast<__half2*>(&p.y));
    return {a.x*scale,a.y*scale,b.x*scale,b.y*scale};
}
D uint2 pack4(float4 p,float scale){
    return {__float_as_uint(packed(p.x*scale,p.y*scale)),__float_as_uint(packed(p.z*scale,p.w*scale))};
}
D float4 loadPrefix(Checkpoint p){
#if HALF_PREFIX
    return unpack4(p,1.f);
#else
    return p;
#endif
}
D Checkpoint storePrefix(float4 p){
#if HALF_PREFIX
    return pack4(p,1.f);
#else
    return p;
#endif
}
D float4 loadGrad(Partial p){
#if HALF_PARTIAL
    return unpack4(p,1.f/2048.f);
#else
    return p;
#endif
}
D float clipGrad(float v) {return fmaxf(-31.98f,fminf(v,31.98f));}
D Partial storeGrad(float4 p) {
#if HALF_PARTIAL
    return pack4({clipGrad(p.x),clipGrad(p.y),clipGrad(p.z),clipGrad(p.w)},2048.f);
#else
    return p;
#endif
}

enum Channels { POS=0, VEL=3, LOGS=6, QUAT=9, OP=13, TIME=14, DUR=15, GATE=16, DC=17, SH=20 };
// Motion is an explicit displacement of both current and filtered points.
// No trajectory parameters are evaluated while rasterizing a single frame.
D float projectCode(float x,float step,float strength){
    return x+strength*(rintf(x*step)/step-x);
}
D bool wireFit(const Frame &f){
    return f.sh_step>=0 && f.t*30.f+.001f>=f.angular->onset;
}
struct Axes {
    float r,x,y,z,inv;
    float3 a,b,c,s2;
    D Axes(const Frame &f,int i){
        const float *p=f.p+i;
        int n=f.n;
        r=p[QUAT*n]; x=p[(QUAT+1)*n]; y=p[(QUAT+2)*n]; z=p[(QUAT+3)*n];
        inv=rsqrtf(fmaxf(r*r+x*x+y*y+z*z,1.e-20f));
        r*=inv;x*=inv;y*=inv;z*=inv;
        // Use the normalized, rounded quaternion and its local tangent.
        bool snap=wireFit(f);
        float blendQ=snap?f.angular->quat:0.f;
        if(blendQ>0.f){
            r=projectCode(r,127.f,blendQ);
            x=projectCode(x,127.f,blendQ);
            y=projectCode(y,127.f,blendQ);
            z=projectCode(z,127.f,blendQ);
            float d=rsqrtf(fmaxf(r*r+x*x+y*y+z*z,1.e-20f));
            r*=d;x*=d;y*=d;z*=d;
        }
        // Rows of the local-to-world rotation matrix.
        a={1-2*(y*y+z*z), 2*(x*y-r*z), 2*(x*z+r*y)};
        b={2*(x*y+r*z), 1-2*(x*x+z*z), 2*(y*z-r*x)};
        c={2*(x*z-r*y), 2*(y*z+r*x), 1-2*(x*x+y*y)};
        float k=snap?f.angular->size:0.f;
        s2={__expf(2*projectCode(p[LOGS*n],12.f,k)),
            __expf(2*projectCode(p[(LOGS+1)*n],12.f,k)),
            __expf(2*projectCode(p[(LOGS+2)*n],12.f,k))};
    }
    D float3 toLocal(float3 w){return w.x*a+w.y*b+w.z*c;}
    D float3 toWorld(float3 v){return {mix3(a,v),mix3(b,v),mix3(c,v)};}
};

struct Projection {
    float z, nx, ny, sx, sy;
    float3 gx,gy;
    D Projection(const Frame& f, float3 world){
        z=mix3(xyz(f.view[2]),world)+f.view[2].w;
        float iz=1.f/fmaxf(z,1.e-5f);
        nx=(mix3(xyz(f.view[0]),world)+f.view[0].w)*iz;
        ny=(mix3(xyz(f.view[1]),world)+f.view[1].w)*iz;
        sx=f.fx*iz; sy=f.fy*iz;
        float limx=.65f*f.w/f.fx, limy=.65f*f.h/f.fy;
        gx=sx*(xyz(f.view[0])-fminf(limx,fmaxf(-limx,nx))*xyz(f.view[2]));
        gy=sy*(xyz(f.view[1])-fminf(limy,fmaxf(-limy,ny))*xyz(f.view[2]));
    }
};

D float shade(const Frame &f,int i,float3 world,float2 &grad){
    const Angular &a=*f.angular;
    if(f.t<=0 || a.rate==0)return 0;
    float3 mean=ray(world,a.center);
    float3 dir=ray(world,f.center);
    float sum=0;
    #pragma unroll
    for(int j=0;j<2;j++){
        float x=angularDot(a.axis[j],dir)-pivot(a,mean,j)*(1.f/127);
        float w=projectCode(f.p[(14+j)*f.n+i],127.f,wireFit(f)?a.slope:0.f)*a.span[j];
        float val=copysignf(1.f,x)*a.strength[j];
        sum+=val*fminf(fabsf(x),fmaxf(-fabsf(x),w));
        float dw=fabsf(w)<fabsf(x)?val*a.span[j]:0.f;
        if(j==0)grad.x=dw;else grad.y=dw;
    }
    return sum;
}
D float3 radiance(const Frame& f, int i, float3 world){
    float3 c=get3(f.p,f.n,DC*f.n+i);
    float gain=wireFit(f)?f.angular->dc:0.f;
    if(gain>0.f){
        c={projectCode(c.x,56.f,gain),projectCode(c.y,56.f,gain),projectCode(c.z,56.f,gain)};
    }
    float3 rgb=make_float3(.5f,.5f,.5f)+Y00*c;
    float2 dummy={};
    float y=shade(f,i,world,dummy);
    // On the reader a bounded base is followed by a signed directional term.
    if(f.t>0.f && f.angular->base>0.f)
        return {fmaxf(0.f,rgb.x)+y,fmaxf(0.f,rgb.y)+y,fmaxf(0.f,rgb.z)+y};
    return {fmaxf(0.f,rgb.x+y),fmaxf(0.f,rgb.y+y),fmaxf(0.f,rgb.z+y)};
}

// Minimize the quadratic form on a closed tile. The minimum is the
// unconstrained center, or lies on one of the two facing edges.
D bool intersects(Blob b,int tx,int ty,float r2){
    float l=tx*DX-b.xyab.x, top=ty*DY-b.xyab.y;
    float u=fmaxf(l,fminf(0.f,l+DX-1));
    float v=fmaxf(top,fminf(0.f,top+DY-1));
    float a=b.xyab.z,c=b.attr.x,h=b.xyab.w;
    float U=fmaxf(l,fminf(-h*v/a,l+DX-1));
    float V=fmaxf(top,fminf(-h*u/c,top+DY-1));
    float q1=(a*u+2*h*V)*u+c*V*V;
    float q2=(c*v+2*h*U)*v+a*U*U;
    return fminf(q1,q2)<=r2;
}

// Local passes keep every occluder in selected tiles. Only these tiles
// contribute to the scan, sort, composite, backward pass and optimizer.
D bool selected(const Frame &f,int x,int y){
    return !f.local || f.selection[(f.cam*f.rows+y)*f.cols+x];
}
constexpr int SMALL=12;
constexpr int GROUPS=2048;
constexpr int GIANT=1024;
D void shiftIntrinsics(Frame &f){
    if(f.cams>1 && f.cam<f.cams){
        float4 d=f.calibration[f.cam];
        float r=1.f/f.stride;
        f.fx+=d.x*r;f.fy+=d.y*r;f.cx+=d.z*r;f.cy+=d.w*r;
    }
}
// D. Estimate inverse depth at the pixel inside each oriented ellipsoid.
// A Gaussian's conditional mean depth on the camera plane is affine.
// The two coefficients below are that slope in inverse depth units.
constexpr float SLOPE = .0f;
constexpr float Z_CLAMP = .06f;
constexpr int SURFACE_STYLE = 1;
// D. Source and target use the same implicit surface for reprojection.
constexpr float SOURCE_CROSS = .55f;
constexpr float QUANTILES = .30f;
template<bool infer>
__global__ void project(Frame f){
    shiftIntrinsics(f);
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=f.n;
    if(i>=n) return;
    f.offset[i]=0;
    float op=sigmoid(projectCode(f.p[OP*n+i],8.f,wireFit(f)?f.angular->logit:0.f));
    if(!(op>=minA)) return;
    float3 world=get3(f.p,n,i);
    Projection p(f,world);
    if(!(p.z>.2f)) return;
    float u=f.fx*p.nx+f.cx-.5f, v=f.fy*p.ny+f.cy-.5f;
    Axes rot(f,i);
    float3 dx=rot.toLocal(p.gx),dy=rot.toLocal(p.gy);
    float3 sx=mul(rot.s2,dx),sy=mul(rot.s2,dy);
    float lowpass=FOOTPRINT/float(f.stride*f.stride);
    float a=mix3(dx,sx)+lowpass,c=mix3(dy,sy)+lowpass,h=mix3(dx,sy);
    float det=a*c-h*h;
    if(!(det>0 && a+c < 1.e7f) || !isfinite(u) || !isfinite(v)) return;
    float r2=2.f*__logf(op/minA);
    float rx=sqrtf(a*r2),ry=sqrtf(c*r2);
    if(u+rx<0||v+ry<0||u-rx>f.w-1||v-ry>f.h-1) return;
    int x0=max(0,int((u-rx)/DX)),x1=min(f.cols-1,int((u+rx)/DX));
    int y0=max(0,int((v-ry)/DY)),y1=min(f.rows-1,int((v+ry)/DY));
    float inv=1.f/det;
    Blob b={{u,v,c*inv,-h*inv},{a*inv,0,0,op}};
    int width=x1-x0+1,height=y1-y0+1;
    if(width<=0 || height<=0) return;
    unsigned mask=0;
    if(width*height<=SMALL){
        // Store the actual footprint as a compact bit mask. Expansion
        // then uses the very same decisions as the prefix sum.
        for(int y=y0;y<=y1;++y){
            for(int x=x0;x<=x1;++x){
                bool hit=selected(f,x,y) && intersects(b,x,y,r2);
                mask|=unsigned(hit)<<((y-y0)*width+(x-x0));
            }
        }
        if(!mask) return;
        f.offset[i]=__popc(mask);
    }else{
        // Integer work list. Scheduling order between warps is irrelevant
        // because each warp owns the range of one Gaussian.
        unsigned slot=atomicAdd(f.large,1u);
        f.large[slot+1]=i;
        if(width*height>GIANT){
            unsigned* queue=f.large+f.n+1;
            queue[1+atomicAdd(queue,1u)]=i;
        }
    }
    float3 rgb=radiance(f,i,world);
    b.attr.y=packed(rgb.x,rgb.y);
    b.attr.z=rgb.z;
    f.blobs[i]=b;
    f.depth[i]=p.z;
    if constexpr(infer && SLOPE!=0.f){
        float3 dz=rot.toLocal(xyz(f.view[2]));
        float cx=mix3(sx,dz),cy=mix3(sy,dz);
        float scale=SLOPE/(p.z*p.z);
        reinterpret_cast<float2*>(f.shgrad)[i]={scale*(b.xyab.z*cx+b.xyab.w*cy),
                                                scale*(b.xyab.w*cx+b.attr.x*cy)};
    }
    f.boxes[i]={x0,y0,width+(height<<16),int(mask)};
}

D unsigned depthCode(const Frame& f,int i){
    int bits=32-f.tilebits;
    // Match the high bits used by the LGS1 sort, including ties.
    if(f.angular->order>0.f && bits>=19)return __float_as_uint(f.depth[i])>>13;
    // A logarithmic key keeps relative precision nearly uniform across depth.
    float depth=.5f+(.0625f*__log2f(f.depth[i]/f.depthRef));
    unsigned code=__float2uint_rz(__saturatef(depth)*float((1u<<bits)-1));
    return min(code,(1u<<bits)-1);
}
D void emit(const Frame& f,unsigned index,unsigned tile,unsigned code,int point){
    f.keys[index]=(tile<<(32-f.tilebits))|code;
    f.ids[index]=point;
    f.order[index]=index;
}
__global__ void expand(Frame f){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.n) return;
    unsigned begin=i ? f.offset[i-1] : 0;
    if(begin==f.offset[i]) return;
    int4 box=f.boxes[i];
    unsigned mask=box.w;
    if(!mask) return;
    int width=box.z&65535;
    unsigned code=depthCode(f,i);
    while(mask){
        int k=__ffs(mask)-1;
        int y=k/width;
        int tile=(box.y+y)*f.cols+box.x+k-y*width;
        emit(f,begin++,tile,code,i);
        mask&=mask-1;
    }
}

template<bool write>
__global__ void largeFootprints(Frame f){
    int lane=threadIdx.x%32;
    for(int slot=blockIdx.x*4+threadIdx.x/32;slot<f.large[0];slot+=4*gridDim.x){
        int i=f.large[slot+1];
        int4 box=f.boxes[i];
        int width=box.z&65535,height=box.z>>16;
        int count=width*height;
        if(count>GIANT) continue;
        Blob b=f.blobs[i];
        float r2=2.f*__logf(b.attr.w/minA);
        unsigned code=write?depthCode(f,i):0;
        unsigned offset=write && i?f.offset[i-1]:0;
        for(int base=0;base<count;base+=32){
            int k=base+lane;
            int y=k/width;
            int x=k-y*width+box.x;
            y+=box.y;
            unsigned flags=__ballot_sync(MASK,k<count && selected(f,x,y) && intersects(b,x,y,r2));
            if(write && (flags>>lane & 1)){
                unsigned rank=__popc(flags&((1u<<lane)-1));
                if(offset+rank<f.offset[i])
                    emit(f,offset+rank,y*f.cols+x,code,i);
            }
            offset+=__popc(flags);
        }
        if(lane==0){
            if(!write) f.offset[i]=offset;
            else while(offset<f.offset[i])
                emit(f,offset++,box.y*f.cols+box.x,code,i);
        }
    }
}
// The very largest projections span thousands of tiles. Give each
// an entire block. Prefix ranks of the warp masks preserve row order.
template<bool write>
__global__ void giantFootprints(Frame f){
    __shared__ int sizes[8];
    unsigned* queue=f.large+f.n+1;
    int tid=threadIdx.x,lane=tid%32,warp=tid/32;
    for(int slot=blockIdx.x;slot<queue[0];slot+=gridDim.x){
        int i=queue[1+slot];
        int4 box=f.boxes[i];
        int width=box.z&65535, height=box.z>>16;
        int count=width*height;
        Blob b=f.blobs[i];
        float r2=2.f*__logf(b.attr.w/minA);
        unsigned code=write?depthCode(f,i):0;
        unsigned offset=write && i?f.offset[i-1]:0;
        for(int base=0;base<count;base+=256){
            int k=base+tid;
            int y=k/width, x=k-y*width+box.x;
            y+=box.y;
            bool hit=k<count && selected(f,x,y) && intersects(b,x,y,r2);
            if constexpr(write){
                unsigned mask=__ballot_sync(MASK,hit);
                if(!lane) sizes[warp]=__popc(mask);
                __syncthreads();
                unsigned rank=__popc(mask&((1u<<lane)-1));
                unsigned total=0;
                #pragma unroll
                for(int j=0;j<8;++j){
                    if(j<warp) rank+=sizes[j];
                    total+=sizes[j];
                }
                __syncthreads();
                if(hit && offset+rank<f.offset[i]) emit(f,offset+rank,y*f.cols+x,code,i);
                offset+=total;
            }else offset+=__syncthreads_count(hit);
        }
        if(!tid){
            if(!write) f.offset[i]=offset;
            else while(offset<f.offset[i]) emit(f,offset++,box.y*f.cols+box.x,code,i);
        }
    }
}

__global__ void ranges(Frame f){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.count) return;
    int shift=32-f.tilebits;
    unsigned key=f.sortedKeys[i]>>shift;
    if(i==0 || (f.sortedKeys[i-1]>>shift)!=key) f.tileStart[key]=i;
    if(i+1==f.count || (f.sortedKeys[i+1]>>shift)!=key) f.tileEnd[key]=i+1;
}

D int pixel(const Frame &f,int tile,int t) {
    int x=(tile%f.cols)*DX+t%DX;
    int y=(tile/f.cols)*DY+t/DX;
    return x<f.w && y<f.h ? y*f.w+x : -1;
}
D float weight(Blob b,float x,float y) {
    float e=(b.xyab.z*x*x+b.attr.x*y*y)*.5f+b.xyab.w*x*y;
    return fminf(.99f,b.attr.w*__expf(-e));
}
D float3 correct(float3 v,const float *w) {
    return v+get3(w,1,9)+v.x*get3(w,1,0)+v.y*get3(w,1,3)+v.z*get3(w,1,6);
}

D float radial(const Frame& f,int id){
    float u=((id%f.w)+.5f-f.cx)/f.fx,v=((id/f.w)+.5f-f.cy)/f.fy;
    return u*u+v*v-.40f;
}
constexpr int FWARPS=4;
template<bool infer>
__global__ void render(Frame f, const uchar3* ground) {
    // One warp blends a tile in groups of 32. Save prefix composites only
    // at group boundaries. Each lane owns a short column of pixels.
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int tile=blockIdx.x*FWARPS+warp;
    if(tile>=f.cols*f.rows) return;
    int begin=f.tileStart[tile], end=f.tileEnd[tile];
    if(f.local && begin==end) return;
    int x0=(tile%f.cols)*DX, y0=(tile/f.cols)*DY;
    constexpr int PIX=AREA/32;
    float trans[PIX];
    float3 rgb[PIX];
    float avg[PIX]={},second[PIX]={},weights[PIX]={},peak[PIX]={},mode[PIX]={};
    float nearZ[PIX]={},midZ[PIX]={},farZ[PIX]={};
    __shared__ float2 slope[FWARPS][32];
    __shared__ float invDepth[FWARPS][32];
    #pragma unroll
    for(int j=0;j<PIX;++j){trans[j]=1.f; rgb[j]={0,0,0};}
    __shared__ Blob loaded[FWARPS][32];
    int bucket=begin/32+tile;
    bool done=false;
    for(int base=begin;base<end;base+=32,++bucket){
        if constexpr(infer){
            if(done) break;
        }else if(lane==0) f.bucketTile[bucket]=done ? tile|0x80000000u : tile;
        if(done) continue;
        if(base+lane<end){
            int point=f.ids[f.sortedOrder[base+lane]];
            loaded[warp][lane]=f.blobs[point];
            invDepth[warp][lane]=1.f/f.depth[point];
            if constexpr(infer && SLOPE!=0.f)
                slope[warp][lane]=reinterpret_cast<const float2*>(f.shgrad)[point];
        }
        // The first group starts with black and unit transmittance.
        // Reconstruct that prefix in the backward pass.
        if(!infer && base!=begin){
            #pragma unroll
            for(int j=0;j<PIX;++j)
                f.prefix[AREA*bucket+j*32+lane]=storePrefix(rgba(rgb[j],trans[j]));
        }
        __syncwarp();
        int limit=min(32,end-base);
        #pragma unroll 4
        for(int q=0;q<limit;++q){
            Blob b=loaded[warp][q];
            float du=b.xyab.x-(x0+lane%DX);
            float dv=b.xyab.y-(y0+lane/DX);
            float3 c=color(b);
            #pragma unroll
            for(int j=0;j<PIX;++j) {
                float a=weight(b,du,dv-j*(32/DX));
                if(a>=minA){
                    float next=trans[j]*(1.f-a);
                    if(next>=transCutoff){
                        float k=a*trans[j];
                        rgb[j]=rgb[j]+k*c;
                        if constexpr(infer){
                            float dep=invDepth[warp][q];
                            if constexpr(SLOPE!=0.f){
                                float2 tilt=slope[warp][q];
                                float z=tilt.x*du+tilt.y*(dv-j*(32/DX));
                                // du and dv point back towards the center,
                                // cancelling the sign in d(1/z)/dz.
                                dep+=fminf(Z_CLAMP*dep,fmaxf(-Z_CLAMP*dep,z));
                            }
                            if constexpr(SURFACE_STYLE>0){
                                if(trans[j]>.5f+QUANTILES && next<=.5f+QUANTILES) nearZ[j]=dep;
                                if(trans[j]>.5f && next<=.5f) midZ[j]=dep;
                                if(trans[j]>.5f-QUANTILES && next<=.5f-QUANTILES) farZ[j]=dep;
                            }
                            avg[j]+=k*dep;
                            second[j]+=k*k*dep;
                            weights[j]+=k*k;
                            mode[j]=k>peak[j]?dep:mode[j];
                            peak[j]=fmaxf(peak[j],k);
                        }else{
                            float dep=invDepth[warp][q];
                            if(trans[j]>SOURCE_CROSS && next<=SOURCE_CROSS)midZ[j]=dep;
                            if(f.cam>=f.cams){
                                if(trans[j]>.5f+QUANTILES && next<=.5f+QUANTILES)nearZ[j]=dep;
                                if(trans[j]>.5f-QUANTILES && next<=.5f-QUANTILES)farZ[j]=dep;
                                avg[j]+=k*dep;
                                mode[j]=k>peak[j]?dep:mode[j];
                                peak[j]=fmaxf(peak[j],k);
                            }
                            second[j]+=k*k*dep;
                            weights[j]+=k*k;
                        }
                    }
                    trans[j]=next;
                }
            }
        }
        float maximum=trans[0];
        #pragma unroll
        for(int j=1;j<PIX;++j) maximum=fmaxf(maximum,trans[j]);
        done=__all_sync(MASK,maximum<transCutoff);
    }
    int n=f.w*f.h;
    #pragma unroll
    for(int j=0;j<PIX;++j) {
        int id=pixel(f,tile,32*j+lane);
        if(id>=0){
            float norm=1.f/(1.f-COVERAGE*trans[j]);
            float3 o=norm*rgb[j];
            float3 v={__saturatef(o.x),__saturatef(o.y),__saturatef(o.z)};
            if constexpr(infer){
                f.image[id]=v.x; f.image[id+n]=v.y; f.image[id+2*n]=v.z;
                float main=second[j]/fmaxf(1.e-7f,weights[j]);
                float rear=mode[j],front=avg[j]/fmaxf(1.e-7f,1.f-trans[j]);
                if constexpr(SURFACE_STYLE>0){
                    if(nearZ[j]>0) front=nearZ[j];
                    if(farZ[j]>0) rear=farZ[j];
                    if constexpr(SURFACE_STYLE==1) if(midZ[j]>0)main=midZ[j];
                    if constexpr(SURFACE_STYLE==3) if(midZ[j]>0)main=.40f*midZ[j]+.60f*main;
                }
                f.surface[id]={front,main,rear,1.f-trans[j]};
                continue;
            }
            // Store the uncorrected luma and coverage for the removal test.
            f.surface[id]={.25f*(o.x+o.z)+.5f*o.y,1.f-COVERAGE*trans[j],0,0};
            // Refresh visibility on every global pass and whenever
            // this source tile is revisited in the local photometric fit.
            float idepth=second[j]/fmaxf(1.e-7f,weights[j]);
            if(midZ[j]>0.f) idepth=midZ[j];
            if(f.cam>=f.cams){
                // An interpolated training view has no measured RGB or
                // lens parameters of its own. Its target is synthesized
                // on the sender after this stage, before computing loss.
                f.surface[id].z=idepth;
                // Front and rear depth hypotheses. Scratch until superviseFrame
                // has finished blending and can write the actual target.
                f.surface[id].w=nearZ[j]>0.f?nearZ[j]:avg[j]/fmaxf(1.e-7f,1.f-trans[j]);
                f.target[id]=farZ[j]>0.f?farZ[j]:mode[j];
                f.imageGrad[id]=rgba(o,norm);
                f.image[id]=v.x; f.image[id+n]=v.y; f.image[id+2*n]=v.z;
                continue;
            }
            // The motion prior is half-resolution. Native views update
            // one sample per 2x2 cell at the original sensor location.
            int x=f.dx+(id%f.w)*f.stride, y=f.dy+(id/f.w)*f.stride;
            if(f.sh_step>=0 && (f.stride==2 || ((x|y)&1)==0)){
                int area=f.sourceW==f.w?n/4:n;
                float& prior=f.support[f.cam*area+(y/2)*(f.sourceW/2)+x/2];
                float d=idepth/(idepth+.10f);
                float rate=f.t==0.f?.45f:(f.local?.47f:.14f);
                if(prior==0.f)rate=1.f;
                prior+=rate*(d-prior);
            }
            if(f.local){
                // Fused robust photometric derivative. SSIM on full views
                // handles the cross-tile terms during global correction.
                int source=(f.dy+f.stride*(id/f.w))*f.sourceW+f.dx+f.stride*(id%f.w);
                uchar3 g=ground[source];
                const float *w=f.cc+f.cam*12;
                float k=f.lens[0]*radial(f,id);
                float3 err=correct(v,w)+k*v-(1.f/255.f)*make_float3(g.x,g.y,g.z);
                float3 s=mul(err,err);
                float3 d=mul(err,make_float3(rsqrtf(s.x+.0004f)+18,rsqrtf(s.y+.0004f)+18,rsqrtf(s.z+.0004f)+18));
                d=f.l1*d;
                float3 z={o.x>1?0.f:(1.f+k)*d.x+mix3(d,get3(w,1,0)),
                          o.y>1?0.f:(1.f+k)*d.y+mix3(d,get3(w,1,3)),
                          o.z>1?0.f:(1.f+k)*d.z+mix3(d,get3(w,1,6))};
                z=norm*z;
                f.imageGrad[id]=rgba(z,-mix3(z,o));
                continue;
            }
            // Keep the original rendering for the transmittance derivative.
            f.imageGrad[id]=rgba(o,norm);
            v=correct(v,f.cc+f.cam*12)+(f.lens[0]*radial(f,id))*v;
            f.image[id]=v.x; f.image[id+n]=v.y; f.image[id+2*n]=v.z;
            int source=(f.dy+f.stride*(id/f.w))*f.sourceW+f.dx+f.stride*(id%f.w);
            uchar3 g=ground[source];
            f.target[id]=g.x*(1.f/255.f);
            f.target[id+n]=g.y*(1.f/255.f);
            f.target[id+2*n]=g.z*(1.f/255.f);
        }
    }
}

// Deterministic reduction of per-pixel camera derivatives.
D float warpSum(float x){
    #pragma unroll
    for(int d=16;d;d>>=1) x+=__shfl_down_sync(MASK,x,d);
    return x;
}
#include "edges.cuh"
__global__ void photometricGrad(Frame f,const float *ssimGrad,const float *perceptual){
    float cc[13]={};
    int n=f.w*f.h;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
        float3 orig=xyz(f.imageGrad[i]);
        float rgb[3]={__saturatef(orig.x),__saturatef(orig.y),__saturatef(orig.z)};
        float grad[3];
        #pragma unroll
        for(int k=0;k<3;++k){
            int id=i+k*n;
            float g=ssimGrad[id];
            if(perceptual) g+=perceptual[id];
            grad[k]=g;
            cc[9+k]+=g;
            #pragma unroll
            for(int j=0;j<3;++j) cc[j*3+k]+=rgb[j]*g;
        }
        // Retain the original camera response objective.
        float edge=details::strength(f,i,n);
        float3 g={grad[0]+.75f*edge,grad[1]+1.5f*edge,grad[2]+.75f*edge};
        if(f.cam>=f.cams){
            float3 d=f.imageGrad[i].w*g;
            f.imageGrad[i]=rgba(d,-mix3(d,orig));
            continue;
        }
        float r2=radial(f,i);
        cc[12]+=r2*mix3(g,make_float3(rgb[0],rgb[1],rgb[2]));
        float mult=1.f+r2*f.lens[0];
        const float* w=f.cc+f.cam*12;
        float3 d={orig.x>1 ? 0.f : mult*g.x+mix3(g,get3(w,1,0)),
                  orig.y>1 ? 0.f : mult*g.y+mix3(g,get3(w,1,3)),
                  orig.z>1 ? 0.f : mult*g.z+mix3(g,get3(w,1,6))};
        // y=R/(1-cT). Its RGB gradient is scaled by 1/(1-cT).
        // Starting the reverse residual at -grad_R dot y includes the
        // derivative of the denominator with respect to transparency.
        d=f.imageGrad[i].w*d;
        f.imageGrad[i]=rgba(d,-mix3(d,orig));
    }
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    #pragma unroll
    for(int k=0;k<13;++k) {
        float v=warpSum(cc[k]);
        if(lane==0) f.colorGrad[k*(gridDim.x*4)+blockIdx.x*4+warp]=v;
    }
}

D void adam(float* p,float* m,float* v,int i,float g,float rate,float b1,float b2){
    float a=m[i]+.1f*(g-m[i]);
    float b=.999f*v[i]+.001f*g*g;
    m[i]=a; v[i]=b;
    p[i]-=rate*(a*b1)/(sqrtf(b*b2)+1.e-15f);
}
constexpr int LOSS_BLOCKS=1024;
__global__ void updateColors(Frame f){
    int id=blockIdx.x;
    float g=0;
    if(id==12*f.cams){
        const float *base=f.colorGrad+12*LOSS_BLOCKS*4;
        for(int i=threadIdx.x;i<LOSS_BLOCKS*4;i+=32) g+=base[i];
        g=warpSum(g);
        if(!threadIdx.x){
            adam(f.lens,f.lens+1,f.lens+2,0,g+.001f*f.lens[0],2*f.lr[10],f.b1,f.b2);
            f.lens[0]=fminf(.24f,fmaxf(-.32f,f.lens[0]));
        }
        return;
    }
    if(id/12==f.cam){
        const float *base=f.colorGrad+(id%12)*LOSS_BLOCKS*4;
        for(int i=threadIdx.x;i<LOSS_BLOCKS*4;i+=32) g+=base[i];
        g=warpSum(g);
    }
    if(!threadIdx.x)
        adam(f.cc,f.ccm,f.ccv,id,g+f.regCC*f.cc[id],f.lr[10],f.b1,f.b2);
}

constexpr int BWARPS=4;
__global__ void __launch_bounds__(BWARPS*32) blendGrad(Frame f,int buckets){
    // Systolic scan of the pixels through each depth-ordered group. Lane l
    // owns splat l and receives a running transmittance and one scalar
    // residual (the remaining color dotted with the upstream gradient).
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int bucket=blockIdx.x*BWARPS+warp;
    if(bucket>=buckets) return;
    unsigned code=f.bucketTile[bucket];
    if(code==0xffffffffu) return;
    int tile=code&0x7fffffff;
    int base=f.tileStart[tile];
    int index=base+(bucket-base/32-tile)*32+lane;
    bool valid=index<f.tileEnd[tile];
    int instance=valid ? f.sortedOrder[index] : 0;
    if(code>>31){
        if(valid){
            f.partialShape[instance]={};
            f.partialColor[instance]={};
            f.partialAlpha[instance]=0;
            f.rayStats[instance]={};
        }
        return;
    }
    Blob b=valid ? f.blobs[f.ids[instance]] : Blob{};
    float3 c=color(b);
    float u=b.xyab.x-(tile%f.cols)*DX;
    float v=b.xyab.y-(tile/f.cols)*DY;
    __shared__ float4 deriv[BWARPS][AREA];
    __shared__ float2 init[BWARPS][AREA+32];
    __shared__ float2 ys[BWARPS][AREA];
    __shared__ float prefixY[BWARPS][AREA+32];
    prefixY[warp][AREA+lane]=0.f;
    init[warp][AREA+lane]={};
    #pragma unroll
    for(int j=lane;j<AREA;j+=32){
        int pix=pixel(f,tile,j);
        float4 p=bucket==base/32+tile ? float4{0.f,0.f,0.f,1.f} : loadPrefix(f.prefix[AREA*bucket+j]);
        float4 d=pix<0?float4{}:f.imageGrad[pix];
        deriv[warp][j]=d;
        float4 yy=pix<0?float4{}:f.surface[pix];
        ys[warp][j]={yy.x,yy.y};
        prefixY[warp][j]=.25f*(p.x+p.z)+.5f*p.y;
        init[warp][j]={pix<0?0.f:p.w,mix3(xyz(d),xyz(p))+d.w};
    }
    __syncwarp();
    float gx=0,gy=0,gxx=0,gxy=0,gyy=0,ga=0;
    float3 gc={};
    float T=0,residual=0;
    float prefix=0.f,energy=0.f,removal=0.f;
    float luma=.25f*(c.x+c.z)+.5f*c.y;
    #pragma unroll 4
    for(int k=0;k<AREA+31;++k){
        int px=(k-lane)&(AREA-1);
        float x=u-px%DX, y=v-px/DX;
        float a=weight(b,x,y);
        float2 s=init[warp][k];
        float3 d=xyz(deriv[warp][px]);
        float prior=__shfl_up_sync(MASK,T,1);
        float rem=__shfl_up_sync(MASK,residual,1);
        float old=lane ? prior : s.x;
        float scan=__shfl_up_sync(MASK,prefix,1);
        prefix=lane ? scan : prefixY[warp][k];
        float2 yd=ys[warp][px];
        residual=lane ? rem : s.y;
        T=a>=minA?old*(1.f-a):old;
        if(a>=minA && T>=transCutoff){
            // With y=RGB/D and D=1-kT_final the exact luminance loss on
            // deletion is a*(prefix+T*c-y)/(D-a). The floor and clamp
            // suppress errors in half-precision prefixes for opaque layers.
            float mass=old*a/fmaxf(.02f,yd.y);
            float change=a*(prefix+old*luma-yd.x)/fmaxf(.003f,yd.y-a);
            energy+=mass*mass;
            removal+=fminf(change*change,mass*mass+.000001f);
            prefix+=old*a*luma;
            float dot=old*mix3(c,d);
            float g=a*(residual+dot)/(1.f-a);
            residual+=a*dot;
            gc=gc+(a*old)*d;
            ga+=g;
            gx-=g*(b.xyab.z*x+b.xyab.w*y);
            gy-=g*(b.attr.x*y+b.xyab.w*x);
            gxx+=g*x*x;
            gxy+=g*x*y;
            gyy+=g*y*y;
        }
    }
    if(valid){
        f.partialShape[instance]=storeGrad({gx,gy,gxx,gxy});
        f.partialColor[instance]=storeGrad(rgba(gc,gyy));
        f.partialAlpha[instance]=ga;
        f.rayStats[instance]={energy,removal};
    }
}

// A 244's compressed Adam moments with a tunable gradient prediction.
// The first moment is stored relative to the RMS. The upper 16 bits
// store the log RMS with .0005 spacing, near the per-visit decay.
D void optimize(const Frame& f,int k,float grad,float rate){
    float mix=f.local?f.lr[9]:LOOKAHEAD;
    if constexpr(COMPRESS_ADAM){
        auto word=reinterpret_cast<unsigned*>(f.m)+k;
        unsigned bits=*word;
        float old=exp2f((int(bits>>16)-64640)*(.0005f/0.69314718f));
        float prev=__half2float(__ushort_as_half((unsigned short)bits))*old;
        float a=prev+.1f*(grad-prev);
        float rms=sqrtf(fmaxf(.999f*old*old+.001f*grad*grad,1.e-28f));
        int e=__float2int_rn(fmaf(1386.29436f,__log2f(rms),64640.f));
        *word=__half_as_ushort(__float2half_rn(a/rms))|(unsigned(max(0,min(e,65535)))<<16);
        float direction=a+mix*(grad-a);
        f.p[k]-=rate*(direction*f.b1)/(rms*sqrtf(f.b2)+1.e-15f);
    }else{
        float a=f.m[k]+.1f*(grad-f.m[k]);
        float b=.999f*f.v[k]+.001f*grad*grad;
        f.m[k]=a;f.v[k]=b;
        f.p[k]-=rate*((a+mix*(grad-a))*f.b1)/(sqrtf(b*f.b2)+1.e-15f);
    }
}
D void apply(const Frame& f,int i,int channel,float grad,int rate){
    int k=channel*f.n+i;
    optimize(f,k,grad,f.lr[rate]);
}
D void apply3(const Frame& f,int i,int channel,float3 grad,int rate){
    apply(f,i,channel,grad.x,rate);
    apply(f,i,channel+1,grad.y,rate);
    apply(f,i,channel+2,grad.z,rate);
}
D float3 covarianceGrad(const Frame &f, int i, const Axes &rot, float3 a, float3 b, float3 c,
                        float3 gdiag) {
    // Differentiate the rotation matrix then project onto the tangent
    // plane of the normalized quaternion.
    float r=rot.r,x=rot.x,y=rot.y,z=rot.z;
    float gr=2.f*(z*(b.x-a.y)+y*(a.z-c.x)+x*(c.y-b.z));
    float gx=2.f*(r*(c.y-b.z)+y*(b.x+a.y)+z*(a.z+c.x)-2*x*(b.y+c.z));
    float gy=2.f*(r*(a.z-c.x)+x*(b.x+a.y)+z*(c.y+b.z)-2*y*(a.x+c.z));
    float gz=2.f*(r*(b.x-a.y)+x*(a.z+c.x)+y*(b.z+c.y)-2*z*(a.x+b.y));
    float proj=gr*r+gx*x+gy*y+gz*z;
    apply(f,i,QUAT,rot.inv*(gr-r*proj),3);
    apply(f,i,QUAT+1,rot.inv*(gx-x*proj),3);
    apply(f,i,QUAT+2,rot.inv*(gy-y*proj),3);
    apply(f,i,QUAT+3,rot.inv*(gz-z*proj),3);
    return {gdiag.x+f.regS*sqrtf(rot.s2.x),gdiag.y+f.regS*sqrtf(rot.s2.y),
            gdiag.z+f.regS*sqrtf(rot.s2.z)};
}

constexpr int CHUNK=256;
D void reduceChunk(const Frame& f, int begin, int end, int stride, int lane){
    float4 shape={},color={};
    float alpha=0.f,energy=0.f,removal=0.f;
    for(int j=begin+lane*stride;j<end;j+=32*stride){
        float4 a=loadGrad(f.partialShape[j]),b=loadGrad(f.partialColor[j]);
        alpha+=f.partialAlpha[j];
        float2 r=f.rayStats[j];energy+=r.x;removal+=r.y;
        shape.x+=a.x; shape.y+=a.y; shape.z+=a.z; shape.w+=a.w;
        color.x+=b.x; color.y+=b.y; color.z+=b.z; color.w+=b.w;
    }
    shape={warpSum(shape.x),warpSum(shape.y),warpSum(shape.z),warpSum(shape.w)};
    color={warpSum(color.x),warpSum(color.y),warpSum(color.z),warpSum(color.w)};
    alpha=warpSum(alpha);energy=warpSum(energy);removal=warpSum(removal);
    if(!lane){
        f.partialShape[begin]=storeGrad(shape);
        f.partialColor[begin]=storeGrad(color);
        f.partialAlpha[begin]=alpha;
        f.rayStats[begin]={energy,removal};
    }
}
// Each point covering at least two full chunks intersects at least
// floor(length/CHUNK) multiples of CHUNK. Assign those warps disjoint
// subranges and combine the results in a second, much shorter pass.
__global__ void reduceChunks(Frame f){
    int j=(blockIdx.x*4+threadIdx.x/32)*CHUNK;
    if(j>=f.count) return;
    int i=f.ids[j];
    int begin=i?f.offset[i-1]:0, end=f.offset[i];
    int chunks=(end-begin)/CHUNK, k=(j-begin)/CHUNK;
    if(chunks<2 || k>=chunks) return;
    int start=begin+k*CHUNK;
    reduceChunk(f,start,k+1==chunks?end:start+CHUNK,1,threadIdx.x%32);
}
__global__ void reduceLarge(Frame f){
    int lane=threadIdx.x%32;
    for(int slot=blockIdx.x*4+threadIdx.x/32;slot<f.large[0];slot+=4*gridDim.x){
        int i=f.large[slot+1];
        int begin=i?f.offset[i-1]:0, end=f.offset[i];
        if(end-begin<=SMALL) continue;
        int chunks=(end-begin)/CHUNK;
        if(chunks>=2) reduceChunk(f,begin,begin+chunks*CHUNK,CHUNK,lane);
        else reduceChunk(f,begin,end,1,lane);
    }
}
__global__ void __launch_bounds__(128,3) updatePoints(Frame f){
    shiftIntrinsics(f);
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    // The unsorted emission array consists of one contiguous range
    // per Gaussian, ordered by point index. In a local pass most
    // ranges are empty. Launch a thread per emission and let only
    // the first thread of each nonempty range update its point.
    if(f.local){
        if(i>=f.count)return;
        unsigned point=f.ids[i];
        if(i && f.ids[i-1]==point)return;
        i=point;
    }else if(i>=f.n)return;
    int start=i?f.offset[i-1]:0;
    int stop=f.offset[i];
    if(f.local && stop==start) return;
    float ux=0,uy=0,xx=0,xy=0,yy=0,ga=0,energy=0,removal=0;
    float3 gc={};
    if(stop-start>SMALL) stop=start+1;
    for(int j=start;j<stop;++j){
        float4 shape=loadGrad(f.partialShape[j]);
        float4 color=loadGrad(f.partialColor[j]);
        ux+=shape.x; uy+=shape.y;
        xx+=shape.z; xy+=shape.w; yy+=color.w;
        gc=gc+xyz(color);
        ga+=f.partialAlpha[j];
        float2 r=f.rayStats[j];energy+=r.x;removal+=r.y;
    }
    if(f.cam<f.cams){
        // A moving-window estimate for each real training direction.
        // Do not erase the unseen fraction of a local crop.
        float &v=f.visible[f.cam*f.n+i];
        v=f.local?fmaxf(.88f*v,energy):.32f*v+.68f*energy;
    }
    float2 old=f.impact[i];
    float blend=f.local?.023f:.043f;
    f.impact[i]={old.x+blend*(energy-old.x),old.y+blend*(removal-old.y)};
    int n=f.n;
    float3 world=get3(f.p,n,i);
    float3 gp={},da={},db={},dc={},diag={};
    float4 dcal={};
    Axes rot(f,i);
    if(start!=stop){
        Blob blob=f.blobs[i];
        float3 col=color(blob);
        if(f.t>0.f && f.angular->base>0.f)
            col=make_float3(.5f,.5f,.5f)+Y00*get3(f.p,f.n,DC*f.n+i);
        gc.x=col.x>0 ? gc.x : 0.f;
        gc.y=col.y>0 ? gc.y : 0.f;
        gc.z=col.z>0 ? gc.z : 0.f;

        float u=ux*f.w*.5f,v=uy*f.h*.5f;
        f.gradSum[i]+=sqrtf(u*u+v*v);
        f.observations[i]+=1.f;
        // Gradient in projected covariance coordinates, 2 dL/dSigma.
        float a=blob.xyab.z,h=blob.xyab.w,c=blob.attr.x;
        float a0=a*xx+h*xy, a1=a*xy+h*yy;
        float b0=h*xx+c*xy, b1=h*xy+c*yy;
        float kxx=a0*a+a1*h;
        float kxy=a0*h+a1*c;
        float kyy=b0*h+b1*c;
        Projection p(f,world);
        float3 dx=rot.toLocal(p.gx),dy=rot.toLocal(p.gy);
        float3 dX=mul(rot.s2,kxx*dx+kxy*dy);
        float3 dY=mul(rot.s2,kxy*dx+kyy*dy);
        da=p.gx.x*dX+p.gy.x*dY;
        db=p.gx.y*dX+p.gy.y*dY;
        dc=p.gx.z*dX+p.gy.z*dY;
        diag=mul(dx,dX)+mul(dy,dY);

        float3 row=xyz(f.view[2]);
        float3 dgx=rot.toWorld(dX),dgy=rot.toWorld(dY);
        if(!f.local){
            float r=1.f/f.stride;
            dcal={(ux*p.nx+mix3(p.gx,dgx)/f.fx)*r,
                  (uy*p.ny+mix3(p.gy,dgy)/f.fy)*r,ux*r,uy*r};
        }
        gp=(ux-mix3(dgx,row)/p.z)*p.gx+(uy-mix3(dgy,row)/p.z)*p.gy
           -((mix3(dgx,p.gx)+mix3(dgy,p.gy))/p.z)*row;
    }
    if(!f.local){
        int lane=threadIdx.x%32;
        int count=min(32,f.n-(i-lane));
        unsigned valid=__activemask();
        // Group one camera gradient per warp. Out-of-bounds lanes at
        // the very end of a point array must not enter the reduction.
        #pragma unroll
        for(int gap=16;gap>0;gap/=2){
            float4 v={__shfl_down_sync(valid,dcal.x,gap),__shfl_down_sync(valid,dcal.y,gap),
                      __shfl_down_sync(valid,dcal.z,gap),__shfl_down_sync(valid,dcal.w,gap)};
            if(lane+gap<count){
                dcal.x+=v.x;dcal.y+=v.y;dcal.z+=v.z;dcal.w+=v.w;
            }
        }
        if(!lane) reinterpret_cast<float4*>(f.scratch)[i/32]=dcal;
    }
    if(f.local){
        if(ga==0 && gc.x==0 && gc.y==0 && gc.z==0) return;
        // In a moving tile the support may be a thin fringe of a mostly
        // static splat. Compare the footprint's visible energy against
        // near-term visibility in this camera and the all-view estimate.
        float prior=f.visible[f.cam*f.n+i];
        float support=(energy+.0015f)/(energy+.011f+.23f*prior+.08f*old.x);
        float deficit=fminf(1.f,1.f-1.36f*support);
        f.lr[0]*=1.f-f.lr[1]*deficit;
        float mult=1.f-f.lr[5]*deficit;
        f.lr[2]*=mult; f.lr[3]*=mult; f.lr[4]*=mult;
        f.lr[8]*=1.f-f.lr[6]*deficit;
        f.activity[i]+=1.f-f.lr[7]*deficit;
    }
    float3 gs=covarianceGrad(f,i,rot,da,db,dc,diag);
    apply3(f,i,LOGS,gs,2);
    // Adapt the world-space learning rate to splat size. The lower
    // bound prevents small, poorly initialized points getting stuck.
    float var=(rot.s2.x+rot.s2.y+rot.s2.z)*(1.f/3);
    float speed=__powf(var/(EXTENT*EXTENT),RATE_SIZE);
    if constexpr(RATE_DEPTH>0.f){
        float z=mix3(xyz(f.view[2]),world)+f.view[2].w;
        speed*=__powf(fmaxf(.25f,z/f.depthRef),RATE_DEPTH);
    }
    float lr=f.lr[0]*fminf(2.6f,fmaxf(.40f,speed));
    optimize(f,i,gp.x,lr);
    optimize(f,i+n,gp.y,lr);
    optimize(f,i+2*n,gp.z,lr);
    float op=sigmoid(f.p[OP*n+i]);
    float gOp=(ga+f.regO*op)*(1.f-op);
    apply(f,i,OP,gOp,4);
    apply3(f,i,DC,Y00*gc,8);
    if(f.t>0 && !f.local && f.angular->rate>0.f){
        float2 grad={};
        shade(f,i,world,grad);
        float d=gc.x+gc.y+gc.z;
        #pragma unroll
        for(int j=0;j<2;j++){
            int ix=(14+j)*f.n+i;
            float g=d*(j?grad.y:grad.x)+f.angular->penalty*f.p[ix]/f.n;
            optimize(f,ix,g,f.angular->rate);
            f.p[ix]=fminf(1.f,fmaxf(-1.f,f.p[ix]));
        }
    }
}
__global__ void calibrate(Frame f){
    // Independent Adam moments for each training camera intrinsic.
    float d=0.f;
    int c=blockIdx.x;
    auto buf=reinterpret_cast<float*>(f.scratch);
    for(int i=threadIdx.x;i<(f.n+31)/32;i+=blockDim.x) d+=buf[4*i+c];
    d=warpSum(d);
    __shared__ float reduced[32];
    if(!(threadIdx.x%32)) reduced[threadIdx.x/32]=d;
    __syncthreads();
    if(threadIdx.x>=32)return;
    d=warpSum(threadIdx.x<blockDim.x/32?reduced[threadIdx.x]:0.f);
    if(threadIdx.x) return;
    int k=f.cam*4+c;
    float* p=reinterpret_cast<float*>(f.calibration);
    float* m=p+4*f.cams;
    float* v=m+4*f.cams;
    float rate=(f.t>0?.003f:.045f)*(c<2?1.5f:1.f);
    d+=.00027f*p[k];
    m[k]=.8f*m[k]+.2f*d;
    v[k]=.95f*v[k]+.05f*d*d;
    p[k]=fminf(2.4f,fmaxf(-2.4f,p[k]-rate*m[k]/(sqrtf(v[k])+1.e-10f)));
}
#define CHECK(call) do {cudaError_t e=(call);if(e!=cudaSuccess) return -int(e);}while(0)
extern "C" int forward(Options *opts,const View *view,const Buffers *buf,
                       const uchar3* rgb,size_t scratchSize){
    Frame f(*opts,*view,*buf);
    int blocks=(f.n+THREADS-1)/THREADS;
    CHECK(cudaMemset(f.large,0,sizeof(unsigned)));
    CHECK(cudaMemset(f.large+f.n+1,0,sizeof(unsigned)));
    if(f.cams==1) project<true><<<blocks,THREADS>>>(f);
    else project<false><<<blocks,THREADS>>>(f);
    largeFootprints<false><<<GROUPS,128>>>(f);
    giantFootprints<false><<<512,256>>>(f);
    size_t size=scratchSize;
    CHECK(scanOffsets(f.scratch,size,f.offset,f.n));
    CHECK(cudaMemcpy(&f.count,f.offset+f.n-1,sizeof(int),cudaMemcpyDeviceToHost));
    opts->count=f.count;
    if(f.count>f.capacity) return f.count;
    if(f.local && !f.count)return 0;
    int tiles=f.cols*f.rows;
    if(f.count){
        expand<<<blocks,THREADS>>>(f);
        largeFootprints<true><<<GROUPS,128>>>(f);
        giantFootprints<true><<<512,256>>>(f);
        size=scratchSize;
        CHECK(sortTiles(f.scratch,size,f.keys,f.sortedKeys,f.order,f.sortedOrder,f.count));
    }
    CHECK(cudaMemset(f.tileStart,0,tiles*sizeof(int)));
    CHECK(cudaMemset(f.tileEnd,0,tiles*sizeof(int)));
    CHECK(cudaMemset(f.bucketTile,0xff,(tiles+(f.count+31)/32)*sizeof(int)));
    if(f.count) ranges<<<(f.count+255)/256,256>>>(f);
    if(f.cams==1) render<true><<<(tiles+FWARPS-1)/FWARPS,32*FWARPS>>>(f,rgb);
    else render<false><<<(tiles+FWARPS-1)/FWARPS,32*FWARPS>>>(f,rgb);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int backward(const Options *opts,const View *view,const Buffers *buf,
                        const float *ssimGrad,const float *perceptual) {
    Frame f(*opts,*view,*buf);
    if(f.local && !f.count)return 0;
    if(!f.local) photometricGrad<<<LOSS_BLOCKS,128>>>(f,ssimGrad,perceptual);
    if(f.lr[10]!=0.f) updateColors<<<12*f.cams+1,32>>>(f);
    int buckets=f.cols*f.rows+(f.count+31)/32;
    blendGrad<<<(buckets+BWARPS-1)/BWARPS,32*BWARPS>>>(f,buckets);
    if(f.count) reduceChunks<<<(f.count+4*CHUNK-1)/(4*CHUNK),128>>>(f);
    reduceLarge<<<GROUPS,128>>>(f);
    updatePoints<<<((f.local?f.count:f.n)+127)/128,128>>>(f);
    if(!f.local && f.cam<f.cams && f.step>=64) calibrate<<<4,256>>>(f);
    CHECK(cudaGetLastError());
    return 0;
}

#include "features.cuh"
#include "orientation.cuh"
#include "local.cuh"
#include "refine.cuh"
#include "texture.cuh"
#include "recovery.cuh"

#endif

#if defined(BUILD_MAIN)
#include "tracking.cuh"
#include "semiglobal.cuh"
#endif
