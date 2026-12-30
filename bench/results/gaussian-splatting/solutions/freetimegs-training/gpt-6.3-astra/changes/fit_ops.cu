// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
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
constexpr float minA = 1.f/255.f, transCutoff = .0001f;
constexpr float Y00 = .28209479177387814f;
constexpr unsigned MASK = 0xffffffffu;

struct Options {
    int n, w, h, bands, degree, capacity, count, cam, cams, step, sh_step, sh_period, sourceW, dx, dy, stride;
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
struct Buffers {
    float *p, *m, *v, *shgrad, *cc, *ccm, *ccv;
    bool *fixed;
    float *gradSum, *observations;
    Blob *blobs;
    int4 *boxes;
    float *depth;
    unsigned *offset, *tileStart, *tileEnd;
    unsigned *keys, *order, *ids, *sortedKeys, *sortedOrder, *bucketTile;
    float4 *prefix, *partialColor, *partialShape;
    float *partialAlpha;
    float *image, *target;
    float4 *imageGrad;
    float *colorGrad;
    void *scratch;
    unsigned *large;
    uint4 *appearance;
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

enum Channels { POS=0, VEL=3, LOGS=6, QUAT=9, OP=13, TIME=14, DUR=15, GATE=16, DC=17, SH=20 };
struct Motion {
    float gate, dt, shape, falloff, op, visibility;
    D Motion(const Frame &f, int i){
        int n=f.n;
        gate=sigmoid(20*f.p[GATE*n+i]);
        dt=f.t-f.p[TIME*n+i];
        shape=sigmoid(f.p[DUR*n+i]);
        float a=dt/fmaxf(1.e-6f,f.duration*shape);
        falloff=__expf(-.5f*a*a);
        op=sigmoid(f.p[OP*n+i]);
        visibility=gate+(1-gate)*falloff;
    }
};

struct Axes {
    float r,x,y,z,inv;
    float3 a,b,c,s2;
    D Axes(const Frame &f,int i){
        const float *p=f.p+i;
        int n=f.n;
        r=p[QUAT*n]; x=p[(QUAT+1)*n]; y=p[(QUAT+2)*n]; z=p[(QUAT+3)*n];
        inv=rsqrtf(fmaxf(r*r+x*x+y*y+z*z,1.e-20f));
        r*=inv;x*=inv;y*=inv;z*=inv;
        // Rows of the local-to-world rotation matrix.
        a={1-2*(y*y+z*z), 2*(x*y-r*z), 2*(x*z+r*y)};
        b={2*(x*y+r*z), 1-2*(x*x+z*z), 2*(y*z-r*x)};
        c={2*(x*z-r*y), 2*(y*z+r*x), 1-2*(x*x+y*y)};
        s2={__expf(2*p[LOGS*n]),__expf(2*p[(LOGS+1)*n]),__expf(2*p[(LOGS+2)*n])};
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

D void basis(float3 dir,float *b) {
    float x=dir.x,y=dir.y,z=dir.z;
    float xx=x*x,yy=y*y,zz=z*z;
    b[0]=-.488602512f*y; b[1]=.488602512f*z; b[2]=-.488602512f*x;
    b[3]=1.09254843f*x*y; b[4]=-1.09254843f*y*z;
    b[5]=.315391565f*(2*zz-xx-yy); b[6]=-1.09254843f*x*z;
    b[7]=.546274215f*(xx-yy);
    b[8]=-.59004359f*y*(3*xx-yy); b[9]=2.89061144f*x*y*z;
    b[10]=-.45704580f*y*(4*zz-xx-yy); b[11]=.37317633f*z*(2*zz-3*xx-3*yy);
    b[12]=-.45704580f*x*(4*zz-xx-yy); b[13]=1.44530572f*z*(xx-yy);
    b[14]=-.59004359f*x*(xx-3*yy);
}
// Packed snapshot of eight coefficients per channel and point.
struct SHBlock {
    uint4 r,g,b;
    D SHBlock(const Frame &f,int i,int k){
        auto p=f.appearance+k*f.n+i;
        r=p[0]; g=p[2*f.n]; b=p[4*f.n];
    }
    D float3 read(int k) const {
        return {__half2float(reinterpret_cast<const __half*>(&r)[k]),
                __half2float(reinterpret_cast<const __half*>(&g)[k]),
                __half2float(reinterpret_cast<const __half*>(&b)[k])};
    }
};
// Directional component of the position derivative. Accumulate the
// derivatives of spherical harmonics with the three color gradients.
D float3 angularGradient(const Frame& f,int i,float3 world,float3 colorGrad){
    float3 ray=world-f.center;
    float norm=rsqrtf(fmaxf(1.e-12f,mix3(ray,ray)));
    float3 d=norm*ray;
    float x=d.x,y=d.y,z=d.z;
    float w[15];
    #pragma unroll
    for(int j=0;j<2;++j){
        SHBlock block(f,i,j);
        #pragma unroll
        for(int k=0;k<8;++k)
            if(j*8+k<15) w[j*8+k]=j*8+k<f.bands?mix3(colorGrad,block.read(k)):0.f;
    }
    float xx=x*x, yy=y*y, zz=z*z, xy=x*y, yz=y*z, xz=x*z;
    float3 g;
    g.x=-.488602512f*w[2]+1.09254843f*(w[3]*y-w[6]*z+w[7]*x)-.63078313f*w[5]*x;
    g.y=-.488602512f*w[0]+1.09254843f*(w[3]*x-w[4]*z-w[7]*y)-.63078313f*w[5]*y;
    g.z= .488602512f*w[1]-1.09254843f*(w[4]*y+w[6]*x)+1.26156626f*w[5]*z;
    if(f.bands==15){
        g.x+=-.59004359f*(6*xy*w[8]+3*(xx-yy)*w[14])+2.89061144f*yz*w[9]
            -.45704580f*((4*zz-3*xx-yy)*w[12]-2*xy*w[10])
            +xz*(2.89061144f*w[13]-2.23905798f*w[11]);
        g.y+=-.59004359f*(3*(xx-yy)*w[8]-6*xy*w[14])+2.89061144f*xz*w[9]
            -.45704580f*((4*zz-xx-3*yy)*w[10]-2*xy*w[12])
            -yz*(2.89061144f*w[13]+2.23905798f*w[11]);
        g.z+=2.89061144f*xy*w[9]-3.6563664f*(yz*w[10]+xz*w[12])
            +1.11952899f*(2*zz-xx-yy)*w[11]+1.44530572f*(xx-yy)*w[13];
    }
    return norm*(g-mix3(g,d)*d);
}

D float3 radiance(const Frame& f, int i, float3 world){
    float3 rgb=make_float3(.5f,.5f,.5f)+Y00*get3(f.p,f.n,DC*f.n+i);
    float b[15]; basis(unit(world-f.center),b);
    #pragma unroll
    for(int j=0;j<2;++j) if(j*8<f.bands){
        SHBlock block(f,i,j);
        #pragma unroll
        for(int k=0;k<8;++k)
            if(j*8+k<15 && j*8+k<f.bands) rgb=rgb+b[j*8+k]*block.read(k);
    }
    return {fmaxf(0.f,rgb.x),fmaxf(0.f,rgb.y),fmaxf(0.f,rgb.z)};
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

constexpr int SMALL=12;
constexpr int GROUPS=2048;
constexpr int GIANT=1024;
__global__ void project(Frame f){
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=f.n;
    if(i>=n) return;
    f.offset[i]=0;
    Motion m(f,i);
    float op=m.visibility*m.op;
    if(!(op>=minA)) return;
    float3 world=get3(f.p,n,i)+m.dt*get3(f.p,n,VEL*n+i);
    Projection p(f,world);
    if(!(p.z>.2f)) return;
    float u=f.fx*p.nx+f.cx-.5f, v=f.fy*p.ny+f.cy-.5f;
    Axes rot(f,i);
    float3 dx=rot.toLocal(p.gx),dy=rot.toLocal(p.gy);
    float3 sx=mul(rot.s2,dx),sy=mul(rot.s2,dy);
    float lowpass=.3f/float(f.stride*f.stride);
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
                bool hit=intersects(b,x,y,r2);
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
    f.boxes[i]={x0,y0,width+(height<<16),int(mask)};
}

D unsigned depthCode(const Frame& f,int i){
    int bits=32-f.tilebits;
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
            unsigned flags=__ballot_sync(MASK,k<count && intersects(b,x,y,r2));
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
            bool hit=k<count && intersects(b,x,y,r2);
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

constexpr int FWARPS=4;
__global__ void render(Frame f, const uchar3* ground) {
    // One warp blends a tile in groups of 32. Save prefix composites only
    // at group boundaries. Each lane owns a short column of pixels.
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int tile=blockIdx.x*FWARPS+warp;
    if(tile>=f.cols*f.rows) return;
    int begin=f.tileStart[tile], end=f.tileEnd[tile];
    int x0=(tile%f.cols)*DX, y0=(tile/f.cols)*DY;
    constexpr int PIX=AREA/32;
    float trans[PIX];
    float3 rgb[PIX];
    #pragma unroll
    for(int j=0;j<PIX;++j){trans[j]=1.f; rgb[j]={0,0,0};}
    __shared__ Blob loaded[FWARPS][32];
    int bucket=begin/32+tile;
    bool done=false;
    for(int base=begin;base<end;base+=32,++bucket){
        if(lane==0) f.bucketTile[bucket]=done ? tile|0x80000000u : tile;
        if(done) continue;
        if(base+lane<end) loaded[warp][lane]=f.blobs[f.ids[f.sortedOrder[base+lane]]];
        // The first group starts with black and unit transmittance.
        // Reconstruct that prefix in the backward pass.
        if(base!=begin){
            #pragma unroll
            for(int j=0;j<PIX;++j)
                f.prefix[AREA*bucket+j*32+lane]=rgba(rgb[j],trans[j]);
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
                    if(next>=transCutoff)
                        rgb[j]=rgb[j]+(a*trans[j])*c;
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
            float3 v={__saturatef(rgb[j].x),__saturatef(rgb[j].y),__saturatef(rgb[j].z)};
            // Keep the original rendering for the transmittance derivative.
            f.imageGrad[id]=rgba(rgb[j],0);
            v=correct(v,f.cc+f.cam*12);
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
__global__ void photometricGrad(Frame f,const float *ssimGrad,const float *perceptual){
    float cc[12]={};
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
        float3 g={grad[0],grad[1],grad[2]};
        const float* w=f.cc+f.cam*12;
        float3 d={orig.x>1 ? 0.f : g.x+mix3(g,get3(w,1,0)),
                  orig.y>1 ? 0.f : g.y+mix3(g,get3(w,1,3)),
                  orig.z>1 ? 0.f : g.z+mix3(g,get3(w,1,6))};
        f.imageGrad[i]=rgba(d,-mix3(d,orig));
    }
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    #pragma unroll
    for(int k=0;k<12;++k) {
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
        }
        return;
    }
    Blob b=valid ? f.blobs[f.ids[instance]] : Blob{};
    float3 c=color(b);
    float u=b.xyab.x-(tile%f.cols)*DX;
    float v=b.xyab.y-(tile/f.cols)*DY;
    __shared__ float4 deriv[BWARPS][AREA];
    __shared__ float2 init[BWARPS][AREA+32];
    init[warp][AREA+lane]={};
    #pragma unroll
    for(int j=lane;j<AREA;j+=32){
        int pix=pixel(f,tile,j);
        float4 p=bucket==base/32+tile ? float4{0.f,0.f,0.f,1.f} : f.prefix[AREA*bucket+j];
        float4 d=pix<0?float4{}:f.imageGrad[pix];
        deriv[warp][j]=d;
        init[warp][j]={pix<0?0.f:p.w,mix3(xyz(d),xyz(p))+d.w};
    }
    __syncwarp();
    float gx=0,gy=0,gxx=0,gxy=0,gyy=0,ga=0;
    float3 gc={};
    float T=0,residual=0;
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
        residual=lane ? rem : s.y;
        T=a>=minA?old*(1.f-a):old;
        if(a>=minA && T>=transCutoff){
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
        f.partialShape[instance]={gx,gy,gxx,gxy};
        f.partialColor[instance]=rgba(gc,gyy);
        f.partialAlpha[instance]=ga;
    }
}

D void apply(const Frame& f,int i,int channel,float grad,int rate){
    int k=channel*f.n+i;
    adam(f.p,f.m,f.v,k,grad,f.lr[rate],f.b1,f.b2);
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
    float alpha=0.f;
    for(int j=begin+lane*stride;j<end;j+=32*stride){
        float4 a=f.partialShape[j],b=f.partialColor[j];
        alpha+=f.partialAlpha[j];
        shape.x+=a.x; shape.y+=a.y; shape.z+=a.z; shape.w+=a.w;
        color.x+=b.x; color.y+=b.y; color.z+=b.z; color.w+=b.w;
    }
    shape={warpSum(shape.x),warpSum(shape.y),warpSum(shape.z),warpSum(shape.w)};
    color={warpSum(color.x),warpSum(color.y),warpSum(color.z),warpSum(color.w)};
    alpha=warpSum(alpha);
    if(!lane){
        f.partialShape[begin]=shape;
        f.partialColor[begin]=color;
        f.partialAlpha[begin]=alpha;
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
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.n) return;
    int start=i?f.offset[i-1]:0;
    int stop=f.offset[i];
    float ux=0,uy=0,xx=0,xy=0,yy=0,ga=0;
    float3 gc={};
    if(stop-start>SMALL) stop=start+1;
    for(int j=start;j<stop;++j){
        float4 shape=f.partialShape[j];
        float4 color=f.partialColor[j];
        ux+=shape.x; uy+=shape.y;
        xx+=shape.z; xy+=shape.w; yy+=color.w;
        gc=gc+xyz(color);
        ga+=f.partialAlpha[j];
    }
    int n=f.n;
    Motion m(f,i);
    float3 vel=get3(f.p,n,VEL*n+i);
    float3 world=get3(f.p,n,i)+m.dt*vel;
    float3 gp={},da={},db={},dc={},diag={};
    Axes rot(f,i);
    if(start!=stop){
        Blob blob=f.blobs[i];
        float3 col=color(blob);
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
        gp=(ux-mix3(dgx,row)/p.z)*p.gx+(uy-mix3(dgy,row)/p.z)*p.gy
           -((mix3(dgx,p.gx)+mix3(dgy,p.gy))/p.z)*row;
    }
    if(f.bands && start!=stop) gp=gp+angularGradient(f,i,world,gc);
    float3 gs=covarianceGrad(f,i,rot,da,db,dc,diag);
    apply3(f,i,LOGS,gs,2);
    apply3(f,i,POS,gp,0);
    if(!f.fixed[i]) apply3(f,i,VEL,m.dt*gp,1);

    float gOp=(ga+f.regO*m.op*m.visibility)*(1.f-m.op);
    float dv=ga/fmaxf(1.e-12f,m.visibility);
    float sigma=fmaxf(1.e-6f,m.shape*f.duration);
    float dtime=dv*(1-m.gate)*m.falloff*m.dt/(sigma*sigma);
    apply(f,i,OP,gOp,4);
    apply(f,i,TIME,dtime-mix3(gp,vel),5);
    apply(f,i,DUR,dtime*m.dt*(1-m.shape),6);
    apply(f,i,GATE,20*m.gate*(1-m.gate)*(dv*(1-m.falloff)-f.regG),7);
    apply3(f,i,DC,Y00*gc,8);

    // The SH gradient is an outer product with just six inputs.
    // Retain these inputs until Adam consumes the entire view window.
    if(f.bands){
        float3 dir=unit(world-f.center);
        float *out=f.shgrad+6*n*(f.sh_period-1)+i;
        out[0]=dir.x; out[n]=dir.y; out[2*n]=dir.z;
        out[3*n]=gc.x; out[4*n]=gc.y; out[5*n]=gc.z;
    }
}
__global__ void updateSH(Frame f){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.n) return;
    int c=blockIdx.y,n=f.n;
    float g[15]={};
    for(int s=0;s<f.sh_period;++s){
        const float* base=f.shgrad+6*n*s+i;
        float3 dir={base[0],base[n],base[n*2]};
        float scale=base[n*(3+c)];
        float b[15];
        basis(dir,b);
        #pragma unroll
        for(int k=0;k<15;++k) g[k]+=b[k]*scale;
    }
    #pragma unroll
    for(int j=0;j<2;++j){
        uint4 block={};
        #pragma unroll
        for(int q=0;q<8;++q) {
            int k=8*j+q;
            if(k<15 && k<f.bands){
                int id=(SH+c+3*k)*n+i;
                adam(f.p,f.m,f.v,id,g[k]/f.sh_period,f.lr[9],f.shb1,f.shb2);
                reinterpret_cast<__half*>(&block)[q]=__float2half(f.p[id]);
            }
        }
        f.appearance[(2*c+j)*n+i]=block;
    }
}

#define CHECK(call) do {cudaError_t e=(call);if(e!=cudaSuccess) return -int(e);}while(0)
extern "C" int forward(Options *opts,const View *view,const Buffers *buf,
                       const uchar3* rgb,size_t scratchSize){
    Frame f(*opts,*view,*buf);
    int blocks=(f.n+THREADS-1)/THREADS;
    CHECK(cudaMemset(f.large,0,sizeof(unsigned)));
    CHECK(cudaMemset(f.large+f.n+1,0,sizeof(unsigned)));
    project<<<blocks,THREADS>>>(f);
    largeFootprints<false><<<GROUPS,128>>>(f);
    giantFootprints<false><<<512,256>>>(f);
    size_t size=scratchSize;
    CHECK(scanOffsets(f.scratch,size,f.offset,f.n));
    CHECK(cudaMemcpy(&f.count,f.offset+f.n-1,sizeof(int),cudaMemcpyDeviceToHost));
    opts->count=f.count;
    if(f.count>f.capacity) return f.count;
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
    render<<<(tiles+FWARPS-1)/FWARPS,32*FWARPS>>>(f,rgb);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int backward(const Options *opts,const View *view,const Buffers *buf,
                        const float *ssimGrad,const float *perceptual) {
    Frame f(*opts,*view,*buf);
    photometricGrad<<<LOSS_BLOCKS,128>>>(f,ssimGrad,perceptual);
    if(f.lr[10]!=0.f) updateColors<<<12*f.cams,32>>>(f);
    int buckets=f.cols*f.rows+(f.count+31)/32;
    blendGrad<<<(buckets+BWARPS-1)/BWARPS,32*BWARPS>>>(f,buckets);
    if(f.count) reduceChunks<<<(f.count+4*CHUNK-1)/(4*CHUNK),128>>>(f);
    reduceLarge<<<GROUPS,128>>>(f);
    updatePoints<<<(f.n+127)/128,128>>>(f);
    if(f.sh_step&&f.bands) updateSH<<<dim3((f.n+127)/128,3),128>>>(f);
    CHECK(cudaGetLastError());
    return 0;
}

#include "features.cuh"

#endif
