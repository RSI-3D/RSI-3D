#include <cuda_runtime.h>
#include <initializer_list>

// Separable antialiased bicubic interpolation for the training photographs.
template<bool horizontal>
__global__ void resizeAxis(const unsigned char* in, void* result, int w, int h, int out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int ow = horizontal ? out : w, oh = horizontal ? h : out;
    if (x >= ow || y >= oh) return;
    in += blockIdx.z * h * w;
    int idx = (blockIdx.z * oh + y) * ow + x;
    int size = horizontal ? w : h;
    float scale = float(size) / out;
    float filter = fmaxf(1.f, scale);
    float center = ((horizontal ? x : y) + 0.5f) * scale - .5f;
    int start = max(0, __float2int_ru(center - 2 * filter));
    int end = min(size-1, __float2int_rd(center + 2 * filter));
    float v = 0, sum = 0;
    for (int i = start; i <= end; ++i) {
        float d = fabsf((center-i) / filter);
        float wt = d < 1 ? (1.5f*d - 2.5f)*d*d + 1.f
                         : ((-.5f*d + 2.5f)*d - 4)*d + 2;
        sum += wt;
        v += wt * in[horizontal ? (y*w + i) : (i*w + x)];
    }
    float c = rintf(fminf(255.f, fmaxf(0.f, v / sum)));
    if (horizontal) static_cast<unsigned char*>(result)[idx] = (unsigned char)c;
    else static_cast<float*>(result)[idx] = c * (1.f/255.f);
}

extern "C" void resizeImages(int n, int w, int h, int ow, int oh,
                             const unsigned char* in, unsigned char* tmp, float* out) {
    dim3 threads(32, 8);
    resizeAxis<true><<<dim3((ow+31)/32, (h+7)/8, 3*n), threads>>>(in, tmp, w, h, ow);
    resizeAxis<false><<<dim3((ow+31)/32, (oh+7)/8, 3*n), threads>>>(tmp, out, ow, h, oh);
}

#include "blend.cuh"
#include "binning.cuh"
extern "C" void sortPairs(const int*, int*, const int*, int*, int);

__device__ __forceinline__ float sum4(float x) {
    x+=__shfl_xor_sync(0xffffffff, x, 1);
    x+=__shfl_xor_sync(0xffffffff, x, 2);
    return x;
}

__device__ __forceinline__ float3 sum4(float3 x) {
    return {sum4(x.x),sum4(x.y),sum4(x.z)};
}

__device__ __forceinline__ float3 inv3(float3 a) {
    return {1.f/a.x,1.f/a.y,1.f/a.z};
}

__device__ __forceinline__ float smoothSign(float x,float eps) {
    return x * rsqrtf(x*x + eps*eps);
}

struct Samples {
    int stride, off, pitch, pixels;
    __device__ inline int index(int x,int y) const {
        return (y*pitch+x)*stride+off;
    }
};

__device__ __forceinline__ float warpTotal(float v){
    #pragma unroll
    for(int i=16;i>0;i>>=1)v+=__shfl_down_sync(0xffffffff,v,i);
    return v;
}

// Robust weighted updates to the per-view RGB offset and exposure slope.
__global__ void updateOffset(Camera c, Workspace w, int it, Samples sm,Lens lens,float rate) {
    if(unsigned(*w.count)>unsigned(w.capacity))return;
    __shared__ float4 values[16];
    unsigned lane=threadIdx.x, n=c.width*c.height;
    float4 correction=*c.offset;
    float3 offset=xyz(correction);
    __shared__ float2 exposure[16];
    float2 slope={};
    float3 sum={};
    float weight=0;
    constexpr int passes=2;
    #pragma unroll
    for (int j=0; j<passes; ++j) {
        unsigned i=(((j*512+lane)*2654435761u) + unsigned(it)*39891u)%n;
        float4 col=w.colors[i];
        int k=sm.index(i%c.width,i/c.width);
        float3 rgb={float(c.image[k]),float(c.image[k+sm.pixels]),float(c.image[k+2*sm.pixels])};
        rgb=lens.compensate(c,rgb,i%c.width,i/c.width);
        float3 x=rgb-float3{.45f,.45f,.45f};
        float3 d=xyz(col)-rgb-offset-x*correction.w;
        float a=col.w<.1f ? 1.f/(1.f+dot(d,d)*500.f) : 0.f;
        sum=sum+d*a;
        weight+=a;
        slope.x+=dot(x,d)*a;
        slope.y+=dot(x,x)*a;
    }
    float4 total={warpTotal(sum.x),warpTotal(sum.y),warpTotal(sum.z),warpTotal(weight)};
    slope={warpTotal(slope.x),warpTotal(slope.y)};
    if(!(lane&31)){
        values[lane/32]=total;
        exposure[lane/32]=slope;
    }
    __syncthreads();
    if(lane>=32)return;
    float4 v=lane<16?values[lane]:float4{};
    float2 e=lane<16?exposure[lane]:float2{};
    float4 mean={warpTotal(v.x),warpTotal(v.y),warpTotal(v.z),warpTotal(v.w)};
    e={warpTotal(e.x),warpTotal(e.y)};
    if(!lane){
        float3 u=offset*.95f+xyz(mean)*(.30f*rate/(12.5f*passes+mean.w));
        float gain=correction.w*.95f+e.x*(.25f*rate/(7.5f*passes+e.y));
        *c.offset={fminf(.033f,fmaxf(-.033f,u.x)),fminf(.033f,fmaxf(-.033f,u.y)),
                   fminf(.033f,fmaxf(-.033f,u.z)),fminf(.06f,fmaxf(-.06f,gain))};
    }
}

// Stagger the boundaries between 4x4 windows from one step to the next.
__global__ void lossCUDA(Camera cam, Workspace w, int shift, float ssim, float l2,
                         float threshold, Samples sm,float sharpen,int importance,Lens lens,Metric opts) {
    int x=blockIdx.x*32 + threadIdx.x - (shift&3);
    int y=4*(blockIdx.y*blockDim.y + threadIdx.y) - (shift>>2);
    int count=cam.width*cam.height;
    float4 correction=*cam.offset;
    float3 offset=xyz(correction)-float3{.45f,.45f,.45f}*correction.w;
    float3 p[4], t[4], u={}, v={}, a={}, b={}, c={};
    #pragma unroll
    for (int j=0; j<4; j++) {
        int i=(y+j)*cam.width+x;
        bool inside=unsigned(x)<cam.width && unsigned(y+j)<cam.height;
        p[j]=inside ? xyz(w.colors[i]) : float3{};
        int k=sm.index(x,y+j);
        float3 raw=inside ? float3{cam.image[k],cam.image[k+sm.pixels],cam.image[k+sm.pixels*2]}:float3{};
        t[j]=inside ? offset+lens.compensate(cam,raw,x,y+j)*(1+correction.w):float3{};
        u=u+p[j];
        v=v+t[j];
        a=a+p[j]*p[j];
        b=b+t[j]*t[j];
        c=c+p[j]*t[j];
    }
    u=sum4(u)*(1.f/16);
    v=sum4(v)*(1.f/16);
    float d1=opts.sslevel*opts.sslevel,d2=opts.sscontrast*opts.sscontrast;
    float3 c1={d1,d1,d1},c2={d2,d2,d2};
    // Mild contrast compensation for the renderer's minimum screen footprint.
    // Raise low-contrast detail but attenuate the correction around
    // strong edges to bound the color error near occlusion boundaries.
    float3 var=sum4(b)*(1.f/16)-v*v;
    float energy=fmaxf(0.f,var.x+var.y+var.z);
    float amount=cam.filter==.3f ? .112f : .055f;
    float sharp=l2>3.f ? 1.f+amount*sharpen*rsqrtf(1.f+40.f*energy) : 1.f;
    float3 A=inv3(u*u+v*v+c1);
    float3 predvar=sum4(a)*(1.f/16)-u*u;
    float3 B=inv3(predvar+var*(sharp*sharp)+c2);
    float factor=1.f;
    if(opts.focus)factor=powf(fminf(10.f,.17f+energy*130.f),opts.focus);
    float3 L=(u*v*2+c1)*A;
    float3 Q=((sum4(c)*(1.f/8)-u*v*2)*sharp+c2)*B;
    float3 du=Q*(v-u*L)*A*2;
    float3 dv=L*B*2;
    #pragma unroll
    for(int j=0;j<4;j++) {
        float3 high=(t[j]-v)*sharp;
        float3 d=(p[j]-v)-high;
        float3 g=du+dv*(high-Q*(p[j]-u));
        float3 s={smoothSign(d.x,opts.smooth),smoothSign(d.y,opts.smooth),smoothSign(d.z,opts.smooth)};
        float3 total=s*(1-ssim)+d*l2;
        if(opts.ss_power){
            float similarity=(Q.x+Q.y+Q.z)*.333333f;
            g=g*powf(fminf(2.f,fmaxf(.1f,1.36f-similarity)),opts.ss_power);
        }
        total=total-g*ssim;
        if(opts.edges || opts.edge_l2) {
            // Match horizontal and vertical differences on disjoint pairs.
            // Shifting the windows changes the selected pairs each step.
            float3 vj=p[j^1]-t[j^1];
            float3 h=p[j]-t[j];
            float3 hj={__shfl_xor_sync(0xffffffff,h.x,1),__shfl_xor_sync(0xffffffff,h.y,1),__shfl_xor_sync(0xffffffff,h.z,1)};
            float3 dv=h-vj,dh=h-hj;
            float3 vg={smoothSign(dv.x,.015f),smoothSign(dv.y,.015f),smoothSign(dv.z,.015f)};
            float3 hg={smoothSign(dh.x,.015f),smoothSign(dh.y,.015f),smoothSign(dh.z,.015f)};
            total=total+(vg+hg)*opts.edges+(dv+dh)*opts.edge_l2;
        }
        if(opts.chroma){
            float l=.299f*total.x+.587f*total.y+.114f*total.z;
            total=total+(float3{l,l,l}-total)*opts.chroma;
        }
        float3 grad=total*(factor/(3*count));
        // Precompute the output term of the opacity gradient once.
        // The backpropagation wavefront adds the current color prefix.
        float hit=-dot(p[j],grad);
        if (unsigned(x)<cam.width && unsigned(y+j)<cam.height)
            w.imageGrads[(y+j)*cam.width+x]=make4(grad,hit);
    }
}

template<bool mono> int iterate(int n, const Camera *camera, const Data *model, const Schedule *schedule,
                         const Workspace *workspace, float background, float l2,
                         float threshold) {
    Camera cam=*camera;
    Schedule sched=*schedule;
    Workspace w=*workspace;
    Lens lens={sched.linear,sched.quartic,sched.pedestal,sched.curve};
    int stride=sched.stride;
    Samples sm={1,0,cam.width,cam.width*cam.height};
    if(stride>1){
        int ox=sched.phase%stride, oy=sched.phase/stride;
        sm.stride=stride;
        sm.off=ox+oy*cam.width;
        int w=(cam.width-ox+stride-1)/stride;
        int h=(cam.height-oy+stride-1)/stride;
        cam.fx/=stride; cam.fy/=stride;
        cam.dx=(.5f*(cam.width-1)+cam.dx-ox)/stride-.5f*(w-1);
        cam.dy=(.5f*(cam.height-1)+cam.dy-oy)/stride-.5f*(h-1);
        cam.filter=(sched.filterVar>0 ? sched.filterVar : cam.filter)/(stride*stride);
        cam.width=w;cam.height=h;
    } else if(sched.filterVar>0) {
        cam.filter=cam.filter<.2f?sched.filterVar*.25f:sched.filterVar;
    }
    int nx=(cam.width+side-1)/side, ny=(cam.height+side-1)/side;
    int blocks=(n+127)/128;
    if (nx*ny>65536) return -2;
    int pairs=0;
    bool local=sched.bins;
    while(true) {
        w=*workspace;
        if(local){
            w.keys=(uint32_t*)sched.bins;
            w.keysOut=nullptr;
            cudaMemsetAsync(w.ids,0,(queueAt+1)*sizeof(uint32_t));
        }
        cudaMemsetAsync(w.count,0,3*sizeof(int));
        projectCUDA<mono><<<blocks,128>>>(n,cam,model->param,sched,w,nx,ny);
        emitAllCUDA<1024><<<1024,256>>>(w,nx,sched.mult,n);
        if(local)bins::sort<<<bins::groups*3,bins::threads,binCapacity*sizeof(DepthID)>>>(w,nx*ny);
        if(sched.failed)break;
        cudaError_t status=cudaMemcpy(&pairs,w.count,sizeof(int),cudaMemcpyDeviceToHost);
        if(status!=cudaSuccess)return -100-int(status);
        if(!local || pairs>=0)break;
        // Retry a frame with globally sorted pairs if any tile overflowed.
        local=false;
    }
    if(pairs>w.capacity) return pairs;
    int groups=(local?0:nx*ny)+(pairs+31)/32;
    if(sched.failed)groups=w.capacity/32;
    if(!local){
        if(pairs)sortPairs((int*)w.keys,(int*)w.keysOut,(int*)w.ids,(int*)w.idsOut,pairs);
        cudaMemsetAsync(w.ranges,0,nx*ny*sizeof(int2));
        if(pairs)rangesCUDA<<<(pairs+255)/256,256>>>(pairs,w.keysOut,w.ranges);
    }
    if(sched.importance==-4) {
        finalColorCUDA<<<dim3(nx,ny),pixels>>>(cam,w,background,sched);
        return pairs;
    }
    cudaMemsetAsync(w.buckets,0xff,groups*sizeof(int2));
    if(sched.zbuf)
        blendCUDA<false,true><<<dim3(nx,ny),pixels>>>(cam,w,background,nullptr,sched.tstop,sched.astop,sched.unpremultiply,sched.failed,sched);
    else blendCUDA<false><<<dim3(nx,ny),pixels>>>(cam,w,background,nullptr,sched.tstop,sched.astop,sched.unpremultiply,sched.failed,sched);
    if(sched.iteration>sched.loss.expstart) updateOffset<<<1,512>>>(cam,w,sched.iteration,sm,lens,sched.loss.exprate);
    lossCUDA<<<dim3((cam.width+34)/32,(cam.height+34)/32),dim3(32,8)>>>(
        cam,w,(7*sched.iteration)&15,sched.dssim,l2,threshold,sm,sched.sharpness,sched.importance,lens,sched.loss);
    auto blocksBack=min(3072,(groups+warps-1)/warps);
    if(sched.importance<0)
        backwardCUDA<false><<<blocksBack,32*warps>>>(cam,w,sched.failed?-1:groups,nx,0,sched.tstop,sched.astop);
    else
        backwardCUDA<true><<<blocksBack,32*warps>>>(cam,w,sched.failed?-1:groups,nx,sched.importance,sched.tstop,sched.astop);
    stepCUDA<mono><<<blocks,128>>>(n,cam,*model,sched,w.splat,w.grad,w.visible,w.count,w.capacity);
    if(sched.sh>0) {
        int count=n*(mono?8:24)*(sched.degree>2?2:1);
        if(mono && sched.chromaSH)count+=8*n;
        stepSH<<<(count+255)/256,256>>>(count,*model,sched.sh,mono?8*n:0,
                     sched.chromaSH,sched.upper,sched.regularize);
    }
    return pairs;
}

extern "C" int trainStep(int n, const Camera *camera, const Data *model, const Schedule *schedule,
                         const Workspace *workspace, float background, float l2,
                         float threshold) {
    if(schedule->mono)
        return iterate<true>(n,camera,model,schedule,workspace,background,l2,threshold);
    return iterate<false>(n,camera,model,schedule,workspace,background,l2,threshold);

}
// Centered 4:2:0 chroma interpolation at the RGB sample positions.
__device__ __forceinline__ float chroma420(const unsigned char *channel,
                                         int x, int y, int w, int h) {
    int cx=x>>1, cy=y>>1;
    int nx=min(w-1,max(0,cx+((x&1)?1:-1)));
    int ny=min(h-1,max(0,cy+((y&1)?1:-1)));
    int a=3*channel[cy*w+cx]+channel[ny*w+cx];
    int b=3*channel[cy*w+nx]+channel[ny*w+nx];
    return float(((3*a+b+8-(x&1))>>4)-128);
}

__global__ void unpack420(const unsigned char *Y, const unsigned char *U,
                          const unsigned char *V, unsigned char *rgb, int w, int h) {
    int x=blockIdx.x*32+threadIdx.x, y=blockIdx.y*8+threadIdx.y;
    if(x>=w || y>=h) return;
    int cw=(w+1)/2, ch=(h+1)/2;
    int off=blockIdx.z*cw*ch;
    float u=chroma420(U+off,x,y,cw,ch);
    float v=chroma420(V+off,x,y,cw,ch);
    float l=Y[(blockIdx.z*h+y)*w+x];
    rgb+=(blockIdx.z*3*h+y)*w+x;
    rgb[0]=min(255,max(0,__float2int_rn(l+1.402f*v)));
    rgb[w*h]=min(255,max(0,__float2int_rn(l-.344136f*u-.714136f*v)));
    rgb[2*w*h]=min(255,max(0,__float2int_rn(l+1.772f*u)));
}

extern "C" void yuvToRGB(int n, int w, int h, const unsigned char *y, const unsigned char *u,
                         const unsigned char *v, unsigned char *rgb) {
    unpack420<<<dim3((w+31)/32,(h+7)/8,n),dim3(32,8)>>>(y,u,v,rgb,w,h);
}

// Fit a local plane to nearby COLMAP points. A wide interval in Morton
// order supplies candidates, with a radial weight for locality.
__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}

__global__ void initPlanes(int n, Model model, const int* ids) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=n) return;
    int i=ids[k];
    float3 x=xyz(model.pos[i]);
    float scale=expf(model.scale[i].x);
    float3 u={},v={},w={};
    float mass=0;
    for (int j=max(0,k-96); j<min(k+97,n); ++j) {
        float3 d=(xyz(model.pos[ids[j]])-x)*(1.f/scale);
        float weight=expf(-dot(d,d)*.09f);
        mass+=weight;
        u=u+d*(weight*d.x);
        v=v+d*(weight*d.y);
        w=w+d*(weight*d.z);
    }
    if (mass<6) return;
    // Power iteration on the adjugate estimates the least-varying axis.
    float3 a=cross3(v,w), b=cross3(w,u), c=cross3(u,v);
    float3 t=a.x>b.y && a.x>c.z ? a : b.y>c.z ? b : c;
    #pragma unroll
    for(int q=0;q<3;q++) t=normalize3(a*t.x+b*t.y+c*t.z);
    float trace=u.x+v.y+w.z;
    float e=dot(t,u*t.x+v*t.y+w*t.z);
    float planarity=dot(t,a*t.x+b*t.y+c*t.z)*4.f/(trace*trace+1.e-12f);
    if (!(planarity>.18f && e<.18f*trace)) return;
    if (t.z<0) t=t*(-1.f);
    float r=sqrtf(.5f*(1+t.z));
    model.quat[i]=make_float4(r,-t.y*(.5f/r),t.x*(.5f/r),0);
    model.scale[i].z -= fminf(1.2f,1.4f*planarity)*(1.f-5.f*e/trace);
}

extern "C" void alignInitial(int n, const Data* data, const int* ids) {
    initPlanes<<<(n+127)/128,128>>>(n,data->param,ids);
}
#include "stereo.cuh"
#include "refine.cuh"
#include "geometry.cuh"
#include "select.cuh"

// Refine the shuffled epoch on the host, preserving one visit per camera.
// The training loop pops from the end. Prefer candidates dissimilar to
// the last few poses in viewing direction and normalized position.
extern "C" void balanceViews(const Camera* pose,int* ids,int n,float norm,int samples,int window){
    for(int i=n-2;i>0;--i){
        float high=-1.e20f;
        int k=i;
        for(int j=0;j<samples && j<=i;j++){
            const Camera &a=pose[ids[i-j]];
            float score=1.e20f;
            for(int r=1;r<=window && r+i<n;r++){
                const Camera &b=pose[ids[i+r]];
                float u=a.center.x-b.center.x,v=a.center.y-b.center.y,z=a.center.z-b.center.z;
                float3 p=a.z,q=b.z;
                float distance=norm*(u*u+v*v+z*z)+2.f-2.f*(p.x*q.x+p.y*q.y+p.z*q.z);
                float rate=distance*(1.f+.22f*(r-1));
                score=rate<score?rate:score;
            }
            if(score>high){high=score;k=i-j;}
        }
        int t=ids[k]; ids[k]=ids[i]; ids[i]=t;
    }
}

#include "codec.cuh"
#include "response.cuh"
