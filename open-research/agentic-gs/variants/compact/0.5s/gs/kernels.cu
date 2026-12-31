#include <cuda_runtime.h>
#include <mma.h>
#include "optical_modes.cuh"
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
#include "impact.cuh"
#include "response.cuh"
#include "visibility.cuh"
#include "backup.cuh"
#include "collect.cuh"
#include "photo_fit.cuh"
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

// Exposure residuals and a Gauss-Newton alignment update.
constexpr int sampleWarps=192;
// Sorting has finished with the unsorted key buffer for this view.
__device__ __forceinline__ float sumWarp(float x) {
    #pragma unroll
    for(int j=16;j>0;j>>=1) x+=__shfl_down_sync(0xffffffff,x,j);
    return x;
}
#include "registration.cuh"
#include "flow_fit.cuh"

__global__ void exposureSamples(Camera c, Workspace w, int it, Samples sm, Lens lens, float4* warp, Schedule s) {
    if(unsigned(*w.count)>unsigned(w.capacity))return;
    unsigned lane=blockIdx.x*128+threadIdx.x;
    unsigned i=(lane*2654435761u+unsigned(it)*39891u)%(c.width*c.height);
    int x=i%c.width,y=i/c.width;
    float4 col=w.colors[i];
    int k=sm.index(x,y);
    float3 rgb={float(c.pixel(k)),float(c.pixel(k+sm.pixels)),float(c.pixel(k+2*sm.pixels))};
    rgb=lens.compensate(c,rgb,x,y);
    float4 correction=*c.offset;
    float3 tone=rgb-float3{.45f,.45f,.45f};
    float3 d=xyz(col)-rgb-xyz(correction)-tone*correction.w;
    float a=col.w<.1f ? 1.f/(1.f+dot(d,d)*500.f) : 0.f;
    float4 residual={sumWarp(d.x*a),sumWarp(d.y*a),sumWarp(d.z*a),sumWarp(a)};
    float2 slope={sumWarp(dot(tone,d)*a),sumWarp(dot(tone,tone)*a)};
    if(warp){
        // Solve for the coupled image warp alongside the photometric calibration.
        float gx=0,gy=0;
        float3 coeff={.25f,.5f,.25f};
        float factor=c.filter<.2f?.25f:.5f;
        if(x>0 && x+1<c.width && y>0 && y+1<c.height && col.w<.15f){
            gx=factor*dot(coeff,xyz(w.colors[i+1])-xyz(w.colors[i-1]));
            gy=factor*dot(coeff,xyz(w.colors[i+c.width])-xyz(w.colors[i-c.width]));
            // Symmetric image alignment. Include part of the measured
            // gradient when the model has yet to resolve fine edges.
            if(s.green) {
                // The image residual is sampled on the current lattice, but
                // the surrounding native-resolution measurements retain
                // a more accurate gradient on fine texture.
                int idx=2*(x+y*s.pitchFull);
                float dx=c.read(s.green,idx+1)-c.read(s.green,idx-1);
                float dy=c.read(s.green,idx+s.pitchFull)-c.read(s.green,idx-s.pitchFull);
                gx=.58f*gx+.21f*dx;
                gy=.58f*gy+.21f*dy;
            } else {
                int g=k+sm.pixels;
                float dx=float(c.pixel(g+sm.stride))-float(c.pixel(g-sm.stride));
                float dy=float(c.pixel(g+sm.stride*sm.pitch))-float(c.pixel(g-sm.stride*sm.pitch));
                gx=.70f*gx+.30f*factor*dx;
                gy=.70f*gy+.30f*factor*dy;
            }
        }
        float u=(2.f*x+1.f-c.width)/c.width,v=(2.f*y+1.f-c.height)/c.width;
        float reliability=1.f/(1.f+85.f*dot(d,d)+32.f*(gx*gx+gy*gy));
        flow::collect(w,gx,gy,u,v*c.width/c.height,dot(d,coeff),reliability);
        float depth=0.f;
        if(s.zbuf && x>0 && x+1<c.width && y>0 && y+1<c.height){
            // At a silhouette, the foreground controls the deformation
            // of the edge. Prefer it over the conservative far plane.
            const float *z=reinterpret_cast<const float*>(w.imageGrads)+i;
            float edge=fminf(fminf(z[-1],z[1]),fminf(z[-c.width],z[c.width]));
            float front=fminf(z[0],edge);
            if(front>.15f && front<1.e7f)
                depth=.62f*depthBasis(front*s.invRadius)
                     +.38f*depthBasis(fminf(z[0],1.e6f)*s.invRadius);
        }
        registration::accumulate(w,gx,gy,u,v,float(c.height)/c.width,depth,dot(d,coeff),reliability);
    }
    if(!(lane&31)){
        reinterpret_cast<float4*>(w.keys)[lane/32]=residual;
        reinterpret_cast<float2*>(w.keys+4*sampleWarps)[lane/32]=slope;
    }
}
__global__ __launch_bounds__(registration::matrixSize) void updateOffset(Camera c, Workspace w, float rate, float4* warp, float warpRate) {
    if(unsigned(*w.count)>unsigned(w.capacity))return;
    if(blockIdx.x==2){
        flow::update(w,reinterpret_cast<float2*>(warp+8),warpRate);
        return;
    }
    if(blockIdx.x){
        registration::update(w,warp,warpRate);
        return;
    }
    if(threadIdx.x>=32)return;
    float4 correction=*c.offset;
    float4 value={};
    float2 slope={};
    #pragma unroll
    for(int j=threadIdx.x;j<sampleWarps;j+=32) {
        float4 a=reinterpret_cast<float4*>(w.keys)[j];
        float2 b=reinterpret_cast<float2*>(w.keys+4*sampleWarps)[j];
        value=make4(xyz(value)+xyz(a),value.w+a.w);
        slope.x+=b.x;
        slope.y+=b.y;
    }
    float3 sum={sumWarp(value.x),sumWarp(value.y),sumWarp(value.z)};
    float weight=sumWarp(value.w);
    float xy=sumWarp(slope.x),xx=sumWarp(slope.y);
    if(!threadIdx.x) {
        float3 u=xyz(correction)*.95f+sum*(.30f*rate/(75.f*(sampleWarps/96.f)+weight));
        float gain=correction.w*.95f+xy*(.25f*rate/(45.f*(sampleWarps/96.f)+xx));
        *c.offset={fminf(.033f,fmaxf(-.033f,u.x)),fminf(.033f,fmaxf(-.033f,u.y)),
                   fminf(.033f,fmaxf(-.033f,u.z)),fminf(.06f,fmaxf(-.06f,gain))};
    }
}

// Stagger the boundaries between 4x4 windows from one step to the next.
__global__ void lossCUDA(Camera cam, Workspace w, int shift, float ssim, float l2,
                         float threshold, Samples sm,float sharpen,int importance,Lens lens,Metric opts,float fill,float4 *residual) {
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
        float3 raw=inside ? float3{cam.pixel(k),cam.pixel(k+sm.pixels),cam.pixel(k+sm.pixels*2)}:float3{};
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
        // In the angular model some low frequency error is predictable
        // from neighboring rays. Reduce its influence on the point model.
        d=d-(u-v)*opts.lowpass;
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
        // Partial normalization by opacity. The resulting loss gradient
        // has a factor 1/(1-fill*T) and the effective background fill*C.
        if(fill && unsigned(x)<cam.width && unsigned(y+j)<cam.height)grad=grad*(1.f/(1.f-fill*w.colors[(y+j)*cam.width+x].w));
        // Precompute the output term of the opacity gradient once.
        // The backpropagation wavefront adds the current color prefix.
        float hit=-dot(p[j],grad);
        // The RGB deletion path transports an explicit color prefix instead
        // of a scalar dot product. Use that spare slot for local salience.
        if(importance==4){
            hit=1.f;
            if(opts.localContrast){
                float power=(energy+predvar.x+predvar.y+predvar.z)*.5f;
                hit=__powf(fminf(35.f,fmaxf(.06f,.25f+power*opts.contrastScale)),opts.localContrast);
            }
            if(opts.relativeError){
                float mismatch=dot(p[j]-t[j],p[j]-t[j])/(.0015f+energy);
                hit*=__powf(fminf(8.f,.25f+mismatch),opts.relativeError);
            }
        }
        if (unsigned(x)<cam.width && unsigned(y+j)<cam.height){
            int addr=(y+j)*cam.width+x;
            w.imageGrads[addr]=make4(grad,hit);
            if(residual)residual[addr]=make4(t[j]-p[j],rsqrtf(.001f+energy*(1.f/3.f)));
        }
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
    // Preserve the full SH and appearance strides on every prefix.
    int blocks=((sched.active ? sched.active : n)+127)/128;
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
        emitAllCUDA<<<1024,256>>>(w,nx,sched.mult,n);
        if(local)bins::sort<<<bins::groups*3,bins::threads,4096*sizeof(DepthID)>>>(w,nx*ny);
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
    // Local ranges are contiguous and rounded to whole buckets.
    // Only the global fallback can leave gaps between their addresses.
    if(!local)cudaMemsetAsync(w.buckets,0xff,groups*sizeof(int2));
    if(sched.importance==-8)
        blendCUDA<false,false,false><<<dim3(nx,ny),pixels>>>(cam,w,background,nullptr,sched.tstop,sched.astop,sched.unpremultiply,sched.failed,sched);
    else if(sched.zbuf)
        blendCUDA<false,true><<<dim3(nx,ny),pixels>>>(cam,w,background,nullptr,sched.tstop,sched.astop,sched.unpremultiply,sched.failed,sched);
    else blendCUDA<false><<<dim3(nx,ny),pixels>>>(cam,w,background,nullptr,sched.tstop,sched.astop,sched.unpremultiply,sched.failed,sched);
    if(sched.importance==-8){
        collectError(cam,w,lens,sched);
        return pairs;
    }
    if(sched.iteration>sched.loss.expstart && (sched.loss.exprate>0.f || sched.warpRate>0.f)) {
        auto live=sched.warpRate>0.f?sched.warp:nullptr;
        exposureSamples<<<sampleWarps/4,128>>>(cam,w,sched.iteration,sm,lens,live,sched);
        updateOffset<<<live?3:1,live?registration::matrixSize:32>>>(cam,w,sched.loss.exprate,live,sched.warpRate);
    }
    if(sched.samples)display::accumulate(cam,w,lens,sched);
    if(sched.backup && sched.channels==-3)
        collectError(cam,w,lens,sched);
    else if(sched.backup)
        updateBasis<<<dim3((sched.cols+31)/32,(sched.rows+7)/8),dim3(32,8)>>>(cam,w,lens,sched);
    lossCUDA<<<dim3((cam.width+34)/32,(cam.height+34)/32),dim3(32,8)>>>(
        cam,w,(7*sched.iteration)&15,sched.dssim,l2,threshold,sm,sched.sharpness,sched.importance,lens,sched.loss,sched.fill,sched.residual);
    if(sched.response){
        cudaMemsetAsync(sched.moments,0,21*sizeof(float)*n);
        response::gather<<<dim3(nx,ny),pixels>>>(cam,w,sched);
        response::project<<<blocks,128>>>(n,cam,*model,w,sched);
        return pairs;
    }
    if(sched.effect && sched.importance<3)deletionEffects<<<dim3(nx,ny),pixels>>>(cam,w,sched);
    auto blocksBack=(groups+warps-1)/warps;
    if(blocksBack>3072)blocksBack=3072;
    if(sched.importance==-4){
        backwardCUDA<false,false,false,true><<<blocksBack,32*warps>>>(cam,w,sched.failed?-1:groups,nx,0,sched.tstop,sched.astop);
        updateDC<<<blocks,128>>>(n,cam,*model,sched,w.splat,w.grad,w.visible,w.count,w.capacity);
        return pairs;
    }
    if(sched.importance==4 && sched.effect)
        backwardCUDA<false,true,true><<<blocksBack,32*warps>>>(cam,w,sched.failed?-1:groups,nx,sched.importance,sched.tstop,sched.astop,sched.effect);
    else if(sched.importance==3 && sched.effect)
        backwardCUDA<false,true><<<blocksBack,32*warps>>>(cam,w,sched.failed?-1:groups,nx,sched.importance,sched.tstop,sched.astop,sched.effect);
    else if(sched.importance<0)
        backwardCUDA<false><<<blocksBack,32*warps>>>(cam,w,sched.failed?-1:groups,nx,0,sched.tstop,sched.astop);
    else
        backwardCUDA<true><<<blocksBack,32*warps>>>(cam,w,sched.failed?-1:groups,nx,sched.importance,sched.tstop,sched.astop);
    if(sched.angular){
        if(sched.covariance)accumulateDirection<true><<<blocks,128>>>(n,cam,*model,w,sched);
        else accumulateDirection<false><<<blocks,128>>>(n,cam,*model,w,sched);
    }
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
#include "spacing.cuh"
#include "selection.cuh"

// Greedy camera spacing in a small randomized pool, on the host.
extern "C" void diversify(const Camera* cams, int* order, int count, float norm, int trials, int history){
    for(int i=count-2;i>0;--i) {
        float best=-1.e20f;
        int index=i;
        for(int k=i;k>=0 && k>i-trials;--k){
            const Camera& a=cams[order[k]];
            float closest=1.e20f;
            for(int j=1;j<=history && i+j<count;++j){
                const Camera& b=cams[order[i+j]];
                float x=a.center.x-b.center.x,y=a.center.y-b.center.y,z=a.center.z-b.center.z;
                float d=norm*(x*x+y*y+z*z)+2.f-2.f*(a.z.x*b.z.x+a.z.y*b.z.y+a.z.z*b.z.z);
                float cost=d*(1.f+.22f*(j-1));
                closest=cost<closest?cost:closest;
            }
            if(closest>best){best=closest;index=k;}
        }
        int swap=order[index]; order[index]=order[i]; order[i]=swap;
    }
}

#include "footprint.cuh"
#include "snap.cuh"
#include "dictionary.cuh"
#include "angular_vq.cuh"
#include "priority.cuh"
