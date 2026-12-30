#include <cuda_runtime.h>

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

__device__ __forceinline__ float smoothSign(float x) {
    return x * rsqrtf(x*x + .000016f);
}

// Robust weighted updates to the per-view RGB offset and exposure slope.
__global__ void updateOffset(Camera c, Workspace w, int it) {
    __shared__ float4 values[512];
    unsigned lane=threadIdx.x, n=c.width*c.height;
    float4 correction=*c.offset;
    float3 offset=xyz(correction);
    __shared__ float2 exposure[512];
    float2 slope={};
    float3 sum={};
    float weight=0;
    for (int j=0; j<6; ++j) {
        unsigned i=(((j*512+lane)*2654435761u) + unsigned(it)*39891u)%n;
        float4 col=w.colors[i];
        float3 rgb={float(c.image[i]),float(c.image[i+n]),float(c.image[i+2*n])};
        float3 x=rgb-float3{.45f,.45f,.45f};
        float3 d=xyz(col)-rgb-offset-x*correction.w;
        float a=col.w<.1f ? 1.f/(1.f+dot(d,d)*500.f) : 0.f;
        sum=sum+d*a;
        weight+=a;
        slope.x+=dot(x,d)*a;
        slope.y+=dot(x,x)*a;
    }
    values[lane]=make4(sum,weight);
    exposure[lane]=slope;
    __syncthreads();
    for (int j=256; j>0; j>>=1) {
        if (lane<j) {
            float4 a=values[lane], b=values[lane+j];
            values[lane]=make4(xyz(a)+xyz(b),a.w+b.w);
            exposure[lane].x+=exposure[lane+j].x;
            exposure[lane].y+=exposure[lane+j].y;
        }
        __syncthreads();
    }
    if (!lane) {
        float4 mean=values[0];
        float3 u=offset*.95f+xyz(mean)*(.30f/(75+mean.w));
        float gain=correction.w*.95f+exposure[0].x*(.25f/(45+exposure[0].y));
        *c.offset={fminf(.033f,fmaxf(-.033f,u.x)),fminf(.033f,fmaxf(-.033f,u.y)),
                   fminf(.033f,fmaxf(-.033f,u.z)),fminf(.06f,fmaxf(-.06f,gain))};
    }
}

// Stagger the boundaries between 4x4 windows from one step to the next.
__global__ void lossCUDA(Camera cam, Workspace w, int shift, float ssim, float l2,
                         float threshold) {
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
        t[j]=inside ? offset+float3{cam.image[i],cam.image[i+count],cam.image[i+count*2]}*(1+correction.w) : float3{};
        u=u+p[j];
        v=v+t[j];
        a=a+p[j]*p[j];
        b=b+t[j]*t[j];
        c=c+p[j]*t[j];
    }
    u=sum4(u)*(1.f/16);
    v=sum4(v)*(1.f/16);
    float3 c1={.0001f,.0001f,.0001f}, c2={.0009f,.0009f,.0009f};
    // Mild contrast compensation for the renderer's minimum screen footprint.
    // Raise low-contrast detail but attenuate the correction around
    // strong edges to bound the color error near occlusion boundaries.
    float3 var=sum4(b)*(1.f/16)-v*v;
    float energy=fmaxf(0.f,var.x+var.y+var.z);
    float amount=cam.filter==.3f ? .112f : .055f;
    float sharp=l2>3.f ? 1.f+amount*rsqrtf(1.f+40.f*energy) : 1.f;
    float3 A=inv3(u*u+v*v+c1);
    float3 B=inv3(sum4(a)*(1.f/16)-u*u + var*(sharp*sharp)+c2);
    float3 L=(u*v*2+c1)*A;
    float3 Q=((sum4(c)*(1.f/8)-u*v*2)*sharp+c2)*B;
    float3 du=Q*(v-u*L)*A*2;
    float3 dv=L*B*2;
    #pragma unroll
    for(int j=0;j<4;j++) {
        float3 high=(t[j]-v)*sharp;
        float3 d=(p[j]-v)-high;
        float3 g=du+dv*(high-Q*(p[j]-u));
        float3 s={smoothSign(d.x),smoothSign(d.y),smoothSign(d.z)};
        float3 grad=(s*(1-ssim)+d*l2-g*ssim)*(1.f/(3*count));
        // Include local texture residuals in the refinement decision.
        float3 detail=(p[j]-u)-high;
        float error=fabsf(d.x)+fabsf(d.y)+fabsf(d.z);
        float texture=fabsf(detail.x)+fabsf(detail.y)+fabsf(detail.z);
        float hit=(.80f*error+.40f*texture)>threshold;
        if (unsigned(x)<cam.width && unsigned(y+j)<cam.height)
            w.imageGrads[(y+j)*cam.width+x]=make4(grad,hit);
    }
}

extern "C" int trainStep(int n, const Camera *camera, const Data *model, const Schedule *schedule,
                         const Workspace *workspace, float background, float l2,
                         float threshold) {
    Camera cam=*camera;
    Schedule sched=*schedule;
    Workspace w=*workspace;
    int nx=(cam.width+side-1)/side, ny=(cam.height+side-1)/side;
    int blocks=(n+127)/128;
    if (nx*ny>65536) return -2;
    cudaMemsetAsync(w.count,0,3*sizeof(int));
    projectCUDA<<<blocks,128>>>(n,cam,model->param,sched,w,nx,ny);
    emitLargeCUDA<32><<<512,256>>>(w,nx,sched.mult,n);
    emitLargeCUDA<256><<<256,256>>>(w,nx,sched.mult,n);
    int pairs=0;
    cudaError_t status=cudaMemcpy(&pairs,w.count,sizeof(int),cudaMemcpyDeviceToHost);
    if(status!=cudaSuccess) return -100-int(status);
    if(pairs>w.capacity) return pairs;
    int groups=nx*ny+(pairs+31)/32;
    if(pairs) sortPairs((int*)w.keys,(int*)w.keysOut,(int*)w.ids,(int*)w.idsOut,pairs);
    cudaMemsetAsync(w.ranges,0,nx*ny*sizeof(int2));
    cudaMemsetAsync(w.buckets,0xff,groups*sizeof(int2));
    if(pairs) rangesCUDA<<<(pairs+255)/256,256>>>(pairs,w.keysOut,w.ranges);
    blendCUDA<<<dim3(nx,ny),pixels>>>(cam,w,background);
    if(sched.iteration>1480) updateOffset<<<1,512>>>(cam,w,sched.iteration);
    lossCUDA<<<dim3((cam.width+34)/32,(cam.height+34)/32),dim3(32,8)>>>(
        cam,w,(7*sched.iteration)&15,sched.dssim,l2,threshold);
    backwardCUDA<<<(groups+warps-1)/warps,32*warps>>>(cam,w,groups,nx);
    stepCUDA<<<blocks,128>>>(n,cam,*model,sched,w.splat,w.grad,w.visible);
    if(sched.sh>0) {
        int count=n*(sched.degree>2?48:24);
        stepSH<<<(count+255)/256,256>>>(count,*model,sched.sh);
    }
    return pairs;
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
