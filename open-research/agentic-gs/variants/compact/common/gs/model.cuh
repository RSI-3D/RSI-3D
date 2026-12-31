#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// Parameters and the corresponding Adam moments are stored in three
// identically shaped buffers. Each property is a contiguous float4 array.
// Each harmonic band stores eight coefficients for a color channel.
template<class T> struct Attributes {
    float4 *pos, *scale, *quat, *dc;
    T *sh;
};
using Model = Attributes<__half>;
struct alignas(16) Stats {
    float grad, absGrad, views, hits;
};
struct Moments {
    ushort4 *pos, *scale, *quat, *dc;
    unsigned short *sh;
};
struct Data {
    Model param;
    Moments first, second;
    Stats *stats;
    __half* shGrad;
};
struct Camera {
    float3 x, y, z; // rotation rows
    float3 trans, center;
    float fx, fy;
    int width, height, rgb8;
    __half *image;
    // Read the original 8-bit lattice with the same rounding as the
    // half-precision pyramid. The filtered level keeps fractional samples.
    __device__ __forceinline__ float read(const __half* base,int index) const {
        if(!rgb8)return float(base[index]);
        return __half2float(__float2half((1.f/255.f)*reinterpret_cast<const unsigned char*>(base)[index]));
    }
    __device__ __forceinline__ float pixel(int index) const { return read(image,index); }
    float dx, dy, filter;
    float4 *offset;
};
struct Metric {
    float smooth,sscontrast,sslevel,chroma,focus,exprate;
    int expstart;
    float edges,edge_l2,ss_power,lowpass;
    float localContrast,relativeError,contrastScale;
};
struct Schedule {
    float position, scale, rotation, opacity, dc, sh, dssim, mult;
    int degree, iteration;
    float invRadius;
    int stride,phase,mono;
    float filterVar,sharpness,beta;
    float travel,localLR,penalty;
    int importance,sparse;
    void *bins;
    float linear,quartic,pedestal;
    int *failed;
    float curve;
    float relativeScale, transparency;
    float axisPower,axisNorm,depthMove,lookPos,lookAlpha,lookShape,lookDc,epsilon,colorRate;
    float radiusLimit,areaLimit,radiusDecay,maxStretch,relativeRadius;
    float cullAlpha,skipGrad,cullSize;
    float tstop,astop;
    int unpremultiply;
    float *zbuf;
    int pitch,depthGrid;
    float occlude,guard,depthRadius,depthMax;
    float chromaSH,upper,regularize,luma;
    float beta1,posMomentum,wideRate,sizeRate,nearRate,rotPower;
    float compensation;
    Metric loss;
    float contract,gradGate,opacityBias;
    signed char *backup;
    int cols,rows,channels,basis;
    float4 *effect;
    float fill;
    float* angular;
    float4 *changes, *residual;
    float4 *warp;
    const __half *green;
    int pitchFull;
    float warpRate,peak;
    float *response,*moments;
    float irregular,bound;
    __half *samples;
    float *gram;
    int covariance;
    int active; // Training prefix length. Zero activates the entire cloud.
    float dilation;
    float4 *levelDelta;
    int coarseColor, deltaCount;
    float deltaStep, deltaDecay;
};

// After reordering has stopped, estimate a luma difference between a
// coarse color and its later refinement. The fourth lane holds the
// conditional frequency of coarse observations among the active views.
__device__ __forceinline__ void updateLevel(const Schedule& s,int i,float3 g){
    if(!s.levelDelta || i>=s.deltaCount)return;
    float4 v=s.levelDelta[i];
    float a=(float(s.coarseColor)-v.w)*(g.x+g.y+g.z);
    if(!isfinite(a))return;
    v.z=.49f*v.z+.51f*a;
    v.y=.954f*v.y+.046f*a*a;
    float step=s.deltaStep*(v.z+.15f*(a-v.z))*rsqrtf(v.y+1.e-28f);
    v.x=fminf(.11f,fmaxf(-.11f,(1.f-s.deltaDecay)*v.x-step));
    s.levelDelta[i]=v;
}

__device__ __forceinline__ float3 operator+(float3 a, float3 b) {
    return {a.x+b.x,a.y+b.y,a.z+b.z};
}
__device__ __forceinline__ float3 operator-(float3 a, float3 b) {
    return {a.x-b.x,a.y-b.y,a.z-b.z};
}
__device__ __forceinline__ float3 operator*(float3 a, float3 b) {
    return {a.x*b.x,a.y*b.y,a.z*b.z};
}
__device__ __forceinline__ float3 operator*(float3 a, float b) {
    return {a.x*b,a.y*b,a.z*b};
}
__device__ __forceinline__ float dot(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
__device__ __forceinline__ float3 xyz(float4 a) {
    return {a.x,a.y,a.z};
}
__device__ __forceinline__ float4 make4(float3 a, float b) {
    return {a.x,a.y,a.z,b};
}
__device__ __forceinline__ float3 normalize3(float3 a) {
    return a*rsqrtf(dot(a,a) + 1e-16f);
}
__device__ __forceinline__ float4 normalize4(float4 a, float &inv) {
    inv = rsqrtf(a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w + 1e-16f);
    return {a.x*inv,a.y*inv,a.z*inv,a.w*inv};
}

// Undo the common lens response before assigning colors to the scene.
struct Lens {
    float a,b,pedestal,curve;
    // Model shoulder compression near the white point.
    __device__ inline float3 shift(float3 x) const {
        float3 b={pedestal,pedestal,pedestal};
        float3 sq=x*x;
        return x+b+((x*.25f)-(sq*sq)*.98f)*curve;
    }
    __device__ inline float3 compensate(Camera c, float3 raw,int x,int y) const {
        float u=(x-.5f*(c.width-1)-c.dx)/c.width;
        float v=(y-.5f*(c.height-1)-c.dy)/c.width;
        float r=u*u+v*v;
        float g=1.f+a*(.119f-r)+b*(.022f-r*r);
        if(curve){
            float3 t=raw+shift(raw)*(1.f-g);
            return raw+shift(t)*(1.f-g);
        }
        float3 zero={pedestal,pedestal,pedestal};
        return (raw+zero)*(1.f/fmaxf(.6f,g))-zero;
    }
};

struct Rotation {
    float3 x,y,z;
    __device__ explicit Rotation(float4 q) {
        float r=q.x, a=q.y, b=q.z, c=q.w;
        x={1-2*(b*b+c*c), 2*(a*b+r*c), 2*(a*c-r*b)};
        y={2*(a*b-r*c), 1-2*(a*a+c*c), 2*(b*c+r*a)};
        z={2*(a*c+r*b), 2*(b*c-r*a), 1-2*(a*a+b*b)};
    }
    __device__ float3 apply(float3 a) const {
        return x*a.x+y*a.y+z*a.z;
    }
    __device__ float3 inverse(float3 a) const {
        return {dot(x,a), dot(y,a), dot(z,a)};
    }
};

constexpr float c0 = 0.28209479177f;
__device__ __forceinline__ void basis(float3 v, int deg, float* f) {
    float x=v.x, y=v.y, z=v.z;
    f[0] = -0.488602512f*y;
    f[1] =  0.488602512f*z;
    f[2] = -0.488602512f*x;
    if (deg > 1) {
        f[3] =  1.09254843f*x*y;
        f[4] = -1.09254843f*y*z;
        f[5] =  0.315391565f*(3*z*z-1);
        f[6] = -1.09254843f*x*z;
        f[7] =  0.546274215f*(x*x-y*y);
        if (deg > 2) {
            f[8] = -0.59004359f*y*(3*x*x-y*y);
            f[9] =  2.89061144f*x*y*z;
            f[10]= -0.4570458f*y*(5*z*z-1);
            f[11]=  0.37317633f*z*(5*z*z-3);
            f[12]= -0.4570458f*x*(5*z*z-1);
            f[13]=  1.44530572f*z*(x*x-y*y);
            f[14]= -0.59004359f*x*(x*x-3*y*y);
        }
    }
}

struct Projection {
    float3 p;
    float2 uv;
    float3 jx, jy, u, v, scale;
    float4 quat;
    float invnorm;
    __device__ void evaluate(int i, float3 center, Camera cam, Model model, float dilation=0.f) {
        float3 m = center;
        p = float3{dot(cam.x,m), dot(cam.y,m), dot(cam.z,m)} + cam.trans;
        float iz = 1.f/p.z;
        uv = {cam.fx*p.x*iz + .5f*(cam.width-1)+cam.dx,
              cam.fy*p.y*iz + .5f*(cam.height-1)+cam.dy};
        float3 s = xyz(model.scale[i]);
        scale = {expf(s.x),expf(s.y),expf(s.z)};
        scale=scale*(1.f+dilation);
        quat = normalize4(model.quat[i], invnorm);
        Rotation rot(quat);
        float lx=.65f*cam.width/cam.fx, ly=.65f*cam.height/cam.fy;
        jx = (cam.x - cam.z*fminf(lx,fmaxf(-lx,p.x*iz)))*(cam.fx*iz);
        jy = (cam.y - cam.z*fminf(ly,fmaxf(-ly,p.y*iz)))*(cam.fy*iz);
        u = rot.inverse(jx)*scale;
        v = rot.inverse(jy)*scale;
    }
};

struct Splat {
    float4 shape; // inverse covariance (xx, xy, yy), opacity
    float4 color;
    float2 center;
};

// Store the per-view color in 16 bits per channel between kernels, so
// each projected Gaussian fits one aligned 32-byte memory transaction.
struct PackedSplat {
    float4 shape;
    float2 center;
    __half2 rg, ba;
    __device__ operator Splat() const {
        float2 c=__half22float2(rg);
        return {shape,{c.x,c.y,__half2float(ba.x),0},center};
    }
};

struct Grad {
    float2 uv, absUV;
    float3 shape;
    float alpha;
    float3 rgb;
    float hits;
};

// Scale normalized image derivatives for accumulation in half2.
// Make shape derivatives dimensionless using the projected variance.
// Off-diagonal entries scale with the product of standard deviations.
__device__ __forceinline__ float3 rescaleConic(float4 q) {
    float det=fmaxf(1.e-22f,q.x*q.z-q.y*q.y);
    // An almost edge-on ellipse can lose the last bits of the determinant.
    // Keep the geometric mean representable even with flush-to-zero math.
    float x=fmaxf(1.e-14f,det/q.z), z=fmaxf(1.e-14f,det/q.x);
    return {x*1024.f,sqrtf(x*z)*1024.f,z*1024.f};
}

struct alignas(8) Accumulator {
    __half2 conic, extra;
    __half2 uv, absUV, rg, ba;
    __device__ Grad unpack(float4 q) const {
        constexpr float factor=1.f/2048;
        float2 a=__half22float2(uv), b=__half22float2(absUV);
        float2 x=__half22float2(rg), y=__half22float2(ba);
        float2 m=__half22float2(conic), t=__half22float2(extra);
        float3 h=rescaleConic(q);
        return {{a.x*factor,a.y*factor},{b.x*factor,b.y*factor},
                 {m.x/h.x,m.y/h.y,t.x/h.z},y.y*factor,{x.x*factor,x.y*factor,y.x*factor},64.f*t.y};
    }
};

__device__ __forceinline__ float4 quatBackward(float4 q, float s, float3 dx, float3 dy, float3 dz) {
    // Columns of dLoss / dRotation. Differentiate unit quaternion and project
    // onto the tangent space before rescaling to the unconstrained parameter.
    float r=q.x, a=q.y, b=q.z, c=q.w;
    float ex = dx.y+dy.x, ey = dx.z+dz.x, ez = dy.z+dz.y;
    float rx = dy.z-dz.y, ry = dz.x-dx.z, rz = dx.y-dy.x;
    float4 g = {a*rx+b*ry+c*rz,
                r*rx + b*ex+c*ey - 2*a*(dy.y+dz.z),
                r*ry + a*ex+c*ez - 2*b*(dx.x+dz.z),
                r*rz + a*ey+b*ez - 2*c*(dx.x+dy.y)};
    float t = r*g.x + a*g.y + b*g.z + c*g.w;
    return {2*s*(g.x-r*t),2*s*(g.y-a*t),2*s*(g.z-b*t),2*s*(g.w-c*t)};
}

__device__ __forceinline__ float update(float value, float g, float &m, float &v, float lr) {
    m = fmaf(.1f,g,.9f*m);
    v = fmaf(.001f*g,g,.999f*v);
    return value - lr * m * rsqrtf(v + 1.e-30f);
}

// If a Gaussian was out of view the missing gradients were zero. Sum the
// decaying momentum updates as a geometric series when it becomes visible.
struct Gap {
    float m, v, travel, beta, first, eps;
    __device__ explicit Gap(int skipped, float b, float extra,float b1) : beta(b), first(b1) {
        m=exp2f(skipped * log2f(first));
        // With long gaps and a short memory v can underflow to zero.
        // Avoid multiplying a vanishing first moment by an infinite reciprocal.
        v=exp2f(fmaxf(-96.f,skipped*log2f(beta)));
        travel=(1.f-m*rsqrtf(v))*(first/(sqrtf(beta)-first))*extra;
    }
    __device__ float resume(float x, float g, float &mean, float &variance, float lr,float lead) const {
        x -= lr*travel*mean*rsqrtf(variance+eps);
        mean *= m;
        variance *= v;
        mean = fmaf(1.f-first,g,first*mean);
        variance = fmaf(1.f-beta,g*g,beta*variance);
        return x - lr*(mean+lead*(g-mean))*rsqrtf(variance+eps);
    }
};

// The first moment has a wide dynamic range. For the second moment use
// logarithmic storage with one code step per factor of beta2. Thus an
// iteration with a zero gradient still decays the second moment.
__device__ __forceinline__ float decodeMean(unsigned short m) {
    return __uint_as_float(unsigned(m)<<16);
}
__device__ __forceinline__ unsigned short encodeMean(float m) {
    return (__float_as_uint(m)+0x8000u)>>16;
}
__device__ __forceinline__ float decodeVar(unsigned short v) {
    return exp2f((int(v)-57000)*.00144341687f);
}
__device__ __forceinline__ unsigned short encodeVar(float v) {
    return __float2uint_rn(fminf(65535,fmaxf(0,57000.f+log2f(v)*692.8005f)));
}

// Pass the four current parameter values through registers so that
// the post-update regularizers only write each attribute once.
__device__ __forceinline__ float4 adam(int i, float4 x, ushort4 *mom, ushort4 *var,
                                      float4 grad, float lr, float lr4, Gap gap,float lead,float last) {
    ushort4 m=mom[i], v=var[i];
    float4 a={decodeMean(m.x),decodeMean(m.y),decodeMean(m.z),decodeMean(m.w)};
    float4 b={decodeVar(v.x),decodeVar(v.y),decodeVar(v.z),decodeVar(v.w)};
    x.x=gap.resume(x.x, grad.x, a.x, b.x, lr,lead);
    x.y=gap.resume(x.y, grad.y, a.y, b.y, lr,lead);
    x.z=gap.resume(x.z, grad.z, a.z, b.z, lr,lead);
    x.w=gap.resume(x.w, grad.w, a.w, b.w, lr4,last);
    mom[i]={encodeMean(a.x),encodeMean(a.y),encodeMean(a.z),encodeMean(a.w)};
    var[i]={encodeVar(b.x),encodeVar(b.y),encodeVar(b.z),encodeVar(b.w)};
    return x;
}

struct alignas(16) Harmonics {
    __half coeff[8];
};

template<bool mono> __device__ __forceinline__ void addSH(int i, int n, Data data, Schedule sched,
                                      float3 rgb, float3 dir) {
    float f[15];
    basis(dir, sched.degree, f);
    int terms = (sched.degree+1)*(sched.degree+1)-1;
    auto dst=reinterpret_cast<Harmonics*>(data.shGrad);
    #pragma unroll
    for (int g=0;g<2;++g) {
        if (8*g<terms) {
            int idx=i+3*g*n;
            Harmonics x=dst[idx];
            Harmonics y,z;
            if constexpr(!mono){y=dst[idx+n];z=dst[idx+2*n];}
            float y0=(rgb.x+rgb.y+rgb.z)*.33333333f;
            float lum=y0+sched.luma*(.30f*rgb.x+.55f*rgb.y+.15f*rgb.z-y0);
            #pragma unroll
            for(int j=0;j<8;++j) {
                int k=g*8+j;
                if (k<15 && k<terms) {
                    float3 grad=rgb*(f[k]*1024.f);
                    if constexpr(mono){
                        x.coeff[j]=float(x.coeff[j])+lum*(f[k]*1024.f);
                    } else {
                        x.coeff[j]=float(x.coeff[j])+grad.x;
                        y.coeff[j]=float(y.coeff[j])+grad.y;
                        z.coeff[j]=float(z.coeff[j])+grad.z;
                    }
                }
            }
            dst[idx]=x;
            if constexpr(!mono){dst[idx+n]=y; dst[idx+2*n]=z;}
        }
    }
    if constexpr(mono){
        if(sched.chromaSH){
            Harmonics chroma=dst[i+n];
            #pragma unroll
            for(int j=0;j<3;j++){
                chroma.coeff[j]=float(chroma.coeff[j])+(rgb.x-rgb.y)*(512.f*f[j]);
                chroma.coeff[4+j]=float(chroma.coeff[4+j])+(rgb.z-rgb.y)*(512.f*f[j]);
            }
            dst[i+n]=chroma;
        }
    }
}

__global__ void stepSH(int count, Data data, float lr, int single,float chroma,float upper,float decay) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=count) return;
    float regularize=decay;
    if(single>0 && idx>=single) {
        if(chroma && idx<2*single){
            lr*=chroma;
        }else{
            idx+=(chroma?1:2)*single;
            lr*=upper;
            regularize*=2;
        }
    }
    float v=decodeVar(data.second.sh[idx]), m=decodeMean(data.first.sh[idx]);
    float a=data.param.sh[idx];
    float g=__half2float(data.shGrad[idx])*(1.f/1024);
    data.param.sh[idx]=update(a*(1.f-regularize),isfinite(g)?g:0.f,m,v,lr);
    data.first.sh[idx]=encodeMean(m);
    data.second.sh[idx]=encodeVar(v);
    data.shGrad[idx]=0.f;
}

template<bool mono> __global__ void __launch_bounds__(128,6) stepCUDA(int n, Camera cam, Data data, Schedule sched,
                         const PackedSplat* splats, Accumulator *grads, const unsigned char* visible, const int *count, int capacity) {
    if(sched.failed && unsigned(*count)>unsigned(capacity)) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=n || !visible[i]) return;
    const Splat s = splats[i];
    Grad g=grads[i].unpack(s.shape);
    if(sched.importance>=0 && sched.importance<=2){
        float gx=.5f*cam.width*g.uv.x, gy=.5f*cam.height*g.uv.y;
        float ax=.5f*cam.width*g.absUV.x, ay=.5f*cam.height*g.absUV.y;
        Stats stat = data.stats[i];
        stat.grad += sqrtf(gx*gx+gy*gy);
        stat.absGrad += sqrtf(ax*ax+ay*ay);
        stat.views += sched.importance==1 && !g.hits ? .25f:1.f;
        // Convert lattice samples to per-image coverage before combining
        // them with full frames in the same refinement period.
        stat.hits += g.hits * (sched.stride>1 ? sched.stride*sched.stride : (cam.filter<.2f ? 3.8f : 1.f));
        data.stats[i]=stat;
    }
    // No pixel in this view contributed to the gradient. Leave the
    // optimizer state for the same deferred update as a culled point.
    if (g.alpha==0 && g.rgb.x==0 && g.rgb.y==0 && g.rgb.z==0) return;


    float weight=fabsf(g.rgb.x)+fabsf(g.rgb.y)+fabsf(g.rgb.z);
    if(weight*float(cam.width*cam.height)<sched.skipGrad)return;
    float4 pos=data.param.pos[i];
    float3 center=xyz(pos);
    Projection proj;
    proj.evaluate(i,center,cam,data.param,sched.dilation);
    // dSigma = -Q dQ Q, Q the inverse projected covariance.
    float a=s.shape.x, b=s.shape.y, c=s.shape.z;
    float xx=-g.shape.x, xy=-g.shape.y, yy=-g.shape.z;
    float dxx=xx*a*a + 2*xy*a*b + yy*b*b;
    float dxy=xx*a*b + xy*(a*c+b*b) + yy*b*c;
    float dyy=xx*b*b + 2*xy*b*c + yy*c*c;
    if(sched.compensation>0){
        float direct=cam.filter*(1.f-sched.compensation);
        float A=dot(proj.u,proj.u)+direct,B=dot(proj.u,proj.v),C=dot(proj.v,proj.v)+direct;
        float denom=1.f/fmaxf(1.e-10f,A*C-B*B);
        // The determinant ratio changes the log of peak opacity.
        dxx+=.5f*g.alpha*(C*denom-a);
        dxy+=.5f*g.alpha*(-B*denom-b);
        dyy+=.5f*g.alpha*(A*denom-c);
    }
    float3 du=(proj.u*dxx+proj.v*dxy)*2;
    float3 dv=(proj.u*dxy+proj.v*dyy)*2;
    float3 dlogscale = du*proj.u + dv*proj.v;
    float3 rx=du*proj.scale, ry=dv*proj.scale;
    float4 dq=quatBackward(proj.quat,proj.invnorm,
        proj.jx*rx.x+proj.jy*ry.x, proj.jx*rx.y+proj.jy*ry.y,
        proj.jx*rx.z+proj.jy*ry.z);
    Rotation rot(proj.quat);
    float3 jx=rot.apply(rx), jy=rot.apply(ry);
    float iz=1.f/proj.p.z;
    float ux=proj.p.x*iz, uy=proj.p.y*iz;
    float lx=.65f*cam.width/cam.fx, ly=.65f*cam.height/cam.fy;
    float dx=iz*dot(cam.z,jx)*cam.fx;
    float dy=iz*dot(cam.z,jy)*cam.fy;
    float3 dpos=(cam.x*(cam.fx*g.uv.x - (fabsf(ux)<lx ? dx:0)) +
                 cam.y*(cam.fy*g.uv.y - (fabsf(uy)<ly ? dy:0)) +
                 cam.z*(dx*fminf(lx,fmaxf(-lx,ux)) + dy*fminf(ly,fmaxf(-ly,uy))
                     - ux*cam.fx*g.uv.x - uy*cam.fy*g.uv.y
                     - dot(jx,proj.jx) - dot(jy,proj.jy)))*iz;

    float alpha0=sched.compensation>0?1.f/(1.f+__expf(-pos.w)):s.shape.w;
    float dop = g.alpha*(1-alpha0);
    // Half accumulators can saturate on a very large, thin projected
    // footprint. Leave its state unchanged for the next observation.
    float check=dpos.x+dpos.y+dpos.z+dop+dlogscale.x+dlogscale.y+dlogscale.z
                +dq.x+dq.y+dq.z+dq.w+g.rgb.x+g.rgb.y+g.rgb.z;
    // An edge-on projection with a nearly singular conic can
    // exceed the compact variance range even when still finite.
    float norm2=dot(dlogscale,dlogscale)+dot(dpos,dpos)+dot(xyz(dq),xyz(dq))+dq.w*dq.w;
    if(!(norm2<1024.f) || !isfinite(check))return;
    if (s.color.x<=0) g.rgb.x=0;
    if (s.color.y<=0) g.rgb.y=0;
    if (s.color.z<=0) g.rgb.z=0;
    int last=int(data.param.dc[i].w);
    int skipped=sched.sparse ? 0 : max(0,sched.iteration-last-1);
    Gap gap(skipped,sched.beta,sched.travel,sched.beta1);
    if(sched.sparse) {
        // Count contributing observations for each Gaussian. Compensate for
        // early moment bias without assuming it was sampled in every view.
        float age=last+1;
        float corr=sqrtf(1.f-exp2f(age*log2f(sched.beta)))/(1.f-exp2f(age*-0.15200309f));
        sched.position*=corr;
        sched.scale*=corr;
        sched.rotation*=corr;
        sched.opacity*=corr;
        sched.dc*=corr;
    }
    // A fixed world-space step moves nearer splats more in the image.
    // Compensate partially, with a bound for distant background points.
    float relative=proj.p.z*sched.invRadius;
    float rate=fminf(2.2f, fmaxf(sched.nearRate, powf(.18f+.82f*relative,sched.wideRate)));
    if(sched.localLR>0) {
        float major=fmaxf(proj.scale.x,fmaxf(proj.scale.y,proj.scale.z));
        float target=fminf(2.5f*rate, fmaxf(.24f*rate,major*sched.invRadius*sched.sizeRate));
        rate+=sched.localLR*(target-rate);
    }
    if(sched.penalty>0.f) dop+=sched.penalty*s.shape.w*(1.f-s.shape.w);
    gap.eps=1.e-30f+sched.epsilon*sched.epsilon;
    Gap spatial=gap;
    spatial.travel*=sched.posMomentum;
    if(sched.rotPower){
        float large=fmaxf(proj.scale.x,fmaxf(proj.scale.y,proj.scale.z));
        float small=fminf(proj.scale.x,fminf(proj.scale.y,proj.scale.z));
        float factor=fminf(2.f,fmaxf(.12f,small/large));
        sched.rotation*=powf(factor*2.f,sched.rotPower);
    }
    sched.opacity*=1.f+sched.transparency*(1.f-2.f*alpha0);
    if(sched.relativeScale){
        float footprint=rsqrtf(fmaxf(1.e-7f,a*c-b*b));
        sched.scale*=powf(fminf(8.f,fmaxf(.16f,footprint)),sched.relativeScale);
    }
    pos=adam(i,pos,data.first.pos,data.second.pos,
         make4(dpos,dop),sched.position*rate,sched.opacity,spatial,sched.lookPos,sched.lookAlpha);
    // Prefer translation along the larger axes. Normalize the three
    // gains to avoid changing the total step with eccentricity.
    if(sched.axisPower || sched.depthMove){
        float3 d=xyz(pos)-center;
        if(sched.axisPower){
            float3 dims=proj.scale;
            float3 w=dims*(1.f/fmaxf(dims.x,fmaxf(dims.y,dims.z)));
            float3 u={powf(fmaxf(.05f,w.x),sched.axisPower),
                      powf(fmaxf(.05f,w.y),sched.axisPower),
                      powf(fmaxf(.05f,w.z),sched.axisPower)};
            float gain=1.f+sched.axisNorm*(rsqrtf(dot(u,u)*(1.f/3.f))-1.f);
            d=rot.apply(rot.inverse(d)*u)*gain;
        }
        if(sched.depthMove){
            float3 ray=normalize3(center-cam.center);
            d=d+ray*(sched.depthMove*dot(d,ray));
        }
        pos=make4(center+d,pos.w);
    }
    float4 logs=adam(i,data.param.scale[i],data.first.scale,data.second.scale,
         make4(dlogscale,0),sched.scale,0,gap,sched.lookShape,0.f);
    // Discourage diffuse opacity before finalizing the model topology.
    pos.w+=sched.opacity*sched.opacityBias;
    data.param.pos[i]=pos;
    // Accumulate color sensitivity between the last split and pruning.
    if(sched.importance==-2 || sched.importance==2)logs.w+=weight*float(cam.width*cam.height);
    if(sched.radiusLimit || sched.areaLimit || sched.maxStretch || sched.contract){
        // Limit the angular extent over successive observations. Large
        // elements can otherwise drift in front of most of a new view.
        float4 ls=logs;
        // Counteract excessive overlap while the model is growing.
        float pressure=sched.contract*sched.scale;
        ls.x-=pressure;
        ls.y-=pressure;
        ls.z-=pressure;
        float3 dims=proj.scale;
        float hi=fmaxf(dims.x,fmaxf(dims.y,dims.z));
        float lo=fminf(dims.x,fminf(dims.y,dims.z));
        float bound=hi;
        if(sched.radiusLimit){
            float distance=sched.relativeRadius ? fminf(proj.p.z,sched.relativeRadius/sched.invRadius) : proj.p.z;
            bound=fminf(bound,sched.radiusLimit*distance);
        }
        if(sched.maxStretch)bound=fminf(bound,lo*sched.maxStretch);
        if(bound<hi){
            float x=__logf(bound);
            ls.x-=fminf(sched.radiusDecay,fmaxf(0.f,ls.x-x));
            ls.y-=fminf(sched.radiusDecay,fmaxf(0.f,ls.y-x));
            ls.z-=fminf(sched.radiusDecay,fmaxf(0.f,ls.z-x));
        }
        if(sched.areaLimit){
            float limit=sched.areaLimit*cam.fx;
            if(a*c-b*b<1.f/(limit*limit*limit*limit)){
                ls.x-=sched.radiusDecay;
                ls.y-=sched.radiusDecay;
                ls.z-=sched.radiusDecay;
            }
        }
        float upper=__logf(32.f/sched.invRadius);
        ls.x=fminf(upper,fmaxf(-20.f,ls.x));
        ls.y=fminf(upper,fmaxf(-20.f,ls.y));
        ls.z=fminf(upper,fmaxf(-20.f,ls.z));
        logs=ls;
    }
    data.param.scale[i]=logs;
    if(sched.rotation)data.param.quat[i]=adam(i,data.param.quat[i],data.first.quat,data.second.quat,
         dq,sched.rotation,sched.rotation,gap,sched.lookShape,sched.lookShape);
    updateLevel(sched,i,g.rgb);
    float4 base=adam(i,data.param.dc[i],data.first.dc,data.second.dc,
         make4(g.rgb*c0,0),sched.dc*(1.f+sched.colorRate*(1.f-2.f*alpha0)),0,gap,sched.lookDc,0.f);
    base.w=sched.sparse ? last+1:sched.iteration;
    data.param.dc[i]=base;
    if (sched.importance>-3 && sched.degree && (g.rgb.x!=0 || g.rgb.y!=0 || g.rgb.z!=0)) addSH<mono>(i,n,data,sched,g.rgb,normalize3(center-cam.center));
}

// After the final shape projection only base color is trainable.
__global__ void updateDC(int n,Camera cam,Data data,Schedule s,const PackedSplat *splats,
                         const Accumulator *grads,const unsigned char *visible,const int *count,int capacity){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if((s.failed && unsigned(*count)>unsigned(capacity)) || i>=n || !visible[i])return;
    float2 rg=__half22float2(grads[i].rg);
    float3 g=float3{rg.x,rg.y,__low2float(grads[i].ba)}*(1.f/2048.f);
    float weight=fabsf(g.x)+fabsf(g.y)+fabsf(g.z);
    if(!isfinite(weight) || weight*float(cam.width*cam.height)<s.skipGrad)return;
    const Splat a=splats[i];
    if(a.color.x<=0)g.x=0;
    if(a.color.y<=0)g.y=0;
    if(a.color.z<=0)g.z=0;
    updateLevel(s,i,g);
    float4 v=data.param.dc[i];
    Gap gap(max(0,s.iteration-int(v.w)-1),s.beta,s.travel,s.beta1);
    gap.eps=1.e-30f+s.epsilon*s.epsilon;
    v=adam(i,v,data.first.dc,data.second.dc,make4(g*c0,0.f),s.dc,0.f,gap,s.lookDc,0.f);
    v.w=float(s.iteration);
    data.param.dc[i]=v;
}
