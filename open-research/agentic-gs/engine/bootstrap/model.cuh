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
struct Stats {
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
    int width, height;
    __half *image;
    float dx, dy, filter;
    float4 *offset;
};
struct Schedule {
    float position, scale, rotation, opacity, dc, sh, dssim, mult;
    int degree, iteration;
    float invRadius;
};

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
    __device__ void evaluate(int i, float3 center, Camera cam, Model model) {
        float3 m = center;
        p = float3{dot(cam.x,m), dot(cam.y,m), dot(cam.z,m)} + cam.trans;
        float iz = 1.f/p.z;
        uv = {cam.fx*p.x*iz + .5f*(cam.width-1)+cam.dx,
              cam.fy*p.y*iz + .5f*(cam.height-1)+cam.dy};
        float3 s = xyz(model.scale[i]);
        scale = {expf(s.x),expf(s.y),expf(s.z)};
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
    float x=det/q.z, z=det/q.x;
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
    float m, v, travel;
    __device__ explicit Gap(int skipped) {
        m=exp2f(skipped * -0.1520030934f);
        v=exp2f(skipped * -0.00144341687f);
        travel=(1.f-m*rsqrtf(v))*9.04524f;
    }
    __device__ float resume(float x, float g, float &mean, float &variance, float lr) const {
        x -= lr*travel*mean*rsqrtf(variance+1.e-30f);
        mean *= m;
        variance *= v;
        return update(x,g,mean,variance,lr);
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

__device__ __forceinline__ void adam(int i, float4 *p, ushort4 *mom, ushort4 *var,
                                      float4 grad, float lr, float lr4, Gap gap) {
    float4 x=p[i];
    ushort4 m=mom[i], v=var[i];
    float4 a={decodeMean(m.x),decodeMean(m.y),decodeMean(m.z),decodeMean(m.w)};
    float4 b={decodeVar(v.x),decodeVar(v.y),decodeVar(v.z),decodeVar(v.w)};
    x.x=gap.resume(x.x, grad.x, a.x, b.x, lr);
    x.y=gap.resume(x.y, grad.y, a.y, b.y, lr);
    x.z=gap.resume(x.z, grad.z, a.z, b.z, lr);
    x.w=gap.resume(x.w, grad.w, a.w, b.w, lr4);
    p[i]=x;
    mom[i]={encodeMean(a.x),encodeMean(a.y),encodeMean(a.z),encodeMean(a.w)};
    var[i]={encodeVar(b.x),encodeVar(b.y),encodeVar(b.z),encodeVar(b.w)};
}

struct alignas(16) Harmonics {
    __half coeff[8];
};

__device__ __forceinline__ void addSH(int i, int n, Data data, Schedule sched,
                                      float3 rgb, float3 dir) {
    float f[15];
    basis(dir, sched.degree, f);
    int terms = (sched.degree+1)*(sched.degree+1)-1;
    auto dst=reinterpret_cast<Harmonics*>(data.shGrad);
    #pragma unroll
    for (int g=0;g<2;++g) {
        if (8*g<terms) {
            int idx=i+3*g*n;
            Harmonics x=dst[idx], y=dst[idx+n], z=dst[idx+n*2];
            #pragma unroll
            for(int j=0;j<8;++j) {
                int k=g*8+j;
                if (k<15 && k<terms) {
                    float3 grad=rgb*(f[k]*1024.f);
                    x.coeff[j]=float(x.coeff[j])+grad.x;
                    y.coeff[j]=float(y.coeff[j])+grad.y;
                    z.coeff[j]=float(z.coeff[j])+grad.z;
                }
            }
            dst[idx]=x; dst[idx+n]=y; dst[idx+2*n]=z;
        }
    }
}

__global__ void stepSH(int count, Data data, float lr) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=count) return;
    float v=decodeVar(data.second.sh[idx]), m=decodeMean(data.first.sh[idx]);
    float a=data.param.sh[idx];
    data.param.sh[idx]=update(a,__half2float(data.shGrad[idx])*(1.f/1024),m,v,lr);
    data.first.sh[idx]=encodeMean(m);
    data.second.sh[idx]=encodeVar(v);
    data.shGrad[idx]=0.f;
}

__global__ void stepCUDA(int n, Camera cam, Data data, Schedule sched,
                         const PackedSplat* splats, Accumulator *grads, const unsigned char* visible) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=n || !visible[i]) return;
    const Splat s = splats[i];
    Grad g=grads[i].unpack(s.shape);
    float gx=.5f*cam.width*g.uv.x, gy=.5f*cam.height*g.uv.y;
    float ax=.5f*cam.width*g.absUV.x, ay=.5f*cam.height*g.absUV.y;
    Stats stat = data.stats[i];
    stat.grad += sqrtf(gx*gx+gy*gy);
    stat.absGrad += sqrtf(ax*ax+ay*ay);
    stat.views += 1;
    // Convert lattice samples to per-image coverage before combining
    // them with full frames in the same refinement period.
    stat.hits += g.hits * (cam.filter<.2f ? 3.8f : 1.f);
    data.stats[i]=stat;
    // No pixel in this view contributed to the gradient. Leave the
    // optimizer state for the same deferred update as a culled point.
    if (g.alpha==0 && g.rgb.x==0 && g.rgb.y==0 && g.rgb.z==0) return;


    float3 center=xyz(data.param.pos[i]);
    Projection proj;
    proj.evaluate(i,center,cam,data.param);

    // dSigma = -Q dQ Q, Q the inverse projected covariance.
    float a=s.shape.x, b=s.shape.y, c=s.shape.z;
    float xx=-g.shape.x, xy=-g.shape.y, yy=-g.shape.z;
    float dxx=xx*a*a + 2*xy*a*b + yy*b*b;
    float dxy=xx*a*b + xy*(a*c+b*b) + yy*b*c;
    float dyy=xx*b*b + 2*xy*b*c + yy*c*c;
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

    float dop = g.alpha*(1-s.shape.w);
    if (s.color.x<=0) g.rgb.x=0;
    if (s.color.y<=0) g.rgb.y=0;
    if (s.color.z<=0) g.rgb.z=0;
    int last=int(data.param.dc[i].w);
    Gap gap(max(0,sched.iteration-last-1));
    // A fixed world-space step moves nearer splats more in the image.
    // Compensate partially, with a bound for distant background points.
    float relative=proj.p.z*sched.invRadius;
    float rate=fminf(2.2f, fmaxf(.72f, powf(.18f+.82f*relative,.61f)));
    adam(i,data.param.pos,data.first.pos,data.second.pos,
         make4(dpos,dop),sched.position*rate,sched.opacity,gap);
    adam(i,data.param.scale,data.first.scale,data.second.scale,
         make4(dlogscale,0),sched.scale,0,gap);
    adam(i,data.param.quat,data.first.quat,data.second.quat,
         dq,sched.rotation,sched.rotation,gap);
    adam(i,data.param.dc,data.first.dc,data.second.dc,
         make4(g.rgb*c0,0),sched.dc,0,gap);
    data.param.dc[i].w=sched.iteration;
    if (sched.degree && (g.rgb.x!=0 || g.rgb.y!=0 || g.rgb.z!=0)) addSH(i,n,data,sched,g.rgb,normalize3(center-cam.center));
}
