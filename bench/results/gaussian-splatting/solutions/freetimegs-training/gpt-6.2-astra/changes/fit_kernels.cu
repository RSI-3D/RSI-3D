// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include <cuda_runtime.h>
#include <cmath>

namespace {
enum Field { XYZ, VEL, LOG_SCALE, QUAT, LOGIT, TIME, DURATION, GATE, DC, SH, NFIELDS };
struct Parameters { float* v[NFIELDS]; };
struct Geometry { float* xyz; float* scale; float* quat; float* opacity; };
struct Gradients {
    const float* screen;
    const float* opacity;
    const float* xyz;
    const float* dc;
    const float* sh;
    const float* scale;
    const float* quat;
    const int* radii;
    const int* inverse;
};
struct Rates {
    float lr[NFIELDS];
    float bias1, bias2, reg_opacity, reg_scale, reg_gate, max_duration;
};
__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void transform(int n, float time, float max_duration, Parameters p, Geometry out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float dt = time - p.v[TIME][i];
    const float gate = sigmoid(20.0f * p.v[GATE][i]);
    const float duration = fmaxf(max_duration / 6.0f * sigmoid(p.v[DURATION][i]), 1e-12f);
    const float z = dt / duration;
    const float exposure = gate + (1.0f - gate) * expf(-0.5f * z * z);
    out.opacity[i] = sigmoid(p.v[LOGIT][i]) * exposure;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int k = 3 * i + c;
        out.xyz[k] = p.v[XYZ][k] + dt * p.v[VEL][k];
        out.scale[k] = expf(p.v[LOG_SCALE][k]);
    }
    float4 q = reinterpret_cast<const float4*>(p.v[QUAT])[i];
    const float inv_norm = rsqrtf(fmaxf(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w, 1e-24f));
    reinterpret_cast<float4*>(out.quat)[i] =
        make_float4(q.x * inv_norm, q.y * inv_norm, q.z * inv_norm, q.w * inv_norm);
}

__device__ __forceinline__ void adam(float* p, float* first, float* second, int k, float g,
                                     float lr, float bias1, float bias2) {
    const float m = first[k] + 0.1f * (g - first[k]);
    const float v = second[k] * 0.999f + 0.001f * g * g;
    first[k] = m;
    second[k] = v;
    p[k] -= lr * bias1 * m / (sqrtf(v) * bias2 + 1e-15f);
}

__global__ void update_geometry(int n, float time, Parameters p, Parameters first, Parameters second,
                                Geometry out, Gradients g, Rates rates,
                                float* grad_sum, float* count, bool collect) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float dt = time - p.v[TIME][i];
    const bool stationary = p.v[GATE][i] > 4.0f;
    const float gate = sigmoid(20.0f * p.v[GATE][i]);
    const float sig_duration = sigmoid(p.v[DURATION][i]);
    const float duration = fmaxf(rates.max_duration / 6.0f * sig_duration, 1e-12f);
    const float z = dt / duration;
    const float temporal = expf(-0.5f*z*z);
    const float exposure = gate + (1.0f - gate) * temporal;
    const float op = sigmoid(p.v[LOGIT][i]);
    const int j = g.inverse ? g.inverse[i] : i;
    const float opacity_grad = j >= 0 ? g.opacity[j] : 0.0f;
    const float temporal_grad = opacity_grad * op * (1.0f-gate) * temporal;
    float time_grad = temporal_grad * z / duration;

    #define UPDATE(field,k,gradient) adam(p.v[field], first.v[field], second.v[field], k, gradient, \
                                           rates.lr[field], rates.bias1, rates.bias2)
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int k = 3 * i + c;
        const float d_xyz = j >= 0 ? g.xyz[3*j+c] : 0.0f;
        const float d_scale = j >= 0 ? g.scale[3*j+c] : 0.0f;
        const float d_dc = j >= 0 ? g.dc[3*j+c] : 0.0f;
        if (!stationary) {
            time_grad -= p.v[VEL][k] * d_xyz;
            UPDATE(VEL, k, dt*d_xyz);
        }
        UPDATE(XYZ, k, d_xyz);
        UPDATE(LOG_SCALE, k, out.scale[k] * (d_scale + rates.reg_scale));
        UPDATE(DC, k, d_dc);
    }
    float dot = 0.0f, norm2 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int k = 4 * i + c;
        dot += out.quat[k] * (j >= 0 ? g.quat[4*j+c] : 0.0f);
        norm2 += p.v[QUAT][k] * p.v[QUAT][k];
    }
    const float inv_norm = rsqrtf(fmaxf(norm2, 1e-24f));
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int k = 4 * i + c;
        UPDATE(QUAT, k, ((j >= 0 ? g.quat[4*j+c] : 0.0f) - out.quat[k] * dot) * inv_norm);
    }
    UPDATE(LOGIT, i, op * (1.0f - op) * exposure * (opacity_grad + rates.reg_opacity));
    if (!stationary) {
        UPDATE(TIME, i, time_grad);
        UPDATE(DURATION, i, temporal_grad * z * z * (1.0f - sig_duration));
        UPDATE(GATE, i, 20.0f * gate * (1.0f - gate)
                        * (opacity_grad * op * (1.0f - temporal) - rates.reg_gate));
    }
    #undef UPDATE
    if (collect && j >= 0 && g.radii[j] > 0) {
        const float gx = g.screen[4*j];
        const float gy = g.screen[4*j+1];
        grad_sum[i] += sqrtf(gx*gx + gy*gy);
        count[i] += 1.0f;
    }
}

__global__ void update_sh(int total, int width, int used, float* p, float* m, float* v,
                          const float* grad, const int* inverse, int grad_width, float lr, float b1, float b2) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= total) return;
    const int i = k / width;
    if (k - i * width >= used) return;
    const int j = inverse ? inverse[i] : i;
    const float value = j >= 0 ? grad[j*grad_width + k-i*width] : 0.0f;
    adam(p, m, v, k, value, lr, b1, b2);
}
}

extern "C" int transform_gaussians(int n, float time, float max_duration, const Parameters* p,
                                   const Geometry* out, cudaStream_t stream) {
    transform<<<(n+255)/256,256,0,stream>>>(n, time, max_duration, *p, *out);
    return int(cudaGetLastError());
}
extern "C" int update_gaussians(int n, float time, const Parameters* p, const Parameters* m,
                                const Parameters* v, const Geometry* out, const Gradients* g,
                                const Rates* rates, float* sum, float* count, int collect,
                                int sh_width, int sh_used, cudaStream_t stream) {
    update_geometry<<<(n+255)/256,256,0,stream>>>(n,time,*p,*m,*v,*out,*g,*rates,sum,count,collect);
    const int total = n * sh_width;
    if (sh_used > 0)
        update_sh<<<(total+255)/256,256,0,stream>>>(total, sh_width, sh_used, p->v[SH],
            m->v[SH], v->v[SH], g->sh, g->inverse, sh_used, rates->lr[SH], rates->bias1, rates->bias2);
    return int(cudaGetLastError());
}

namespace {
// Splitting a source changes its opacity and scale to preserve transmittance
// and the line integral of its footprint (3DGS-MCMC, Eq. 9).
__global__ void split_sources(int n, const long long* source, const long long* copies,
                              float* logits, float* log_scales, float threshold) {
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= n) return;
    const int i = source[k];
    const int count = min(51, int(copies[k])+1);
    const double logit = logits[i];
    const double log_trans = -fmax(logit,0.) - log1p(exp(-fabs(logit)));
    const double opacity = -expm1(log_trans);
    const double split = -expm1(log_trans / count);
    double term = count * split, integral = term;
    for (int j = 2; j <= count; ++j) {
        term *= -split * (count-j+1)/j;
        integral += term / sqrt(double(j));
    }
    const float log_factor = float(log(opacity / fmax(integral,1e-20)));
    const float clipped = fminf(fmaxf(float(split),threshold), 1.0f-1.1920928955078125e-7f);
    logits[i] = logf(clipped/(1.0f-clipped));
    for (int j=0;j<3;++j) log_scales[3*i+j] += log_factor;
}
}
extern "C" int split_gaussians(int n, const long long* source, const long long* copies,
                               float* logits, float* log_scales, float threshold, cudaStream_t stream) {
    split_sources<<<(n+127)/128,128,0,stream>>>(n,source,copies,logits,log_scales,threshold);
    return int(cudaGetLastError());
}

#include "pixel_ops.cuh"
#include "perceptual_kernels.cuh"

namespace {
// Bound the ellipse using the largest spatial scale and the norm of its
// projection Jacobian. The margin includes the rasterizer's pixel filter.
__global__ void select_view(int n, Geometry geom, const float* projection,
                            float x_margin, float y_margin, bool* mask) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if (geom.opacity[i] < 1.0f/255.0f) {
        mask[i]=false;
        return;
    }
    const float3 xyz = reinterpret_cast<const float3*>(geom.xyz)[i];
    const float depth = projection[3]*xyz.x + projection[7]*xyz.y
                      + projection[11]*xyz.z + projection[15];
    if (depth <= 0) {
        mask[i]=false;
        return;
    }
    const float u=(projection[0]*xyz.x+projection[4]*xyz.y+projection[8]*xyz.z+projection[12])/depth;
    const float v=(projection[1]*xyz.x+projection[5]*xyz.y+projection[9]*xyz.z+projection[13])/depth;
    if (fabsf(u)<=1 && fabsf(v)<=1) {
        mask[i]=true;
        return;
    }
    float jx=0.0f, jy=0.0f;
    for (int c=0; c<3; ++c) {
        const float x=projection[4*c] - u*projection[4*c+3];
        const float y=projection[4*c+1] - v*projection[4*c+3];
        jx += x*x;
        jy += y*y;
    }
    const float3 scale=reinterpret_cast<const float3*>(geom.scale)[i];
    const float r=4.75f*fmaxf(scale.x,fmaxf(scale.y,scale.z))/depth;
    mask[i]=fabsf(u)<=1+x_margin+r*sqrtf(jx) && fabsf(v)<=1+y_margin+r*sqrtf(jy);
}
}
extern "C" int select_gaussians(int n,const Geometry* geom,const float* projection,int h,int w,
                                bool* mask,cudaStream_t stream) {
    select_view<<<(n+255)/256,256,0,stream>>>(n,*geom,projection,10.0f/w,10.0f/h,mask);
    return int(cudaGetLastError());
}

#include "pack_rows.cuh"
