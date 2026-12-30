#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace {
constexpr int stride = 4;
constexpr int bx = 16, by = 8, radius = 5;
constexpr int rows = (by - 1) * stride + 2 * radius + 1;
__constant__ float weight[11] = {
    0.0010283801f, 0.0075987582f, 0.0360007733f, 0.1093606874f,
    0.2130055279f, 0.2660117149f, 0.2130055279f, 0.1093606874f,
    0.0360007733f, 0.0075987582f, 0.0010283801f
};

// Evaluate a subset of SSIM window centers. The training loop cycles the
// sampling offset, so all pixel centers contribute over successive updates.
__global__ void window_stats(const float* image, const float* target,
                             float4* stats, int w, int h, int nx, int ny,
                             int sx, int sy) {
    __shared__ float horizontal[5][rows][bx];
    const int lane = threadIdx.x;
    const int cx = blockIdx.x * bx + lane;
    const int px = cx * stride + sx;
    const int top = blockIdx.y * by * stride + sy - radius;
    image += blockIdx.z * w * h;
    target += blockIdx.z * w * h;
    for (int row = threadIdx.y; row < rows; row += by) {
        const int y = top + row;
        float mx=0.f, my=0.f, xx=0.f, yy=0.f, xy=0.f;
        if (y >= 0 && y < h) {
            #pragma unroll
            for (int k = 0; k < 11; ++k) {
                const int x = px + k - radius;
                const bool inside = x >= 0 && x < w;
                const float a = inside ? image[y*w+x] : 0.f;
                const float b = inside ? target[y*w+x] : 0.f;
                const float q = weight[k];
                mx += q*a; my += q*b; xx += q*(a*a); yy += q*(b*b); xy += q*(a*b);
            }
        }
        horizontal[0][row][lane] = mx;
        horizontal[1][row][lane] = my;
        horizontal[2][row][lane] = xx;
        horizontal[3][row][lane] = yy;
        horizontal[4][row][lane] = xy;
    }
    __syncthreads();
    const int cy = blockIdx.y * by + threadIdx.y;
    if (cx >= nx || cy >= ny) return;
    float m[5] = {};
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        #pragma unroll
        for (int k = 0; k < 11; ++k)
            m[j] += weight[k] * horizontal[j][threadIdx.y*stride+k][lane];
    }
    const float a = 2.f*m[0]*m[1] + 0.0001f;
    const float b = 2.f*(m[4] - m[0]*m[1]) + 0.0009f;
    const float c = m[0]*m[0] + m[1]*m[1] + 0.0001f;
    const float d = (m[2] - m[0]*m[0]) + (m[3] - m[1]*m[1]) + 0.0009f;
    const float inv = 1.f/(c*d);
    const float ssim = a*b*inv;
    const float gx = -2.f*ssim/d;
    const float gy = 2.f*a*inv;
    const float bias = 2.f*(m[1]*b*inv - m[0]*ssim/c) - gx*m[0] - gy*m[1];
    stats[(blockIdx.z*ny+cy)*nx+cx] = make_float4(bias, gx, gy, ssim);
}

__global__ void image_gradient(const float* image, const float* target,
                               const float4* stats, float* out, int w, int h,
                               int nx, int ny, int sx, int sy, float mix) {
    const int x = blockIdx.x*blockDim.x + threadIdx.x;
    const int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int pos = (blockIdx.z*h+y)*w+x;
    const float a = image[pos], b = target[pos];
    const int cx_last = (x+radius-sx)/stride;
    const int cy_last = (y+radius-sy)/stride;
    float grad = 0.f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int cy = cy_last-j;
        const int ky = y - (cy*stride+sy) + radius;
        if (cy < 0 || cy >= ny || ky < 0 || ky > 10) continue;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int cx = cx_last-i;
            const int kx = x - (cx*stride+sx) + radius;
            if (cx < 0 || cx >= nx || kx < 0 || kx > 10) continue;
            const float4 v = stats[(blockIdx.z*ny+cy)*nx+cx];
            grad += weight[ky]*weight[kx]*(v.x + v.y*a + v.z*b);
        }
    }
    out[pos] = (1.f-mix)*(a-b)*(rsqrtf((a-b)*(a-b) + 0.000225f) + 3.f)/(3*w*h) - (mix/(3*nx*ny))*grad;
}
}

extern "C" void photometric(const float* image, const float* target, float4* stats,
                            float* gradient, int w, int h, int sx, int sy,
                            float mix, cudaStream_t stream) {
    const int nx = (w-sx+stride-1)/stride, ny = (h-sy+stride-1)/stride;
    window_stats<<<dim3((nx+bx-1)/bx,(ny+by-1)/by,3),dim3(bx,by),0,stream>>>(
        image, target, stats, w, h, nx, ny, sx, sy);
    image_gradient<<<dim3((w+31)/32,(h+7)/8,3),dim3(32,8),0,stream>>>(
        image, target, stats, gradient, w, h, nx, ny, sx, sy, mix);
}

namespace {
__global__ void add_stats(int n, const float4* screen, const int* radius,
                          float* maximum, float* grad, float* absolute, float* seen) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || radius[i] <= 0) return;
    const float4 g = screen[i];
    maximum[i] = fmaxf(maximum[i], float(radius[i]));
    grad[i] += sqrtf(g.x*g.x+g.y*g.y);
    absolute[i] += sqrtf(g.z*g.z+g.w*g.w);
    seen[i] += 1.f;
}

struct Group {
    float* param;
    const float* grad;
    unsigned short* mean;
    unsigned short* square;
    float rate;
};
struct GeometryAdam { Group xyz, color, opacity, scale, rotation; };

__device__ inline unsigned short round_moment(float v,unsigned random) {
    // Round the low sixteen significand bits stochastically, retaining the FP32 exponent.
    unsigned bits=__float_as_uint(v);
    return (bits+(random>>16))>>16;
}
__device__ inline float unpack_moment(unsigned short bits) {
    return __uint_as_float(unsigned(bits)<<16);
}
template<int width>
__device__ void update_group(Group a,int i,float correction,float eps,unsigned seed) {
    if(!a.grad) return;
    #pragma unroll
    for(int c=0;c<width;++c) {
        int j=width*i+c;
        float g=a.grad[j],m=unpack_moment(a.mean[j]);
        float root=unpack_moment(a.square[j]);
        m=fmaf(.1f,g-m,m);
        root=sqrtf(fmaf(.999f,root*root,.001f*g*g));
        unsigned random=seed+unsigned(j)*0x85ebca6bu;
        random=(random^(random>>16))*0xc2b2ae35u;
        a.mean[j]=round_moment(m,random);
        a.square[j]=round_moment(root,random*0x9e3779b9u);
        // Cauchy-Schwarz bounds the exact Adam first moment below 7.3 times its RMS.
        root=fmaxf(root,.125f*fabsf(m));
        a.param[j]-=(a.rate*correction)*m/(root+eps);
    }
}
__global__ void geometry_adam(GeometryAdam groups, int n, float correction,
                              float eps, const float* seen, float age,unsigned update) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (seen) {
        const float3 position_grad = reinterpret_cast<const float3*>(groups.xyz.grad)[i];
        const float3 color_grad = reinterpret_cast<const float3*>(groups.color.grad)[i];
        if (!(position_grad.x || position_grad.y || position_grad.z || color_grad.x ||
              color_grad.y || color_grad.z || (groups.opacity.grad && groups.opacity.grad[i]))) return;
        float fraction = fminf(1.f,(seen[i]+4.f)/(age+8.f));
        correction *= rsqrtf(fmaxf(fraction,0.25f));
    }
    unsigned seed=update*0x9e3779b9u;
    update_group<3>(groups.xyz,i,correction,eps,seed);
    update_group<3>(groups.color,i,correction,eps,seed+175u);
    update_group<1>(groups.opacity,i,correction,eps,seed+245u);
    update_group<3>(groups.scale,i,correction,eps,seed+175u);
    update_group<4>(groups.rotation,i,correction,eps,seed+280u);
}
}

extern "C" void accumulate_stats(int n, const float4* screen, const int* radius, float* maximum,
                                 float* grad, float* absolute, float* seen, cudaStream_t stream) {
    add_stats<<<(n+255)/256,256,0,stream>>>(n,screen,radius,maximum,grad,absolute,seen);
}
extern "C" void step_geometry(const GeometryAdam& groups, int n, float correction,
                              float eps, const float* seen, float age,unsigned update,cudaStream_t stream) {
    geometry_adam<<<(n+127)/128,128,0,stream>>>(groups,n,correction,eps,seen,age,update);
}

#include "stereo.cuh"

#include <cuda_fp16.h>
namespace {
__global__ void sh_adam(int n,float* param,const float* grad,__half* moment,__half* root,
                        float rate,float correction,float eps) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float g=grad[i];
    float m=__half2float(moment[i])*(1.f/65536.f);
    float s=__half2float(root[i])*(1.f/65536.f);
    if(!(g || m || s)) return;
    m += .1f*(g-m);
    s = sqrtf(.999f*s*s+.001f*g*g);
    moment[i]=__float2half_rn(fminf(65504.f,fmaxf(-65504.f,m*65536.f)));
    root[i]=__float2half_rn(fminf(65504.f,s*65536.f));
    param[i]-=rate*correction*m/(s+eps);
}
}
extern "C" void step_sh(int n,float* param,const float* grad,__half* moment,__half* root,
                       float rate,float correction,float eps,cudaStream_t stream) {
    sh_adam<<<(n+255)/256,256,0,stream>>>(n,param,grad,moment,root,rate,correction,eps);
}

namespace {
__global__ void pack_vertices(int begin,int n,int bands,int output_bands,const float* xyz,
        const float* dc,const float* sh,const float* opacity,const float* scale,
        const float* rotation,float* output) {
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int row=blockIdx.x*(blockDim.x/32)+warp;
    if(row>=n) return;
    int g=begin+row,width=17+3*output_bands;
    for(int field=lane;field<width;field+=32) {
        float value=0.f;
        if(field<3) value=xyz[3*g+field];
        else if(field>=6 && field<9) value=dc[3*g+field-6];
        else if(field>=9 && field<9+3*output_bands) {
            int col=field-9,channel=col/output_bands,band=col%output_bands;
            if(band<bands) value=sh[3*(g*bands+band)+channel];
        } else if(field>=9+3*output_bands) {
            int col=field-9-3*output_bands;
            if(!col) value=opacity[g];
            else if(col<=3) value=scale[3*g+col-1];
            else value=rotation[4*g+col-4];
        }
        output[row*width+field]=value;
    }
}
}
extern "C" void pack_ply(int begin,int n,int bands,int output_bands,const float* xyz,
        const float* dc,const float* sh,const float* opacity,const float* scale,
        const float* rotation,float* output,cudaStream_t stream) {
    pack_vertices<<<(n+7)/8,256,0,stream>>>(begin,n,bands,output_bands,xyz,dc,sh,opacity,scale,rotation,output);
}

namespace {
__device__ inline unsigned morton_axis(float x,float center,float scale) {
    float u=__fdiv_rn(x-center,scale);
    unsigned code=unsigned((__fdiv_rn(u,1.f+fabsf(u))+1.f)*511.5f);
    code=(code|(code<<16))&0x030000ffu;
    code=(code|(code<<8))&0x0300f00fu;
    code=(code|(code<<4))&0x030c30c3u;
    return (code|(code<<2))&0x09249249u;
}
__global__ void morton_rows(int n,const float3* xyz,const float* center,const float* scale,int* keys) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const float3 p=xyz[i];
    keys[i]=morton_axis(p.x,center[0],scale[0])|(morton_axis(p.y,center[1],scale[1])<<1)|
            (morton_axis(p.z,center[2],scale[2])<<2);
}
template<class T>
__global__ void gather_rows(int n,int width,int kept,const long long* parent,const long long* order,
    const float* source,float* param,const T* first,const T* second,T* m,T* v,bool reset) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*width) return;
    int row=i/width,offset=int(parent[row])*width+i-row*width;
    if(param) param[i]=source[offset];
    if(m) {
        bool inherit=!reset && order[row]<kept;
        m[i]=inherit ? first[offset] : T(0.f);
        v[i]=inherit ? second[offset] : T(0.f);
    }
}
}
extern "C" void spatial_codes(int n,const float3* xyz,const float* center,const float* scale,
                               int* keys,cudaStream_t stream) {
    morton_rows<<<(n+255)/256,256,0,stream>>>(n,xyz,center,scale,keys);
}
extern "C" void remap_rows(int n,int width,int kept,int half_moments,int reset,
    const long long* parent,const long long* order,const float* source,float* param,
    const void* first,const void* second,void* m,void* v,cudaStream_t stream) {
    int blocks=(n*width+255)/256;
    if(!blocks) return;
    if(half_moments) gather_rows<<<blocks,256,0,stream>>>(n,width,kept,parent,order,source,param,
        (const unsigned short*)first,(const unsigned short*)second,(unsigned short*)m,(unsigned short*)v,bool(reset));
    else gather_rows<<<blocks,256,0,stream>>>(n,width,kept,parent,order,source,param,
        (const float*)first,(const float*)second,(float*)m,(float*)v,bool(reset));
}
