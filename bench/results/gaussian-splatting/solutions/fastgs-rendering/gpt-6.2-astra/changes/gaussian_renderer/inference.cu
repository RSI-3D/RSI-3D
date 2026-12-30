#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <stdexcept>
#include "auxiliary.h"

namespace py = pybind11;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
struct Buffer {
    T* ptr = nullptr;
    size_t capacity = 0;

    void reserve(size_t n) {
        if (n <= capacity) return;
        if (ptr) check(cudaFree(ptr));
        ptr = nullptr;
        capacity = 0;
        check(cudaMalloc(&ptr, n * sizeof(T)));
        capacity = n;
    }
    ~Buffer() { if (ptr) cudaFree(ptr); }
};

struct Shape {
    float4 a; // Cxx, Cxy, Cxz, Cyy
    float4 b; // Cyz, Czz, opacity threshold exponent, original index bits
};

struct Cluster {
    float4 center; // largest world-space support radius in w
    float4 extent; // largest low-pass support in w
};

struct Projected {
    float4 pos_color; // image center, packed red/green, blue
    float4 conic;
};

__device__ __forceinline__ float3 covariance_product(float3 u, Shape c) {
    return make_float3(c.a.x*u.x + c.a.y*u.y + c.a.z*u.z,
                       c.a.y*u.x + c.a.w*u.y + c.b.x*u.z,
                       c.a.z*u.x + c.b.x*u.y + c.b.y*u.z);
}

__device__ __forceinline__ float inner(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

__device__ __forceinline__ float scaled_sh_constant(int i) {
    const float constants[16] = {0.28209479f, -0.48860251f, 0.48860251f, -0.48860251f,
        1.09254843f, -1.09254843f, 0.31539157f, -1.09254843f, 0.54627422f,
        -0.59004359f, 2.89061144f, -0.45704580f, 0.37317633f, -0.45704580f,
        1.44530572f, -0.59004359f};
    return constants[i];
}

// Eight fp16 coefficients per vector load, interleaved by warp.
struct ShPacket { uint4 bits; };
struct ShScale { float4 value; };
constexpr int lookup_side=256;

__device__ __forceinline__ int pack_four(int x,int y,int z,int w) {
    return (x&255)|((y&255)<<8)|((z&255)<<16)|((unsigned)(w&255)<<24);
}

__global__ void build_basis(int4* lut) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=lookup_side*lookup_side) return;
    float x=(2.f/lookup_side)*((i%lookup_side)+0.5f)-1.f;
    float y=(2.f/lookup_side)*((i/lookup_side)+0.5f)-1.f;
    float z=1.f-fabsf(x)-fabsf(y);
    if(z<0.f) {
        float old_x=x;
        x=copysignf(1.f-fabsf(y),old_x);
        y=copysignf(1.f-fabsf(old_x),y);
    }
    float inv=rsqrtf(x*x+y*y+z*z);
    x*=inv;y*=inv;z*=inv;
    float xx=x*x,yy=y*y,zz=z*z,xy=x*y;
    float v[16]={0.f,y,z,x,xy,y*z,2.f*zz-xx-yy,x*z,xx-yy,
        y*(3.f*xx-yy),xy*z,y*(4.f*zz-xx-yy),z*(2.f*zz-3.f*xx-3.f*yy),
        x*(4.f*zz-xx-yy),z*(xx-yy),x*(xx-3.f*yy)};
    int values[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
        int q[4];
        #pragma unroll
        for(int k=0;k<4;++k) q[k]=__float2int_rn(168.f*scaled_sh_constant(4*j+k)*v[4*j+k]);
        values[j]=pack_four(q[0],q[1],q[2],q[3]);
    }
    lut[i]=make_int4(values[0],values[1],values[2],values[3]);
}

__global__ void prepare(int n, const float3* xyz, const float3* dc, const float* sh,
                        const float* op, const float3* axes, const float4* rotations, const int* order, int coeffs,
                        float4* positions, Shape* shapes, ShPacket* packed, ShScale* scales) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int src = order[i];
    float3 p = xyz[src];
    float opacity = op[src];
    positions[i] = make_float4(p.x, p.y, p.z, opacity);
    float3 a=axes[src];
    float4 quat=rotations[src];
    float r=quat.x,x=quat.y,y=quat.z,z=quat.w;
    float3 u=make_float3((1.f-2.f*(y*y+z*z))*a.x,2.f*(x*y-r*z)*a.y,2.f*(x*z+r*y)*a.z);
    float3 v=make_float3(2.f*(x*y+r*z)*a.x,(1.f-2.f*(x*x+z*z))*a.y,2.f*(y*z-r*x)*a.z);
    float3 w=make_float3(2.f*(x*z-r*y)*a.x,2.f*(y*z+r*x)*a.y,(1.f-2.f*(x*x+y*y))*a.z);
    shapes[i]={make_float4(inner(u,u),inner(u,v),inner(u,w),inner(v,v)),
               make_float4(inner(v,w),inner(w,w),2.f*logf(fmaxf(1.f,255.f*opacity)),log2f(fmaxf(1e-20f,opacity)))};
    float base[3],factor[3];
    #pragma unroll
    for (int ch=0;ch<3;++ch) {
        base[ch]=reinterpret_cast<const float*>(dc)[3*src+ch]*0.28209479f+0.5f;
        float coeff[16],peak=1e-12f;
        #pragma unroll
        for (int j=0;j<16;++j) {
            coeff[j]=(j && j<=coeffs)?sh[(src*coeffs+j-1)*3+ch]:0.f;
            peak=fmaxf(peak,fabsf(coeff[j]));
        }
        float norm=127.f/peak;
        int words[4];
        #pragma unroll
        for(int j=0;j<4;++j) words[j]=pack_four(__float2int_rn(norm*coeff[4*j]),
            __float2int_rn(norm*coeff[4*j+1]),__float2int_rn(norm*coeff[4*j+2]),__float2int_rn(norm*coeff[4*j+3]));
        packed[(i/32*3+ch)*32+i%32].bits=make_uint4(words[0],words[1],words[2],words[3]);
        factor[ch]=peak/(127.f*168.f);
    }
    __half2 rg=__floats2half2_rn(base[0],base[1]), br=__floats2half2_rn(base[2],factor[0]*1024.f);
    __half2 gb=__floats2half2_rn(factor[1]*1024.f,factor[2]*1024.f);
    scales[i].value=make_float4(*reinterpret_cast<float*>(&rg),*reinterpret_cast<float*>(&br),
                                *reinterpret_cast<float*>(&gb),0.f);
}

__global__ void bound_clusters(int n,const float4* positions,const Shape* shapes,Cluster* clusters) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    float4 p=positions[min(i,(unsigned)n-1)];
    Shape c=shapes[min(i,(unsigned)n-1)];
    float axy=fabsf(c.a.y), axz=fabsf(c.a.z), ayz=fabsf(c.b.x);
    float spectral=fmaxf(c.a.x+axy+axz,fmaxf(c.a.w+axy+ayz,c.b.y+axz+ayz));
    float radius=sqrtf(fmaxf(0.f,spectral*c.b.z)), filter=sqrtf(0.3f*c.b.z);
    float3 lo=make_float3(p.x,p.y,p.z), hi=lo;
    for (int d=8;d;d/=2) {
        lo.x=fminf(lo.x,__shfl_xor_sync(0xffffffff,lo.x,d));
        lo.y=fminf(lo.y,__shfl_xor_sync(0xffffffff,lo.y,d));
        lo.z=fminf(lo.z,__shfl_xor_sync(0xffffffff,lo.z,d));
        hi.x=fmaxf(hi.x,__shfl_xor_sync(0xffffffff,hi.x,d));
        hi.y=fmaxf(hi.y,__shfl_xor_sync(0xffffffff,hi.y,d));
        hi.z=fmaxf(hi.z,__shfl_xor_sync(0xffffffff,hi.z,d));
        radius=fmaxf(radius,__shfl_xor_sync(0xffffffff,radius,d));
        filter=fmaxf(filter,__shfl_xor_sync(0xffffffff,filter,d));
    }
    if ((i%16)==0 && i<(unsigned)n) clusters[i/16]={
        make_float4((lo.x+hi.x)*0.5f,(lo.y+hi.y)*0.5f,(lo.z+hi.z)*0.5f,radius),
        make_float4((hi.x-lo.x)*0.5f,(hi.y-lo.y)*0.5f,(hi.z-lo.z)*0.5f,filter)};
}

__device__ __forceinline__ float4 transform_extent(float4 e,const float* m) {
    return make_float4(fabsf(m[0])*e.x+fabsf(m[4])*e.y+fabsf(m[8])*e.z,
                       fabsf(m[1])*e.x+fabsf(m[5])*e.y+fabsf(m[9])*e.z,
                       0.f,fabsf(m[3])*e.x+fabsf(m[7])*e.y+fabsf(m[11])*e.z);
}

__device__ __forceinline__ bool cluster_visible(Cluster c,const float* proj,int w,int h,
                                                float tx,float ty,float mult) {
    float4 p=transformPoint4x4(make_float3(c.center.x,c.center.y,c.center.z),proj);
    float4 e=transform_extent(c.extent,proj);
    float far=p.w+e.w+1e-5f;
    if (far<=0.2f) return false;
    float radius=c.center.w*sqrtf(mult);
    float filter=c.extent.w*sqrtf(mult)+1;
    // Include the projection derivative over the clamped view cone and the low-pass footprint.
    float padx=radius*sqrtf(1.69f+1.f/(tx*tx))+2.f*filter*far/w;
    float pady=radius*sqrtf(1.69f+1.f/(ty*ty))+2.f*filter*far/h;
    return fabsf(p.x)<=far+e.x+padx && fabsf(p.y)<=far+e.y+pady;
}

__global__ void cull_clusters(int n,const Cluster* clusters,const float* proj,int w,int h,
                              float tx,float ty,float mult,unsigned char* visible) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) visible[i]=cluster_visible(clusters[i],proj,w,h,tx,ty,mult);
}

__device__ __forceinline__ float3 color_sh(int i,float3 d,const ShPacket* packed,
        const ShScale* scales,const int4* lut,int degree) {
    float inv=1.f/(fabsf(d.x)+fabsf(d.y)+fabsf(d.z));
    float x=d.x*inv,y=d.y*inv;
    if(d.z<0.f) {
        float old_x=x;
        x=copysignf(1.f-fabsf(y),old_x);
        y=copysignf(1.f-fabsf(old_x),y);
    }
    int ix=min(lookup_side-1,max(0,(int)((x+1.f)*(0.5f*lookup_side))));
    int iy=min(lookup_side-1,max(0,(int)((y+1.f)*(0.5f*lookup_side))));
    int4 basis=lut[iy*lookup_side+ix];
    if(degree<3) { basis.w=0;basis.z=degree==2 ? basis.z&255 : 0; }
    if(degree<2) basis.y=0;
    if(degree==0) basis.x=0;
    float4 scale=scales[i].value;
    float2 rg=__half22float2(*reinterpret_cast<__half2*>(&scale.x));
    float2 br=__half22float2(*reinterpret_cast<__half2*>(&scale.y));
    float2 gb=__half22float2(*reinterpret_cast<__half2*>(&scale.z));
    float base[3]={rg.x,rg.y,br.x},factors[3]={br.y,gb.x,gb.y},rgb[3];
    #pragma unroll
    for(int ch=0;ch<3;++ch) {
        uint4 c=packed[(i/32*3+ch)*32+i%32].bits;
        int sum=__dp4a(basis.x,(int)c.x,0);
        sum=__dp4a(basis.y,(int)c.y,sum);sum=__dp4a(basis.z,(int)c.z,sum);sum=__dp4a(basis.w,(int)c.w,sum);
        rgb[ch]=fmaxf(0.f,base[ch]+(factors[ch]/1024.f)*sum);
    }
    return make_float3(rgb[0],rgb[1],rgb[2]);
}

struct Footprint {
    float rx, ry, correlation, mult;
};

struct LargeSplat {
    float2 center;
    unsigned point, depth;
    Footprint footprint;
};

struct Bounds { int x0, x1, y0, y1; };

struct TileBins {
    uint64_t* keys;
    uint64_t* front;
    unsigned* counts;
    unsigned* spill;
    int capacity;
    int pitch;
    unsigned* large;
    unsigned* wide;
    unsigned* spill_count;
    unsigned point_count;
    LargeSplat* records;
};

struct Gather {
    int tile;
    uint64_t key;
};

__device__ __forceinline__ Bounds tile_box(float2 p, Footprint f, dim3 grid) {
    return {max(0,__float2int_rd((p.x-f.rx)/16)), min((int)grid.x,__float2int_rd((p.x+f.rx)/16)+1),
            max(0,__float2int_rd((p.y-f.ry)/16)), min((int)grid.y,__float2int_rd((p.y+f.ry)/16)+1)};
}

__device__ __forceinline__ int2 tile_row(int y, float2 p, Footprint f, Bounds box) {
    int x0=box.x0,x1=box.x1;
    if (x1-x0>1 && (p.y-f.ry<16*y || p.y+f.ry>=16*y+16)) {
        float inv_ry=1.f/f.ry;
        float perp=f.rx*sqrtf(fmaxf(0.f,1.f-f.correlation*f.correlation));
        float shear=f.rx*f.correlation;
        float lo=(16.f*y-p.y)*inv_ry, hi=lo+16.f*inv_ry;
        float l=fminf(hi,fmaxf(lo,-f.correlation)), r=fminf(hi,fmaxf(lo,f.correlation));
        float left=p.x+l*shear-perp*sqrtf(fmaxf(0.f,1.f-l*l));
        float right=p.x+r*shear+perp*sqrtf(fmaxf(0.f,1.f-r*r));
        x0=max(x0,__float2int_rd(left/16)); x1=min(x1,__float2int_rd(right/16)+1);
    }
    return make_int2(x0,x1);
}

__device__ __forceinline__ Bounds micro_box(float2 p, Footprint f) {
    float expansion=rsqrtf(f.mult);
    return {__float2int_ru(p.x-f.rx*expansion-0.01f)>>3,
            __float2int_rd((p.x+f.rx*expansion+0.01f)/8),
            __float2int_ru(p.y-f.ry*expansion-0.01f)>>2,
            __float2int_rd((p.y+f.ry*expansion+0.01f)/4)};
}

__device__ __forceinline__ unsigned micro_mask(int x,int y,Bounds box) {
    int row0=max(0,min(4,box.y0-4*y)),row1=max(0,min(4,box.y1-4*y+1));
    unsigned rows=(1u<<(2*row1))-(1u<<(2*row0));
    unsigned cols=((box.x0<=2*x && box.x1>=2*x)?0x55:0) |
                  ((box.x0<=2*x+1 && box.x1>=2*x+1)?0xaa:0);
    return rows&cols;
}

constexpr int front_size=256;

__device__ __forceinline__ size_t front_index(unsigned tile,unsigned slot) {
    return (size_t)(tile/8)*(8*front_size)+(slot/8)*64+(tile%8)*8+slot%8;
}

__device__ __forceinline__ void insert_key(TileBins bins,unsigned tile,uint64_t key) {
    unsigned slot=atomicAdd(bins.counts+tile,1u);
    if(slot<front_size && slot<bins.capacity) bins.front[front_index(tile,slot)]=key;
    else if (slot<(unsigned)bins.capacity) bins.keys[(size_t)tile*bins.pitch+slot]=key;
    else if (slot==(unsigned)bins.capacity) {
        unsigned entry=atomicAdd(bins.spill_count,1u);
        bins.spill[entry]=tile;
    }
}

template<bool gathering>
__device__ __forceinline__ unsigned visit_tiles(float2 p,Footprint f,dim3 grid,unsigned id,
        unsigned depth,TileBins bins,Gather& gather) {
    Bounds box=tile_box(p,f,grid), micro=micro_box(p,f);
    unsigned count=0;
    for (int y=box.y0;y<box.y1;++y) {
        int2 row=tile_row(y,p,f,box);
        for (int x=row.x;x<row.y;++x) {
            unsigned mask=micro_mask(x,y,micro);
            if (mask) {
                unsigned tile=y*grid.x+x;
                uint64_t key=(uint64_t(depth)<<32)|(id<<8)|mask;
                if (gathering) { if (tile==(unsigned)gather.tile) gather.key=key; }
                else insert_key(bins,tile,key);
                ++count;
            }
        }
    }
    return count;
}

template<int workers>
__device__ __forceinline__ void expand_record(dim3 grid,TileBins bins,LargeSplat record,int lane) {
    float2 p=record.center;Footprint f=record.footprint;
    Bounds box=tile_box(p,f,grid),micro=micro_box(p,f);
    int width=box.x1-box.x0,area=width*(box.y1-box.y0);
    uint64_t key=(uint64_t(record.depth)<<32)|(record.point<<8);
    for(int offset=lane;offset<area;offset+=workers) {
        int dy=offset/width,x=box.x0+offset-dy*width,y=box.y0+dy;
        int2 row=tile_row(y,p,f,box);
        unsigned mask=micro_mask(x,y,micro);
        if(x>=row.x && x<row.y && mask) insert_key(bins,y*grid.x+x,key|mask);
    }
}

__global__ void expand_large(dim3 grid,TileBins bins) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    for(int entry=warp;entry<*bins.large;entry+=gridDim.x*4)
        expand_record<32>(grid,bins,bins.records[entry],lane);
    for(int entry=blockIdx.x;entry<*bins.wide;entry+=gridDim.x)
        expand_record<128>(grid,bins,bins.records[bins.point_count-entry-1],threadIdx.x);
}

__device__ __forceinline__ bool project_shape(float4 s,Shape c,const float* view,const float* proj,
        int w,int h,float tx,float ty,float mult,float2& center,Footprint& f,float4& conic,unsigned& depth) {

    float3 p=make_float3(s.x,s.y,s.z);
    float3 v=transformPoint4x3(p,view);
    if (v.z<=0.2f || s.w<1.f/255.f) return false;

    float iz=1.f/v.z;
    float sx=fminf(1.3f*tx, fmaxf(-1.3f*tx,v.x*iz));
    float sy=fminf(1.3f*ty, fmaxf(-1.3f*ty,v.y*iz));
    float fx=(0.5f*w/tx)*iz, fy=(0.5f*h/ty)*iz;
    float3 jx=make_float3((view[0]-sx*view[2])*fx,(view[4]-sx*view[6])*fx,(view[8]-sx*view[10])*fx);
    float3 jy=make_float3((view[1]-sy*view[2])*fy,(view[5]-sy*view[6])*fy,(view[9]-sy*view[10])*fy);
    float3 cjx=covariance_product(jx,c);
    float a=inner(jx,cjx)+0.3f, b=inner(jy,cjx), d=inner(jy,covariance_product(jy,c))+0.3f;
    float det=a*d-b*b;
    if (!(det>0.f)) return false;
    float4 hp=transformPoint4x4(p,proj);
    float iw=1.f/(hp.w+1e-7f);
    center=make_float2((hp.x*iw+1.f)*(0.5f*w)-0.5f,(hp.y*iw+1.f)*(0.5f*h)-0.5f);
    float inv=1.f/det;
    float root=sqrtf(0.72134752f*d*inv);
    conic=make_float4(root,-(b/d)*root,sqrtf(0.72134752f/d),c.b.w);
    mult*=0.98f;
    float extent=c.b.z*mult;
    f={sqrtf(extent*a),sqrtf(extent*d),b*rsqrtf(a*d),mult};
    depth=__float_as_uint(v.z);
    return true;
}

__global__ void project(int n, const float4* __restrict__ positions,
                        const Shape* __restrict__ shapes, const ShPacket* __restrict__ sh, const ShScale* sh_scale, const int4* lut, const unsigned char* visible,
                        const float* __restrict__ view, const float* __restrict__ proj,
                        const float3* cam, const float* bg, int w, int h, float tx, float ty, float mult,
                        int degree, dim3 grid, Projected* __restrict__ splats,
                        TileBins bins) {
    int i=blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=n) return;
    if (!visible[i/16]) return;
    float4 s=positions[i];
    float2 center;Footprint f;float4 conic;unsigned depth;
    if(!project_shape(s,shapes[i],view,proj,w,h,tx,ty,mult,center,f,conic,depth)) return;
    float3 p=make_float3(s.x,s.y,s.z);
    Bounds box=tile_box(center,f,grid);
    int nx=box.x1-box.x0,ny=box.y1-box.y0;
    if (nx<=0 || ny<=0) return;
    if (nx*ny>6) {
        unsigned slot=nx*ny<150?atomicAdd(bins.large,1u):bins.point_count-1-atomicAdd(bins.wide,1u);
        bins.records[slot]={center,(unsigned)i,depth,f};
    } else {
        if(nx==1 && ny==1) {
            unsigned mask=micro_mask(box.x0,box.y0,micro_box(center,f));
            if(!mask) return;
            insert_key(bins,box.y0*grid.x+box.x0,(uint64_t(depth)<<32)|(i<<8)|mask);
        } else {
            Gather unused;
            if(!visit_tiles<false>(center,f,grid,i,depth,bins,unused)) return;
        }
    }

    float3 eye=*cam;
    float3 col=color_sh(i,make_float3(p.x-eye.x,p.y-eye.y,p.z-eye.z),sh,sh_scale,lut,degree);
    __half2 rg=__floats2half2_rn(col.x-bg[0],col.y-bg[1]);
    __half2 blue=__float2half2_rn(col.z-bg[2]);
    splats[i]={make_float4(center.x,center.y,*reinterpret_cast<float*>(&rg),*reinterpret_cast<float*>(&blue)),conic};

}

template<class Key>
__device__ __forceinline__ Key exchange(Key a, unsigned lane_xor, bool take_min) {
    Key b=__shfl_xor_sync(0xffffffff,a,lane_xor);
    return take_min ? min(a,b) : max(a,b);
}

// Sort a power-of-two sequence with warp exchanges inside each 32-key run.
template<unsigned first=0,class Key>
__device__ void sort_keys(Key* keys, unsigned size) {
    unsigned tid=threadIdx.x;
    if constexpr(first==0) for (unsigned i=tid;i<size;i+=blockDim.x) {
        Key v=keys[i];
        #pragma unroll
        for (unsigned k=2;k<=32;k*=2) {
            #pragma unroll
            for (unsigned j=k/2;j;j/=2)
                v=exchange(v,j,((i&k)==0)==((i&j)==0));
        }
        keys[i]=v;
    }
    __syncthreads();
    for (unsigned k=first?first:64;k<=size;k*=2) {
        for (unsigned j=k/2;j>=32;j/=2) {
            for (unsigned p=tid;p<size/2;p+=blockDim.x) {
                unsigned i=2*(p & ~(j-1))+(p & (j-1));
                Key a=keys[i],b=keys[i+j];
                bool up=(i&k)==0;
                keys[i]=up?min(a,b):max(a,b);
                keys[i+j]=up?max(a,b):min(a,b);
            }
            __syncthreads();
        }
        for (unsigned i=tid;i<size;i+=blockDim.x) {
            Key v=keys[i];
            #pragma unroll
            for (unsigned j=16;j;j/=2)
                v=exchange(v,j,((i&k)==0)==((i&j)==0));
            keys[i]=v;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ unsigned sort_size(unsigned count) {
    return count<=32 ? 32 : (1u<<(32-__clz(count-1)));
}

__device__ __forceinline__ __half2 exp2_pair(__half2 x) {
    unsigned y;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(*reinterpret_cast<unsigned*>(&x)));
    return *reinterpret_cast<__half2*>(&y);
}

struct BlendStorage {
    float2 colors[8][32];
    uint4 polynomial[8][32];
};

__device__ __forceinline__ unsigned as_bits(__half2 v) {return *reinterpret_cast<unsigned*>(&v);}
__device__ __forceinline__ __half2 as_pair(unsigned v) {return *reinterpret_cast<__half2*>(&v);}

template<class Key>
__device__ void blend_pixels(int tile,dim3 grid,int w,int h,int count,const Key* keys,
        const Projected* splats,const float* bg,__half* output,BlendStorage& store) {
    unsigned group=threadIdx.x/16,lane=threadIdx.x%16,shift=(group%2)*16;
    unsigned lanes=0xffffu<<shift;
    int ox=16*(tile%grid.x)+8*(group%2),oy=16*(tile/grid.x)+4*(group/2);
    int px=2*(lane%4),py=lane/4,x=ox+px,y=oy+py;
    __half2 local_x=__float2half2_rn(px),local_y=__float2half2_rn(py);
    __half2 t=__float2half2_rn(1.f);
    __half2 r=__float2half2_rn(bg[0]),g=__float2half2_rn(bg[1]),b=__float2half2_rn(bg[2]);
    const __half2 cutoff=__float2half2_rn(1.f/255.f), stop=__float2half2_rn(0.005f);
    for(unsigned s=0;s<count;s+=32) {
        if(__all_sync(lanes,__hblt2(t,stop))) break;
        int selected=0;
        #pragma unroll
        for(int part=0;part<32;part+=16) {
        unsigned at=s+part+lane;
        uint32_t tag=at<count?(uint32_t)keys[at]:0;
        bool relevant=tag&(1u<<group);
        Projected p;float u=0.f,v=0.f;
        if(relevant) {
            p=splats[tag>>8];
            float4 k=p.conic;
            float dx=p.pos_color.x-ox,dy=p.pos_color.y-oy;
            u=k.x*dx+k.y*dy;v=k.z*dy;
            float du=fmaxf(0.f,fabsf(u-(3.5f*k.x+1.5f*k.y))-(3.5f*k.x+1.5f*fabsf(k.y)));
            float dv=fmaxf(0.f,fabsf(v-1.5f*k.z)-1.5f*k.z);
            relevant=du*du+dv*dv<=k.w+8.01f;
        }
        unsigned mask=__ballot_sync(lanes,relevant)>>shift;
        if(relevant) {
            unsigned rank=selected+__popc(mask&((1u<<lane)-1));
            float4 k=p.conic;
            store.polynomial[group][rank]=make_uint4(as_bits(__floats2half2_rn(u,u-k.x)),as_bits(__float2half2_rn(v)),
                as_bits(__floats2half2_rn(-k.x,-k.y)),as_bits(__floats2half2_rn(-k.z,k.w)));
            store.colors[group][rank]=make_float2(p.pos_color.z,p.pos_color.w);
        }
        selected+=__popc(mask);
        }
        __syncwarp(lanes);
        for(int j=0;j<selected;++j) {
            uint4 q=store.polynomial[group][j];
            __half2 ab=as_pair(q.z),cl=as_pair(q.w);
            __half2 u=__hfma2(local_y,__high2half2(ab),__hfma2(local_x,__low2half2(ab),as_pair(q.x)));
            __half2 v=__hfma2(local_y,__low2half2(cl),as_pair(q.y));
            __half2 exponent=__hfma2(__hneg2(u),u,__hfma2(__hneg2(v),v,__high2half2(cl)));
            __half2 alpha=__hmin2(exp2_pair(exponent),__float2half2_rn(0.99f));
            alpha=as_pair(as_bits(alpha)&__hge2_mask(alpha,cutoff));
            __half2 weight=__hmul2(t,alpha);
            t=__hsub2(t,weight);
            float2 c=store.colors[group][j];
            __half2 rg=*reinterpret_cast<__half2*>(&c.x);
            r=__hfma2(weight,__low2half2(rg),r);g=__hfma2(weight,__high2half2(rg),g);
            b=__hfma2(weight,*reinterpret_cast<__half2*>(&c.y),b);
        }
        __syncwarp(lanes);
    }
    if (y<h && x<w) {
        int pix=y*w+x, stride=w*h;
        if (x+1<w && !(w&1)) {
            *reinterpret_cast<__half2*>(output+pix)=r;
            *reinterpret_cast<__half2*>(output+stride+pix)=g;
            *reinterpret_cast<__half2*>(output+2*stride+pix)=b;
        } else {
            output[pix]=__low2half(r);output[pix+stride]=__low2half(g);output[pix+2*stride]=__low2half(b);
            if (x+1<w) {
                output[pix+1]=__high2half(r);output[pix+1+stride]=__high2half(g);output[pix+1+2*stride]=__high2half(b);
            }
        }
    }
}

constexpr int shared_keys=512;

__global__ void __launch_bounds__(128) sort_and_blend(dim3 grid, int w, int h, TileBins bins,
        const Projected* splats, const float* bg, __half* output) {
    int tile=blockIdx.x, count=bins.counts[tile];
    if (count>bins.capacity) return;
    __shared__ union {
        struct { uint64_t raw[shared_keys]; unsigned indices[shared_keys]; } sorting;
        struct { unsigned tags[shared_keys]; BlendStorage blend; } rendering;
    } memory;
    auto& raw=memory.sorting.raw;
    auto& indices=memory.sorting.indices;
    auto& tags=memory.rendering.tags;
    auto& store=memory.rendering.blend;
    uint64_t* global=bins.keys+(size_t)tile*bins.pitch;
    unsigned size=sort_size(count);
    if(count<=shared_keys) {
        unsigned mask=size-1;
        for(unsigned i=threadIdx.x;i<size;i+=blockDim.x) {
            uint64_t v=i<count?(i<front_size?bins.front[front_index(tile,i)]:global[i]):UINT64_MAX;
            raw[i]=v;
            indices[i]=((unsigned)(v>>32)&~mask)|i;
        }
        __syncthreads();
        sort_keys(indices,size);
        unsigned destinations[4],values[4];
        #pragma unroll
        for(unsigned item=0;item<4;++item) {
            unsigned i=threadIdx.x+128*item;
            if(i>=(unsigned)count) continue;
            unsigned k=indices[i],prefix=k&~mask;
            uint64_t exact=raw[k&mask];
            int dest=i;
            // Complete ties in the shortened depth with the exact depth and Gaussian ID.
            for(int j=i-1;j>=0 && (indices[j]&~mask)==prefix;--j) dest-=raw[indices[j]&mask]>exact;
            for(int j=i+1;j<count && (indices[j]&~mask)==prefix;++j) dest+=raw[indices[j]&mask]<exact;
            destinations[item]=dest;values[item]=(unsigned)exact;
        }
        __syncthreads();
        #pragma unroll
        for(unsigned item=0;item<4;++item) if(threadIdx.x+128*item<count) tags[destinations[item]]=values[item];
        __syncthreads();
        blend_pixels(tile,grid,w,h,count,tags,splats,bg,output,store);
    } else {
        for(unsigned start=0;start<size;start+=shared_keys) {
            for(unsigned i=threadIdx.x;i<shared_keys;i+=blockDim.x) {
                unsigned j=start+i;
                raw[i]=j<count?(j<front_size?bins.front[front_index(tile,j)]:global[j]):UINT64_MAX;
            }
            __syncthreads();
            sort_keys(raw,shared_keys);
            for(unsigned i=threadIdx.x;i<shared_keys;i+=blockDim.x)
                global[start+i]=raw[(start&shared_keys)?shared_keys-1-i:i];
            __syncthreads();
        }
        sort_keys<2*shared_keys>(global,size);
        blend_pixels(tile,grid,w,h,count,global,splats,bg,output,store);
    }
}

// A very dense tile can exceed its inline allocation. Reconstruct its complete
// list from the projected ellipses in a scratch array sized for the whole model.
__global__ void __launch_bounds__(128) blend_spilled(int n, dim3 grid, int w, int h,
        TileBins bins,const Projected* splats,const float4* positions,const Shape* shapes,
        const unsigned char* visible,const float* view,const float* proj,float tx,float ty,float mult,
        const float* bg,__half* output,uint64_t* scratch) {
    unsigned n_tiles=*bins.spill_count;
    __shared__ unsigned next;
    __shared__ BlendStorage store;
    for (unsigned j=0;j<n_tiles;++j) {
        int tile=bins.spill[j];
        if (threadIdx.x==0) next=0;
        __syncthreads();
        for (int i=threadIdx.x;i<n;i+=blockDim.x) {
            if(!visible[i/16]) continue;
            float2 xy;Footprint f;float4 conic;unsigned depth;
            if(!project_shape(positions[i],shapes[i],view,proj,w,h,tx,ty,mult,xy,f,conic,depth)) continue;
            int x=tile%grid.x, y=tile/grid.x;
            if (xy.x+f.rx < x*16 || xy.x-f.rx >= x*16+16 ||
                xy.y+f.ry < y*16 || xy.y-f.ry >= y*16+16) continue;
            Gather g={tile,UINT64_MAX};
            visit_tiles<true>(make_float2(xy.x,xy.y),f,grid,i,depth,bins,g);
            if (g.key!=UINT64_MAX) scratch[atomicAdd(&next,1u)]=g.key;
        }
        __syncthreads();
        unsigned count=next, size=sort_size(count);
        for (unsigned i=count+threadIdx.x;i<size;i+=blockDim.x) scratch[i]=UINT64_MAX;
        __syncthreads();
        sort_keys(scratch,size);
        blend_pixels(tile,grid,w,h,count,scratch,splats,bg,output,store);
        __syncthreads();
    }
}

class Rasterizer {
public:
    Rasterizer(int n, uintptr_t xyz, uintptr_t dc, uintptr_t sh, uintptr_t opacity, uintptr_t axes, uintptr_t rotations,
               uintptr_t order, int coeffs, uintptr_t stream_ptr) : n_(n) {
        auto stream=reinterpret_cast<cudaStream_t>(stream_ptr);
        positions.reserve(n); shapes.reserve(n); harmonics.reserve(((n+31)/32)*32*3); sh_scale.reserve(n); lookup.reserve(lookup_side*lookup_side);
        build_basis<<<lookup_side*lookup_side/256,256,0,stream>>>(lookup.ptr);
        clusters.reserve((n+15)/16); visible.reserve((n+15)/16); splats.reserve(n); records.reserve(n);
        scratch.reserve(1u<<(32-__builtin_clz((unsigned)std::max(32,n)-1)));
        keys.reserve(16ull*1024*1024);front.reserve(8192*front_size);
        counts.reserve(65540); spill.reserve(65536);
        if (n) {
            prepare<<<(n+255)/256,256,0,stream>>>(n,(float3*)xyz,(float3*)dc,(float*)sh,(float*)opacity,
                (float3*)axes,(float4*)rotations,(int*)order,coeffs,positions.ptr,shapes.ptr,harmonics.ptr,sh_scale.ptr);
            bound_clusters<<<(n+255)/256,256,0,stream>>>(n,positions.ptr,shapes.ptr,clusters.ptr);
            check(cudaGetLastError());
        }
    }

    void draw(uintptr_t view, uintptr_t proj, uintptr_t eye, uintptr_t bg, int w, int h,
              float tx, float ty, float mult, int degree, uintptr_t result, uintptr_t radii,
              uintptr_t stream_ptr) {
        auto stream=reinterpret_cast<cudaStream_t>(stream_ptr);
        dim3 grid((w+15)/16,(h+15)/16);
        int tiles=grid.x*grid.y;
        counts.reserve(tiles+3);spill.reserve(tiles);
        keys.reserve(size_t(tiles)*48);front.reserve(size_t((tiles+15)/16)*16*front_size);
        int capacity=1<<(31-__builtin_clz((unsigned)(keys.capacity/tiles-8)));
        capacity=std::min(capacity,32768);
        TileBins bins={keys.ptr,front.ptr,counts.ptr,spill.ptr,capacity,capacity+8,counts.ptr+tiles,counts.ptr+tiles+1,counts.ptr+tiles+2,(unsigned)n_,records.ptr};
        check(cudaMemsetAsync(counts.ptr,0,(tiles+3)*sizeof(unsigned),stream));
        if (n_) {
            int groups=(n_+15)/16;
            cull_clusters<<<(groups+127)/128,128,0,stream>>>(groups,clusters.ptr,(float*)proj,w,h,tx,ty,mult,visible.ptr);
            project<<<(n_+127)/128,128,0,stream>>>(n_,positions.ptr,shapes.ptr,harmonics.ptr,sh_scale.ptr,lookup.ptr,visible.ptr,(float*)view,
               (float*)proj,(float3*)eye,(float*)bg,w,h,tx,ty,mult,degree,grid,splats.ptr,bins);
        }
        expand_large<<<512,128,0,stream>>>(grid,bins);
        sort_and_blend<<<tiles,128,0,stream>>>(grid,w,h,bins,splats.ptr,(float*)bg,(__half*)result);
        blend_spilled<<<1,128,0,stream>>>(n_,grid,w,h,bins,splats.ptr,positions.ptr,shapes.ptr,visible.ptr,
                                          (float*)view,(float*)proj,tx,ty,mult,(float*)bg,(__half*)result,scratch.ptr);
        check(cudaGetLastError());
    }
private:
    int n_;
    Buffer<float4> positions;
    Buffer<Shape> shapes;
    Buffer<ShPacket> harmonics;
    Buffer<ShScale> sh_scale;
    Buffer<int4> lookup;
    Buffer<Projected> splats;
    Buffer<Cluster> clusters;
    Buffer<unsigned char> visible;
    Buffer<LargeSplat> records;
    Buffer<uint32_t> counts,spill;
    Buffer<uint64_t> keys,scratch,front;
};

PYBIND11_MODULE(_splat,m) {
    py::class_<Rasterizer>(m,"Rasterizer")
        .def(py::init<int,uintptr_t,uintptr_t,uintptr_t,uintptr_t,uintptr_t,uintptr_t,uintptr_t,int,uintptr_t>())
        .def("draw",&Rasterizer::draw);
}
