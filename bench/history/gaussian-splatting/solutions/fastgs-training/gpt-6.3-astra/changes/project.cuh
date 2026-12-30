#pragma once
#include "model.cuh"

constexpr int side = 8;
constexpr int pixels = side*side;
// Tile intervals run between the first and last sample center.
constexpr float border = 0.0f;
constexpr float span = side-1+2*border;
struct Workspace {
    PackedSplat *splat;
    Accumulator *grad;
    uint32_t *keys, *ids, *keysOut, *idsOut;
    int *count;
    int2 *ranges, *buckets;
    float4 *checkpoints, *colors, *imageGrads;
    uint4 *large;
    unsigned char *visible;
    int capacity;
};

// Compact-box culling. The minimum of a positive quadratic on a rectangle
// outside the center lies on one of the two edges facing the center.
__device__ __forceinline__ bool intersect(float2 center, float4 q, int x, int y, float level) {
    float dx=x*side-center.x-border, dy=y*side-center.y-border;
    float a=fminf(dx+span, fmaxf(dx,0.f));
    float b=fminf(dy+span, fmaxf(dy,0.f));
    float u=fminf(dx+span,fmaxf(dx,-b*q.y/q.x));
    float v=fminf(dy+span,fmaxf(dy,-a*q.y/q.z));
    float p1=a*a*q.x+v*v*q.z+2*a*v*q.y;
    float p2=u*u*q.x+b*b*q.z+2*u*b*q.y;
    return fminf(p1,p2)<=level;
}

// Emit tile/depth keys directly. Aggregating the allocation across all
// active lanes keeps the writes contiguous for small projected ellipses.
__device__ __forceinline__ void emit(Workspace w, int i, uint32_t key) {
    unsigned mask=__activemask();
    int lane=threadIdx.x&31;
    int rank=__popc(mask&((1u<<lane)-1));
    int start=0;
    if (!rank) start=atomicAdd(w.count,__popc(mask));
    int off=__shfl_sync(mask,start,__ffs(mask)-1)+rank;
    if (off<w.capacity) {
        w.keys[off]=key ^ 0x80000000u; // unsigned tile/depth ordered by signed int sort
        w.ids[off]=i;
    }
}

__global__ void projectCUDA(int n, Camera cam, Model model, Schedule sched, Workspace w,
                            int nx, int ny) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=n) return;
    w.visible[i]=0;
    float4 pos=model.pos[i];
    float3 center=xyz(pos);
    float z=dot(cam.z,center)+cam.trans.z;
    if (z<=.2f || pos.w < -5.54f) return;
    // Conservative bound from the largest axis and the maximum
    // Jacobian norm. Cull before evaluating rotation and covariance.
    float3 logs=xyz(model.scale[i]);
    float sigma=expf(fmaxf(logs.x,fmaxf(logs.y,logs.z)));
    float px=fabsf(dot(cam.x,center)+cam.trans.x);
    float py=fabsf(dot(cam.y,center)+cam.trans.y);
    float hx=(.5f*cam.width+4.f)*z;
    float hy=(.5f*cam.height+4.f)*z;
    if(px*cam.fx>hx+3.34f*sigma*sqrtf(cam.fx*cam.fx+.4225f*cam.width*cam.width) ||
       py*cam.fy>hy+3.34f*sigma*sqrtf(cam.fy*cam.fy+.4225f*cam.height*cam.height)) return;
    Projection proj;
    proj.evaluate(i,center,cam,model);
    float xx=dot(proj.u,proj.u)+cam.filter;
    float xy=dot(proj.u,proj.v);
    float yy=dot(proj.v,proj.v)+cam.filter;
    float det=xx*yy-xy*xy;
    if (!(det>0)) return;
    float opacity=1.f/(1.f+expf(-pos.w));
    float level=2*sched.mult*logf(opacity*255.f);
    float dx=sqrtf(level*xx), dy=sqrtf(level*yy);
    float2 p=proj.uv;
    int left=max(0, __float2int_ru((p.x-dx-border-(side-1))/side));
    int right=min(nx-1, __float2int_rd((p.x+dx+border)/side));
    int top=max(0, __float2int_ru((p.y-dy-border-(side-1))/side));
    int bottom=min(ny-1, __float2int_rd((p.y+dy+border)/side));
    if (right<left || bottom<top) return;

    float4 q={yy/det,-xy/det,xx/det,opacity};
    float3 rgb=xyz(model.dc[i])*c0+float3{.5f,.5f,.5f};
    if (sched.degree) {
        float f[15];
        basis(normalize3(center-cam.center),sched.degree,f);
        int terms=(sched.degree+1)*(sched.degree+1)-1;
        auto sh=reinterpret_cast<const Harmonics*>(model.sh);
        #pragma unroll
        for(int g=0;g<2;++g) {
            if (8*g<terms) {
                int idx=i+3*g*n;
                Harmonics x=sh[idx], y=sh[idx+n], z=sh[idx+2*n];
                #pragma unroll
                for(int j=0;j<8;++j) {
                    int k=g*8+j;
                    if (k<15 && k<terms) {
                        float3 a={x.coeff[j],y.coeff[j],z.coeff[j]};
                        rgb=rgb+a*f[k];
                    }
                }
            }
        }
    }
    rgb={fmaxf(rgb.x,0.f),fmaxf(rgb.y,0.f),fmaxf(rgb.z,0.f)};
    w.visible[i]=1;
    w.splat[i]={q,p,__floats2half2_rn(rgb.x,rgb.y),__floats2half2_rn(rgb.z,0.f)};
    w.grad[i]={};
    // Positive view depth. Four bits for the exponent, twelve for mantissa.
    uint32_t depth=min((__float_as_uint(z)-__float_as_uint(.125f))>>11,65535u);
    if (left==right && top==bottom) {
        emit(w,i,((top*nx+left)<<16)|depth);
        return;
    }
    int area=(right-left+1)*(bottom-top+1);
    if (area>32) {
        int offset=area>512 ? n-1-atomicAdd(w.count+2,1) : atomicAdd(w.count+1,1);
        w.large[offset]=make_uint4(i,depth,(left<<16)|top,
                                                ((right-left+1)<<16)|(bottom-top+1));
        return;
    }
    for (int y=top;y<=bottom;++y)
        for (int x=left;x<=right;++x)
            if (intersect(p,q,x,y,level))
                emit(w,i,((y*nx+x)<<16)|depth);
}

// Large footprints are rare but can cover thousands of tiles. Assign
// each to a warp to avoid long, serial tails in the projection kernel.
template<int group> __global__ void emitLargeCUDA(Workspace w, int nx, float mult, int n) {
    int num=w.count[group==32?1:2];
    int lane=threadIdx.x&(group-1);
    for (int task=(blockIdx.x*blockDim.x+threadIdx.x)/group; task<num;
         task+=(blockDim.x*gridDim.x)/group) {
        uint4 item=w.large[group==32 ? task : n-1-task];
        int i=item.x, left=item.z>>16, top=item.z&65535;
        int width=item.w>>16, height=item.w&65535;
        Splat s=w.splat[i];
        float level=2*mult*logf(s.shape.w*255.f);
        for(int t=lane;t<width*height;t+=group) {
            int y=t/width, x=t-y*width+left;
            y+=top;
            if (intersect(s.center,s.shape,x,y,level))
                emit(w,i,((y*nx+x)<<16)|item.y);
        }
    }
}

__global__ void rangesCUDA(int n, const uint32_t* __restrict__ keys, int2* ranges) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int tile=(keys[i]>>16)^0x8000;
    if (i==0) ranges[tile].x=0;
    else {
        int prev=(keys[i-1]>>16)^0x8000;
        if (prev!=tile) {
            ranges[prev].y=i;
            ranges[tile].x=i;
        }
    }
    if (i==n-1) ranges[tile].y=n;
}
