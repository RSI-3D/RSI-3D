// Accumulate normal equations for a fixed-geometry color update.
namespace {
struct ColorPixel {
    float transmittance;
    uint32_t last;
    float3 residual;
};

__global__ void tile_color_residuals(int w, int h, const uint2* ranges,
        const uint32_t* point_list, const uint32_t* bucket_offsets,
        const uint32_t* bucket_tile, const FitCheckpoint* sampled_t,
        const float2* positions, const float4* conics,
        const uint32_t* contributors, const uint32_t* tile_max,
        const float* image, const float* target, float4* sums) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int bucket = blockIdx.x * 4 + warp;
    const int nx = (w+BLOCK_X-1)/BLOCK_X, ny = (h+BLOCK_Y-1)/BLOCK_Y;
    if (bucket >= bucket_offsets[nx*ny-1]) return;
    const int tile = bucket_tile[bucket];
    const uint2 range = ranges[tile];
    const int start = tile ? bucket_offsets[tile-1] : 0;
    const int first = (bucket-start)*32;
    if (first >= tile_max[tile]) return;
    const int splat = first+lane;
    const bool live = range.x+splat < range.y;
    const int g = live ? point_list[range.x+splat] : 0;
    const float2 xy = live ? positions[g] : make_float2(0,0);
    const float4 con = live ? conics[g] : make_float4(0,0,0,0);
    const int left = tile%nx*BLOCK_X, top = tile/nx*BLOCK_Y;
    __shared__ ColorPixel pixels[4][BLOCK_SIZE];
    for (int j=lane; j<BLOCK_SIZE; j+=32) {
        int x = left+j%BLOCK_X, y = top+j/BLOCK_X;
        ColorPixel p{};
        if (x<w && y<h) {
            int k = y*w+x;
            p.last = contributors[k];
            if (first < p.last) {
                p.transmittance = sampled_t[size_t(bucket)*BLOCK_SIZE+j];
                p.residual = make_float3(target[k]-image[k], target[w*h+k]-image[w*h+k],
                                          target[2*w*h+k]-image[2*w*h+k]);
            }
        }
        pixels[warp][j]=p;
    }
    __syncwarp();
    float t = 0.f;
    float4 total = make_float4(0,0,0,0);
    #pragma unroll 1
    for (int i=0; i<BLOCK_SIZE+31; ++i) {
        t = __shfl_up_sync(0xffffffff,t,1);
        const int j = i-lane;
        if (lane==0 && j<BLOCK_SIZE) t=pixels[warp][j].transmittance;
        if (!live || j<0 || j>=BLOCK_SIZE || splat>=pixels[warp][j].last) continue;
        const float dx = xy.x-float(left+j%BLOCK_X), dy=xy.y-float(top+j/BLOCK_X);
        const float power = -0.5f*(con.x*dx*dx+con.z*dy*dy)-con.y*dx*dy;
        if (power>0.f) continue;
        const float alpha = fminf(.99f,con.w*__expf(power));
        if (alpha<1.f/255.f) continue;
        const float weight = alpha*t;
        t *= (1.f-alpha);
        const float3 e = pixels[warp][j].residual;
        total.x += weight;
        total.y += weight*e.x;
        total.z += weight*e.y;
        total.w += weight*e.z;
    }
    if (total.x>0.f) {
        atomicAdd(&sums[g].x,total.x);
        atomicAdd(&sums[g].y,total.y);
        atomicAdd(&sums[g].z,total.z);
        atomicAdd(&sums[g].w,total.w);
    }
}

template<bool WithGram>
__global__ void add_color_equations(int n, const float4* sums, const float3* positions,
                    const float3* camera, float* normal, float* rhs) {
    const int g=blockIdx.x*blockDim.x+threadIdx.x;
    if (g>=n) return;
    float4 sample=sums[g];
    if (!(sample.x>0.f)) return;
    const float3 p=positions[g], o=camera[0];
    float x=p.x-o.x,y=p.y-o.y,z=p.z-o.z;
    float inv=rsqrtf(fmaxf(1.e-18f,x*x+y*y+z*z));
    x*=inv; y*=inv; z*=inv;
    float b[9]={1.f,-1.7320508f*y,1.7320508f*z,-1.7320508f*x,
                3.8729833f*x*y,-3.8729833f*y*z,1.118034f*(2*z*z-x*x-y*y),
                -3.8729833f*x*z,1.9364917f*(x*x-y*y)};
    int k=0;
    #pragma unroll
    for (int i=0;i<9;++i) {
        #pragma unroll
        for(int j=0;j<=i;++j) if constexpr (WithGram) normal[(k++)*n+g] += sample.x*b[i]*b[j];
        rhs[(3*i)*n+g] += b[i]*sample.y;
        rhs[(3*i+1)*n+g] += b[i]*sample.z;
        rhs[(3*i+2)*n+g] += b[i]*sample.w;
    }
}

__global__ void solve_color_equations(int n,int coefficients,const float* normal,const float* rhs,
                           float* dc,float* sh,float step,float shrink) {
    const int g=blockIdx.x*blockDim.x+threadIdx.x;
    if(g>=n || normal[g]<0.1f) return;
    float l[9][9]={};
    int k=0;
    #pragma unroll
    for(int i=0;i<9;++i) {
        #pragma unroll
        for(int j=0;j<=i;++j) {
            float a=normal[(k++)*n+g];
            if(i==j) a += 0.1f+normal[g]*(i >= 4 ? 2.5f*shrink : (i ? shrink : .008f));
            for(int t=0;t<j;++t) a-=l[i][t]*l[j][t];
            l[i][j] = i==j ? sqrtf(fmaxf(a,1.e-8f)) : a/l[j][j];
        }
    }
    #pragma unroll
    for(int c=0;c<3;++c) {
        float solution[9];
        for(int i=0;i<9;++i) {
            float a=rhs[(3*i+c)*n+g];
            for(int j=0;j<i;++j) a-=l[i][j]*solution[j];
            solution[i]=a/l[i][i];
        }
        for(int i=8;i>=0;--i) {
            float a=solution[i];
            for(int j=i+1;j<9;++j) a-=l[j][i]*solution[j];
            solution[i]=a/l[i][i];
        }
        float angular=0.f;
        for(int i=1;i<9;++i) angular+=solution[i]*solution[i];
        float amplitude=fabsf(solution[0])+2.8f*sqrtf(angular);
        float factor=3.5449077f*step*fminf(1.f,.18f/fmaxf(amplitude,1.e-9f));
        dc[g*3+c]+=factor*solution[0];
        for(int i=0;i<8;++i) sh[(g*coefficients+i)*3+c]+=factor*solution[i+1];
    }
}
}

extern "C" void appearance_view(int n,int w,int h,int overlaps,int buckets,char** buffers,
      const float* image,const float* target,const float3* xyz,const float3* camera,
      float4* sums,float* normal,float* rhs) {
    using namespace CudaRasterizer;
    int tiles=((w+BLOCK_X-1)/BLOCK_X)*((h+BLOCK_Y-1)/BLOCK_Y);
    char *g=buffers[0],*b=buffers[1],*i=buffers[2],*s=buffers[3];
    auto geom=GeometryState::fromChunk(g,n);
    auto bin=BinningState::fromChunk(b,overlaps);
    auto img=ImageState::fromChunk(i,w*h,tiles);
    auto sample=SampleState::fromChunk(s,buckets);
    if(buckets) tile_color_residuals<<<(buckets+3)/4,128>>>(w,h,img.ranges,bin.point_list,
        img.bucket_offsets,sample.bucket_to_tile,sample.T,geom.means2D,geom.conic_opacity,
        img.n_contrib,img.max_contrib,image,target,sums);
    if(normal) add_color_equations<true><<<(n+255)/256,256>>>(n,sums,xyz,camera,normal,rhs);
    else add_color_equations<false><<<(n+255)/256,256>>>(n,sums,xyz,camera,normal,rhs);
}
extern "C" void appearance_solve(int n,int coefficients,const float* normal,const float* rhs,
        float* dc,float* sh,float step,float shrink) {
    solve_color_equations<<<(n+127)/128,128>>>(n,coefficients,normal,rhs,dc,sh,step,shrink);
}

namespace {
__global__ void detail_target(int w,int h,const float* image,const float* target,float* output,float weight) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h) return;
    int i=(blockIdx.z*h+y)*w+x;
    int left=x ? -1 : 0,right=x+1<w ? 1 : 0,up=y ? -w : 0,down=y+1<h ? w : 0;
    float e=target[i]-image[i];
    float near=(target[i+left]-image[i+left])+(target[i+right]-image[i+right])+
               (target[i+up]-image[i+up])+(target[i+down]-image[i+down]);
    output[i]=target[i]+weight*(e-.25f*near);
}
}
extern "C" void residual_detail(int w,int h,const float* image,const float* target,float* out,float weight,cudaStream_t stream) {
    detail_target<<<dim3((w+31)/32,(h+7)/8,3),dim3(32,8),0,stream>>>(w,h,image,target,out,weight);
}
