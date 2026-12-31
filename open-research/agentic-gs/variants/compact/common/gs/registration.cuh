#pragma once
// Gauss-Newton normal equations for all displacement parameters of one
// camera. Keep the residual in the last column of the Jacobian. Sorting
// no longer needs the unsorted ID buffer when these kernels run.
namespace registration {
constexpr int modes=31;
constexpr int batch=128, pitch=batch+16;
constexpr int partials=sampleWarps/4;
constexpr int matrixSize=3*16*16;
static_assert(sampleWarps%4==0 && modes<32);

__device__ __forceinline__ float* scratch(Workspace w) {
    return reinterpret_cast<float*>(w.keys+8*sampleWarps);
}

// Each block holds 128 rows, one per pixel. Multiply the weighted
// Jacobian by its transpose in three lower-triangular blocks. Use float
// to accumulate both the Gram matrix and the right-hand side.
__device__ __forceinline__ void accumulate(Workspace w, float gx, float gy, float u, float v,
                                            float aspect, float depth, float e, float weight) {
    float zoom=gx*u+gy*v, roll=gy*u-gx*v;
    float4 q=quadratic(u,v,aspect).derivative(gx,gy);
    float4 odd=oddModes(u,v,aspect).derivative(gx,gy);
    float4 cross=crossOdd(u,v,aspect).derivative(gx,gy);
    float second=.5f*depth*depth;
    float jac[32]={
        gx,gy,zoom,roll,
        gx*u-gy*v, gy*u+gx*v, zoom*u-gx*(1.f/3.f),zoom*v-gy*(aspect*aspect/3.f),
        q.x,q.y,q.z,q.w, odd.x,odd.y,odd.z,odd.w,
        cross.x,cross.y,cross.z,cross.w, depth*gx,depth*gy,depth*zoom,depth*roll,
        depth*(gx*u-gy*v),depth*(gy*u+gx*v),
        depth*(zoom*u-gx*(1.f/3.f)),depth*(zoom*v-gy*(aspect*aspect/3.f)),
        second*gx,second*gy,second*zoom,e
    };
    __shared__ __align__(32) half X[32][pitch];
    float a=sqrtf(weight);
    #pragma unroll
    for(int k=0;k<32;k++) X[k][threadIdx.x]=__float2half(a*jac[k]);
    __syncthreads();
    int r=threadIdx.x>>5;
    if(r>=3) return;
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> A;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> B;
    wmma::fragment<wmma::accumulator,16,16,16,float> G;
    wmma::fill_fragment(G,0.f);
    #pragma unroll
    for(int k=0;k<batch;k+=16){
        wmma::load_matrix_sync(A,&X[r?16:0][k],pitch);
        wmma::load_matrix_sync(B,&X[r==2?16:0][k],pitch);
        wmma::mma_sync(G,A,B,G);
    }
    wmma::store_matrix_sync(scratch(w)+matrixSize*blockIdx.x+256*r,G,16,wmma::mem_row_major);
}

__device__ __forceinline__ float gram(const float *p,int i,int j) {
    if(i<16 && j>=16) return p[256+16*(j-16)+i];
    return p[(i>=16?256:0)+(j>=16?256:0)+16*(i&15)+(j&15)];
}

__device__ __forceinline__ void update(Workspace w,float4 *warp,float rate) {
    __shared__ float total[matrixSize];
    int i=threadIdx.x;
    const float *p=scratch(w);
    float sum=0.f;
    #pragma unroll
    for(int k=0;k<partials;k++) sum+=p[k*matrixSize+i];
    total[i]=sum;
    __syncthreads();
    if(i>=modes)return;
    // Damped normal system with a diagonal floor and additional
    // damping proportional to the local curvature. Shrink off-diagonal
    // couplings to limit noise when a mode has poor spatial support.
    float h[modes];
    #pragma unroll
    for(int j=0;j<modes;j++){
        float v=gram(total,i,j);
        h[j]=i==j ? v+.034f : .856f*v;
    }
    float d=gram(total,i,modes);
    // One row per lane. Eliminate columns in the same order everywhere
    // with a scalar pivot broadcast from the corresponding row.
    constexpr unsigned mask=(1u<<modes)-1;
    #pragma unroll
    for(int k=0;k<modes;k++){
        float inv=1.f/fmaxf(1.e-6f,__shfl_sync(mask,h[k],k));
        float ratio=h[k]*inv;
        #pragma unroll
        for(int j=k+1;j<modes;j++){
            float t=__shfl_sync(mask,h[j],k);
            h[j]=i==k ? t*inv : h[j]-ratio*t;
        }
        float t=__shfl_sync(mask,d,k);
        d=i==k ? t*inv : d-ratio*t;
    }
    float old=reinterpret_cast<float*>(warp)[i];
    float gain=i<2?1.f:i<4?.84f:i<8?.78f:i<23?.75f:.55f;
    float damping=i<4?.005f:i<8?.009f:i<23?.016f:.032f;
    float val=old+gain*rate*(fminf(.70f,fmaxf(-.70f,d))-damping*old);
    float bound=i<4?1.68f:2.4f;
    reinterpret_cast<float*>(warp)[i]=fminf(bound,fmaxf(-bound,val));
}
}
