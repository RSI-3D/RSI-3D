#pragma once
// Ten bits for three zero-mean basis coefficients. Maximize the
// explained energy by choosing the better of two quantization grids.
namespace walsh {
__device__ __forceinline__ float3 decode(int packed){
    float factor=packed>=512?5.f:.6f;
    auto read=[&](int x){
        int v=(x&7)-3;
        return v*abs(v)*factor;
    };
    return {read(packed),read(packed>>3),read(packed>>6)};
}
__device__ __forceinline__ int encode(float gx,float gy,float diag){
    float best=1.e30f;
    int id=0;
    #pragma unroll
    for(int t=0;t<2;t++){
        float q=t?5.f:.6f;
        auto code=[&](float u){
            return 3+min(3,max(-3,__float2int_rn(copysignf(sqrtf(fabsf(u)/q),u))));
        };
        int x=code(gx)|(code(gy)<<3)|(code(diag)<<6)|(t<<9);
        float3 v=decode(x);
        float a=gx-v.x,b=gy-v.y,c=diag-v.z;
        float energy=a*a+b*b+c*c;
        if(energy<best)best=energy,id=x;
    }
    return id;
}
}

// The four chroma deviations sum to zero. Fit the three remaining
// orthogonal modes directly to avoid transmitting redundant signs.
namespace walsh {
__device__ __forceinline__ float contrast(const float *v, int k){
    float a=v[0],b=v[1],c=v[2],d=v[3];
    return .25f*(k==0?(b+d-a-c):k==1?(c+d-a-b):(a+d-b-c));
}
__device__ __forceinline__ int quant(float x){
    return max(0,min(14,7+__float2int_rn(copysignf(sqrtf(fabsf(x)/.27f),x))));
}
__device__ __forceinline__ float chroma(int code){
    int v=code-7;
    return v*abs(v)*.27f;
}
}
