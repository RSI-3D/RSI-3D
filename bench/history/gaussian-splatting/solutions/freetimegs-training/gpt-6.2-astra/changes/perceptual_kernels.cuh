// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#pragma once
#include <cuda_bf16.h>

namespace {
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
    return __shfl_sync(0xffffffff, v, 0);
}

// Each warp handles the feature vector at one spatial location. Normalization
// and the learned linear channel weights are accumulated in single precision.
__global__ void feature_distance(int pixels, int channels, const __nv_bfloat16* a,
                                 const __nv_bfloat16* b, const float* weights,
                                 float* scores, __nv_bfloat16* da) {
    const int p = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (p >= pixels) return;
    const int lane = threadIdx.x & 31;
    a += p * channels;
    b += p * channels;
    da += p * channels;
    float aa = 0.0f, bb = 0.0f;
    for (int c=lane; c<channels; c+=32) {
        const float x = __bfloat162float(a[c]);
        const float y = __bfloat162float(b[c]);
        aa += x*x;
        bb += y*y;
    }
    const float inv_a = rsqrtf(warp_sum(aa)+1e-8f);
    const float inv_b = rsqrtf(warp_sum(bb)+1e-8f);
    float dot = 0.0f, score = 0.0f;
    for (int c=lane; c<channels; c+=32) {
        const float x = __bfloat162float(a[c]) * inv_a;
        const float residual = x - __bfloat162float(b[c])*inv_b;
        const float weighted = weights[c] * residual;
        dot += x * weighted;
        score += residual * weighted;
    }
    dot = warp_sum(dot);
    score = warp_sum(score);
    if (lane == 0) scores[p] = score;
    const float scale = 2.0f * inv_a / pixels;
    for (int c=lane; c<channels; c+=32) {
        const float x = __bfloat162float(a[c])*inv_a;
        const float residual = x - __bfloat162float(b[c])*inv_b;
        da[c] = __float2bfloat16_rn(scale * (weights[c]*residual - x*dot));
    }
}
}
extern "C" int lpips_distance(int pixels, int channels, const __nv_bfloat16* a,
                              const __nv_bfloat16* b, const float* weights, float* scores,
                              __nv_bfloat16* da, cudaStream_t stream) {
    feature_distance<<<(pixels+7)/8,256,0,stream>>>(pixels,channels,a,b,weights,scores,da);
    return int(cudaGetLastError());
}
