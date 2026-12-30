// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#pragma once

namespace {
__device__ __forceinline__ float clamp_color(float x) {
    return fminf(1.0f, fmaxf(0.0f, x));
}

__global__ void prepare_image(int height, int width, int row_stride, int scale,
                              const float* raw, const unsigned char* rgb, const float* affine,
                              float* corrected, float* target) {
    const int total = height * width;
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total) return;
    const int row = p / width;
    const int col = p - row * width;
    const unsigned char* gt = rgb + (row * row_stride + col) * scale * 3;
    float input[3] = {clamp_color(raw[p]), clamp_color(raw[p+total]), clamp_color(raw[p+2*total])};
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float value = input[c];
        if (affine)
            value += input[0]*affine[c] + input[1]*affine[3+c] + input[2]*affine[6+c] + affine[9+c];
        corrected[c*total + p] = value;
        int sum = 0;
        for (int dy = 0; dy < scale; ++dy)
            for (int dx = 0; dx < scale; ++dx)
                sum += gt[(dy*row_stride + dx)*3 + c];
        target[c*total + p] = sum * (1.0f / (255*scale*scale));
    }
}

template<bool affine_gradient>
__global__ void backprop_image(int total, const float* raw, const float* affine,
                               const float* grad, float* grad_raw, float* partials) {
    __shared__ float sums[12][8];
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    float input[4] = {0,0,0,1};
    float delta[3] = {0,0,0};
    if (p < total) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            input[c] = clamp_color(raw[c*total+p]);
            delta[c] = grad[c*total+p];
        }
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float d = delta[c];
            if (affine)
                d += delta[0]*affine[c*3] + delta[1]*affine[c*3+1] + delta[2]*affine[c*3+2];
            float value = raw[c*total+p];
            grad_raw[c*total+p] = (value >= 0.0f && value <= 1.0f) ? d : 0.0f;
        }
    }
    if (affine_gradient) {
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            float sum = input[i / 3] * delta[i % 3];
            #pragma unroll
            for (int shift = 16; shift; shift >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, shift);
            if ((threadIdx.x & 31) == 0)
                sums[i][threadIdx.x >> 5] = sum;
        }
        __syncthreads();
        if (threadIdx.x < 12) {
            float sum = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                sum += sums[threadIdx.x][j];
            partials[blockIdx.x * 12 + threadIdx.x] = sum;
        }
    }
}
}

extern "C" int prepare_training_image(int h, int w, int row_stride, int scale, const float* raw,
                                      const unsigned char* gt, const float* affine,
                                      float* pred, float* target, cudaStream_t stream) {
    prepare_image<<<(h*w+255)/256,256,0,stream>>>(h,w,row_stride,scale,raw,gt,affine,pred,target);
    return int(cudaGetLastError());
}
extern "C" int training_image_backward(int n, const float* raw, const float* affine, const float* grad,
                                       float* grad_raw, float* partials, cudaStream_t stream) {
    const int blocks = (n+255)/256;
    if (partials) {
        backprop_image<true><<<blocks,256,0,stream>>>(n,raw,affine,grad,grad_raw,partials);
    } else {
        backprop_image<false><<<blocks,256,0,stream>>>(n,raw,affine,grad,grad_raw,partials);
    }
    return int(cudaGetLastError());
}
