#include "api.h"
#include <cuda_runtime.h>
#include <math.h>

namespace fastgs {

__global__ void multiTensorAdamZeroGradCUDA(MultiAdamArgs args) {
    const int total = args.offset[args.n_tensors];
    const int tid = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (tid >= total) return;

    int t = 0;
    #pragma unroll
    for (int k = 1; k < 6; ++k) {
        if (k < args.n_tensors && tid >= args.offset[k]) {
            t = k;
        }
    }

    const int local = tid - args.offset[t];
    const int len = args.len[t];
    if (local >= len) return;

    const int rem = len - local;
    const float b1 = args.beta1;
    const float one_minus_b1 = 1.0f - b1;
    const float b2 = args.beta2;
    const float one_minus_b2 = 1.0f - b2;
    const float neg_step_size = -args.step_size[t];
    const float inv_bc2_sqrt = 1.0f / args.bc2_sqrt[t];
    const float eps = args.eps;

    float* p_ptr = args.param[t] + local;
    float* g_ptr = args.grad[t] + local;
    float* m_ptr = args.exp_avg[t] + local;
    float* v_ptr = args.exp_avg_sq[t] + local;

    // Because offset[t] is 4-aligned, local is always a multiple of 4 (16-byte aligned!)
    if (rem >= 4) {
        float4 g4 = *reinterpret_cast<const float4*>(g_ptr);
        float4 m4 = *reinterpret_cast<const float4*>(m_ptr);
        float4 v4 = *reinterpret_cast<const float4*>(v_ptr);
        bool g_nz = (g4.x != 0.0f || g4.y != 0.0f || g4.z != 0.0f || g4.w != 0.0f);
        if (!g_nz && m4.x == 0.0f && m4.y == 0.0f && m4.z == 0.0f && m4.w == 0.0f &&
            v4.x == 0.0f && v4.y == 0.0f && v4.z == 0.0f && v4.w == 0.0f) {
            return;
        }
        float4 p4 = *reinterpret_cast<const float4*>(p_ptr);

        m4.x += one_minus_b1 * (g4.x - m4.x);
        m4.y += one_minus_b1 * (g4.y - m4.y);
        m4.z += one_minus_b1 * (g4.z - m4.z);
        m4.w += one_minus_b1 * (g4.w - m4.w);

        v4.x = b2 * v4.x + one_minus_b2 * (g4.x * g4.x);
        v4.y = b2 * v4.y + one_minus_b2 * (g4.y * g4.y);
        v4.z = b2 * v4.z + one_minus_b2 * (g4.z * g4.z);
        v4.w = b2 * v4.w + one_minus_b2 * (g4.w * g4.w);

        p4.x += neg_step_size * (m4.x / (sqrtf(v4.x) * inv_bc2_sqrt + eps));
        p4.y += neg_step_size * (m4.y / (sqrtf(v4.y) * inv_bc2_sqrt + eps));
        p4.z += neg_step_size * (m4.z / (sqrtf(v4.z) * inv_bc2_sqrt + eps));
        p4.w += neg_step_size * (m4.w / (sqrtf(v4.w) * inv_bc2_sqrt + eps));

        *reinterpret_cast<float4*>(p_ptr) = p4;
        *reinterpret_cast<float4*>(m_ptr) = m4;
        *reinterpret_cast<float4*>(v_ptr) = v4;
        if (g_nz) {
            *reinterpret_cast<float4*>(g_ptr) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        for (int j = 0; j < rem; ++j) {
            float p = p_ptr[j];
            float g = g_ptr[j];
            float m = m_ptr[j];
            float v = v_ptr[j];
            m += one_minus_b1 * (g - m);
            v = b2 * v + one_minus_b2 * (g * g);
            p += neg_step_size * (m / (sqrtf(v) * inv_bc2_sqrt + eps));
            p_ptr[j] = p;
            m_ptr[j] = m;
            v_ptr[j] = v;
            g_ptr[j] = 0.0f;
        }
    }
}

void launch_multi_tensor_adam(const MultiAdamArgs& args, cudaStream_t stream) {
    if (args.n_tensors <= 0) return;
    int total = args.offset[args.n_tensors];
    if (total <= 0) return;
    int threads_needed = total / 4;
    int block = 256;
    int grid = (threads_needed + block - 1) / block;
    multiTensorAdamZeroGradCUDA<<<grid, block, 0, stream>>>(args);
}

} // namespace fastgs
