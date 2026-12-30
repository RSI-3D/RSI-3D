// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include <cuda_runtime.h>
#include <math.h>

namespace {

// Equation 9 of "3D Gaussian Splatting as Markov Chain Monte Carlo".
// Preserve the floating-point operation order of the gsplat relocation kernel.
__global__ void relocate(
    const float* opacities, const float* scales, const int* repetitions,
    const float* binomials, int count, int table_width,
    float* relocated_opacities, float* relocated_scales
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) {
        return;
    }
    const int copies = repetitions[row];
    const float opacity = opacities[row];
    const float child = 1.0f - powf(1.0f - opacity, 1.0f / copies);
    float denominator = 0.0f;
    for (int i = 1; i <= copies; ++i) {
        for (int k = 0; k < i; ++k) {
            const float binomial = binomials[(i - 1) * table_width + k];
            const float term = (pow(-1.0f, k) / sqrt(static_cast<float>(k + 1)))
                               * pow(child, k + 1);
            denominator += binomial * term;
        }
    }
    const float multiplier = opacity / denominator;
    relocated_opacities[row] = child;
    for (int axis = 0; axis < 3; ++axis) {
        relocated_scales[row * 3 + axis] = multiplier * scales[row * 3 + axis];
    }
}

}  // namespace

extern "C" int ftgs_relocate(
    const float* opacities, const float* scales, const int* repetitions,
    const float* binomials, int count, int table_width,
    float* relocated_opacities, float* relocated_scales, cudaStream_t stream
) {
    constexpr int threads = 256;
    if (count) {
        relocate<<<(count + threads - 1) / threads, threads, 0, stream>>>(
            opacities, scales, repetitions, binomials, count, table_width,
            relocated_opacities, relocated_scales
        );
    }
    return cudaGetLastError();
}
