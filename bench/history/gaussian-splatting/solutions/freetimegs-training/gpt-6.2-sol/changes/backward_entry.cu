// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include "rasterizer.h"
#include <cuda_runtime.h>

extern "C" int ftgs_backward(
    int count, int degree, int harmonics, int pairs, int buckets, int width, int height,
    float scale_modifier, float tan_x, float tan_y,
    const float* background, const float* means, const float* dc, const float* sh,
    const float* scales, const float* rotations, const float* view, const float* projection,
    const float* camera, const int* radii,
    char* geometry, char* binning, char* pixels, char* samples, const float* pixel_gradient,
    float* screen_gradient, float* conic_gradient, float* opacity_gradient, float* rgb_gradient,
    float* mean_gradient, float* covariance_gradient, float* dc_gradient, float* sh_gradient,
    float* scale_gradient, float* rotation_gradient
) {
    if (count) {
        CudaRasterizer::Rasterizer::backward(
            count, degree, harmonics, pairs, buckets, background, width, height,
            means, dc, sh, nullptr, scales, scale_modifier, rotations, nullptr,
            view, projection, camera, tan_x, tan_y, radii, geometry, binning, pixels, samples,
            pixel_gradient, screen_gradient, conic_gradient, opacity_gradient, rgb_gradient,
            mean_gradient, covariance_gradient, dc_gradient, sh_gradient, scale_gradient,
            rotation_gradient, false
        );
    }
    return cudaGetLastError();
}
