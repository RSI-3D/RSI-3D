// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include "rasterizer.h"
#include <cuda_runtime.h>
#include <new>

using Allocate = void*(*)(int, size_t);

extern "C" int ftgs_forward(
    int count, int degree, int harmonics, int width, int height,
    float scale_modifier, float tan_x, float tan_y, float multiplier,
    const float* background, const float* means, const float* dc, const float* sh,
    const float* opacity, const float* scales, const float* rotations, const float* view,
    const float* projection, const float* camera, float* rgb, float* depth, int* radii,
    Allocate allocate, int* rendered, int* buckets
) {
    const auto buffer = [allocate](int index) {
        return [allocate, index](size_t bytes) {
            auto* result = static_cast<char*>(allocate(index, bytes));
            if (result == nullptr) throw std::bad_alloc();
            return result;
        };
    };
    try {
        auto result = CudaRasterizer::Rasterizer::forward(
            buffer(0), buffer(1), buffer(2), buffer(3), count, degree, harmonics,
            background, width, height, means, dc, sh, nullptr, opacity, scales,
            scale_modifier, rotations, nullptr, nullptr, view, projection, camera,
            multiplier, tan_x, tan_y, false, rgb, depth, radii, false, false, nullptr
        );
        *rendered = std::get<0>(result);
        *buckets = std::get<1>(result);
    } catch (const std::bad_alloc&) {
        return -1;
    }
    return cudaGetLastError();
}
