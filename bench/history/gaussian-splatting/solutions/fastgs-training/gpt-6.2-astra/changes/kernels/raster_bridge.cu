// A small C interface keeps the offline build independent of PyTorch headers.
// PyTorch owns the device buffers for each frame and its backward pass.
#include <tuple>
#include "rasterizer.h"

struct RasterFrame {
    int width, height, points, degree, coefficients;
    float tan_x, tan_y, mult, variance; int pattern; float transmittance_limit; const float* covariance;
};
struct Inputs {
    const float *xyz, *dc, *sh, *opacity, *scale, *rotation;
    const float *background, *view, *projection, *camera;
    const int *metric;
};
struct Gradients {
    float *screen, *conic, *opacity, *color, *xyz, *covariance, *dc, *sh, *scale, *rotation;
};
struct Reserved { char* ptr[4]; size_t capacity[4]; };
using Allocate = char* (*)(int, size_t);

extern "C" int raster_forward(const RasterFrame& f, const Inputs& a, Allocate allocate,
                               float* image, int* radii, int* counts, int* sizes,const Reserved* cache) {
    try {
    auto alloc = [allocate,cache](int index) {
        return [=](size_t bytes) {
            if(cache && cache->ptr[index] && bytes<=cache->capacity[index]) return cache->ptr[index];
            char* buffer = allocate(index, bytes); if (!buffer) throw std::bad_alloc(); return buffer; };
    };
    auto sizes_out = CudaRasterizer::Rasterizer::forward(
        alloc(0), alloc(1), alloc(2), alloc(3), f.points, f.degree, f.coefficients,
        a.background, f.width, f.height, a.xyz, a.dc, a.sh, nullptr, a.opacity,
        a.scale, 1.f, a.rotation,f.covariance, a.metric, a.view, a.projection, a.camera,
        f.mult, f.tan_x, f.tan_y, false, image, radii, false, counts != nullptr, counts, f.variance, f.transmittance_limit);
    sizes[0] = std::get<0>(sizes_out);
    sizes[1] = std::get<1>(sizes_out);
    return 0;
    } catch (const std::exception&) { return 1; }
}
extern "C" void raster_backward(const RasterFrame& f, const Inputs& a, int overlaps,
                                int buckets, const int* radii, char** buffers,
                                const float* image_grad, const float* image, const Gradients& grad) {
    CudaRasterizer::Rasterizer::backward(
        f.points, f.degree, f.coefficients, overlaps, buckets, nullptr,
        a.background, f.width, f.height, a.xyz, a.dc, a.sh, nullptr, a.scale, 1.f,
        a.rotation,f.covariance, a.view, a.projection, a.camera, f.tan_x, f.tan_y,
        radii, buffers[0], buffers[1], buffers[2], buffers[3], image_grad,
        grad.screen, grad.conic, grad.opacity, grad.color, grad.xyz, grad.covariance,
        grad.dc, grad.sh, grad.scale, grad.rotation, false, f.variance, image,a.opacity,f.pattern);
}
