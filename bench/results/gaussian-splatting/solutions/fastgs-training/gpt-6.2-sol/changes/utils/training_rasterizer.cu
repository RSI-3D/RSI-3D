#include <cuda_runtime.h>
#include <stdexcept>
#include <tuple>

#include "rasterizer.h"
#include "config.h"
#include "forward.h"
#include "backward.h"

namespace {

using Allocator = char* (*)(int, size_t);
using CudaRasterizer::Rasterizer;

struct Workspace {
    char* pointer = nullptr;
    size_t capacity = 0;

    char* reserve(Allocator allocator, int slot, size_t bytes)
    {
        if (bytes > capacity) {
            const size_t requested = bytes + bytes / 8;
            char* result = allocator(slot, requested);
            if (!result)
                throw std::bad_alloc();
            pointer = result;
            capacity = requested;
        }
        return pointer;
    }
};

struct RasterState {
    Workspace geometry, binning, image, samples, scratch;
    int point_count = 0;
    int width = 0, height = 0;
    int rendered = 0, buckets = 0;
    bool compact = false;
    int compact_axis = 0;
};

void zero(float* pointer, size_t elements)
{
    if (elements)
        cudaMemsetAsync(pointer, 0, elements * sizeof(float));
}

} // namespace

extern "C" RasterState* fastgs_create_rasterizer()
{
    return new RasterState;
}

extern "C" void fastgs_destroy_rasterizer(RasterState* state)
{
    delete state;
}

extern "C" int fastgs_rasterize(
    RasterState* state, Allocator allocator, int points, int degree, int coefficients,
    int width, int height, float tan_x, float tan_y, float mult, bool training, int lattice_phase, int sample_stride, int compact_axis,
    const float* background, const float* xyz, const float* dc, const float* sh,
    const float* opacity, const float* scale, const float* rotation, const float* covariance,
    const float* view, const float* projection, const float* center, float* image, int* radii)
{
    try {
        state->point_count = points;
        state->width = width;
        state->height = height;
        state->rendered = 0;
        state->buckets = 0;
        state->compact = lattice_phase >= 0;
        state->compact_axis = compact_axis;
        if (points == 0) {
            const int output_w = state->compact && (sample_stride == 4 || compact_axis == 0) ? (width + 1 - (lattice_phase & 1)) / 2 : width;
            const int phase_y = sample_stride == 4 ? lattice_phase >> 1 : lattice_phase & 1;
            const int output_h = state->compact && (sample_stride == 4 || compact_axis == 1) ? (height + 1 - phase_y) / 2 : height;
            zero(image, size_t(output_w) * output_h * NUM_CHAFFELS);
        } else {
            std::tie(state->rendered, state->buckets) = Rasterizer::forward(
                [&](size_t bytes) { return state->geometry.reserve(allocator, 0, bytes); },
                [&](size_t bytes) { return state->binning.reserve(allocator, 1, bytes); },
                [&](size_t bytes) { return state->image.reserve(allocator, 2, bytes); },
                [&](size_t bytes) { return state->samples.reserve(allocator, 3, bytes); },
                points, degree, coefficients, background, width, height, xyz, dc, sh,
                nullptr, opacity, scale, 1.0f, rotation, covariance, nullptr, view, projection,
                center, mult, tan_x, tan_y, false, image, radii, false, false, nullptr, training, lattice_phase, sample_stride, compact_axis);
        }
        return cudaPeekAtLastError();
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    } catch (const std::exception&) {
        return cudaErrorUnknown;
    }
}

extern "C" int fastgs_raster_backward(
    RasterState* state, Allocator allocator, int degree, int coefficients, float tan_x, float tan_y,
    bool accumulate_sh, int sample_stride, int ray_phase,
    const float* background, const float* xyz, const float* dc, const float* sh,
    const float* scale, const float* rotation, const float* covariance, const float* view, const float* projection,
    const float* center, const int* radii, const float* image_gradient,
    float* xyz_grad, float* screen_grad, float* dc_grad, float* sh_grad,
    float* opacity_grad, float* scale_grad, float* rotation_grad, float* batched_covariance_grad)
{
    try {
        const size_t points = state->point_count;
        const size_t rendered = state->rendered;
        if (!points)
            return cudaSuccess;
        const size_t scratch_size = points * (4 + NUM_CHAFFELS + 6);
        float* conic_grad = reinterpret_cast<float*>(
            state->scratch.reserve(allocator, 4, scratch_size * sizeof(float)));
        float* color_grad = conic_grad + points * 4;
        float* covariance_grad = covariance ? batched_covariance_grad : color_grad + points * NUM_CHAFFELS;

        zero(xyz_grad, points * 3);
        zero(dc_grad, points * 3);
        if (!accumulate_sh)
            zero(sh_grad, points * coefficients * 3);
        if (covariance) {
            zero(covariance_grad, points * 6);
        } else {
            zero(scale_grad, points * 3);
            zero(rotation_grad, points * 4);
        }
        if (!rendered) {
            zero(screen_grad, points * 4);
            zero(opacity_grad, points);
            return cudaPeekAtLastError();
        }
        Rasterizer::backward(
            points, degree, coefficients, rendered, state->buckets, background,
            state->width, state->height, xyz, dc, sh, nullptr, covariance ? nullptr : scale, 1.0f,
            covariance ? nullptr : rotation, covariance, view, projection, center, tan_x, tan_y, radii, state->geometry.pointer,
            state->binning.pointer, state->image.pointer, state->samples.pointer, image_gradient,
            screen_grad, conic_grad, opacity_grad, color_grad, xyz_grad, covariance_grad,
            dc_grad, sh_grad, scale_grad, rotation_grad, false, accumulate_sh, sample_stride, ray_phase, state->compact, state->compact_axis);
        return cudaPeekAtLastError();
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    } catch (const std::exception&) {
        return cudaErrorUnknown;
    }
}

extern "C" int fastgs_count_metric(RasterState* state, const int* mask, int* counts)
{
    if (state->point_count && state->rendered) {
        Rasterizer::countMetric(
            state->point_count, state->rendered, state->width, state->height,
            state->geometry.pointer, state->binning.pointer, state->image.pointer, mask, counts);
    }
    return cudaPeekAtLastError();
}

extern "C" int fastgs_covariance(int points, const float* scales, const float* rotations, float* result)
{
    FORWARD::covariance(points, scales, rotations, result);
    return cudaPeekAtLastError();
}

extern "C" int fastgs_covariance_backward(
    int points, const float* scales, const float* rotations, const float* gradient,
    float* scale_grad, float* rotation_grad)
{
    BACKWARD::covariance(points, scales, rotations, gradient, scale_grad, rotation_grad);
    return cudaPeekAtLastError();
}
