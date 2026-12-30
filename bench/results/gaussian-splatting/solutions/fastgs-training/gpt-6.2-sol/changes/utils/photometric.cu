#include <cuda_runtime.h>

namespace {

constexpr int tile_width = 32;
constexpr int tile_height = 16;
constexpr int radius = 5;
constexpr int halo_height = tile_height + 2 * radius;
constexpr int halo_width = tile_width + 2 * radius;
constexpr int shared_stride = 48;

__constant__ float gaussian[11] = {
    0.001028380123898387f, 0.0075987582094967365f,
    0.036000773310661316f, 0.10936068743467331f,
    0.21300552785396576f, 0.26601171493530273f,
    0.21300552785396576f, 0.10936068743467331f,
    0.036000773310661316f, 0.0075987582094967365f,
    0.001028380123898387f,
};

__constant__ float compact_gaussian[11] = {
    0, 0, 0, 0.0151996247f, 0.218751742f, 0.532097267f,
    0.218751742f, 0.0151996247f, 0, 0, 0,
};

__device__ float read_pixel(const float* plane, int x, int y, int width, int height)
{
    return (x >= 0 && y >= 0 && x < width && y < height) ? plane[y * width + x] : 0.0f;
}

template<bool CompactX, bool CompactY>
__global__ void ssim_derivatives(
    const float* __restrict__ image, const float* __restrict__ target,
    float* __restrict__ derivatives, int width, int height, int elements, float ssim_scale)
{
    const int plane_size = width * height;
    const int plane_offset = blockIdx.z * plane_size;
    const int tile_x = blockIdx.x * tile_width;
    const int tile_y = blockIdx.y * tile_height;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * tile_width + tx;
    __shared__ float samples[2][halo_height][shared_stride];
    __shared__ float horizontal[5][halo_height][tile_width];

    for (int i = tid; i < halo_height * halo_width; i += tile_height * tile_width) {
        const int row = i / halo_width;
        const int col = i % halo_width;
        const int x = tile_x + col - radius;
        const int y = tile_y + row - radius;
        samples[0][row][col] = read_pixel(image + plane_offset, x, y, width, height);
        samples[1][row][col] = read_pixel(target + plane_offset, x, y, width, height);
    }
    __syncthreads();

    for (int row = ty; row < halo_height; row += tile_height) {
        float x_mean = 0, y_mean = 0, xx = 0, yy = 0, xy = 0;
        #pragma unroll
        for (int j = CompactX ? 3 : 0; j < (CompactX ? 8 : 11); ++j) {
            const float x = samples[0][row][tx + j];
            const float y = samples[1][row][tx + j];
            const float weight = CompactX ? compact_gaussian[j] : gaussian[j];
            x_mean = fmaf(weight, x, x_mean);
            y_mean = fmaf(weight, y, y_mean);
            xx = fmaf(weight, x * x, xx);
            yy = fmaf(weight, y * y, yy);
            xy = fmaf(weight, x * y, xy);
        }
        horizontal[0][row][tx] = x_mean;
        horizontal[1][row][tx] = y_mean;
        horizontal[2][row][tx] = xx;
        horizontal[3][row][tx] = yy;
        horizontal[4][row][tx] = xy;
    }
    __syncthreads();

    const int x = tile_x + tx, y = tile_y + ty;
    if (x >= width || y >= height) {
        return;
    }
    float moments[5] = {};
    #pragma unroll
    for (int j = CompactY ? 3 : 0; j < (CompactY ? 8 : 11); ++j) {
        const float weight = CompactY ? compact_gaussian[j] : gaussian[j];
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            moments[k] = fmaf(weight, horizontal[k][ty + j][tx], moments[k]);
        }
    }
    const float mu1 = moments[0], mu2 = moments[1];
    const float mu1_sq = mu1 * mu1;
    const float mu2_sq = mu2 * mu2;
    const float mu1_mu2 = mu1 * mu2;
    // Match the reference subtraction of the rounded products in the moments.
    const float sigma1_sq = __fsub_rn(moments[2], mu1_sq);
    const float sigma2_sq = __fsub_rn(moments[3], mu2_sq);
    const float sigma12 = __fsub_rn(moments[4], mu1_mu2);
    constexpr float c1 = 0.0001f, c2 = 0.0009f;
    const float C = fmaf(2.0f, mu1_mu2, c1);
    const float D = fmaf(2.0f, sigma12, c2);
    const float A = mu1_sq + mu2_sq + c1;
    const float B = sigma1_sq + sigma2_sq + c2;
    const float d_mu = (mu2 * 2.0f * D) / (A * B)
                     - (mu2 * 2.0f * C) / (A * B)
                     - (mu1 * 2.0f * C * D) / (A * A * B)
                     + (mu1 * 2.0f * C * D) / (A * B * B);
    const int index = plane_offset + y * width + x;
    derivatives[index] = d_mu * ssim_scale;
    derivatives[index + elements] = ((-C * D) / (A * B * B)) * ssim_scale;
    derivatives[index + 2 * elements] = ((2.0f * C) / (A * B)) * ssim_scale;
}

__device__ float sign_difference(float left, float right)
{
    return float(left > right) - float(left < right);
}

template<bool CompactX, bool CompactY>
__global__ void photometric_backward(
    const float* __restrict__ image, const float* __restrict__ target,
    const float* __restrict__ derivatives, float* __restrict__ gradient,
    int width, int height, int elements, float l1_scale, float squared_scale, float edge_x, float edge_y)
{
    const int plane_size = width * height;
    const int plane_offset = blockIdx.z * plane_size;
    const int tile_x = blockIdx.x * tile_width;
    const int tile_y = blockIdx.y * tile_height;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * tile_width + tx;
    __shared__ float samples[3][halo_height][shared_stride];
    __shared__ float horizontal[3][halo_height][tile_width];

    for (int i = tid; i < halo_height * halo_width; i += tile_height * tile_width) {
        const int row = i / halo_width;
        const int col = i % halo_width;
        const int x = tile_x + col - radius;
        const int y = tile_y + row - radius;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            samples[k][row][col] = read_pixel(
                derivatives + k * elements + plane_offset, x, y, width, height);
        }
    }
    __syncthreads();

    for (int row = ty; row < halo_height; row += tile_height) {
        float moments[3] = {};
        #pragma unroll
        for (int j = CompactX ? 3 : 0; j < (CompactX ? 8 : 11); ++j) {
            const float weight = CompactX ? compact_gaussian[j] : gaussian[j];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                moments[k] = fmaf(weight, samples[k][row][tx + j], moments[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            horizontal[k][row][tx] = moments[k];
        }
    }
    __syncthreads();

    const int x = tile_x + tx, y = tile_y + ty;
    if (x >= width || y >= height) {
        return;
    }
    float moments[3] = {};
    #pragma unroll
    for (int j = CompactY ? 3 : 0; j < (CompactY ? 8 : 11); ++j) {
        const float weight = CompactY ? compact_gaussian[j] : gaussian[j];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            moments[k] = fmaf(weight, horizontal[k][ty + j][tx], moments[k]);
        }
    }
    const int index = plane_offset + y * width + x;
    const float pix1 = image[index], pix2 = target[index];
    const float ssim = fmaf(pix2, moments[2], fmaf(pix1 * 2.0f, moments[1], moments[0]));
    const float sign = float(pix1 > pix2) - float(pix1 < pix2);
    const float residual = pix1 - pix2;
    const float baseline = __fadd_rn(ssim, l1_scale * sign);
    float result = squared_scale == 0.0f ? baseline : fmaf(squared_scale, residual, baseline);
    if (edge_x != 0.0f) {
        float derivative = 0.0f;
        if (x > 0)
            derivative += sign_difference(residual, image[index - 1] - target[index - 1]);
        if (x + 1 < width)
            derivative += sign_difference(residual, image[index + 1] - target[index + 1]);
        result += edge_x * derivative;
    }
    if (edge_y != 0.0f) {
        float derivative = 0.0f;
        if (y > 0)
            derivative += sign_difference(residual, image[index - width] - target[index - width]);
        if (y + 1 < height)
            derivative += sign_difference(residual, image[index + width] - target[index + width]);
        result += edge_y * derivative;
    }
    gradient[index] = result;
}

} // namespace

extern "C" int fastgs_photo_gradient(
    const float* image, const float* target, float* derivatives, float* gradient,
    int width, int height, int channels, float l1_scale, float ssim_scale, float squared_scale,
    int sample_stride, int compact_axis, float edge_weight, cudaStream_t stream)
{
    const int elements = width * height * channels;
    const dim3 blocks((width + tile_width - 1) / tile_width,
                      (height + tile_height - 1) / tile_height, channels);
    const dim3 threads(tile_width, tile_height);
    const float edge_x = width > 1 ? edge_weight / (channels * height * (width - 1)) : 0.0f;
    const float edge_y = height > 1 ? edge_weight / (channels * (height - 1) * width) : 0.0f;
    if (sample_stride == 2 && compact_axis == 1) {
        ssim_derivatives<false, true><<<blocks, threads, 0, stream>>>(
            image, target, derivatives, width, height, elements, ssim_scale);
        photometric_backward<false, true><<<blocks, threads, 0, stream>>>(
            image, target, derivatives, gradient, width, height, elements, l1_scale, squared_scale, edge_x, edge_y);
    } else if (sample_stride == 2) {
        ssim_derivatives<true, false><<<blocks, threads, 0, stream>>>(
            image, target, derivatives, width, height, elements, ssim_scale);
        photometric_backward<true, false><<<blocks, threads, 0, stream>>>(
            image, target, derivatives, gradient, width, height, elements, l1_scale, squared_scale, edge_x, edge_y);
    } else if (sample_stride == 4) {
        ssim_derivatives<true, true><<<blocks, threads, 0, stream>>>(
            image, target, derivatives, width, height, elements, ssim_scale);
        photometric_backward<true, true><<<blocks, threads, 0, stream>>>(
            image, target, derivatives, gradient, width, height, elements, l1_scale, squared_scale, edge_x, edge_y);
    } else {
        ssim_derivatives<false, false><<<blocks, threads, 0, stream>>>(
            image, target, derivatives, width, height, elements, ssim_scale);
        photometric_backward<false, false><<<blocks, threads, 0, stream>>>(
            image, target, derivatives, gradient, width, height, elements, l1_scale, squared_scale, edge_x, edge_y);
    }
    return cudaPeekAtLastError();
}
