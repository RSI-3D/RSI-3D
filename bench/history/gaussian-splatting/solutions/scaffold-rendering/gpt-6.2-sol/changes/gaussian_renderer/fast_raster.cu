#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cub/iterator/transform_input_iterator.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include "auxiliary.h"

namespace {

struct Arena {
    char* data;
    size_t bytes = 0;

    template<class T>
    T* take(size_t count) {
        bytes = (bytes + 255) & ~size_t(255);
        T* result = data ? reinterpret_cast<T*>(data + bytes) : nullptr;
        bytes += count * sizeof(T);
        return result;
    }
};

struct CountForPoint {
    const uint32_t* counts;
    __device__ uint32_t operator()(uint64_t key) const { return counts[uint32_t(key)]; }
};
using DepthCounts = cub::TransformInputIterator<uint32_t, CountForPoint, const uint64_t*>;

struct HasOpacity {
    __device__ bool operator()(int radius) const { return radius >= 0; }
};

struct Geometry {
    float2* xy;
    float4* conic;
    uint2* compressed_conic;
    float* cutoff;
    uint64_t* depth_in;
    uint64_t* depth_sorted;
    char* depth_sort;
    size_t depth_sort_bytes = 0;
    uint2* bounds;
    uint2* cells;
    uint32_t* counts;
    uint32_t* offsets;
    uint2* ranges;
    uint2* rgb;
    int* active;
    char* select;
    size_t select_bytes = 0;
    char* scan;
    size_t scan_bytes = 0;

    Geometry(Arena& a, int points, int tiles, cudaStream_t stream) {
        xy = a.take<float2>(points);
        conic = a.take<float4>(points);
        compressed_conic = a.take<uint2>(points);
        cutoff = a.take<float>(points);
        depth_in = a.take<uint64_t>(points);
        depth_sorted = a.take<uint64_t>(points);
        bounds = a.take<uint2>(points);
        cells = a.take<uint2>(points);
        counts = a.take<uint32_t>(points);
        offsets = a.take<uint32_t>(points);
        ranges = a.take<uint2>(tiles);
        rgb = a.take<uint2>(points);
        active = a.take<int>(1);
        cub::DeviceSelect::If(nullptr, select_bytes, static_cast<const int*>(nullptr),
                              static_cast<int*>(nullptr), active, points, HasOpacity{}, stream);
        select = a.take<char>(select_bytes);
        cub::DeviceRadixSort::SortKeys(nullptr, depth_sort_bytes, depth_in, depth_sorted,
                                      points, 32, 64, stream);
        depth_sort = a.take<char>(depth_sort_bytes);
        cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, DepthCounts(depth_sorted, {counts}),
                                      offsets, points, stream);
        scan = a.take<char>(scan_bytes);
    }
};

struct Binning {
    cub::DoubleBuffer<uint32_t> keys;
    cub::DoubleBuffer<uint32_t> ids;
    char* sort;
    size_t sort_bytes = 0;

    Binning(Arena& a, int count, int bits, cudaStream_t stream) {
        keys.d_buffers[0] = a.take<uint32_t>(count);
        keys.d_buffers[1] = a.take<uint32_t>(count);
        ids.d_buffers[0] = a.take<uint32_t>(count);
        ids.d_buffers[1] = a.take<uint32_t>(count);
        cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, keys, ids, count, 0, bits, stream);
        sort = a.take<char>(sort_bytes);
    }
};

__device__ uint32_t pack_rect(unsigned lower, unsigned upper) {
    return lower | (upper << 16);
}

__device__ float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ unsigned encode_halves(float first, float second) {
    __half2_raw raw = __floats2half2_rn(first, second);
    return unsigned(raw.x) | (unsigned(raw.y) << 16);
}

__device__ float2 decode_halves(unsigned word) {
    __half2_raw raw;
    raw.x = word & 65535u;
    raw.y = word >> 16;
    return __half22float2(__half2(raw));
}

constexpr unsigned full_precision = 0x7e00u;

struct Matrix4 {
    const float* data;
    int row_stride;
    int col_stride;

    __device__ float operator[](int index) const {
        return data[(index / 4) * row_stride + (index % 4) * col_stride];
    }
};

Matrix4 matrix(const float* data, bool transposed) {
    return transposed ? Matrix4{data, 1, 4} : Matrix4{data, 4, 1};
}

__device__ float3 transformPoint4x3(float3 p, Matrix4 m) {
    return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
}

__device__ float4 transformPoint4x4(float3 p, Matrix4 m) {
    float3 v = transformPoint4x3(p, m);
    return {v.x, v.y, v.z, m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15]};
}

__device__ float pixel_center(float ndc, int size) {
    float half = 0.5f * size;
    return fmaf(ndc, half, half - 0.5f);
}

struct WorldCovariance {
    float aa, ab, ac, bb, bc, cc;
};

__device__ WorldCovariance world_covariance(float3 scale, float4 rotation, float modifier) {
    float r = rotation.x, x = rotation.y, y = rotation.z, z = rotation.w;
    scale.x *= modifier;
    scale.y *= modifier;
    scale.z *= modifier;
    float3 a = {
        scale.x * (1.0f - 2.0f * (y * y + z * z)),
        scale.y * (2.0f * (x * y - r * z)),
        scale.z * (2.0f * (x * z + r * y)),
    };
    float3 b = {
        scale.x * (2.0f * (x * y + r * z)),
        scale.y * (1.0f - 2.0f * (x * x + z * z)),
        scale.z * (2.0f * (y * z - r * x)),
    };
    float3 c = {
        scale.x * (2.0f * (x * z - r * y)),
        scale.y * (2.0f * (y * z + r * x)),
        scale.z * (1.0f - 2.0f * (x * x + y * y)),
    };
    float aa = dot(a, a), ab = dot(a, b), ac = dot(a, c);
    float bb = dot(b, b), bc = dot(b, c), cc = dot(c, c);
    return {aa, ab, ac, bb, bc, cc};
}

__device__ float3 screen_covariance(
    WorldCovariance cov, float3 p_view, Matrix4 view,
    float focal_x, float focal_y, float tan_x, float tan_y)
{
    float inverse_z = __fdividef(1.0f, p_view.z);
    float limit_x = 1.3f * tan_x, limit_y = 1.3f * tan_y;
    float tx = fminf(limit_x, fmaxf(-limit_x, p_view.x * inverse_z));
    float ty = fminf(limit_y, fmaxf(-limit_y, p_view.y * inverse_z));
    float jx = focal_x * inverse_z, jy = focal_y * inverse_z;
    float jxz = -jx * tx, jyz = -jy * ty;
    float3 u = {
        view[0] * jx + view[2] * jxz,
        view[4] * jx + view[6] * jxz,
        view[8] * jx + view[10] * jxz,
    };
    float3 v = {
        view[1] * jy + view[2] * jyz,
        view[5] * jy + view[6] * jyz,
        view[9] * jy + view[10] * jyz,
    };
    float3 su = {dot(u, {cov.aa, cov.ab, cov.ac}), dot(u, {cov.ab, cov.bb, cov.bc}), dot(u, {cov.ac, cov.bc, cov.cc})};
    float3 sv = {dot(v, {cov.aa, cov.ab, cov.ac}), dot(v, {cov.ab, cov.bb, cov.bc}), dot(v, {cov.ac, cov.bc, cov.cc})};
    return make_float3(dot(su, u) + 0.3f, dot(sv, u), dot(sv, v) + 0.3f);
}

__global__ void prepare_anchors(int n, const float* scales, const float4* rotations,
                                WorldCovariance* covariances)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float3 scale = {scales[6 * i], scales[6 * i + 1], scales[6 * i + 2]};
    covariances[i] = world_covariance(scale, rotations[i], 1.0f);
}

__global__ void filter_anchors(
    int n, const float3* anchors, const WorldCovariance* covariances, Matrix4 view,
    Matrix4 proj, int width, int height, float tan_x, float tan_y, float focal_x,
    float focal_y, dim3 grid, bool* visible)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    visible[i] = false;
    float3 p = anchors[i];
    float3 p_view = transformPoint4x3(p, view);
    if (p_view.z <= 0.2f) return;

    float4 hom = transformPoint4x4(p, proj);
    float inv_w = __fdividef(1.0f, hom.w + 0.0000001f);
    float2 xy = {pixel_center(hom.x * inv_w, width), pixel_center(hom.y * inv_w, height)};
    float3 cov = screen_covariance(covariances[i], p_view, view, focal_x, focal_y, tan_x, tan_y);
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) return;
    float mid = 0.5f * (cov.x + cov.z);
    int radius = __float2int_ru(3.0f * sqrtf(mid + sqrtf(fmaxf(0.1f, mid * mid - det))));
    uint2 lo, hi;
    getRect(xy, radius, lo, hi, grid);
    visible[i] = lo.x < hi.x && lo.y < hi.y && radius > 0;
}

__device__ void project_point(
    int i, float3 p, float3 scale, float4 rotation, float opacity, float scale_modifier,
    Matrix4 view, Matrix4 proj, int width, int height, float tan_x,
    float tan_y, float focal_x, float focal_y, dim3 grid, Geometry geom, int* radii)
{
    radii[i] = 0;
    float3 p_view = transformPoint4x3(p, view);
    if (p_view.z <= 0.2f) return;

    float4 hom = transformPoint4x4(p, proj);
    float inv_w = __fdividef(1.0f, hom.w + 0.0000001f);
    float2 xy = {pixel_center(hom.x * inv_w, width), pixel_center(hom.y * inv_w, height)};

    float3 cov = screen_covariance(world_covariance(scale, rotation, scale_modifier),
                                   p_view, view, focal_x, focal_y, tan_x, tan_y);
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) return;
    float mid = 0.5f * (cov.x + cov.z);
    int radius = __float2int_ru(3.0f * sqrtf(mid + sqrtf(fmaxf(0.1f, mid * mid - det))));
    uint2 lo, hi;
    getRect(xy, radius, lo, hi, grid);
    if (lo.x >= hi.x || lo.y >= hi.y) return;
    radii[i] = radius;

    if (opacity < 1.0f / 255.0f) return;
    constexpr float log2_alpha_floor = -7.994353436858858f;
    float log2_opacity = __log2f(opacity);
    float cutoff = (log2_alpha_floor - log2_opacity) * 0.6931471805599453f - 0.002f;
    int x0 = int(lo.x) * 2, y0 = int(lo.y) * 4;
    int x1 = int(hi.x) * 2, y1 = int(hi.y) * 4;
    if (det > 0.0f && cov.x > 0.0f && cov.z > 0.0f) {
        // A warp covers an 8x4 cell. Use the alpha support to mask cells inside a tile.
        float dx = sqrtf(-2.0f * cutoff * cov.x) + 0.01f;
        float dy = sqrtf(-2.0f * cutoff * cov.z) + 0.01f;
        if (isfinite(dx) && isfinite(dy)) {
            x0 = max(x0, __float2int_rd((xy.x - dx) * 0.125f));
            x1 = min(x1, __float2int_rd((xy.x + dx) * 0.125f) + 1);
            y0 = max(y0, __float2int_rd((xy.y - dy) * 0.25f));
            y1 = min(y1, __float2int_rd((xy.y + dy) * 0.25f) + 1);
            if (x0 >= x1 || y0 >= y1) return;
            lo = make_uint2(x0 / 2, y0 / 4);
            hi = make_uint2((x1 + 1) / 2, (y1 + 3) / 4);
        }
    }

    float inv_det = 1.0f / det;
    geom.xy[i] = xy;
    uint2 packed = make_uint2(0, full_precision);
    if (det > 0.0f && cov.z > 0.0f && opacity <= 1.0f) {
        constexpr float exponent_scale = 0.8493218002880191f;
        float inv_y = rsqrtf(cov.z);
        float inv_root_det = rsqrtf(det);
        float u = exponent_scale * cov.z * inv_y * inv_root_det;
        float v = -exponent_scale * cov.y * inv_y * inv_root_det;
        float w = exponent_scale * inv_y;
        unsigned uv = encode_halves(u, v);
        unsigned wo = encode_halves(w, log2_opacity);
        float2 uv_error = decode_halves(uv);
        float2 wo_error = decode_halves(wo);
        float x_extent = sqrtf(-2.0f * cutoff * cov.x) + 8.01f;
        float y_extent = sqrtf(-2.0f * cutoff * cov.z) + 4.01f;
        float error = fabsf(uv_error.x - u) * x_extent
                    + (fabsf(uv_error.y - v) + fabsf(wo_error.x - w)) * y_extent;
        if (error < 0.006f && fabsf(wo_error.y - log2_opacity) < 0.001f) {
            packed = make_uint2(uv, wo);
        } else {
            geom.conic[i] = make_float4(u, v, w, log2_opacity);
        }
    } else {
        geom.conic[i] = make_float4(cov.z * inv_det, -cov.y * inv_det, cov.x * inv_det, opacity);
        geom.cutoff[i] = cutoff;
    }
    geom.compressed_conic[i] = packed;
    geom.depth_in[i] = (uint64_t(__float_as_uint(p_view.z)) << 32) | uint32_t(i);
    geom.bounds[i] = make_uint2(pack_rect(lo.x, hi.x), pack_rect(lo.y, hi.y));
    geom.cells[i] = make_uint2(pack_rect(x0, x1), pack_rect(y0, y1));
    geom.counts[i] = (hi.x - lo.x) * (hi.y - lo.y);
}

__global__ void project(
    int n, const float3* centers, const float3* scales,
    const float4* rotations, const float* opacities, float scale_modifier,
    Matrix4 view, Matrix4 proj, int width, int height, float tan_x,
    float tan_y, float focal_x, float focal_y, dim3 grid, Geometry geom, int* radii)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    geom.counts[i] = 0;
    geom.depth_in[i] = i;
    project_point(i, centers[i], scales[i], rotations[i], opacities[i], scale_modifier,
                  view, proj, width, height, tan_x, tan_y, focal_x, focal_y, grid, geom, radii);
}

__device__ float logistic(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

template<int FixedOffsets>
__global__ void project_neural(
    int n, int stride, const float3* centers, const float3* scales, const int* indices,
    const __half* covariances, const __half* colors, const __half* opacities, float modifier,
    Matrix4 view, Matrix4 proj, int width, int height, float tan_x,
    float tan_y, float focal_x, float focal_y, dim3 grid, Geometry geom, int* radii)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float opacity = __half2float(opacities[i]);
    geom.counts[i] = 0;
    geom.depth_in[i] = i;
    if (!(opacity > 0.0f)) {
        radii[i] = -1;
        return;
    }

    if constexpr (FixedOffsets > 0) stride = FixedOffsets;
    int row = i / stride;
    int anchor = indices ? indices[row] : row;
    float3 scale = scales[anchor];
    const __half* cov = covariances + 7 * i;
    scale.x *= logistic(__half2float(cov[0]));
    scale.y *= logistic(__half2float(cov[1]));
    scale.z *= logistic(__half2float(cov[2]));
    float4 rot = make_float4(__half2float(cov[3]), __half2float(cov[4]),
                             __half2float(cov[5]), __half2float(cov[6]));
    float norm_squared = rot.x * rot.x + rot.y * rot.y + rot.z * rot.z + rot.w * rot.w;
    float inv_norm = rsqrtf(fmaxf(norm_squared, 1.0e-24f));
    rot.x *= inv_norm;
    rot.y *= inv_norm;
    rot.z *= inv_norm;
    rot.w *= inv_norm;
    int off = i - row * stride;
    float activated_opacity;
    asm("tanh.approx.f32 %0, %1;" : "=f"(activated_opacity) : "f"(opacity));
    project_point(i, centers[anchor * stride + off], scale, rot, activated_opacity, modifier,
                  view, proj, width, height, tan_x, tan_y, focal_x, focal_y, grid, geom, radii);
    if (geom.counts[i] != 0) {
        const __half* rgb = colors + i * 3;
        geom.rgb[i] = make_uint2(encode_halves(logistic(__half2float(rgb[0])), logistic(__half2float(rgb[1]))),
                                 encode_halves(logistic(__half2float(rgb[2])), 0.0f));
    }
}

constexpr int hidden_channels = 32;
constexpr int decode_warps = 4;
constexpr int decode_rows = 64;

struct Head {
    const __half* weights;
    const __half* bias;
    __half* output;
    int channels;
};

struct HeadSet {
    Head values[3];
};

__global__ void decode_hidden(
    int n, const float3* anchors, const int* indices, const float* camera,
    const __half* base, const float4* direction, const float* appearance, HeadSet heads)
{
    using namespace nvcuda;
    int net = blockIdx.y;
    Head head = heads.values[net];
    int first_row = blockIdx.x * decode_rows;
    int warp = threadIdx.x / 32;
    int channel = threadIdx.x % 32;
    int col = net * hidden_channels + channel;
    float4 weight = direction[col];
    float appearance_bias = appearance && net == 2 ? appearance[channel] : 0.0f;
    __shared__ __align__(32) __half hidden[decode_rows * hidden_channels];
    __shared__ __align__(32) float result[decode_warps][16 * 16];

    for (int r = warp; r < decode_rows; r += decode_warps) {
        int row = first_row + r;
        if (row >= n) {
            hidden[r * hidden_channels + channel] = __float2half_rn(0.0f);
            continue;
        }
        int index = indices ? indices[row] : row;
        float dx, dy, dz, dist;
        if (channel == 0) {
            float3 p = anchors[index];
            dx = p.x - camera[0];
            dy = p.y - camera[1];
            dz = p.z - camera[2];
            dist = sqrtf(dx * dx + dy * dy + dz * dz);
            float inv_dist = 1.0f / dist;
            dx *= inv_dist;
            dy *= inv_dist;
            dz *= inv_dist;
        }
        dx = __shfl_sync(0xffffffffu, dx, 0);
        dy = __shfl_sync(0xffffffffu, dy, 0);
        dz = __shfl_sync(0xffffffffu, dz, 0);
        dist = __shfl_sync(0xffffffffu, dist, 0);
        float value = __half2float(base[index * 3 * hidden_channels + col]);
        value = fmaf(dx, weight.x, value);
        value = fmaf(dy, weight.y, value);
        value = fmaf(dz, weight.z, value);
        value = fmaf(dist, weight.w, value);
        value += appearance_bias;
        hidden[r * hidden_channels + channel] = __float2half_rn(value < 0.0f ? 0.0f : value);
    }
    __syncthreads();

    int out_tiles = (head.channels + 15) / 16;
    constexpr int row_tiles = decode_rows / 16;
    for (int tile = warp; tile < out_tiles * row_tiles; tile += decode_warps) {
        int x = (tile / row_tiles) * 16;
        int y = (tile % row_tiles) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int k = 0; k < hidden_channels; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> lhs;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> rhs;
            wmma::load_matrix_sync(lhs, hidden + y * hidden_channels + k, hidden_channels);
            wmma::load_matrix_sync(rhs, head.weights + x * hidden_channels + k, hidden_channels);
            wmma::mma_sync(acc, lhs, rhs, acc);
        }
        wmma::store_matrix_sync(result[warp], acc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int j = channel; j < 16 * 16; j += 32) {
            int out_y = first_row + y + j / 16;
            int out_x = x + j % 16;
            if (out_y < n && out_x < head.channels) {
                head.output[out_y * head.channels + out_x] =
                    __float2half_rn(result[warp][j] + __half2float(head.bias[out_x]));
            }
        }
        __syncwarp();
    }
}

template<bool CellMask>
__global__ void duplicate(int n, int tiles_x, Geometry geom,
                          uint32_t* __restrict__ keys, uint32_t* __restrict__ ids)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t id = uint32_t(geom.depth_sorted[i]);
    if (geom.counts[id] == 0) return;
    uint32_t pos = i == 0 ? 0 : geom.offsets[i - 1];
    uint2 rect = geom.bounds[id];
    unsigned x_start = rect.x & 65535u;
    unsigned x_end = rect.x >> 16;
    unsigned y_start = rect.y & 65535u;
    unsigned y_end = rect.y >> 16;
    uint2 cells;
    if constexpr (CellMask) cells = geom.cells[id];
    for (unsigned y = y_start; y < y_end; ++y) {
        unsigned row_mask;
        if constexpr (CellMask) {
            int y0 = max(int(cells.y & 65535u) - int(y * 4), 0);
            int y1 = min(int(cells.y >> 16) - int(y * 4), 4);
            row_mask = (1u << (2 * y1)) - (1u << (2 * y0));
        }
        for (unsigned x = x_start; x < x_end; ++x) {
            unsigned value = id;
            if constexpr (CellMask) {
                unsigned col_mask = ((cells.x & 65535u) <= x * 2 ? 0x55u : 0)
                                  | ((cells.x >> 16) >= x * 2 + 2 ? 0xaau : 0);
                value |= (row_mask & col_mask) << 24;
            }
            keys[pos] = y * tiles_x + x;
            ids[pos++] = value;
        }
    }
}

__global__ void identify_ranges(int n, const uint32_t* __restrict__ keys, uint2* __restrict__ ranges)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned tile = keys[i];
    if (i == 0) {
        ranges[tile].x = 0;
    } else {
        unsigned previous = keys[i - 1];
        if (previous != tile) {
            ranges[previous].y = i;
            ranges[tile].x = i;
        }
    }
    if (i == n - 1) ranges[tile].y = n;
}

constexpr int batch = 128;

template<bool CellMask>
__global__ void __launch_bounds__(BLOCK_SIZE) blend(
    int width, int height, Geometry geom, const uint32_t* __restrict__ ids,
    const float3* __restrict__ rgb, const float* __restrict__ background,
    float3* __restrict__ output)
{
    unsigned lane = threadIdx.x;
    unsigned warp = lane / 32;
    unsigned bit = 1u << warp;
    int x = int(blockIdx.x) * BLOCK_X + (warp % 2) * 8 + lane % 8;
    int y = int(blockIdx.y) * BLOCK_Y + (warp / 2) * 4 + (lane % 32) / 8;
    bool inside = x < width && y < height;
    bool done = !inside;
    uint2 range = geom.ranges[blockIdx.y * gridDim.x + blockIdx.x];
    __shared__ float2 positions[batch];
    __shared__ float4 conics[batch];
    __shared__ float4 colors[batch];
    __shared__ unsigned masks[batch];
    float t = 1.0f;
    float r = 0.0f, g = 0.0f, b = 0.0f;

    for (unsigned start = range.x; start < range.y; start += batch) {
        if (__syncthreads_count(done) == BLOCK_SIZE) break;
        unsigned count = min(unsigned(batch), range.y - start);
        if (lane < count) {
            unsigned id = ids[start + lane];
            if constexpr (CellMask) {
                masks[lane] = id >> 24;
                id &= 0x00ffffffu;
            }
            positions[lane] = geom.xy[id];
            uint2 packed = geom.compressed_conic[id];
            float4 conic;
            if (packed.y == full_precision) {
                conic = geom.conic[id];
            } else {
                float2 uv = decode_halves(packed.x), wo = decode_halves(packed.y);
                conic = make_float4(uv.x, uv.y, wo.x, wo.y);
            }
            conics[lane] = conic;
            float3 color;
            if (rgb) {
                color = rgb[id];
            } else {
                uint2 compressed = geom.rgb[id];
                float2 rg = decode_halves(compressed.x), ba = decode_halves(compressed.y);
                color = make_float3(rg.x, rg.y, ba.x);
            }
            colors[lane] = make_float4(color.x, color.y, color.z, conic.w > 0.0f ? geom.cutoff[id] : 0.0f);
        }
        __syncthreads();

        unsigned thread_in_warp = lane % 32;
        for (unsigned chunk = 0; chunk < count; chunk += 32) {
            if (!__any_sync(0xffffffffu, !done)) break;
            unsigned at = chunk + thread_in_warp;
            bool use = at < count;
            if constexpr (CellMask) use = use && (bit & masks[at]);
            unsigned accept = __ballot_sync(0xffffffffu, use);
            while (accept) {
                unsigned j = chunk + __ffs(accept) - 1;
                accept &= accept - 1;
                if (done) continue;
                float2 position = positions[j];
                float4 conic = conics[j];
                float dx = position.x - x, dy = position.y - y;
                float alpha;
                if (conic.w <= 0.0f) {
                    float u = fmaf(conic.y, dy, conic.x * dx);
                    float v = conic.z * dy;
                    float log_alpha = fmaf(-u, u, conic.w - v * v);
                    if (log_alpha < -7.994353436858858f) continue;
                    float exponential;
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(log_alpha));
                    alpha = fminf(0.99f, exponential);
                } else {
                    float power = -0.5f * (conic.x * dx * dx + conic.z * dy * dy) - conic.y * dx * dy;
                    if (power > 0.0f || power < colors[j].w) continue;
                    alpha = fminf(0.99f, conic.w * __expf(power));
                    if (alpha < 1.0f / 255.0f) continue;
                }
                float next = t * (1.0f - alpha);
                if (next < 0.0001f) {
                    done = true;
                    continue;
                }
                float4 color = colors[j];
                float weight = alpha * t;
                r = fmaf(color.x, weight, r);
                g = fmaf(color.y, weight, g);
                b = fmaf(color.z, weight, b);
                t = next;
            }
        }
    }
    if (inside) {
        output[y * width + x] = make_float3(
            r + t * background[0], g + t * background[1], b + t * background[2]);
    }
}

int key_bits(int tiles) {
    return 32 - __builtin_clz(unsigned(tiles > 1 ? tiles - 1 : 1));
}

} // namespace

extern "C" int scaffold_prepare_anchors(int points, const float* scales, const float4* rotations,
                                       WorldCovariance* covariances, cudaStream_t stream)
{
    if (!points) return cudaSuccess;
    prepare_anchors<<<(points + 255) / 256, 256, 0, stream>>>(points, scales, rotations, covariances);
    return cudaPeekAtLastError();
}

extern "C" int scaffold_filter_anchors(
    int points, int width, int height, float tan_x, float tan_y, const float3* anchors,
    const WorldCovariance* covariances, const float* view, const float* proj, bool* visible,
    cudaStream_t stream, int layout)
{
    if (!points) return cudaSuccess;
    dim3 grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y);
    filter_anchors<<<(points + 255) / 256, 256, 0, stream>>>(
        points, anchors, covariances, matrix(view, layout & 1), matrix(proj, layout & 2),
        width, height, tan_x, tan_y,
        width / (2.0f * tan_x), height / (2.0f * tan_y), grid, visible);
    return cudaPeekAtLastError();
}

extern "C" size_t scaffold_visibility_bytes(int anchors, cudaStream_t stream) {
    Arena a{nullptr};
    int* visible = a.take<int>(anchors);
    int* count = a.take<int>(1);
    size_t temp_bytes = 0;
    cub::DeviceSelect::Flagged(nullptr, temp_bytes, cub::CountingInputIterator<int>(0),
                              static_cast<const bool*>(nullptr), visible, count, anchors, stream);
    a.take<char>(temp_bytes);
    return a.bytes;
}

extern "C" int scaffold_select_visible(int anchors, const bool* mask, char* memory,
                                        int* count_host, cudaStream_t stream)
{
    Arena a{memory};
    int* visible = a.take<int>(anchors);
    int* count = a.take<int>(1);
    size_t temp_bytes = 0;
    auto input = cub::CountingInputIterator<int>(0);
    cub::DeviceSelect::Flagged(nullptr, temp_bytes, input, mask, visible, count, anchors, stream);
    char* temp = a.take<char>(temp_bytes);
    cudaError_t status = cub::DeviceSelect::Flagged(temp, temp_bytes, input, mask, visible,
                                                   count, anchors, stream);
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(count_host, count, sizeof(int), cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) return status;
    return cudaStreamSynchronize(stream);
}

extern "C" size_t scaffold_geometry_bytes(int points, int tiles, cudaStream_t stream) {
    Arena a{nullptr};
    Geometry geom(a, points, tiles, stream);
    return a.bytes;
}

extern "C" size_t scaffold_binning_bytes(int count, int tiles, cudaStream_t stream) {
    Arena a{nullptr};
    Binning bin(a, count, key_bits(tiles), stream);
    return a.bytes;
}

extern "C" int scaffold_project(
    int points, int width, int height, float tan_x, float tan_y, float scale_modifier,
    const float3* centers, const float3* scales, const float4* rotations,
    const float* opacity, const float* view, const float* proj,
    int* radii, char* memory, int* overlaps, cudaStream_t stream, int layout)
{
    dim3 grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y);
    Arena a{memory};
    Geometry geom(a, points, grid.x * grid.y, stream);
    project<<<(points + 255) / 256, 256, 0, stream>>>(
        points, centers, scales, rotations, opacity, scale_modifier, matrix(view, layout & 1), matrix(proj, layout & 2),
        width, height, tan_x, tan_y, width / (2.0f * tan_x), height / (2.0f * tan_y),
        grid, geom, radii);
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    status = cub::DeviceRadixSort::SortKeys(geom.depth_sort, geom.depth_sort_bytes,
                                           geom.depth_in, geom.depth_sorted, points, 32, 64, stream);
    if (status != cudaSuccess) return status;
    status = cub::DeviceScan::InclusiveSum(geom.scan, geom.scan_bytes,
                                          DepthCounts(geom.depth_sorted, {geom.counts}),
                                          geom.offsets, points, stream);
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(overlaps, geom.offsets + points - 1, sizeof(int),
                             cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) return status;
    return cudaStreamSynchronize(stream);
}

extern "C" int scaffold_decode(
    int n, int offsets, const float3* anchors, const int* indices, const float* camera,
    const __half* base, const float4* direction, const float* appearance,
    const __half* opacity_weight, const __half* cov_weight, const __half* color_weight,
    const __half* opacity_bias, const __half* cov_bias, const __half* color_bias,
    __half* opacity, __half* covariance, __half* color, cudaStream_t stream)
{
    HeadSet heads = {{
        {opacity_weight, opacity_bias, opacity, offsets},
        {cov_weight, cov_bias, covariance, offsets * 7},
        {color_weight, color_bias, color, offsets * 3},
    }};
    dim3 grid((n + decode_rows - 1) / decode_rows, 3);
    decode_hidden<<<grid, decode_warps * 32, 0, stream>>>(
        n, anchors, indices, camera, base, direction, appearance, heads);
    return cudaPeekAtLastError();
}

extern "C" int scaffold_project_neural(
    int points, int stride, int width, int height, float tan_x, float tan_y, float modifier,
    const float3* centers, const float3* scales, const int* indices,
    const __half* opacity, const __half* covariance, const __half* color,
    const float* view, const float* proj, int* radii, int* compact_radii,
    char* memory, int* host_counts, cudaStream_t stream, int layout)
{
    dim3 grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y);
    Arena a{memory};
    Geometry geom(a, points, grid.x * grid.y, stream);
    auto launch = [&](auto fixed_offsets) {
        project_neural<decltype(fixed_offsets)::value><<<(points + 127) / 128, 128, 0, stream>>>(
            points, stride, centers, scales, indices, covariance, color, opacity, modifier,
            matrix(view, layout & 1), matrix(proj, layout & 2), width, height, tan_x, tan_y,
            width / (2.0f * tan_x), height / (2.0f * tan_y), grid, geom, radii);
    };
    if (stride == 10) launch(std::integral_constant<int, 10>{});
    else launch(std::integral_constant<int, 0>{});
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    status = cub::DeviceSelect::If(geom.select, geom.select_bytes, radii, compact_radii,
                                   geom.active, points, HasOpacity{}, stream);
    if (status != cudaSuccess) return status;
    status = cub::DeviceRadixSort::SortKeys(geom.depth_sort, geom.depth_sort_bytes,
                                           geom.depth_in, geom.depth_sorted, points, 32, 64, stream);
    if (status != cudaSuccess) return status;
    status = cub::DeviceScan::InclusiveSum(geom.scan, geom.scan_bytes,
                                          DepthCounts(geom.depth_sorted, {geom.counts}),
                                          geom.offsets, points, stream);
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(host_counts, geom.offsets + points - 1, sizeof(int),
                             cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(host_counts + 1, geom.active, sizeof(int), cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) return status;
    return cudaStreamSynchronize(stream);
}

struct DecoderWeights {
    const float3* anchors;
    const float3* centers;
    const float3* scales;
    const __half* base;
    const float4* direction;
    const __half* weights[3];
    const __half* biases[3];
};

extern "C" int scaffold_prepare_frame(
    int anchors, int offsets, int width, int height, float tan_x, float tan_y, float modifier,
    const DecoderWeights* model, const bool* mask, const int* selected, const float* camera, const float* appearance,
    const float* view, const float* proj, int* radii, char* visibility, char* logits,
    char* geometry, int* counts, cudaStream_t stream, int matrix_layout)
{
    int n = anchors;
    const int* visible = selected;
    if (mask) {
        cudaError_t status = cudaError_t(scaffold_select_visible(n, mask, visibility, counts, stream));
        if (status != cudaSuccess) return status;
        n = counts[0];
        visible = reinterpret_cast<int*>(visibility);
    }
    int points = n * offsets;
    counts[2] = points;
    if (!points) {
        counts[0] = counts[1] = 0;
        return cudaSuccess;
    }
    Arena buffers{logits};
    __half* opacity = buffers.take<__half>(points);
    __half* covariance = buffers.take<__half>(points * 7);
    __half* color = buffers.take<__half>(points * 3);
    int* raw_radii = buffers.take<int>(points);
    cudaError_t status = cudaError_t(scaffold_decode(
        n, offsets, model->anchors, visible, camera, model->base, model->direction, appearance,
        model->weights[0], model->weights[1], model->weights[2], model->biases[0], model->biases[1], model->biases[2],
        opacity, covariance, color, stream));
    if (status != cudaSuccess) return status;
    return scaffold_project_neural(
        points, offsets, width, height, tan_x, tan_y, modifier, model->centers, model->scales, visible,
        opacity, covariance, color, view, proj, raw_radii, radii, geometry, counts, stream, matrix_layout);
}

extern "C" int scaffold_blend(
    int points, int overlaps, int width, int height, const float3* rgb,
    const float* background, float3* output, char* geometry, char* binning,
    cudaStream_t stream)
{
    dim3 grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y);
    int tiles = grid.x * grid.y;
    Arena a{geometry};
    Geometry geom(a, points, tiles, stream);
    cudaError_t status = cudaMemsetAsync(geom.ranges, 0, tiles * sizeof(uint2), stream);
    if (status != cudaSuccess) return status;
    const uint32_t* ids = nullptr;
    bool pack_cells = points <= (1 << 24);
    if (overlaps > 0) {
        Arena b{binning};
        int bits = key_bits(tiles);
        Binning bin(b, overlaps, bits, stream);
        if (pack_cells) {
            duplicate<true><<<(points + 255) / 256, 256, 0, stream>>>(
                points, grid.x, geom, bin.keys.Current(), bin.ids.Current());
        } else {
            duplicate<false><<<(points + 255) / 256, 256, 0, stream>>>(
                points, grid.x, geom, bin.keys.Current(), bin.ids.Current());
        }
        status = cub::DeviceRadixSort::SortPairs(bin.sort, bin.sort_bytes, bin.keys, bin.ids,
                                               overlaps, 0, bits, stream);
        if (status != cudaSuccess) return status;
        identify_ranges<<<(overlaps + 255) / 256, 256, 0, stream>>>(
            overlaps, bin.keys.Current(), geom.ranges);
        ids = bin.ids.Current();
    }
    if (pack_cells) {
        blend<true><<<grid, BLOCK_SIZE, 0, stream>>>(
            width, height, geom, ids, rgb, background, output);
    } else {
        blend<false><<<grid, BLOCK_SIZE, 0, stream>>>(
            width, height, geom, ids, rgb, background, output);
    }
    return cudaPeekAtLastError();
}

extern "C" const char* scaffold_error(int status) {
    return cudaGetErrorString(cudaError_t(status));
}
