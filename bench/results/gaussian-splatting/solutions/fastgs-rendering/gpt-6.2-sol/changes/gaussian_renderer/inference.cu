#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <climits>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <new>

#include "projection.cuh"
#include "tiling.cuh"
#include "spatial.cuh"

namespace {

constexpr int kWarpWidth = 8;
constexpr int kWarpHeight = 32 / kWarpWidth;
constexpr float kWarpOffsetX = 0.5f * (kWarpWidth - 1);
constexpr float kWarpOffsetY = 0.5f * (kWarpHeight - 1);
constexpr int kThreads = 128;
constexpr int kClusterSize = 64;
constexpr int kBatch = 256;
constexpr float kTransmittanceCutoff = 0.0078f;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLogAlphaMin = -7.99435344f;

struct Projected {
    float2 center;
    float2 extent;
    float4 conic;
    float4 color;
};

struct ModelGaussian {
    float4 position_opacity;
    float4 covariance_0;
    float4 covariance_1;
};

struct Workspace {
    int count;
    int device;
    ModelGaussian* geometry = nullptr;
    Cluster* clusters = nullptr;
    bool* cluster_active = nullptr;
    bool* centered = nullptr;
    ushort4* colors = nullptr;
    Projected* projected = nullptr;
    uint2* metadata = nullptr;
    unsigned* counts = nullptr;
    unsigned* offsets = nullptr;
    void* scan = nullptr;
    size_t scan_bytes = 0;
    unsigned* host_count = nullptr;

    void* keys_in = nullptr;
    void* keys_out = nullptr;
    unsigned* values_in = nullptr;
    unsigned* values_out = nullptr;
    int capacity = 0;
    void* sort = nullptr;
    size_t sort_bytes = 0;

    uint2* ranges = nullptr;
    int tiles = 0;
    cudaEvent_t ready = nullptr;
    cudaEvent_t counted = nullptr;
    cudaStream_t last_stream = nullptr;
};

template <class T>
cudaError_t reserve(T*& slot, size_t bytes, cudaStream_t stream)
{
    if (slot) {
        cudaError_t error = cudaFreeAsync(slot, stream);
        if (error != cudaSuccess)
            return error;
        slot = nullptr;
    }
    return bytes ? cudaMallocAsync(reinterpret_cast<void**>(&slot), bytes, stream) : cudaSuccess;
}

#define TRY(call) do { const cudaError_t error = (call); if (error != cudaSuccess) return error; } while (false)

__global__ void prepare_model(int count, const float3* xyz, const float* opacity,
                              const float3* scales, const float4* rotations, float modifier,
                              const int64_t* order, ModelGaussian* geometry)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int source = order[i];
    const float3 pos = xyz[source];
    const float3 scale = scales[source];
    const float alpha = opacity[source];
    const float cutoff = 2.0f * __logf(alpha * 255.0f);
    float covariance[6];
    compute_covariance(scale, modifier, rotations[source], covariance);
    const float extent = sqrtf(fmaxf(0.0f, cutoff))
        * fabsf(modifier) * fmaxf(scale.x, fmaxf(scale.y, scale.z));
    geometry[i] = {{pos.x, pos.y, pos.z, alpha},
                   {covariance[0], covariance[1], covariance[2], covariance[3]},
                   {covariance[4], covariance[5], cutoff, extent}};
}

__global__ void prepare_colors(int count, int bands, const float3* dc, const float3* sh,
                               const int64_t* order, ushort4* colors)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = bands + 1;
    const int point = i / stride;
    if (point >= count)
        return;
    const int k = i % stride;
    const int source = order[point];
    const float3 color = k ? sh[source * bands + k - 1] : dc[source];
    const int tile = point >> 5;
    const int offset = (tile * stride + k) * 32 + (point & 31);
    colors[offset] = {__half_as_ushort(__float2half_rn(color.x)),
                      __half_as_ushort(__float2half_rn(color.y)),
                      __half_as_ushort(__float2half_rn(color.z)), 0};
}

__device__ __forceinline__ float4 ellipse_coefficients(float4 log_conic)
{
    return {-2.0f * log_conic.x, -log_conic.y, -2.0f * log_conic.z, 0.0f};
}

__global__ void project(int count, int degree, int coefficients,
                        const ModelGaussian* model, const ushort4* colors, const bool* cluster_active,
                        const float* camera, int camera_stride, const bool* centered,
                        CameraMatrix view, CameraMatrix projection, int width, int height,
                        float tan_x, float tan_y, float focal_x, float focal_y, float mult,
                        float limit_x, float limit_y, float blur,
                        dim3 tiles, Projected* projected, uint2* metadata, unsigned* counts,
                        int* radii)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    radii[i] = 0;
    counts[i] = 0;
    if (!cluster_active[i / kClusterSize])
        return;
    const float4 source = model[i].position_opacity;
    const float alpha = source.w;
    if (alpha < 1.0f / 255.0f)
        return;

    const float3 pos = {source.x, source.y, source.z};
    const float depth = transform_coordinate(pos, view, 2);
    if (depth <= 0.2f)
        return;
    const float3 p_view = {transform_coordinate(pos, view, 0),
                           transform_coordinate(pos, view, 1), depth};
    float2 center;
    if (*centered) {
        const float inv_w = __frcp_rn(depth + 1.0e-7f);
        center = {fmaf(p_view.x * inv_w, focal_x, 0.5f * (width - 1)),
                  fmaf(p_view.y * inv_w, focal_y, 0.5f * (height - 1))};
    } else {
        const float inv_w = __frcp_rn(transform_coordinate(pos, projection, 3) + 1.0e-7f);
        center = {fmaf(transform_coordinate(pos, projection, 0) * inv_w, 0.5f * width, 0.5f * (width - 1)),
                  fmaf(transform_coordinate(pos, projection, 1) * inv_w, 0.5f * height, 0.5f * (height - 1))};
    }
    const float4 cov_1 = model[i].covariance_1;
    if (center.x < 0 || center.x >= width || center.y < 0 || center.y >= height) {
        // Bound the support conservatively before loading the full covariance.
        // The norm of the projection Jacobian row bounds the projected radius.
        const float world_extent = cov_1.w * __frcp_rn(depth);
        const float filter_extent = sqrtf(fmaxf(0.0f, cov_1.z)) * blur + 1.0f;
        const float margin_x = world_extent * limit_x + filter_extent;
        const float margin_y = world_extent * limit_y + filter_extent;
        if (center.x + margin_x < 0 || center.x - margin_x >= tiles.x * BLOCK_X
            || center.y + margin_y < 0 || center.y - margin_y >= tiles.y * BLOCK_Y)
            return;
    }
    const float4 cov_0 = model[i].covariance_0;
    const float covariance[6] = {cov_0.x, cov_0.y, cov_0.z, cov_0.w, cov_1.x, cov_1.y};
    const float3 cov = project_covariance(p_view, focal_x, focal_y, tan_x, tan_y,
                                         covariance, view);
    const float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f)
        return;
    const float inv_det = 1.0f / det;
    const float cutoff = cov_1.z;
    const float cutoff_log2 = cutoff * kLog2E;
    const float log_alpha = fmaf(cutoff, 0.5f * kLog2E, kLogAlphaMin);
    const float4 log_conic = {-0.5f * kLog2E * (cov.z * inv_det),
                              kLog2E * (cov.y * inv_det),
                             -0.5f * kLog2E * (cov.x * inv_det), log_alpha};
    const float4 conic = ellipse_coefficients(log_conic);
    const TileBounds bounds = bound_tiles(center, conic, mult * cutoff_log2, tiles);
    unsigned touched;
    unsigned footprint;
    if (tiles.x <= 256 && tiles.y <= 128 && bounds.end.x - bounds.first.x <= 4
        && bounds.end.y - bounds.first.y <= 4) {
        TileMask small{bounds.first};
        visit_tiles(center, conic, bounds, tiles, small);
        const unsigned origin = (bounds.first.y << 8) | bounds.first.x;
        const unsigned neighbors = bounds.first.x & 1 ? 0x2222u : 0x5555u;
        touched = __popc(small.bits) - __popc(small.bits & (small.bits >> 1) & neighbors);
        footprint = (small.bits << kTileOriginBits) | origin;
    } else {
        TileRowCounter large;
        visit_tiles(center, conic, bounds, tiles, large, true);
        touched = large.count;
        footprint = __float_as_uint(cutoff_log2) | kLargeTileFootprint;
    }
    if (!touched)
        return;

    const float3 rgb = compute_color(i, degree, coefficients, pos, camera, camera_stride, colors);
    const float mid = 0.5f * (cov.x + cov.z);
    const float root = sqrtf(fmaxf(0.1f, mid * mid - det));
    radii[i] = __float2int_ru(3.f * sqrtf(mid + root));
    const float2 extent = {sqrtf(fmaxf(0.0f, cutoff * cov.x)) * 1.001f + kWarpOffsetX + 0.01f,
                           sqrtf(fmaxf(0.0f, cutoff * cov.z)) * 1.001f + kWarpOffsetY + 0.01f};
    projected[i] = {center, extent, log_conic, {rgb.x, rgb.y, rgb.z, 0.0f}};
    metadata[i] = {__float_as_uint(depth), footprint};
    counts[i] = touched;
}

template <class Key>
__global__ void duplicate(int count, dim3 tiles, float mult, const Projected* projected,
                          const uint2* metadata, const unsigned* counts, const unsigned* offsets,
                          Key* keys, unsigned* values, unsigned capacity)
{
    if (offsets[count - 1] > capacity)
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || !counts[i])
        return;
    const unsigned offset = i ? offsets[i - 1] : 0;
    const uint2 meta = metadata[i];
    MacroTileWriter<Key> writer{keys, values, static_cast<unsigned>(i), offset, meta.x};
    if (!(meta.y & kLargeTileFootprint)) {
        const unsigned origin_x = meta.y & 255u;
        const unsigned origin_y = (meta.y & kTileOriginMask) >> 8;
        const unsigned macro_x = (tiles.x + 1) / 2;
        unsigned mask = meta.y >> kTileOriginBits;
        while (mask) {
            const unsigned position = __ffs(mask) - 1;
            mask &= mask - 1;
            const unsigned x = origin_x + (position & 3);
            const unsigned y = origin_y + (position >> 2);
            const unsigned adjacent = (x & 1) == 0 && (position & 3) != 3
                ? (mask & (2u << position)) : 0;
            mask ^= adjacent;
            const unsigned membership = (1u << (x & 1)) | (adjacent ? 2u : 0u);
            writer.write(y * macro_x + (x >> 1), membership);
        }
    } else {
        const Projected& p = projected[i];
        const float cutoff = __uint_as_float(meta.y & ~kLargeTileFootprint);
        const float4 conic = ellipse_coefficients(p.conic);
        visit_tiles(p.center, conic, bound_tiles(p.center, conic, mult * cutoff, tiles),
                    tiles, writer, true);
    }
}

template <class Key>
__global__ void find_ranges(int size, const Key* keys, uint2* ranges)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size)
        return;
    constexpr int bits = sizeof(Key) == sizeof(unsigned) ? kDepthBits : 32;
    const unsigned tile = keys[i] >> bits;
    if (!i)
        ranges[tile].x = 0;
    else {
        const unsigned previous = keys[i - 1] >> bits;
        if (previous != tile) {
            ranges[previous].y = i;
            ranges[tile].x = i;
        }
    }
    if (i == size - 1)
        ranges[tile].y = size;
}

template <class Key>
void emit_tiles(Workspace& w, dim3 grid, float mult, cudaStream_t stream)
{
    duplicate<<<(w.count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        w.count, grid, mult, w.projected, w.metadata, w.counts, w.offsets,
        static_cast<Key*>(w.keys_in), w.values_in, w.capacity);
}

template <class Key>
cudaError_t sort_tiles(Workspace& w, int size, int tile_bits, unsigned*& values, cudaStream_t stream)
{
    cub::DoubleBuffer<Key> key_buffers(static_cast<Key*>(w.keys_in), static_cast<Key*>(w.keys_out));
    cub::DoubleBuffer<unsigned> value_buffers(w.values_in, w.values_out);
    constexpr int depth_bits = sizeof(Key) == sizeof(unsigned) ? kDepthBits : 32;
    TRY(cub::DeviceRadixSort::SortPairs(w.sort, w.sort_bytes, key_buffers, value_buffers,
                                       size, 0, depth_bits + tile_bits, stream));
    find_ranges<<<(size + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        size, key_buffers.Current(), w.ranges);
    values = value_buffers.Current();
    return cudaSuccess;
}

__device__ __forceinline__ float fast_exp2(float x)
{
    float result;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}

__global__ void __launch_bounds__(BLOCK_SIZE) blend(
    int width, int height, const uint2* __restrict__ ranges, const unsigned* __restrict__ indices,
    const Projected* __restrict__ projected, const float* __restrict__ background,
    float* __restrict__ out)
{
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int warp_x = blockIdx.x * BLOCK_X + (warp % (BLOCK_X / kWarpWidth)) * kWarpWidth;
    const int warp_y = blockIdx.y * BLOCK_Y + (warp / (BLOCK_X / kWarpWidth)) * kWarpHeight;
    const int x = warp_x + lane % kWarpWidth;
    const int y = warp_y + lane / kWarpWidth;
    const int rank = warp * 32 + lane;
    const bool inside = x < width && y < height;
    const unsigned macro_x = (gridDim.x + 1) / 2;
    const uint2 range = ranges[blockIdx.y * macro_x + (blockIdx.x >> 1)];
    const unsigned membership = 1u << (kMembershipShift + (blockIdx.x & 1));

    __shared__ float4 geometry[kBatch];
    __shared__ float4 conics[kBatch];
    __shared__ float4 colors[kBatch];

    bool done = !inside;
    float t = 1.0f;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    for (unsigned offset = range.x; offset < range.y; offset += kBatch) {
        if (__syncthreads_and(done))
            break;
        if (rank < kBatch && offset + rank < range.y) {
            const unsigned item = indices[offset + rank];
            if (!(item & membership)) {
                geometry[rank] = {0.0f, 0.0f, -1.0f, -1.0f};
            } else {
                const Projected& p = projected[item & kGaussianIndexMask];
                geometry[rank] = {p.center.x, p.center.y, p.extent.x, p.extent.y};
                conics[rank] = p.conic;
                colors[rank] = p.color;
            }
        }
        __syncthreads();

        const int batch = min(static_cast<unsigned>(kBatch), range.y - offset);
        for (int first = 0; first < batch; first += 32) {
            if (__all_sync(0xffffffff, done))
                break;

            const float4 geom = geometry[first + lane];
            const bool overlaps = first + lane < batch
                && fabsf(geom.x - (warp_x + kWarpOffsetX)) <= geom.z
                && fabsf(geom.y - (warp_y + kWarpOffsetY)) <= geom.w;
            unsigned selected = __ballot_sync(0xffffffff, overlaps);
            while (selected) {
                const int j = first + __ffs(selected) - 1;
                selected &= selected - 1;

                if (done)
                    continue;
                const float4 center = geometry[j];
                const float4 conic = conics[j];
                const float dx = center.x - x;
                const float dy = center.y - y;
                const float exponent = conic.w + fminf(
                    0.0f, fmaf(fmaf(conic.y, dy, conic.x * dx), dx, (conic.z * dy) * dy));
                if (exponent < kLogAlphaMin)
                    continue;
                const float alpha = fminf(0.99f, fast_exp2(exponent));
                const float next_t = t * (1.0f - alpha);
                if (next_t < 0.0001f) {
                    done = true;
                    continue;
                }
                const float4 color = colors[j];
                const float weight = alpha * t;
                r = fmaf(color.x, weight, r);
                g = fmaf(color.y, weight, g);
                b = fmaf(color.z, weight, b);
                t = next_t;
                done = next_t < kTransmittanceCutoff;
            }
        }
    }
    if (inside) {
        const int id = y * width + x;
        const int pixels = width * height;
        out[id] = r + t * background[0];
        out[id + pixels] = g + t * background[1];
        out[id + 2 * pixels] = b + t * background[2];
    }
}

cudaError_t initialize(Workspace& w, const float* xyz, const float* opacity,
                       const float* dc, const float* sh, int coefficients,
                       const float* scales, const float* rotations, float modifier,
                       const int64_t* order, cudaStream_t stream)
{
    w.last_stream = stream;
    TRY(cudaEventCreateWithFlags(&w.ready, cudaEventDisableTiming));
    TRY(cudaEventCreateWithFlags(&w.counted, cudaEventDisableTiming));
    TRY(cudaMallocHost(&w.host_count, sizeof(unsigned)));
    TRY(reserve(w.geometry, w.count * sizeof(ModelGaussian), stream));
    const int clusters = (w.count + kClusterSize - 1) / kClusterSize;
    TRY(reserve(w.clusters, clusters * sizeof(Cluster), stream));
    TRY(reserve(w.cluster_active, clusters * sizeof(bool), stream));
    TRY(reserve(w.centered, sizeof(bool), stream));
    const int padded = (w.count + 31) / 32 * 32;
    TRY(reserve(w.colors, padded * (coefficients + 1) * sizeof(ushort4), stream));
    TRY(reserve(w.projected, w.count * sizeof(Projected), stream));
    TRY(reserve(w.metadata, w.count * sizeof(uint2), stream));
    TRY(reserve(w.counts, w.count * sizeof(unsigned), stream));
    TRY(reserve(w.offsets, w.count * sizeof(unsigned), stream));

    if (w.count) {
        TRY(cub::DeviceScan::InclusiveSum(nullptr, w.scan_bytes, w.counts, w.offsets, w.count, stream));
        TRY(reserve(w.scan, w.scan_bytes, stream));
        prepare_model<<<(w.count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            w.count, reinterpret_cast<const float3*>(xyz), opacity,
            reinterpret_cast<const float3*>(scales), reinterpret_cast<const float4*>(rotations),
            modifier, order, w.geometry);
        build_clusters<kClusterSize><<<clusters, kClusterSize, 0, stream>>>(
            w.count, w.geometry, w.clusters);
        const int work = w.count * (coefficients + 1);
        prepare_colors<<<(work + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            w.count, coefficients, reinterpret_cast<const float3*>(dc),
            reinterpret_cast<const float3*>(sh), order, w.colors);
        TRY(cudaPeekAtLastError());
    }
    return cudaEventRecord(w.ready, stream);
}

void destroy(Workspace* w)
{
    if (!w)
        return;
    int previous_device = w->device;
    cudaGetDevice(&previous_device);
    cudaSetDevice(w->device);
    if (w->ready)
        cudaEventSynchronize(w->ready);
    cudaStream_t stream = w->last_stream;
    reserve(w->geometry, 0, stream);
    reserve(w->clusters, 0, stream);
    reserve(w->cluster_active, 0, stream);
    reserve(w->centered, 0, stream);
    reserve(w->colors, 0, stream);
    reserve(w->projected, 0, stream);
    reserve(w->metadata, 0, stream);
    reserve(w->counts, 0, stream);
    reserve(w->offsets, 0, stream);
    reserve(w->scan, 0, stream);
    reserve(w->keys_in, 0, stream);
    reserve(w->keys_out, 0, stream);
    reserve(w->values_in, 0, stream);
    reserve(w->values_out, 0, stream);
    reserve(w->sort, 0, stream);
    reserve(w->ranges, 0, stream);
    if (w->host_count)
        cudaFreeHost(w->host_count);
    if (w->ready)
        cudaEventDestroy(w->ready);
    if (w->counted)
        cudaEventDestroy(w->counted);
    cudaSetDevice(previous_device);
    delete w;
}

}  // namespace

extern "C" int fastgs_create(void** result, int count, const float* xyz, const float* dc,
                                    const float* sh, const float* scales, const float* rotations,
                                    float modifier, cudaStream_t stream, const float* opacity,
                                    int coefficients, const int64_t* order)
{
    int device;
    TRY(cudaGetDevice(&device));
    auto* w = new (std::nothrow) Workspace{count, device};
    if (!w)
        return cudaErrorMemoryAllocation;
    const cudaError_t error = initialize(*w, xyz, opacity, dc, sh, coefficients,
                                          scales, rotations, modifier, order, stream);
    if (error != cudaSuccess) {
        destroy(w);
        return error;
    }
    *result = w;
    return cudaSuccess;
}

extern "C" void fastgs_destroy(void* ptr)
{
    destroy(static_cast<Workspace*>(ptr));
}

extern "C" const char* fastgs_error(int code)
{
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

extern "C" int fastgs_render(void* ptr, int width, int height, float tan_x, float tan_y,
                              int degree, int coefficients, float mult,
                              const float* view, const float* projection, const float* camera,
                              const float* background, float* out, int* radii, cudaStream_t stream,
                              int view_rows, int view_cols, int projection_rows, int projection_cols,
                              int camera_stride)
{
    auto& w = *static_cast<Workspace*>(ptr);
    if (stream != w.last_stream) {
        TRY(cudaStreamWaitEvent(stream, w.ready));
        w.last_stream = stream;
    }
    const dim3 grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y);
    const int tiles = ((grid.x + 1) / 2) * grid.y;
    const CameraMatrix camera_view{view, view_rows, view_cols};
    const CameraMatrix camera_project{projection, projection_rows, projection_cols};
    if (tiles > w.tiles) {
        TRY(reserve(w.ranges, tiles * sizeof(uint2), stream));
        w.tiles = tiles;
    }

    const int tile_bits = 32 - __builtin_clz(tiles - (tiles > 1));
    const bool compact = tile_bits + kDepthBits <= 32;
    unsigned* values = nullptr;
    int size = 0;
    if (w.count) {
        const int blocks = (w.count + kThreads - 1) / kThreads;
        const float focal_x = width / (2.0f * tan_x);
        const float focal_y = height / (2.0f * tan_y);
        const float expand_x = 1.3f * tan_x, expand_y = 1.3f * tan_y;
        const float safety = 1.002f * std::sqrt(mult);
        const int clusters = (w.count + kClusterSize - 1) / kClusterSize;
        cull_clusters<<<(clusters + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            clusters, w.clusters, camera_view, camera_project, 1.0f / tan_x, 1.0f / tan_y,
            safety * std::sqrt(1.0f + expand_x * expand_x) / tan_x,
            safety * std::sqrt(1.0f + expand_y * expand_y) / tan_y, std::sqrt(0.3f) * safety,
            width, height, grid, w.cluster_active, w.centered);
        project<<<blocks, kThreads, 0, stream>>>(
            w.count, degree, coefficients, w.geometry, w.colors, w.cluster_active,
            camera, camera_stride, w.centered, camera_view, camera_project,
            width, height, tan_x, tan_y, focal_x, focal_y, mult,
            focal_x * safety * std::sqrt(1.0f + expand_x * expand_x),
            focal_y * safety * std::sqrt(1.0f + expand_y * expand_y), std::sqrt(0.3f) * safety,
            grid, w.projected, w.metadata, w.counts, radii);
        TRY(cub::DeviceScan::InclusiveSum(w.scan, w.scan_bytes, w.counts, w.offsets, w.count, stream));
        TRY(cudaMemcpyAsync(w.host_count, w.offsets + w.count - 1, sizeof(unsigned),
                            cudaMemcpyDeviceToHost, stream));
        TRY(cudaEventRecord(w.counted, stream));
        if (w.capacity) {
            // Start emission before the host needs the final pair count.
            if (compact)
                emit_tiles<unsigned>(w, grid, mult, stream);
            else
                emit_tiles<uint64_t>(w, grid, mult, stream);
        }
        TRY(cudaMemsetAsync(w.ranges, 0, tiles * sizeof(uint2), stream));
        TRY(cudaEventSynchronize(w.counted));
        size = *w.host_count;
        if (size < 0)
            return cudaErrorInvalidValue;

        if (size > w.capacity) {
            const int64_t slack = static_cast<int64_t>(size) + size / 4;
            const int capacity = static_cast<int>(std::min<int64_t>(
                INT_MAX, (slack + 65535) / 65536 * 65536));
            TRY(reserve(w.keys_in, capacity * sizeof(uint64_t), stream));
            TRY(reserve(w.keys_out, capacity * sizeof(uint64_t), stream));
            TRY(reserve(w.values_in, capacity * sizeof(unsigned), stream));
            TRY(reserve(w.values_out, capacity * sizeof(unsigned), stream));
            cub::DoubleBuffer<uint64_t> keys(static_cast<uint64_t*>(w.keys_in),
                                              static_cast<uint64_t*>(w.keys_out));
            cub::DoubleBuffer<unsigned> indices(w.values_in, w.values_out);
            TRY(cub::DeviceRadixSort::SortPairs(nullptr, w.sort_bytes, keys, indices,
                                               capacity, 0, 64, stream));
            TRY(reserve(w.sort, w.sort_bytes, stream));
            w.capacity = capacity;
            if (compact)
                emit_tiles<unsigned>(w, grid, mult, stream);
            else
                emit_tiles<uint64_t>(w, grid, mult, stream);
        }
        if (size) {
            if (compact)
                TRY(sort_tiles<unsigned>(w, size, tile_bits, values, stream));
            else
                TRY(sort_tiles<uint64_t>(w, size, tile_bits, values, stream));
        }
    } else {
        TRY(cudaMemsetAsync(w.ranges, 0, tiles * sizeof(uint2), stream));
    }

    blend<<<grid, dim3(32, BLOCK_SIZE / 32), 0, stream>>>(
        width, height, w.ranges, values, w.projected, background, out);
    TRY(cudaPeekAtLastError());
    return cudaEventRecord(w.ready, stream);
}
