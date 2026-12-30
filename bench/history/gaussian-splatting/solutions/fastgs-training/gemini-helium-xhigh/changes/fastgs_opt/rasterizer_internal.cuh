#pragma once
#include "kernels_common.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace fgs {

inline uint32_t getHigherMsb(uint32_t n) {
    uint32_t msb = 0;
    while ((1u << msb) < n) ++msb;
    return msb;
}

template<typename T>
inline void obtain(char*& chunk, T*& ptr, size_t count, size_t alignment = 128) {
    uintptr_t addr = (reinterpret_cast<uintptr_t>(chunk) + alignment - 1) & ~(alignment - 1);
    ptr = reinterpret_cast<T*>(addr);
    chunk = reinterpret_cast<char*>(ptr + count);
}

struct DeviceWorkspace {
    void* ptr = nullptr;
    size_t cap = 0;
    void ensure(size_t bytes) {
        if (bytes > cap) {
            if (ptr) cudaFree(ptr);
            size_t new_cap = std::max(bytes, cap + cap / 2);
            new_cap = (new_cap + 4095) & ~size_t(4095);
            if (cudaMalloc(&ptr, new_cap) != cudaSuccess) {
                throw std::runtime_error("fastgs_opt cudaMalloc failed");
            }
            cap = new_cap;
        }
    }
    ~DeviceWorkspace() {
        if (ptr) cudaFree(ptr);
    }
};

struct CachedPtrs {
    // GeomState
    float2* means2D = nullptr;
    float* cov3D = nullptr;
    float4* conic_opacity = nullptr;
    float4* rgb4 = nullptr;
    uint8_t* clamped = nullptr;
    // ImageState
    uint2* ranges = nullptr;
    uint32_t* n_contrib = nullptr;
    uint32_t* max_contrib = nullptr;
    float4* pixel_color_T = nullptr;
    uint32_t* bucket_offsets = nullptr;
    // BinningState
    uint32_t* point_list = nullptr;
    // SampleState
    uint32_t* bucket_to_tile = nullptr;
    uint2* tar_h4 = nullptr;
};

struct RasterStateCache {
    DeviceWorkspace geom_ws;
    DeviceWorkspace img_ws;
    DeviceWorkspace bin_ws;
    DeviceWorkspace sample_ws;
    DeviceWorkspace bwd_ws;
    DeviceWorkspace dl4_ws;
    DeviceWorkspace ssim_ws;
    CachedPtrs ptrs;
    int* h_pinned_int = nullptr;
    int last_P = 0;
    int last_R = 0;
    int last_B = 0;
    int last_W = 0;
    int last_H = 0;
    bool last_u32 = false;
    int last_depth_bits = 0;
    int last_W_full = 0;
    int last_H_full = 0;

    void ensure_pinned() {
        if (!h_pinned_int) {
            cudaMallocHost(&h_pinned_int, 4 * sizeof(int));
        }
    }
    ~RasterStateCache() {
        if (h_pinned_int) cudaFreeHost(h_pinned_int);
    }
};

extern RasterStateCache g_cache;

__forceinline__ __device__ uint2 pack_h4(float x, float y, float z, float w) {
    __half2 h0 = __floats2half2_rn(x, y);
    __half2 h1 = __floats2half2_rn(z, w);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

__forceinline__ __device__ float4 unpack_h4(uint2 u) {
    __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

size_t cub_scan_u32_bytes(int N);
void cub_scan_u32(void* ws, size_t ws_bytes, const uint32_t* in, uint32_t* out, int N, cudaStream_t stream);
size_t cub_sort_u32_bytes(int R);
void cub_sort_u32(void* ws, size_t ws_bytes, const uint32_t* ku, uint32_t* ks, const uint32_t* vu, uint32_t* vs, int R, int end_bit, cudaStream_t stream);
size_t cub_sort_u64_bytes(int R);
void cub_sort_u64(void* ws, size_t ws_bytes, const uint64_t* ku, uint64_t* ks, const uint32_t* vu, uint32_t* vs, int R, int end_bit, cudaStream_t stream);

void launch_bwd_prep(
    int degree, int P,
    const float* means3D, const int* radii, const float* cov3Ds,
    const float* dc, const float* shs_soa, const uint8_t* clamped,
    const float* raw_scales, float scale_modifier,
    const float* raw_rotations, const float* raw_opacities,
    const float* viewmatrix, const float* projmatrix, const float3* campos,
    float focal_x, float focal_y, float tan_fovx, float tan_fovy,
    const float4* dL_dmean2D, const float* dL_dconic3,
    const float* dL_dopacity, const float* dL_dcolors, const uint8_t* touched_flag,
    float* g_mean3D, float* g_dc, float* g_sh_soa,
    float* g_raw_opacity, float* g_raw_scale, float* g_raw_rot,
    bool accum, bool update_stats,
    float* max_radii2D, float* grad_accum, float* grad_accum_abs, float* denom,
    cudaStream_t stream);

} // namespace fgs
