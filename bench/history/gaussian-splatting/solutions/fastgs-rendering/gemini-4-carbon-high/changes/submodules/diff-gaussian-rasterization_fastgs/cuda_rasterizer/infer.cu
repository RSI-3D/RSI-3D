#include "infer.h"
#include "config.h"
#include "auxiliary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>

#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include <algorithm>
#include <cstdint>

namespace {

uint32_t getHigherMsbInfer(uint32_t n)
{
    uint32_t msb = sizeof(n) * 4;
    uint32_t step = msb;
    while (step > 1)
    {
        step /= 2;
        if (n >> msb)
            msb += step;
        else
            msb -= step;
    }
    if (n >> msb)
        msb++;
    return msb;
}

__device__ __forceinline__ float ndc2PixFast(float v, int S)
{
    return ((v + 1.0f) * static_cast<float>(S) - 1.0f) * 0.5f;
}

struct InferWorkspace {
    int device_id = -1;
    size_t cap_P = 0;
    size_t cap_tiles = 0;
    size_t cap_rendered = 0;
    size_t cap_scan_bytes = 0;
    size_t cap_sort_bytes = 0;

    torch::Tensor geom_buf;
    torch::Tensor tile_buf;
    torch::Tensor binning_buf;
    torch::Tensor scan_buf;
    torch::Tensor sort_buf;

    uint32_t* tiles_touched = nullptr;
    uint32_t* point_offsets = nullptr;
    float* depths = nullptr;
    uint32_t* rect_codes = nullptr;
    float4* splat_a = nullptr; // {xy.x, xy.y, conic.x, conic.y}
    float4* splat_b = nullptr; // {conic.z, opacity, rx, ry}
    float4* splat_c = nullptr; // {rgb.x, rgb.y, rgb.z, p_min}

    uint2* ranges = nullptr;

    uint64_t* keys64_unsorted = nullptr;
    uint64_t* keys64_sorted = nullptr;
    uint32_t* keys32_unsorted = nullptr;
    uint32_t* keys32_sorted = nullptr;
    uint32_t* vals_unsorted = nullptr;
    uint32_t* vals_sorted = nullptr;

    uint32_t* h_num_rendered = nullptr;
    cudaEvent_t d2h_event = nullptr;

    template <typename T>
    static void carve(char*& ptr, T*& out, size_t count) {
        uintptr_t p = (reinterpret_cast<uintptr_t>(ptr) + 127u) & ~uintptr_t(127u);
        out = reinterpret_cast<T*>(p);
        ptr = reinterpret_cast<char*>(out + count);
    }

    void ensure_host() {
        if (h_num_rendered == nullptr) {
            cudaHostAlloc(reinterpret_cast<void**>(&h_num_rendered), sizeof(uint32_t), cudaHostAllocDefault);
        }
        if (d2h_event == nullptr) {
            cudaEventCreateWithFlags(&d2h_event, cudaEventDisableTiming);
        }
    }

    void ensure_device(int dev) {
        if (device_id != dev) {
            device_id = dev;
            cap_P = 0;
            cap_tiles = 0;
            cap_rendered = 0;
            cap_scan_bytes = 0;
            cap_sort_bytes = 0;
            if (d2h_event != nullptr) {
                cudaEventDestroy(d2h_event);
                d2h_event = nullptr;
            }
        }
        ensure_host();
    }

    void ensure_geom(size_t P) {
        if (P <= cap_P) return;
        size_t new_P = std::max(P, size_t(1024));
        auto layout = [&](char*& p) {
            carve(p, tiles_touched, new_P);
            carve(p, point_offsets, new_P);
            carve(p, depths, new_P);
            carve(p, rect_codes, new_P);
            carve(p, splat_a, new_P);
            carve(p, splat_b, new_P);
            carve(p, splat_c, new_P);
        };
        char* sizing = nullptr;
        layout(sizing);
        size_t total_bytes = reinterpret_cast<size_t>(sizing) + 256;

        auto opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA, device_id);
        geom_buf = torch::empty({static_cast<int64_t>(total_bytes)}, opts);
        char* base = reinterpret_cast<char*>(geom_buf.data_ptr());
        layout(base);
        cap_P = new_P;
    }

    void ensure_tiles(size_t num_tiles) {
        if (num_tiles <= cap_tiles) return;
        size_t new_tiles = std::max(num_tiles, size_t(16384));
        auto opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA, device_id);
        tile_buf = torch::empty({static_cast<int64_t>(new_tiles * sizeof(uint2) + 256)}, opts);
        char* base = reinterpret_cast<char*>(tile_buf.data_ptr());
        carve(base, ranges, new_tiles);
        cap_tiles = new_tiles;
    }

    void ensure_scan(size_t scan_bytes) {
        if (scan_bytes <= cap_scan_bytes) return;
        size_t new_bytes = std::max(scan_bytes, size_t(65536));
        auto opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA, device_id);
        scan_buf = torch::empty({static_cast<int64_t>(new_bytes)}, opts);
        cap_scan_bytes = new_bytes;
    }

    void ensure_binning(size_t num_rendered) {
        if (num_rendered <= cap_rendered) return;
        size_t new_R = std::max({num_rendered + (num_rendered >> 1), cap_P * 6, size_t(2 * 1024 * 1024)});
        auto layout = [&](char*& p) {
            carve(p, keys64_unsorted, new_R);
            carve(p, keys64_sorted, new_R);
            carve(p, vals_unsorted, new_R);
            carve(p, vals_sorted, new_R);
        };
        char* sizing = nullptr;
        layout(sizing);
        size_t total_bytes = reinterpret_cast<size_t>(sizing) + 256;

        auto opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA, device_id);
        binning_buf = torch::empty({static_cast<int64_t>(total_bytes)}, opts);
        char* base = reinterpret_cast<char*>(binning_buf.data_ptr());
        layout(base);
        keys32_unsorted = reinterpret_cast<uint32_t*>(keys64_unsorted);
        keys32_sorted = reinterpret_cast<uint32_t*>(keys64_sorted);
        cap_rendered = new_R;
    }

    void ensure_sort(size_t sort_bytes) {
        if (sort_bytes <= cap_sort_bytes) return;
        size_t new_bytes = std::max(sort_bytes + (sort_bytes >> 2), size_t(4 * 1024 * 1024));
        auto opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA, device_id);
        sort_buf = torch::empty({static_cast<int64_t>(new_bytes)}, opts);
        cap_sort_bytes = new_bytes;
    }
};

static InferWorkspace g_ws;

__global__ void computeMortonCodesKernel(
    const int P,
    const float* __restrict__ normed_xyz,
    int64_t* __restrict__ codes)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    float nx = normed_xyz[3 * idx + 0];
    float ny = normed_xyz[3 * idx + 1];
    float nz = normed_xyz[3 * idx + 2];

    uint32_t ix = static_cast<uint32_t>(min(2097151.0f, max(0.0f, nx * 2097151.0f)));
    uint32_t iy = static_cast<uint32_t>(min(2097151.0f, max(0.0f, ny * 2097151.0f)));
    uint32_t iz = static_cast<uint32_t>(min(2097151.0f, max(0.0f, nz * 2097151.0f)));

    uint64_t code = 0ULL;
    #pragma unroll
    for (int b = 0; b < 21; ++b) {
        code |= (static_cast<uint64_t>((ix >> b) & 1u) << (3 * b))
              | (static_cast<uint64_t>((iy >> b) & 1u) << (3 * b + 1))
              | (static_cast<uint64_t>((iz >> b) & 1u) << (3 * b + 2));
    }
    codes[idx] = static_cast<int64_t>(code);
}

__global__ void precomputeCov3DKernel(
    const int P,
    const glm::vec3* __restrict__ scales,
    const glm::vec4* __restrict__ rotations,
    float4* __restrict__ cov3d_a,
    float2* __restrict__ cov3d_b)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    glm::vec3 scale = scales[idx];
    glm::vec4 q = rotations[idx];

    glm::mat3 S = glm::mat3(1.0f);
    S[0][0] = scale.x;
    S[1][1] = scale.y;
    S[2][2] = scale.z;

    float r = q.x;
    float x = q.y;
    float y = q.z;
    float z = q.w;

    glm::mat3 R = glm::mat3(
        1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
        2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
        2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
    );

    glm::mat3 M = S * R;
    glm::mat3 Sigma = glm::transpose(M) * M;

    cov3d_a[idx] = { Sigma[0][0], Sigma[0][1], Sigma[0][2], Sigma[1][1] };
    cov3d_b[idx] = { Sigma[1][2], Sigma[2][2] };
}

__device__ __forceinline__ float3 computeCov2DFromView(
    float3 t,
    float focal_x,
    float focal_y,
    float tan_fovx,
    float tan_fovy,
    const float* cov3D,
    const float* viewmatrix)
{
    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    const float txtz = t.x / t.z;
    const float tytz = t.y / t.z;
    t.x = min(limx, max(-limx, txtz)) * t.z;
    t.y = min(limy, max(-limy, tytz)) * t.z;

    glm::mat3 J = glm::mat3(
        focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
        0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
        0, 0, 0);

    glm::mat3 W = glm::mat3(
        viewmatrix[0], viewmatrix[4], viewmatrix[8],
        viewmatrix[1], viewmatrix[5], viewmatrix[9],
        viewmatrix[2], viewmatrix[6], viewmatrix[10]);

    glm::mat3 T = W * J;

    glm::mat3 Vrk = glm::mat3(
        cov3D[0], cov3D[1], cov3D[2],
        cov3D[1], cov3D[3], cov3D[4],
        cov3D[2], cov3D[4], cov3D[5]);

    glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;

    cov[0][0] += 0.3f;
    cov[1][1] += 0.3f;
    return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

__device__ __forceinline__ uint32_t countTilesAndBounds(
    const float2 p,
    const float4 con_o,
    const dim3 grid,
    const float mult,
    uint32_t& out_rect_code,
    float& out_rx,
    float& out_ry)
{
    out_rect_code = 0u;
    float disc = con_o.y * con_o.y - con_o.x * con_o.z;
    if (con_o.x <= 0 || con_o.z <= 0 || disc >= 0) {
        return 0;
    }

    float t_full = 2.0f * __logf(con_o.w * 255.0f);
    float t = mult * t_full;

    float x_term = sqrtf(-(con_o.y * con_o.y * t) / (disc * con_o.x));
    x_term = (con_o.y < 0) ? x_term : -x_term;
    float y_term = sqrtf(-(con_o.y * con_o.y * t) / (disc * con_o.z));
    y_term = (con_o.y < 0) ? y_term : -y_term;

    float2 bbox_argmin = { p.y - y_term, p.x - x_term };
    float2 bbox_argmax = { p.y + y_term, p.x + x_term };

    float2 bbox_min = {
        computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmin.x).x,
        computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmin.y).x
    };
    float2 bbox_max = {
        computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmax.x).y,
        computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmax.y).y
    };

    int2 rect_min = {
        max(0, min((int)grid.x, (int)(bbox_min.x / BLOCK_X))),
        max(0, min((int)grid.y, (int)(bbox_min.y / BLOCK_Y)))
    };
    int2 rect_max = {
        max(0, min((int)grid.x, (int)(bbox_max.x / BLOCK_X + 1))),
        max(0, min((int)grid.y, (int)(bbox_max.y / BLOCK_Y + 1)))
    };

    int y_span = rect_max.y - rect_min.y;
    int x_span = rect_max.x - rect_min.x;
    if (y_span * x_span == 0) {
        return 0;
    }

    bool isY = y_span < x_span;
    uint32_t count = processTiles(
        con_o, disc, t, p,
        bbox_min, bbox_max,
        bbox_argmin, bbox_argmax,
        rect_min, rect_max,
        grid, isY,
        0, 0, 0.0f,
        nullptr, nullptr);

    if (count == 0) {
        return 0;
    }

    if (count == static_cast<uint32_t>(x_span * y_span) &&
        rect_min.x < 1024 && rect_min.y < 1024 &&
        x_span < 32 && y_span < 32)
    {
        out_rect_code = 0x80000000u |
            (static_cast<uint32_t>(y_span) << 25) |
            (static_cast<uint32_t>(x_span) << 20) |
            (static_cast<uint32_t>(rect_min.y) << 10) |
            static_cast<uint32_t>(rect_min.x);
    }

    float det_c = -disc;
    float t_thresh = t_full + 2e-3f;
    if (det_c > 1e-10f && t_thresh > 0.0f) {
        float inv_det = __frcp_ru(det_c);
        float rx = sqrtf(t_thresh * con_o.z * inv_det) + 0.05f;
        float ry = sqrtf(t_thresh * con_o.x * inv_det) + 0.05f;
        if (rx >= 0.0f && ry >= 0.0f) {
            out_rx = rx;
            out_ry = ry;
        } else {
            out_rx = 1e6f;
            out_ry = 1e6f;
        }
    } else {
        out_rx = 1e6f;
        out_ry = 1e6f;
    }

    return count;
}

__device__ __forceinline__ glm::vec3 computeColorFromSHMixed(
    int idx,
    int deg,
    int max_coeffs,
    const float3 p_orig,
    const glm::vec3 campos,
    const float4* __restrict__ dc4_ptr,
    const __half* __restrict__ sh_fp16_ptr)
{
    glm::vec3 pos(p_orig.x, p_orig.y, p_orig.z);
    glm::vec3 dir = pos - campos;
    dir = dir * rsqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);

    float4 dc4 = __ldg(&dc4_ptr[idx]);
    glm::vec3 result = SH_C0 * glm::vec3(dc4.x, dc4.y, dc4.z);

    if (deg > 0 && max_coeffs == 15) {
        const uint4* h4 = reinterpret_cast<const uint4*>(sh_fp16_ptr) + idx * 6;
        auto unpack2 = [](uint32_t u) -> float2 {
            __half2 h2 = *reinterpret_cast<const __half2*>(&u);
            return __half22float2(h2);
        };

        uint4 u0 = __ldg(&h4[0]);
        uint4 u1 = __ldg(&h4[1]);
        float2 f0 = unpack2(u0.x), f1 = unpack2(u0.y), f2 = unpack2(u0.z), f3 = unpack2(u0.w);
        float2 f4 = unpack2(u1.x);

        float x = dir.x, y = dir.y, z = dir.z;
        glm::vec3 sh0(f0.x, f0.y, f1.x);
        glm::vec3 sh1(f1.y, f2.x, f2.y);
        glm::vec3 sh2(f3.x, f3.y, f4.x);
        result = result - SH_C1 * y * sh0 + SH_C1 * z * sh1 - SH_C1 * x * sh2;

        if (deg > 1) {
            uint4 u2 = __ldg(&h4[2]);
            uint4 u3 = __ldg(&h4[3]);
            float2 f5 = unpack2(u1.y), f6 = unpack2(u1.z), f7 = unpack2(u1.w);
            float2 f8 = unpack2(u2.x), f9 = unpack2(u2.y), f10 = unpack2(u2.z), f11 = unpack2(u2.w);
            float2 f12 = unpack2(u3.x);

            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            glm::vec3 sh3(f4.y, f5.x, f5.y);
            glm::vec3 sh4_v(f6.x, f6.y, f7.x);
            glm::vec3 sh5(f7.y, f8.x, f8.y);
            glm::vec3 sh6(f9.x, f9.y, f10.x);
            glm::vec3 sh7(f10.y, f11.x, f11.y);
            result = result +
                SH_C2[0] * xy * sh3 +
                SH_C2[1] * yz * sh4_v +
                SH_C2[2] * (2.0f * zz - xx - yy) * sh5 +
                SH_C2[3] * xz * sh6 +
                SH_C2[4] * (xx - yy) * sh7;

            if (deg > 2) {
                uint4 u4 = __ldg(&h4[4]);
                uint4 u5 = __ldg(&h4[5]);
                float2 f13 = unpack2(u3.y), f14 = unpack2(u3.z), f15 = unpack2(u3.w);
                float2 f16 = unpack2(u4.x), f17 = unpack2(u4.y), f18 = unpack2(u4.z), f19 = unpack2(u4.w);
                float2 f20 = unpack2(u5.x), f21 = unpack2(u5.y), f22 = unpack2(u5.z);

                glm::vec3 sh8(f12.x, f12.y, f13.x);
                glm::vec3 sh9(f13.y, f14.x, f14.y);
                glm::vec3 sh10(f15.x, f15.y, f16.x);
                glm::vec3 sh11(f16.y, f17.x, f17.y);
                glm::vec3 sh12(f18.x, f18.y, f19.x);
                glm::vec3 sh13(f19.y, f20.x, f20.y);
                glm::vec3 sh14(f21.x, f21.y, f22.x);
                result = result +
                    SH_C3[0] * y * (3.0f * xx - yy) * sh8 +
                    SH_C3[1] * xy * z * sh9 +
                    SH_C3[2] * y * (4.0f * zz - xx - yy) * sh10 +
                    SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh11 +
                    SH_C3[4] * x * (4.0f * zz - xx - yy) * sh12 +
                    SH_C3[5] * z * (xx - yy) * sh13 +
                    SH_C3[6] * x * (xx - 3.0f * yy) * sh14;
            }
        }
    } else if (deg > 0 && max_coeffs > 0) {
        const __half* base = sh_fp16_ptr + idx * (max_coeffs * 3);
        auto rd = [&](int k) -> glm::vec3 {
            return glm::vec3(__half2float(base[3 * k + 0]), __half2float(base[3 * k + 1]), __half2float(base[3 * k + 2]));
        };
        float x = dir.x, y = dir.y, z = dir.z;
        result = result - SH_C1 * y * rd(0) + SH_C1 * z * rd(1) - SH_C1 * x * rd(2);
        if (deg > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            result = result +
                SH_C2[0] * xy * rd(3) +
                SH_C2[1] * yz * rd(4) +
                SH_C2[2] * (2.0f * zz - xx - yy) * rd(5) +
                SH_C2[3] * xz * rd(6) +
                SH_C2[4] * (xx - yy) * rd(7);
            if (deg > 2) {
                result = result +
                    SH_C3[0] * y * (3.0f * xx - yy) * rd(8) +
                    SH_C3[1] * xy * z * rd(9) +
                    SH_C3[2] * y * (4.0f * zz - xx - yy) * rd(10) +
                    SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * rd(11) +
                    SH_C3[4] * x * (4.0f * zz - xx - yy) * rd(12) +
                    SH_C3[5] * z * (xx - yy) * rd(13) +
                    SH_C3[6] * x * (xx - 3.0f * yy) * rd(14);
            }
        }
    }
    result += 0.5f;
    return glm::max(result, 0.0f);
}

__global__ void __launch_bounds__(256)
preprocessCullInferCUDA(
    const int P,
    const float4* __restrict__ xyz_op,
    const float4* __restrict__ cov3d_a,
    const float2* __restrict__ cov3d_b,
    const float* __restrict__ view_ptr,
    const int64_t view_s0,
    const int64_t view_s1,
    const float* __restrict__ proj_ptr,
    const int64_t proj_s0,
    const int64_t proj_s1,
    const float mult,
    const int W,
    const int H,
    const float tan_fovx,
    const float tan_fovy,
    const float focal_x,
    const float focal_y,
    const dim3 grid,
    float* __restrict__ depths,
    uint32_t* __restrict__ rect_codes,
    float4* __restrict__ splat_a,
    float4* __restrict__ splat_b,
    uint32_t* __restrict__ tiles_touched)
{
    __shared__ float s_view[16];
    __shared__ float s_proj[16];

    int tid = threadIdx.x;
    if (tid < 16) {
        int r = tid >> 2;
        int c = tid & 3;
        s_view[tid] = view_ptr[r * view_s0 + c * view_s1];
        s_proj[tid] = proj_ptr[r * proj_s0 + c * proj_s1];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + tid;
    if (idx >= P) return;

    float4 xyz_o = __ldg(&xyz_op[idx]);
    float3 p_orig = { xyz_o.x, xyz_o.y, xyz_o.z };

    float p_view_z = s_view[2] * p_orig.x + s_view[6] * p_orig.y + s_view[10] * p_orig.z + s_view[14];
    if (p_view_z <= 0.2f) {
        tiles_touched[idx] = 0;
        return;
    }

    float3 p_view = {
        s_view[0] * p_orig.x + s_view[4] * p_orig.y + s_view[8] * p_orig.z + s_view[12],
        s_view[1] * p_orig.x + s_view[5] * p_orig.y + s_view[9] * p_orig.z + s_view[13],
        p_view_z
    };

    float4 p_hom = transformPoint4x4(p_orig, s_proj);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float2 p_proj_xy = { p_hom.x * p_w, p_hom.y * p_w };

    float4 ca = __ldg(&cov3d_a[idx]);
    float2 cb = __ldg(&cov3d_b[idx]);
    float cov3D[6] = { ca.x, ca.y, ca.z, ca.w, cb.x, cb.y };

    float3 cov = computeCov2DFromView(p_view, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, s_view);

    float det = (cov.x * cov.z - cov.y * cov.y);
    if (det == 0.0f) {
        tiles_touched[idx] = 0;
        return;
    }
    float det_inv = 1.f / det;
    float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

    float2 point_image = { ndc2PixFast(p_proj_xy.x, W), ndc2PixFast(p_proj_xy.y, H) };
    float4 con_o = { conic.x, conic.y, conic.z, xyz_o.w };

    uint32_t rect_code = 0u;
    float rx = 0.0f, ry = 0.0f;
    uint32_t tiles_count = countTilesAndBounds(point_image, con_o, grid, mult, rect_code, rx, ry);
    if (tiles_count == 0) {
        tiles_touched[idx] = 0;
        return;
    }

    depths[idx] = p_view_z;
    rect_codes[idx] = rect_code;
    splat_a[idx] = { point_image.x, point_image.y, con_o.x, con_o.y };
    splat_b[idx] = { con_o.z, con_o.w, rx, ry };
    tiles_touched[idx] = tiles_count;
}

__device__ __forceinline__ uint32_t quantizeDepthKey(float depth, int depth_bits)
{
    uint32_t d_u32 = *reinterpret_cast<const uint32_t*>(&depth);
    uint32_t d_rel = (d_u32 > 0x3E400000u) ? (d_u32 - 0x3E400000u) : 0u;
    if (d_rel > 0x07FFFFFFu) d_rel = 0x07FFFFFFu;
    return d_rel >> (27 - depth_bits);
}

__device__ __forceinline__ void emitSnugBoxKeys32(
    const float2 p,
    const float4 con_o,
    const dim3 grid,
    const float mult,
    const uint32_t idx,
    uint32_t off,
    const uint32_t d_quant,
    const int depth_bits,
    uint32_t* __restrict__ keys32,
    uint32_t* __restrict__ vals)
{
    float disc = con_o.y * con_o.y - con_o.x * con_o.z;
    if (con_o.x <= 0 || con_o.z <= 0 || disc >= 0) return;

    float t = mult * (2.0f * __logf(con_o.w * 255.0f));
    float x_term = sqrtf(-(con_o.y * con_o.y * t) / (disc * con_o.x));
    x_term = (con_o.y < 0) ? x_term : -x_term;
    float y_term = sqrtf(-(con_o.y * con_o.y * t) / (disc * con_o.z));
    y_term = (con_o.y < 0) ? y_term : -y_term;

    float2 bbox_argmin = { p.y - y_term, p.x - x_term };
    float2 bbox_argmax = { p.y + y_term, p.x + x_term };

    float2 bbox_min = {
        computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmin.x).x,
        computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmin.y).x
    };
    float2 bbox_max = {
        computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmax.x).y,
        computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmax.y).y
    };

    int2 rect_min = {
        max(0, min((int)grid.x, (int)(bbox_min.x / BLOCK_X))),
        max(0, min((int)grid.y, (int)(bbox_min.y / BLOCK_Y)))
    };
    int2 rect_max = {
        max(0, min((int)grid.x, (int)(bbox_max.x / BLOCK_X + 1))),
        max(0, min((int)grid.y, (int)(bbox_max.y / BLOCK_Y + 1)))
    };

    int y_span = rect_max.y - rect_min.y;
    int x_span = rect_max.x - rect_min.x;
    if (y_span * x_span == 0) return;

    bool isY = y_span < x_span;
    float BLOCK_U = isY ? BLOCK_Y : BLOCK_X;
    float BLOCK_V = isY ? BLOCK_X : BLOCK_Y;

    if (isY) {
        rect_min = { rect_min.y, rect_min.x };
        rect_max = { rect_max.y, rect_max.x };
        bbox_min = { bbox_min.y, bbox_min.x };
        bbox_max = { bbox_max.y, bbox_max.x };
        bbox_argmin = { bbox_argmin.y, bbox_argmin.x };
        bbox_argmax = { bbox_argmax.y, bbox_argmax.x };
    }

    float2 intersect_max_line = { bbox_max.y, bbox_min.y };
    float min_line = rect_min.x * BLOCK_U;
    float2 intersect_min_line = (bbox_min.x <= min_line)
        ? computeEllipseIntersection(con_o, disc, t, p, isY, min_line)
        : intersect_max_line;

    for (int u = rect_min.x; u < rect_max.x; ++u) {
        float max_line = min_line + BLOCK_U;
        if (max_line <= bbox_max.x) {
            intersect_max_line = computeEllipseIntersection(con_o, disc, t, p, isY, max_line);
        }
        float ellipse_min = (min_line <= bbox_argmin.y && bbox_argmin.y < max_line)
            ? bbox_min.y
            : min(intersect_min_line.x, intersect_max_line.x);
        float ellipse_max = (min_line <= bbox_argmax.y && bbox_argmax.y < max_line)
            ? bbox_max.y
            : max(intersect_min_line.y, intersect_max_line.y);

        int min_tile_v = max(rect_min.y, min(rect_max.y, (int)(ellipse_min / BLOCK_V)));
        int max_tile_v = min(rect_max.y, max(rect_min.y, (int)(ellipse_max / BLOCK_V + 1)));

        for (int v_tile = min_tile_v; v_tile < max_tile_v; ++v_tile) {
            uint32_t tile_id = isY ? (u * grid.x + v_tile) : (v_tile * grid.x + u);
            keys32[off] = (tile_id << depth_bits) | d_quant;
            vals[off] = idx;
            ++off;
        }
        intersect_min_line = intersect_max_line;
        min_line = max_line;
    }
}

template <bool USE_32BIT_KEY>
__global__ void __launch_bounds__(256)
shadeAndDuplicateInferCUDA(
    const int P,
    const int D,
    const int M,
    const float mult,
    const uint32_t max_rendered,
    const bool compute_sh,
    const int depth_bits,
    const float4* __restrict__ xyz_op,
    const float4* __restrict__ dc4_ptr,
    const __half* __restrict__ sh_fp16_ptr,
    const float* __restrict__ campos_ptr,
    const int64_t campos_s0,
    const float4* __restrict__ splat_a,
    const float4* __restrict__ splat_b,
    float4* __restrict__ splat_c,
    const float* __restrict__ depths,
    const uint32_t* __restrict__ point_offsets,
    const uint32_t* __restrict__ tiles_touched,
    const uint32_t* __restrict__ rect_codes,
    uint32_t* __restrict__ keys32_unsorted,
    uint64_t* __restrict__ keys64_unsorted,
    uint32_t* __restrict__ vals_unsorted,
    const dim3 grid)
{
    __shared__ float s_cam[3];
    if (threadIdx.x < 3) {
        s_cam[threadIdx.x] = campos_ptr[threadIdx.x * campos_s0];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    uint32_t tc = tiles_touched[idx];
    if (tc == 0) return;

    float4 sb = __ldg(&splat_b[idx]);
    if (compute_sh) {
        float4 xyz_o = __ldg(&xyz_op[idx]);
        float3 p_orig = { xyz_o.x, xyz_o.y, xyz_o.z };
        glm::vec3 campos(s_cam[0], s_cam[1], s_cam[2]);
        glm::vec3 color = computeColorFromSHMixed(idx, D, M, p_orig, campos, dc4_ptr, sh_fp16_ptr);
        float pmin = -__logf(sb.y * 255.0f) - 1e-3f;
        splat_c[idx] = { color.x, color.y, color.z, pmin };
    }

    uint32_t off = (idx == 0) ? 0u : point_offsets[idx - 1];
    if (off + tc > max_rendered) return;

    float depth = depths[idx];
    uint32_t rc = rect_codes[idx];
    if constexpr (USE_32BIT_KEY) {
        uint32_t d_quant = quantizeDepthKey(depth, depth_bits);
        if (rc & 0x80000000u) {
            uint32_t rx = rc & 0x3FFu;
            uint32_t ry = (rc >> 10) & 0x3FFu;
            uint32_t xs = (rc >> 20) & 0x1Fu;
            uint32_t ys = (rc >> 25) & 0x1Fu;
            for (uint32_t v = ry; v < ry + ys; ++v) {
                uint32_t row_base = v * grid.x;
                for (uint32_t u = rx; u < rx + xs; ++u) {
                    keys32_unsorted[off] = ((row_base + u) << depth_bits) | d_quant;
                    vals_unsorted[off] = static_cast<uint32_t>(idx);
                    ++off;
                }
            }
        } else {
            float4 sa = __ldg(&splat_a[idx]);
            float2 pt = { sa.x, sa.y };
            float4 con_o = { sa.z, sa.w, sb.x, sb.y };
            emitSnugBoxKeys32(
                pt, con_o, grid, mult, static_cast<uint32_t>(idx), off,
                d_quant, depth_bits, keys32_unsorted, vals_unsorted);
        }
    } else {
        if (rc & 0x80000000u) {
            uint32_t rx = rc & 0x3FFu;
            uint32_t ry = (rc >> 10) & 0x3FFu;
            uint32_t xs = (rc >> 20) & 0x1Fu;
            uint32_t ys = (rc >> 25) & 0x1Fu;
            uint32_t depth_bits_raw = *reinterpret_cast<uint32_t*>(&depth);
            for (uint32_t v = ry; v < ry + ys; ++v) {
                uint32_t row_base = v * grid.x;
                for (uint32_t u = rx; u < rx + xs; ++u) {
                    uint64_t key = (static_cast<uint64_t>(row_base + u) << 32) | depth_bits_raw;
                    keys64_unsorted[off] = key;
                    vals_unsorted[off] = static_cast<uint32_t>(idx);
                    ++off;
                }
            }
        } else {
            float4 sa = __ldg(&splat_a[idx]);
            float2 pt = { sa.x, sa.y };
            float4 con_o = { sa.z, sa.w, sb.x, sb.y };
            duplicateToTilesTouched(
                pt, con_o, grid, mult,
                static_cast<uint32_t>(idx), off, depth,
                keys64_unsorted, vals_unsorted);
        }
    }
}

__global__ void __launch_bounds__(256)
identifyTileRanges32CUDA(
    const int L,
    const int depth_bits,
    const uint32_t* __restrict__ keys32_sorted,
    uint2* __restrict__ ranges)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    uint32_t currtile = keys32_sorted[idx] >> depth_bits;
    if (idx == 0) {
        ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = keys32_sorted[idx - 1] >> depth_bits;
        if (currtile != prevtile) {
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1) {
        ranges[currtile].y = L;
    }
}

__global__ void __launch_bounds__(256)
identifyTileRanges64CUDA(
    const int L,
    const uint64_t* __restrict__ keys64_sorted,
    uint2* __restrict__ ranges)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    uint32_t currtile = static_cast<uint32_t>(keys64_sorted[idx] >> 32);
    if (idx == 0) {
        ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = static_cast<uint32_t>(keys64_sorted[idx - 1] >> 32);
        if (currtile != prevtile) {
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1) {
        ranges[currtile].y = L;
    }
}

__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderInferCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    const int W,
    const int H,
    const float4* __restrict__ splat_a,
    const float4* __restrict__ splat_b,
    const float4* __restrict__ splat_c,
    const float* __restrict__ bg_color,
    const int64_t bg_s0,
    float* __restrict__ out_color)
{
    const uint32_t gx = gridDim.x;
    const uint32_t gy = gridDim.y;
    const uint32_t cx_tile = (gx - 1u) >> 1;
    const uint32_t cy_tile = (gy - 1u) >> 1;
    const uint32_t ox = (blockIdx.x + 1u) >> 1;
    const uint32_t oy = (blockIdx.y + 1u) >> 1;
    const uint32_t tile_x = (blockIdx.x & 1u) ? (cx_tile + ox) : (cx_tile - ox);
    const uint32_t tile_y = (blockIdx.y & 1u) ? (cy_tile + oy) : (cy_tile - oy);

    const uint32_t tid = threadIdx.y * BLOCK_X + threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t local_x = ((warp_id & 1u) << 3) | (lane_id & 7u);
    const uint32_t local_y = ((warp_id >> 1) << 2) | (lane_id >> 3);

    const uint2 pix = { tile_x * BLOCK_X + local_x, tile_y * BLOCK_Y + local_y };
    const uint32_t pix_id = W * pix.y + pix.x;
    const float2 pixf = { static_cast<float>(pix.x), static_cast<float>(pix.y) };
    const float tile_px_x = static_cast<float>(tile_x * BLOCK_X);
    const float tile_px_y = static_cast<float>(tile_y * BLOCK_Y);

    const bool inside = (pix.x < static_cast<uint32_t>(W)) && (pix.y < static_cast<uint32_t>(H));
    bool done = !inside;

    const uint32_t tile_id = tile_y * gx + tile_x;
    const uint2 range = ranges[tile_id];
    int toDo = range.y - range.x;
    const int rounds = (toDo + BLOCK_SIZE - 1) / BLOCK_SIZE;

    __shared__ float4 s_a[BLOCK_SIZE];     // {xy.x, xy.y, -0.5f * cx, -cy}
    __shared__ float4 s_cop_r[BLOCK_SIZE]; // {-0.5f * cz, opacity, pmin, rgb.x}
    __shared__ float2 s_gb[BLOCK_SIZE];    // {rgb.y, rgb.z}
    __shared__ uint32_t s_warp_masks[8][9];

    float T = 1.0f;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;

    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        if (i > 0) {
            if (__syncthreads_count(done) == BLOCK_SIZE)
                break;
        }

        const int batch_end = min(BLOCK_SIZE, toDo);
        const int num_chunks = (batch_end + 31) >> 5;

        uint32_t wmask = 0u;
        int progress = i * BLOCK_SIZE + tid;
        if (range.x + progress < range.y)
        {
            uint32_t coll_id = __ldg(&point_list[range.x + progress]);
            float4 sa = __ldg(&splat_a[coll_id]);
            float4 sb = __ldg(&splat_b[coll_id]);
            float4 sc = __ldg(&splat_c[coll_id]);
            s_a[tid] = { sa.x, sa.y, -0.5f * sa.z, -sa.w };
            s_cop_r[tid] = { -0.5f * sb.x, sb.y, sc.w, sc.x };
            s_gb[tid] = { sc.y, sc.z };

            float rel_x = sa.x - tile_px_x;
            float rel_y = sa.y - tile_px_y;
            float x_lo = rel_x - sb.z;
            float x_hi = rel_x + sb.z;
            float y_lo = rel_y - sb.w;
            float y_hi = rel_y + sb.w;

            uint32_t xm = ((x_hi >= 0.0f && x_lo <= 7.0f) ? 0x55u : 0u)
                        | ((x_hi >= 8.0f && x_lo <= 15.0f) ? 0xAAu : 0u);
            uint32_t ym = ((y_hi >= 0.0f && y_lo <= 3.0f) ? 0x03u : 0u)
                        | ((y_hi >= 4.0f && y_lo <= 7.0f) ? 0x0Cu : 0u)
                        | ((y_hi >= 8.0f && y_lo <= 11.0f) ? 0x30u : 0u)
                        | ((y_hi >= 12.0f && y_lo <= 15.0f) ? 0xC0u : 0u);
            wmask = xm & ym;
        }

        if (static_cast<int>(warp_id) < num_chunks) {
            uint32_t m0 = __ballot_sync(0xffffffffu, wmask & 0x01u);
            uint32_t m1 = __ballot_sync(0xffffffffu, wmask & 0x02u);
            uint32_t m2 = __ballot_sync(0xffffffffu, wmask & 0x04u);
            uint32_t m3 = __ballot_sync(0xffffffffu, wmask & 0x08u);
            uint32_t m4 = __ballot_sync(0xffffffffu, wmask & 0x10u);
            uint32_t m5 = __ballot_sync(0xffffffffu, wmask & 0x20u);
            uint32_t m6 = __ballot_sync(0xffffffffu, wmask & 0x40u);
            uint32_t m7 = __ballot_sync(0xffffffffu, wmask & 0x80u);
            if (lane_id < 8u) {
                uint32_t sel = (lane_id < 4u)
                    ? ((lane_id < 2u) ? ((lane_id == 0u) ? m0 : m1) : ((lane_id == 2u) ? m2 : m3))
                    : ((lane_id < 6u) ? ((lane_id == 4u) ? m4 : m5) : ((lane_id == 6u) ? m6 : m7));
                s_warp_masks[lane_id][warp_id] = sel;
            }
        }
        __syncthreads();

        for (int ch_idx = 0; !done && ch_idx < num_chunks; ++ch_idx)
        {
            uint32_t mask = s_warp_masks[warp_id][ch_idx];
            int base_j = ch_idx << 5;
            while (!done && mask != 0u)
            {
                int b = __ffs(mask) - 1;
                mask &= (mask - 1u);
                int j = base_j + b;

                float4 sa = s_a[j];
                float dx = sa.x - pixf.x;
                float dy = sa.y - pixf.y;
                float4 cop_r = s_cop_r[j];
                float power = (sa.z * dx + sa.w * dy) * dx + cop_r.x * (dy * dy);
                if (power > 0.0f || power < cop_r.z)
                    continue;

                float alpha = fminf(0.99f, cop_r.y * __expf(power));
                if (alpha < (1.0f / 255.0f))
                    continue;

                float test_T = T * (1.0f - alpha);
                if (test_T < 0.0001f)
                {
                    done = true;
                    continue;
                }

                float2 gb = s_gb[j];
                float w = alpha * T;
                C0 += cop_r.w * w;
                C1 += gb.x * w;
                C2 += gb.y * w;
                T = test_T;
            }
        }
    }

    if (inside)
    {
        const int plane = H * W;
        out_color[pix_id] = C0 + T * __ldg(&bg_color[0]);
        out_color[plane + pix_id] = C1 + T * __ldg(&bg_color[bg_s0]);
        out_color[2 * plane + pix_id] = C2 + T * __ldg(&bg_color[2 * bg_s0]);
    }
}

} // namespace

torch::Tensor ComputeMortonCodesCUDA(const torch::Tensor& normed_xyz)
{
    c10::cuda::CUDAGuard device_guard(normed_xyz.device());
    const int P = normed_xyz.size(0);
    torch::Tensor codes = torch::empty({P}, normed_xyz.options().dtype(torch::kInt64));
    if (P > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        computeMortonCodesKernel<<<(P + 255) / 256, 256, 0, stream>>>(
            P,
            normed_xyz.data_ptr<float>(),
            codes.data_ptr<int64_t>());
    }
    return codes;
}

std::tuple<torch::Tensor, torch::Tensor> PrecomputeCov3DCUDA(
    const torch::Tensor& scales,
    const torch::Tensor& rotations)
{
    c10::cuda::CUDAGuard device_guard(scales.device());
    const int P = scales.size(0);
    auto opts = scales.options().dtype(torch::kFloat32);
    torch::Tensor cov3d_a = torch::empty({P, 4}, opts);
    torch::Tensor cov3d_b = torch::empty({P, 2}, opts);
    if (P > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        precomputeCov3DKernel<<<(P + 255) / 256, 256, 0, stream>>>(
            P,
            reinterpret_cast<const glm::vec3*>(scales.data_ptr<float>()),
            reinterpret_cast<const glm::vec4*>(rotations.data_ptr<float>()),
            reinterpret_cast<float4*>(cov3d_a.data_ptr<float>()),
            reinterpret_cast<float2*>(cov3d_b.data_ptr<float>()));
    }
    return std::make_tuple(cov3d_a, cov3d_b);
}

torch::Tensor RasterizeGaussiansInferCUDA(
    const torch::Tensor& background,
    const torch::Tensor& xyz_op,
    const torch::Tensor& cov3d_a,
    const torch::Tensor& cov3d_b,
    const torch::Tensor& dc_tensor,
    const torch::Tensor& sh_rest_fp16,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const torch::Tensor& campos,
    const float tan_fovx,
    const float tan_fovy,
    const int image_height,
    const int image_width,
    const int degree,
    const int max_coeffs,
    const float mult)
{
    c10::cuda::CUDAGuard device_guard(xyz_op.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int P = xyz_op.size(0);
    const int H = image_height;
    const int W = image_width;

    auto float_opts = xyz_op.options().dtype(torch::kFloat32);
    torch::Tensor out_color = torch::empty({NUM_CHAFFELS, H, W}, float_opts);

    dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    const size_t num_tiles = static_cast<size_t>(tile_grid.x) * static_cast<size_t>(tile_grid.y);

    g_ws.ensure_device(xyz_op.get_device());
    g_ws.ensure_tiles(num_tiles);

    if (P == 0) {
        cudaMemsetAsync(g_ws.ranges, 0, num_tiles * sizeof(uint2), stream);
        renderInferCUDA<<<tile_grid, block, 0, stream>>>(
            g_ws.ranges, nullptr, W, H, nullptr, nullptr, nullptr,
            background.data_ptr<float>(), background.stride(0),
            out_color.data_ptr<float>());
        return out_color;
    }

    g_ws.ensure_geom(static_cast<size_t>(P));

    size_t scan_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, g_ws.tiles_touched, g_ws.point_offsets, P, stream);
    g_ws.ensure_scan(scan_bytes);

    if (g_ws.cap_rendered == 0) {
        g_ws.ensure_binning(static_cast<size_t>(P) * 6);
        size_t init_sort_bytes = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, init_sort_bytes,
            g_ws.keys64_unsorted, g_ws.keys64_sorted,
            g_ws.vals_unsorted, g_ws.vals_sorted,
            static_cast<int>(g_ws.cap_rendered), 0, 48, stream);
        g_ws.ensure_sort(init_sort_bytes);
    }

    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    const int tile_bits = static_cast<int>(getHigherMsbInfer(static_cast<uint32_t>(num_tiles)));
    const bool use_32bit_key = (tile_bits <= 15);
    const int depth_bits = 32 - tile_bits;

    const float4* dc4_ptr = reinterpret_cast<const float4*>(dc_tensor.data_ptr<float>());
    const __half* sh_fp16_ptr = (max_coeffs > 0)
        ? reinterpret_cast<const __half*>(sh_rest_fp16.data_ptr<at::Half>())
        : nullptr;

    preprocessCullInferCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
        P,
        reinterpret_cast<const float4*>(xyz_op.data_ptr<float>()),
        reinterpret_cast<const float4*>(cov3d_a.data_ptr<float>()),
        reinterpret_cast<const float2*>(cov3d_b.data_ptr<float>()),
        viewmatrix.data_ptr<float>(), viewmatrix.stride(0), viewmatrix.stride(1),
        projmatrix.data_ptr<float>(), projmatrix.stride(0), projmatrix.stride(1),
        mult, W, H, tan_fovx, tan_fovy, focal_x, focal_y, tile_grid,
        g_ws.depths, g_ws.rect_codes,
        g_ws.splat_a, g_ws.splat_b,
        g_ws.tiles_touched);

    cub::DeviceScan::InclusiveSum(
        g_ws.scan_buf.data_ptr(), scan_bytes,
        g_ws.tiles_touched, g_ws.point_offsets, P, stream);

    cudaMemcpyAsync(
        g_ws.h_num_rendered,
        g_ws.point_offsets + (P - 1),
        sizeof(uint32_t),
        cudaMemcpyDeviceToHost,
        stream);
    cudaEventRecord(g_ws.d2h_event, stream);

    const uint32_t launched_cap = static_cast<uint32_t>(g_ws.cap_rendered);
    cudaMemsetAsync(g_ws.ranges, 0, num_tiles * sizeof(uint2), stream);
    if (use_32bit_key) {
        shadeAndDuplicateInferCUDA<true><<<(P + 255) / 256, 256, 0, stream>>>(
            P, degree, max_coeffs, mult, launched_cap, true, depth_bits,
            reinterpret_cast<const float4*>(xyz_op.data_ptr<float>()),
            dc4_ptr, sh_fp16_ptr,
            campos.data_ptr<float>(), campos.stride(0),
            g_ws.splat_a, g_ws.splat_b, g_ws.splat_c,
            g_ws.depths, g_ws.point_offsets, g_ws.tiles_touched, g_ws.rect_codes,
            g_ws.keys32_unsorted, nullptr, g_ws.vals_unsorted, tile_grid);
    } else {
        shadeAndDuplicateInferCUDA<false><<<(P + 255) / 256, 256, 0, stream>>>(
            P, degree, max_coeffs, mult, launched_cap, true, 32,
            reinterpret_cast<const float4*>(xyz_op.data_ptr<float>()),
            dc4_ptr, sh_fp16_ptr,
            campos.data_ptr<float>(), campos.stride(0),
            g_ws.splat_a, g_ws.splat_b, g_ws.splat_c,
            g_ws.depths, g_ws.point_offsets, g_ws.tiles_touched, g_ws.rect_codes,
            nullptr, g_ws.keys64_unsorted, g_ws.vals_unsorted, tile_grid);
    }

    cudaEventSynchronize(g_ws.d2h_event);
    const int num_rendered = static_cast<int>(*g_ws.h_num_rendered);

    if (num_rendered > 0) {
        if (static_cast<uint32_t>(num_rendered) > launched_cap) {
            g_ws.ensure_binning(static_cast<size_t>(num_rendered));
            if (use_32bit_key) {
                shadeAndDuplicateInferCUDA<true><<<(P + 255) / 256, 256, 0, stream>>>(
                    P, degree, max_coeffs, mult, static_cast<uint32_t>(g_ws.cap_rendered), false, depth_bits,
                    reinterpret_cast<const float4*>(xyz_op.data_ptr<float>()),
                    dc4_ptr, sh_fp16_ptr,
                    campos.data_ptr<float>(), campos.stride(0),
                    g_ws.splat_a, g_ws.splat_b, g_ws.splat_c,
                    g_ws.depths, g_ws.point_offsets, g_ws.tiles_touched, g_ws.rect_codes,
                    g_ws.keys32_unsorted, nullptr, g_ws.vals_unsorted, tile_grid);
            } else {
                shadeAndDuplicateInferCUDA<false><<<(P + 255) / 256, 256, 0, stream>>>(
                    P, degree, max_coeffs, mult, static_cast<uint32_t>(g_ws.cap_rendered), false, 32,
                    reinterpret_cast<const float4*>(xyz_op.data_ptr<float>()),
                    dc4_ptr, sh_fp16_ptr,
                    campos.data_ptr<float>(), campos.stride(0),
                    g_ws.splat_a, g_ws.splat_b, g_ws.splat_c,
                    g_ws.depths, g_ws.point_offsets, g_ws.tiles_touched, g_ws.rect_codes,
                    nullptr, g_ws.keys64_unsorted, g_ws.vals_unsorted, tile_grid);
            }
        }

        if (use_32bit_key) {
            size_t sort_bytes = 0;
            cub::DeviceRadixSort::SortPairs(
                nullptr, sort_bytes,
                g_ws.keys32_unsorted, g_ws.keys32_sorted,
                g_ws.vals_unsorted, g_ws.vals_sorted,
                num_rendered, 0, 32, stream);
            g_ws.ensure_sort(sort_bytes);

            cub::DeviceRadixSort::SortPairs(
                g_ws.sort_buf.data_ptr(), sort_bytes,
                g_ws.keys32_unsorted, g_ws.keys32_sorted,
                g_ws.vals_unsorted, g_ws.vals_sorted,
                num_rendered, 0, 32, stream);

            identifyTileRanges32CUDA<<<(num_rendered + 255) / 256, 256, 0, stream>>>(
                num_rendered, depth_bits, g_ws.keys32_sorted, g_ws.ranges);
        } else {
            size_t sort_bytes = 0;
            cub::DeviceRadixSort::SortPairs(
                nullptr, sort_bytes,
                g_ws.keys64_unsorted, g_ws.keys64_sorted,
                g_ws.vals_unsorted, g_ws.vals_sorted,
                num_rendered, 0, 32 + tile_bits, stream);
            g_ws.ensure_sort(sort_bytes);

            cub::DeviceRadixSort::SortPairs(
                g_ws.sort_buf.data_ptr(), sort_bytes,
                g_ws.keys64_unsorted, g_ws.keys64_sorted,
                g_ws.vals_unsorted, g_ws.vals_sorted,
                num_rendered, 0, 32 + tile_bits, stream);

            identifyTileRanges64CUDA<<<(num_rendered + 255) / 256, 256, 0, stream>>>(
                num_rendered, g_ws.keys64_sorted, g_ws.ranges);
        }
    }

    renderInferCUDA<<<tile_grid, block, 0, stream>>>(
        g_ws.ranges,
        g_ws.vals_sorted,
        W, H,
        g_ws.splat_a,
        g_ws.splat_b,
        g_ws.splat_c,
        background.data_ptr<float>(),
        background.stride(0),
        out_color.data_ptr<float>());

    return out_color;
}
