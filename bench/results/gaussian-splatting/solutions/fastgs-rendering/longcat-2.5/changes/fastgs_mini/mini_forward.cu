#include <math.h>
#include <torch/extension.h>
#include <cstdio>
#include <tuple>
#include <cuda_runtime_api.h>
#include <memory>
#include <functional>

#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/auxiliary.h"
#include <cuda.h>
#include "device_launch_parameters.h"
#include <cub/cub.cuh>
#include <cooperative_groups.h>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
namespace cg = cooperative_groups;

#define MF_NUM_CHAFFELS 3

static uint32_t mf_getHigherMsb(uint32_t n)
{
    uint32_t msb = sizeof(n) * 4;
    uint32_t step = msb;
    while (step > 1) {
        step /= 2;
        if (n >> msb) msb += step;
        else msb -= step;
    }
    if (n >> msb) msb++;
    return msb;
}

__device__ glm::vec3 mf_computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means,
                                           glm::vec3 campos, const float* dc, const float* shs)
{
    glm::vec3 pos = means[idx];
    glm::vec3 dir = pos - campos;
    dir = dir / glm::length(dir);
    glm::vec3* direct_color = ((glm::vec3*)dc) + idx;
    glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
    glm::vec3 result = SH_C0 * direct_color[0];
    if (deg > 0) {
        float x = dir.x, y = dir.y, z = dir.z;
        result = result - SH_C1 * y * sh[0] + SH_C1 * z * sh[1] - SH_C1 * x * sh[2];
        if (deg > 1) {
            float xx = x*x, yy = y*y, zz = z*z, xy = x*y, yz = y*z, xz = x*z;
            result = result +
                SH_C2[0]*xy*sh[3] + SH_C2[1]*yz*sh[4] + SH_C2[2]*(2.0f*zz-xx-yy)*sh[5] +
                SH_C2[3]*xz*sh[6] + SH_C2[4]*(xx-yy)*sh[7];
            if (deg > 2) {
                result = result +
                    SH_C3[0]*y*(3.0f*xx-yy)*sh[8] + SH_C3[1]*xy*z*sh[9] +
                    SH_C3[2]*y*(4.0f*zz-xx-yy)*sh[10] +
                    SH_C3[3]*z*(2.0f*zz-3.0f*xx-3.0f*yy)*sh[11] +
                    SH_C3[4]*x*(4.0f*zz-xx-yy)*sh[12] + SH_C3[5]*z*(xx-yy)*sh[13] +
                    SH_C3[6]*x*(xx-3.0f*yy)*sh[14];
            }
        }
    }
    result += 0.5f;
    return glm::max(result, 0.0f);
}

__device__ float3 mf_computeCov2D(const float3& mean, float focal_x, float focal_y, float tan_fovx,
                                   float tan_fovy, const float* cov3D, const float* viewmatrix)
{
    float3 t = transformPoint4x3(mean, viewmatrix);
    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    const float txtz = t.x / t.z;
    const float tytz = t.y / t.z;
    t.x = min(limx, max(-limx, txtz)) * t.z;
    t.y = min(limy, max(-limy, tytz)) * t.z;
    glm::mat3 J = glm::mat3(focal_x/t.z, 0.0f, -(focal_x*t.x)/(t.z*t.z),
                            0.0f, focal_y/t.z, -(focal_y*t.y)/(t.z*t.z), 0, 0, 0);
    glm::mat3 W = glm::mat3(viewmatrix[0], viewmatrix[4], viewmatrix[8],
                            viewmatrix[1], viewmatrix[5], viewmatrix[9],
                            viewmatrix[2], viewmatrix[6], viewmatrix[10]);
    glm::mat3 T = W * J;
    glm::mat3 Vrk = glm::mat3(cov3D[0], cov3D[1], cov3D[2], cov3D[1], cov3D[3],
                              cov3D[4], cov3D[2], cov3D[4], cov3D[5]);
    glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;
    cov[0][0] += 0.3f;
    cov[1][1] += 0.3f;
    return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

__device__ void mf_computeCov3D(const glm::vec3 scale, float mod, const glm::vec4 rot, float* cov3D)
{
    glm::mat3 S = glm::mat3(1.0f);
    S[0][0] = mod * scale.x; S[1][1] = mod * scale.y; S[2][2] = mod * scale.z;
    glm::vec4 q = rot;
    float r = q.x, x = q.y, y = q.z, z = q.w;
    glm::mat3 R = glm::mat3(
        1.f - 2.f*(y*y+z*z), 2.f*(x*y - r*z), 2.f*(x*z + r*y),
        2.f*(x*y + r*z), 1.f - 2.f*(x*x+z*z), 2.f*(y*z - r*x),
        2.f*(x*z - r*y), 2.f*(y*z + r*x), 1.f - 2.f*(x*x+y*y));
    glm::mat3 M = S * R;
    glm::mat3 Sigma = glm::transpose(M) * M;
    cov3D[0] = Sigma[0][0]; cov3D[1] = Sigma[0][1]; cov3D[2] = Sigma[0][2];
    cov3D[3] = Sigma[1][1]; cov3D[4] = Sigma[1][2]; cov3D[5] = Sigma[2][2];
}

template<int C>
__global__ void mf_preprocess(
    int P, int D, int M,
    const float* orig_points,
    const glm::vec3* scales,
    const float scale_modifier,
    const glm::vec4* rotations,
    const float* opacities,
    const float* dc,
    const float* shs,
    const float* cov3D_precomp,
    const float* colors_precomp,
    const float* viewmatrix,
    const float* projmatrix,
    const glm::vec3* cam_pos,
    const float mult,
    const int W, const int H,
    const float tan_fovx, const float tan_fovy,
    const float focal_x, const float focal_y,
    int* radii,
    float2* points_xy_image,
    float* depths,
    float* cov3Ds,
    float* rgb,
    float4* conic_opacity,
    const dim3 grid,
    uint32_t* tiles_touched,
    bool prefiltered)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= P) return;
    radii[idx] = 0;
    tiles_touched[idx] = 0;
    float3 p_view;
    if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view)) return;
    float3 p_orig = { orig_points[3*idx], orig_points[3*idx+1], orig_points[3*idx+2] };
    float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = { p_hom.x*p_w, p_hom.y*p_w, p_hom.z*p_w };
    const float* cov3D;
    if (cov3D_precomp != nullptr) { cov3D = cov3D_precomp + idx*6; }
    else { mf_computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx*6); cov3D = cov3Ds + idx*6; }
    float3 cov = mf_computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);
    float det = (cov.x*cov.z - cov.y*cov.y);
    if (det == 0.0f) return;
    float det_inv = 1.f / det;
    float3 conic = { cov.z*det_inv, -cov.y*det_inv, cov.x*det_inv };
    float mid = 0.5f * (cov.x + cov.z);
    float lambda1 = mid + sqrt(max(0.1f, mid*mid - det));
    float lambda2 = mid - sqrt(max(0.1f, mid*mid - det));
    float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
    float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
    float4 con_o = { conic.x, conic.y, conic.z, opacities[idx] };
    uint32_t tiles_count = duplicateToTilesTouched(point_image, con_o, grid, mult, 0, 0, 0, nullptr, nullptr);
    if (tiles_count == 0) return;
    if (colors_precomp == nullptr) {
        glm::vec3 result = mf_computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, dc, shs);
        rgb[idx*C+0] = result.x; rgb[idx*C+1] = result.y; rgb[idx*C+2] = result.z;
    }
    depths[idx] = p_view.z;
    radii[idx] = my_radius;
    points_xy_image[idx] = point_image;
    conic_opacity[idx] = con_o;
    tiles_touched[idx] = tiles_count;
}

__global__ void mf_duplicateWithKeys(
    int P, const float mult,
    const float2* points_xy, const float* depths, const uint32_t* offsets,
    uint64_t* keys_unsorted, uint32_t* values_unsorted,
    float4* con_o, uint32_t* tiles_touched,
    const uint32_t capacity, int* overflow, dim3 grid)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= P) return;
    if (tiles_touched[idx] > 0) {
        uint32_t off = (idx == 0) ? 0 : offsets[idx-1];
        if (off + tiles_touched[idx] > capacity) {
            if (*overflow == 0) *overflow = 1;
            return;
        }
        duplicateToTilesTouched(points_xy[idx], con_o[idx], grid, mult, idx, off, depths[idx],
                                keys_unsorted, values_unsorted);
    }
}

__global__ void mf_identifyTileRanges(int L, uint64_t* point_list_keys, uint2* ranges)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= L) return;
    uint64_t key = point_list_keys[idx];
    uint32_t currtile = key >> 32;
    bool valid_tile = currtile != (uint32_t)-1;
    if (idx == 0) ranges[currtile].x = 0;
    else {
        uint32_t prevtile = point_list_keys[idx-1] >> 32;
        if (currtile != prevtile) {
            ranges[prevtile].y = idx;
            if (valid_tile) ranges[currtile].x = idx;
        }
    }
    if (idx == L-1 && valid_tile) ranges[currtile].y = L;
}

template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
mf_render(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float2* __restrict__ points_xy_image,
    const float* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color)
{
    auto block = cg::this_thread_block();
    uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
    uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y, H) };
    uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
    uint32_t pix_id = W * pix.y + pix.x;
    float2 pixf = { (float)pix.x, (float)pix.y };
    bool inside = pix.x < W && pix.y < H;
    bool done = !inside;
    uint32_t tile_id = block.group_index().y * horizontal_blocks + block.group_index().x;
    uint2 range = ranges[tile_id];
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;
    __shared__ int collected_id[BLOCK_SIZE];
    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    float T = 1.0f;
    uint32_t contributor = 0;
    float C[CHANNELS] = { 0 };
    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE) {
        int num_done = __syncthreads_count(done);
        if (num_done == BLOCK_SIZE) break;
        int progress = i * BLOCK_SIZE + block.thread_rank();
        if (range.x + progress < range.y) {
            int coll_id = point_list[range.x + progress];
            collected_id[block.thread_rank()] = coll_id;
            collected_xy[block.thread_rank()] = points_xy_image[coll_id];
            collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
        }
        block.sync();
        for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++) {
            contributor++;
            float2 xy = collected_xy[j];
            float2 d = { xy.x - pixf.x, xy.y - pixf.y };
            float4 con_o = collected_conic_opacity[j];
            float power = -0.5f * (con_o.x*d.x*d.x + con_o.z*d.y*d.y) - con_o.y*d.x*d.y;
            if (power > 0.0f) continue;
            float alpha = min(0.99f, con_o.w * exp(power));
            if (alpha < 1.0f / 255.0f) continue;
            float test_T = T * (1 - alpha);
            if (test_T < 0.0001f) { done = true; continue; }
            for (int ch = 0; ch < CHANNELS; ch++)
                C[ch] += features[collected_id[j]*CHANNELS + ch] * alpha * T;
            T = test_T;
        }
    }
    if (inside) {
        for (int ch = 0; ch < CHANNELS; ch++)
            out_color[ch*H*W + pix_id] = C[ch] + T * bg_color[ch];
    }
}

struct FwdState {
    uint32_t capacity = 0;
    uint32_t last_count = 0;
    torch::Tensor keys_unsorted, keys, values_unsorted, values;
    torch::Tensor sort_space;
    torch::Tensor geom, img_ranges, scan_space, overflow;
    int* pinned = nullptr;
    cudaEvent_t event = nullptr;
};

static FwdState g_state;

static void ensure_capacity(uint32_t need, FwdState& s)
{
    if (s.capacity >= need) return;
    uint32_t cap = need < 1024 ? 1024u : need;
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    s.keys_unsorted = torch::empty({(long long)cap}, opts);
    s.keys = torch::empty({(long long)cap}, opts);
    s.values_unsorted = torch::empty({(long long)cap}, iopts);
    s.values = torch::empty({(long long)cap}, iopts);
    s.sort_space = torch::empty({0}, torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA));
    s.capacity = cap;
}

std::tuple<torch::Tensor, torch::Tensor> mf_forward(
    const torch::Tensor& background,
    const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const float tan_fovx, const float tan_fovy,
    const int image_height, const int image_width,
    const torch::Tensor& dc,
    const torch::Tensor& sh,
    const int degree,
    const torch::Tensor& campos,
    const float mult,
    const bool prefiltered)
{
    const int P = means3D.size(0);
    const int H = image_height;
    const int W = image_width;
    const int M = sh.size(0) != 0 ? sh.size(1) : 0;

    auto float_opts = means3D.options().dtype(torch::kFloat32);
    auto int_opts = means3D.options().dtype(torch::kInt32);
    torch::Tensor out_color = torch::empty({MF_NUM_CHAFFELS, H, W}, float_opts);
    torch::Tensor radii = torch::empty({P}, int_opts);

    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    const int num_tiles = tile_grid.x * tile_grid.y;

    torch::Tensor depths = torch::empty({P}, float_opts);
    torch::Tensor means2D = torch::empty({P, 2}, float_opts);
    torch::Tensor cov3Ds = torch::empty({P, 6}, float_opts);
    torch::Tensor rgb = torch::empty({P, MF_NUM_CHAFFELS}, float_opts);
    torch::Tensor conic_opacity = torch::empty({P, 4}, float_opts);
    torch::Tensor tiles_touched = torch::empty({P}, int_opts);
    torch::Tensor point_offsets = torch::empty({P}, int_opts);
    size_t scan_size = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_size, tiles_touched.data_ptr<int>(),
                                  point_offsets.data_ptr<int>(), P);
    torch::Tensor scan_space = torch::empty({(long long)scan_size},
        torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA));

    mf_preprocess<MF_NUM_CHAFFELS><<<(P + 255) / 256, 256>>>(
        P, degree, M, means3D.contiguous().data_ptr<float>(),
        (const glm::vec3*)scales.contiguous().data_ptr<float>(), scale_modifier,
        (const glm::vec4*)rotations.contiguous().data_ptr<float>(),
        opacity.contiguous().data_ptr<float>(), dc.contiguous().data_ptr<float>(),
        sh.contiguous().data_ptr<float>(),
        cov3D_precomp.numel() ? cov3D_precomp.contiguous().data_ptr<float>() : nullptr,
        colors.numel() ? colors.contiguous().data_ptr<float>() : nullptr,
        viewmatrix.contiguous().data_ptr<float>(), projmatrix.contiguous().data_ptr<float>(),
        (const glm::vec3*)campos.contiguous().data_ptr<float>(), mult,
        W, H, tan_fovx, tan_fovy, focal_x, focal_y,
        radii.data_ptr<int>(), (float2*)means2D.data_ptr<float>(), depths.data_ptr<float>(),
        cov3Ds.data_ptr<float>(), rgb.data_ptr<float>(), (float4*)conic_opacity.data_ptr<float>(),
        tile_grid, (uint32_t*)tiles_touched.data_ptr<int>(), prefiltered);

    cub::DeviceScan::InclusiveSum(scan_space.data_ptr(), scan_size,
                                  tiles_touched.data_ptr<int>(), point_offsets.data_ptr<int>(), P);

    FwdState& s = g_state;
    if (s.pinned == nullptr) {
        cudaHostAlloc((void**)&s.pinned, sizeof(int) * 2, cudaHostAllocDefault);
        cudaEventCreate(&s.event);
    }
    uint32_t guess = s.last_count ? (s.last_count + s.last_count / 2 + 1024) : (uint32_t)(P + 1024);
    ensure_capacity(guess, s);

    cudaMemcpyAsync(s.pinned, point_offsets.data_ptr<int>() + P - 1, sizeof(int),
                    cudaMemcpyDeviceToHost, 0);
    cudaEventRecord(s.event, 0);

    if (s.overflow.numel() == 0)
        s.overflow = torch::zeros({1}, int_opts);
    s.overflow.zero_();

    mf_duplicateWithKeys<<<(P + 255) / 256, 256>>>(
        P, mult, (const float2*)means2D.data_ptr<float>(), depths.data_ptr<float>(),
        (uint32_t*)point_offsets.data_ptr<int>(),
        (uint64_t*)s.keys_unsorted.data_ptr<int64_t>(),
        (uint32_t*)s.values_unsorted.data_ptr<int>(),
        (float4*)conic_opacity.data_ptr<float>(),
        (uint32_t*)tiles_touched.data_ptr<int>(), s.capacity,
        s.overflow.data_ptr<int>(), tile_grid);

    cudaEventSynchronize(s.event);
    int num_rendered = (int)s.pinned[0];
    if (num_rendered > (int)s.capacity || s.overflow.item<int>() != 0) {
        // Rare: rebuild with exact capacity and rerun duplication.
        ensure_capacity((uint32_t)num_rendered, s);
        s.overflow.zero_();
        mf_duplicateWithKeys<<<(P + 255) / 256, 256>>>(
            P, mult, (const float2*)means2D.data_ptr<float>(), depths.data_ptr<float>(),
            (uint32_t*)point_offsets.data_ptr<int>(),
            (uint64_t*)s.keys_unsorted.data_ptr<int64_t>(),
            (uint32_t*)s.values_unsorted.data_ptr<int>(),
            (float4*)conic_opacity.data_ptr<float>(),
            (uint32_t*)tiles_touched.data_ptr<int>(), s.capacity,
            s.overflow.data_ptr<int>(), tile_grid);
        num_rendered = (int)s.pinned[0];
        if (num_rendered > (int)s.capacity) {
            // fallback: recompute count synchronously
            cudaMemcpy(s.pinned, point_offsets.data_ptr<int>() + P - 1, sizeof(int),
                       cudaMemcpyDeviceToHost);
            num_rendered = (int)s.pinned[0];
            ensure_capacity((uint32_t)num_rendered, s);
            s.overflow.zero_();
            mf_duplicateWithKeys<<<(P + 255) / 256, 256>>>(
                P, mult, (const float2*)means2D.data_ptr<float>(), depths.data_ptr<float>(),
                (uint32_t*)point_offsets.data_ptr<int>(),
                (uint64_t*)s.keys_unsorted.data_ptr<int64_t>(),
                (uint32_t*)s.values_unsorted.data_ptr<int>(),
                (float4*)conic_opacity.data_ptr<float>(),
                (uint32_t*)tiles_touched.data_ptr<int>(), s.capacity,
                s.overflow.data_ptr<int>(), tile_grid);
        }
    }
    s.last_count = (uint32_t)num_rendered;

    int bit = mf_getHigherMsb((uint32_t)num_tiles);
    if (num_rendered > 0) {
        size_t sorting_size = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, sorting_size,
            (uint64_t*)s.keys_unsorted.data_ptr<int64_t>(), (uint64_t*)s.keys.data_ptr<int64_t>(),
            (uint32_t*)s.values_unsorted.data_ptr<int>(), (uint32_t*)s.values.data_ptr<int>(),
            num_rendered, 0, 32 + bit);
        if ((uint32_t)sorting_size > (uint32_t)s.sort_space.numel())
            s.sort_space = torch::empty({(long long)sorting_size},
                torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA));
        cub::DeviceRadixSort::SortPairs(s.sort_space.data_ptr(), sorting_size,
            (uint64_t*)s.keys_unsorted.data_ptr<int64_t>(), (uint64_t*)s.keys.data_ptr<int64_t>(),
            (uint32_t*)s.values_unsorted.data_ptr<int>(), (uint32_t*)s.values.data_ptr<int>(),
            num_rendered, 0, 32 + bit);
    }

    torch::Tensor ranges = torch::zeros({num_tiles, 2},
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    if (num_rendered > 0)
        mf_identifyTileRanges<<<(num_rendered + 255) / 256, 256>>>(
            num_rendered, (uint64_t*)s.keys.data_ptr<int64_t>(), (uint2*)ranges.data_ptr<int>());

    mf_render<MF_NUM_CHAFFELS><<<tile_grid, block>>>(
        (const uint2*)ranges.data_ptr<int>(), (const uint32_t*)s.values.data_ptr<int>(),
        W, H, (const float2*)means2D.data_ptr<float>(), rgb.data_ptr<float>(),
        (const float4*)conic_opacity.data_ptr<float>(),
        background.contiguous().data_ptr<float>(), out_color.data_ptr<float>());

    return std::make_tuple(out_color, radii);
}
