#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include "cuda_rasterizer/auxiliary.h"

__device__ __forceinline__ void computeCov3DExact(const float* sc, const float* rt, float mod, float* cov3D)
{
    glm::vec3 scale = {sc[0], sc[1], sc[2]};
    glm::mat3 S = glm::mat3(1.0f);
    S[0][0] = mod * scale.x;
    S[1][1] = mod * scale.y;
    S[2][2] = mod * scale.z;

    glm::vec4 q = {rt[0], rt[1], rt[2], rt[3]};
    float r = q.x, x = q.y, y = q.z, z = q.w;
    glm::mat3 R = glm::mat3(
        1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
        2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
        2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
    );
    glm::mat3 M = S * R;
    glm::mat3 Sigma = glm::transpose(M) * M;
    cov3D[0] = Sigma[0][0];
    cov3D[1] = Sigma[0][1];
    cov3D[2] = Sigma[0][2];
    cov3D[3] = Sigma[1][1];
    cov3D[4] = Sigma[1][2];
    cov3D[5] = Sigma[2][2];
}

__global__ void cov3DSetupKernel(const float* __restrict__ scales, const float* __restrict__ rots, float mod, float* __restrict__ cov, int P)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;
    computeCov3DExact(scales + idx*3, rots + idx*4, mod, cov + idx*6);
}

__device__ __forceinline__ float3 computeCov2DExact(const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float* cov3D, const float* viewmatrix)
{
    float3 t = transformPoint4x3(mean, viewmatrix);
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

__device__ __forceinline__ glm::vec3 computeSHExact(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const glm::vec3* dc, const glm::vec3* shs)
{
    glm::vec3 pos = means[idx];
    glm::vec3 dir = pos - campos;
    dir = dir / glm::length(dir);
    glm::vec3* direct_color = ((glm::vec3*)dc) + idx;
    glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
    glm::vec3 result = SH_C0 * direct_color[0];
    if (deg > 0)
    {
        float x = dir.x;
        float y = dir.y;
        float z = dir.z;
        result = result - SH_C1 * y * sh[0] + SH_C1 * z * sh[1] - SH_C1 * x * sh[2];
        if (deg > 1)
        {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            result = result +
                SH_C2[0] * xy * sh[3] +
                SH_C2[1] * yz * sh[4] +
                SH_C2[2] * (2.0f * zz - xx - yy) * sh[5] +
                SH_C2[3] * xz * sh[6] +
                SH_C2[4] * (xx - yy) * sh[7];
            if (deg > 2)
            {
                result = result +
                    SH_C3[0] * y * (3.0f * xx - yy) * sh[8] +
                    SH_C3[1] * xy * z * sh[9] +
                    SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[10] +
                    SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[11] +
                    SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[12] +
                    SH_C3[5] * z * (xx - yy) * sh[13] +
                    SH_C3[6] * x * (xx - 3.0f * yy) * sh[14];
            }
        }
    }
    result += 0.5f;
    return glm::max(result, 0.0f);
}

template<int J>
__device__ __forceinline__ float getf(const float4* __restrict__ p4) {
    if constexpr (J % 4 == 0) return __ldg(p4 + (J / 4)).x;
    else if constexpr (J % 4 == 1) return __ldg(p4 + (J / 4)).y;
    else if constexpr (J % 4 == 2) return __ldg(p4 + (J / 4)).z;
    else return __ldg(p4 + (J / 4)).w;
}

__device__ __forceinline__ glm::vec3 computeSHPack(float px, float py, float pz, int deg, glm::vec3 campos, const float4* __restrict__ p4)
{
    glm::vec3 pos = {px, py, pz};
    glm::vec3 dir = pos - campos;
    dir = dir / glm::length(dir);
    glm::vec3 result = SH_C0 * glm::vec3(getf<0>(p4), getf<1>(p4), getf<2>(p4));
    if (deg > 0)
    {
        float x = dir.x;
        float y = dir.y;
        float z = dir.z;
        result = result - SH_C1 * y * glm::vec3(getf<3>(p4), getf<4>(p4), getf<5>(p4)) + SH_C1 * z * glm::vec3(getf<6>(p4), getf<7>(p4), getf<8>(p4)) - SH_C1 * x * glm::vec3(getf<9>(p4), getf<10>(p4), getf<11>(p4));
        if (deg > 1)
        {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            result = result +
                SH_C2[0] * xy * glm::vec3(getf<12>(p4), getf<13>(p4), getf<14>(p4)) +
                SH_C2[1] * yz * glm::vec3(getf<15>(p4), getf<16>(p4), getf<17>(p4)) +
                SH_C2[2] * (2.0f * zz - xx - yy) * glm::vec3(getf<18>(p4), getf<19>(p4), getf<20>(p4)) +
                SH_C2[3] * xz * glm::vec3(getf<21>(p4), getf<22>(p4), getf<23>(p4)) +
                SH_C2[4] * (xx - yy) * glm::vec3(getf<24>(p4), getf<25>(p4), getf<26>(p4));
            if (deg > 2)
            {
                result = result +
                    SH_C3[0] * y * (3.0f * xx - yy) * glm::vec3(getf<27>(p4), getf<28>(p4), getf<29>(p4)) +
                    SH_C3[1] * xy * z * glm::vec3(getf<30>(p4), getf<31>(p4), getf<32>(p4)) +
                    SH_C3[2] * y * (4.0f * zz - xx - yy) * glm::vec3(getf<33>(p4), getf<34>(p4), getf<35>(p4)) +
                    SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * glm::vec3(getf<36>(p4), getf<37>(p4), getf<38>(p4)) +
                    SH_C3[4] * x * (4.0f * zz - xx - yy) * glm::vec3(getf<39>(p4), getf<40>(p4), getf<41>(p4)) +
                    SH_C3[5] * z * (xx - yy) * glm::vec3(getf<42>(p4), getf<43>(p4), getf<44>(p4)) +
                    SH_C3[6] * x * (xx - 3.0f * yy) * glm::vec3(getf<45>(p4), getf<46>(p4), getf<47>(p4));
            }
        }
    }
    result += 0.5f;
    return glm::max(result, 0.0f);
}

__global__ void preprocessExact(
    int P, int D, int M,
    const float* __restrict__ orig_points,
    const float* __restrict__ opacities,
    const float* __restrict__ dc,
    const float* __restrict__ shs,
    const float4* __restrict__ packed_sh,
    const float* __restrict__ cov3D_precomp,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    int vm_s0, int vm_s1, int pm_s0, int pm_s1,
    const float* __restrict__ campos_ptr,
    const float mult,
    const int W, int H,
    const float tan_fovx, float tan_fovy,
    const float focal_x, float focal_y,
    uint2* __restrict__ ranges, int num_tiles,
    float2* __restrict__ means2D,
    float* __restrict__ depths,
    float4* __restrict__ rgb,
    float4* __restrict__ conic_opacity,
    uint32_t* __restrict__ tiles_touched,
    uint32_t* __restrict__ aux_stats,
    dim3 grid)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;
    tiles_touched[idx] = 0;
    if (idx < num_tiles) ranges[idx] = make_uint2(0u, 0u);
    float vm_l[16], pm_l[16];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int c = 0; c < 4; c++) { vm_l[r*4+c] = viewmatrix[r*vm_s0 + c*vm_s1]; pm_l[r*4+c] = projmatrix[r*pm_s0 + c*pm_s1]; }
    }

    float3 p_view;
    {
        float3 p_orig0 = {orig_points[3*idx], orig_points[3*idx+1], orig_points[3*idx+2]};
        p_view = transformPoint4x3(p_orig0, vm_l);
        if (p_view.z <= 0.2f) return;
    }

    float3 p_orig = {orig_points[3*idx], orig_points[3*idx+1], orig_points[3*idx+2]};
    float4 p_hom = transformPoint4x4(p_orig, pm_l);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = {p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w};

    float3 cov = computeCov2DExact(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D_precomp + idx*6, vm_l);
    float det = (cov.x * cov.z - cov.y * cov.y);
    if (det == 0.0f) return;
    float det_inv = 1.f / det;
    float3 conic = {cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv};
    float2 point_image = {ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H)};
    float4 con_o = {conic.x, conic.y, conic.z, opacities[idx]};

    uint32_t tiles_count = duplicateToTilesTouched(point_image, con_o, grid, mult, 0, 0, 0, nullptr, nullptr);
    if (tiles_count == 0) return;
    uint32_t db = __float_as_uint(p_view.z);
    atomicMax(aux_stats + 0, 0xffffffffu - db);
    atomicMax(aux_stats + 1, db);

    glm::vec3 campos = {campos_ptr[0], campos_ptr[1], campos_ptr[2]};
    glm::vec3 result = computeSHPack(orig_points[3*idx], orig_points[3*idx+1], orig_points[3*idx+2], D, campos, packed_sh + idx*12);
    rgb[idx] = make_float4(result.x, result.y, result.z, 0.0f);
    depths[idx] = p_view.z;
    means2D[idx] = point_image;
    conic_opacity[idx] = con_o;
    tiles_touched[idx] = tiles_count;
}

__device__ inline uint32_t processTilesComp(
    const float4 con_o, const float disc, const float t, const float2 p,
    float2 bbox_min, float2 bbox_max,
    float2 bbox_argmin, float2 bbox_argmax,
    int2 rect_min, int2 rect_max,
    const dim3 grid, const bool isY,
    uint32_t idx, uint32_t off, float depth,
    uint64_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted,
    uint32_t shift, uint32_t dmask
    )
{

    // ---- AccuTile Code ---- //

    // Set variables based on the isY flag
    float BLOCK_U = isY ? BLOCK_Y : BLOCK_X;
    float BLOCK_V = isY ? BLOCK_X : BLOCK_Y;

    if (isY) {
      rect_min = {rect_min.y, rect_min.x};
      rect_max = {rect_max.y, rect_max.x};

      bbox_min = {bbox_min.y, bbox_min.x};
      bbox_max = {bbox_max.y, bbox_max.x};

      bbox_argmin = {bbox_argmin.y, bbox_argmin.x};
      bbox_argmax = {bbox_argmax.y, bbox_argmax.x};
    }

    uint32_t tiles_count = 0;
    float2 intersect_min_line, intersect_max_line;
    float ellipse_min, ellipse_max;
    float min_line, max_line;

    // Initialize max line
    // Just need the min to be >= all points on the ellipse
    // and  max to be <= all points on the ellipse
    intersect_max_line = {bbox_max.y, bbox_min.y};

    min_line = rect_min.x * BLOCK_U;
    // Initialize min line intersections.
    if (bbox_min.x <= min_line) {
      // Boundary case
      intersect_min_line = computeEllipseIntersection(
                con_o, disc, t, p, isY, rect_min.x * BLOCK_U);

    } else {
      // Same as max line
      intersect_min_line = intersect_max_line;
    }


    // Loop over either y slices or x slices based on the `isY` flag.
    for (int u = rect_min.x; u < rect_max.x; ++u)
    {
        // Starting from the bottom or left, we will only need to compute
        // intersections at the next line.
        max_line = min_line + BLOCK_U;
        if (max_line <= bbox_max.x) {
          intersect_max_line = computeEllipseIntersection(
                    con_o, disc, t, p, isY, max_line);
        }

        // If the bbox min is in this slice, then it is the minimum
        // ellipse point in this slice. Otherwise, the minimum ellipse
        // point will be the minimum of the intersections of the min/max lines.
        if (min_line <= bbox_argmin.y && bbox_argmin.y < max_line) {
          ellipse_min = bbox_min.y;
        } else {
          ellipse_min = min(intersect_min_line.x, intersect_max_line.x);
        }

        // If the bbox max is in this slice, then it is the maximum
        // ellipse point in this slice. Otherwise, the maximum ellipse
        // point will be the maximum of the intersections of the min/max lines.
        if (min_line <= bbox_argmax.y && bbox_argmax.y < max_line) {
          ellipse_max = bbox_max.y;
        } else {
          ellipse_max = max(intersect_min_line.y, intersect_max_line.y);
        }

        // Convert ellipse_min/ellipse_max to tiles touched
        // First map back to tile coordinates, then subtract.
        int min_tile_v = max(rect_min.y,
            min(rect_max.y, (int)(ellipse_min / BLOCK_V))
            );
        int max_tile_v = min(rect_max.y,
            max(rect_min.y, (int)(ellipse_max / BLOCK_V + 1))
            );

        tiles_count += max_tile_v - min_tile_v;
        // Only update keys array if it exists.
        if (gaussian_keys_unsorted != nullptr) {
          // Loop over tiles and add to keys array
          for (int v = min_tile_v; v < max_tile_v; v++)
          {
            // For each tile that the Gaussian overlaps, emit a
            // key/value pair. The key is |  tile ID  |      depth      |,
            // and the value is the ID of the Gaussian. Sorting the values
            // with this key yields Gaussian IDs in a list, such that they
            // are first sorted by tile and then by depth.
            uint64_t key = (uint64_t)(isY ? (u * grid.x + v) : (v * grid.x + u));
            key = (key << shift) | ((uint64_t)(*((uint32_t*)&depth)) & (uint64_t)dmask);
            gaussian_keys_unsorted[off] = key;
            gaussian_values_unsorted[off] = idx;
            off++;
          }
        }
        // Max line of this tile slice will be min lin of next tile slice
        intersect_min_line = intersect_max_line;
        min_line = max_line;
    }
    return tiles_count;
}

__device__ inline uint32_t duplicateToTilesComp(
    const float2 p, const float4 con_o, const dim3 grid, const float mult,
    uint32_t idx, uint32_t off, float depth,
    uint64_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted,
    uint32_t shift, uint32_t dmask
    )
{

    //  ---- SNUGBOX Code ---- //

    // Calculate discriminant
    float disc = con_o.y * con_o.y - con_o.x * con_o.z;

    // If ill-formed ellipse, return 0
    if (con_o.x <= 0 || con_o.z <= 0 || disc >= 0) {
        return 0;
    }

    // Threshold: opacity * Gaussian = 1 / 255
    float t = 2.0f * log(con_o.w * 255.0f);
    t = mult * t; // beta in Compact Box

    float x_term = sqrt(-(con_o.y * con_o.y * t) / (disc * con_o.x));
    x_term = (con_o.y < 0) ? x_term : -x_term;
    float y_term = sqrt(-(con_o.y * con_o.y * t) / (disc * con_o.z));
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

    // Rectangular tile extent of ellipse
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

    // If no tiles are touched, return 0
    if (y_span * x_span == 0) {
        return 0;
    }

    // If fewer y tiles, loop over y slices else loop over x slices
    bool isY = y_span < x_span;
    return processTilesComp(
        con_o, disc, t, p,
        bbox_min, bbox_max,
        bbox_argmin, bbox_argmax,
        rect_min, rect_max,
        grid, isY,
        idx, off, depth,
        gaussian_keys_unsorted,
        gaussian_values_unsorted, shift, dmask
    );
}

__global__ void duplicateExact(
    int P, float mult,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const uint32_t* __restrict__ offsets,
    uint64_t* __restrict__ keys,
    uint32_t* __restrict__ values,
    const float4* __restrict__ con_o,
    const uint32_t* __restrict__ tiles_touched,
    uint32_t shift, uint32_t dmask,
    dim3 grid)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;
    if (tiles_touched[idx] > 0) {
        uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
        duplicateToTilesComp(points_xy[idx], con_o[idx], grid, mult, idx, off, depths[idx], keys, values, shift, dmask);
    }
}

__global__ void identifyRangesExact(int L, const uint64_t* __restrict__ keys, uint2* __restrict__ ranges, uint32_t shift)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;
    uint64_t key = keys[idx];
    uint32_t currtile = (uint32_t)(key >> shift);
    bool valid_tile = currtile != (uint32_t)-1;
    if (idx == 0) {
        ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = (uint32_t)(keys[idx - 1] >> shift);
        if (currtile != prevtile) {
            ranges[prevtile].y = idx;
            if (valid_tile) ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1 && valid_tile) ranges[currtile].y = L;
}

template<int BX, int BY, bool AND_OR>
__global__ void __launch_bounds__(BX * BY)
renderExact(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color)
{
    constexpr int BS = BX * BY;
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    uint32_t pix_x = blockIdx.x * BX + threadIdx.x;
    uint32_t pix_y = blockIdx.y * BY + threadIdx.y;
    uint32_t tile_x = (blockIdx.x * BX) / BLOCK_X;
    uint32_t tile_y = (blockIdx.y * BY) / BLOCK_Y;
    uint32_t tile_id = tile_y * horizontal_blocks + tile_x;
    uint32_t pix_id = W * pix_y + pix_x;
    float2 pixf = {(float)pix_x, (float)pix_y};
    bool inside = (pix_x < (uint32_t)W && pix_y < (uint32_t)H);
    bool done = !inside;

    uint2 range = ranges[tile_id];
    int toDo = range.y - range.x;
    const int rounds = (toDo + BS - 1) / BS;
    int rank = threadIdx.x + threadIdx.y * BX;

    __shared__ float2 collected_xy[BS];
    __shared__ float4 collected_co[BS];
    __shared__ float4 collected_rgb[BS];

    float T = 1.0f;
    float C[3] = {0.0f, 0.0f, 0.0f};

    for (int i = 0; i < rounds; i++, toDo -= BS) {
        int num_done;
        if (AND_OR) num_done = __syncthreads_and(done) ? BS : 0;
        else num_done = __syncthreads_count(done);
        if (num_done == BS) break;
        int progress = i * BS + rank;
        if ((int)(range.x) + progress < (int)(range.y)) {
            int cid = point_list[range.x + progress];
            collected_xy[rank] = points_xy_image[cid];
            collected_co[rank] = conic_opacity[cid];
            collected_rgb[rank] = features[cid];
        }
        __syncthreads();

        for (int j = 0; !done && j < min(BS, toDo); j++) {
            float2 xy = collected_xy[j];
            float2 d = {xy.x - pixf.x, xy.y - pixf.y};
            float4 co = collected_co[j];
            float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
            if (power > 0.0f) continue;
            float alpha = min(0.99f, co.w * exp(power));
            if (alpha < 1.0f / 255.0f) continue;
            float test_T = T * (1 - alpha);
            if (test_T < 0.0001f) { done = true; continue; }
            float4 col = collected_rgb[j];
            C[0] += col.x * alpha * T;
            C[1] += col.y * alpha * T;
            C[2] += col.z * alpha * T;
            T = test_T;
        }
    }
    if (inside) {
        out_color[pix_id] = C[0] + T * bg_color[0];
        out_color[H*W + pix_id] = C[1] + T * bg_color[1];
        out_color[2*H*W + pix_id] = C[2] + T * bg_color[2];
    }
}


template<bool USE_AND, bool BRANCHLESS>
__global__ void __launch_bounds__(128)
renderPair2(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color)
{
    constexpr int BS = 128;
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    uint32_t tile_x = blockIdx.x;
    uint32_t tile_y = blockIdx.y;
    uint32_t tile_id = tile_y * horizontal_blocks + tile_x;
    uint32_t x0 = blockIdx.x * 16 + threadIdx.x * 2;
    uint32_t x1 = x0 + 1;
    uint32_t y = blockIdx.y * 16 + threadIdx.y;
    uint32_t pid0 = W * y + x0;
    uint32_t pid1 = W * y + x1;
    float2 pixf0 = {(float)x0, (float)y};
    float2 pixf1 = {(float)x1, (float)y};
    bool in0 = (x0 < (uint32_t)W && y < (uint32_t)H);
    bool in1 = (x1 < (uint32_t)W && y < (uint32_t)H);
    bool done0 = !in0, done1 = !in1;

    uint2 range = ranges[tile_id];
    int toDo = range.y - range.x;
    const int rounds = (toDo + BS - 1) / BS;
    int rank = threadIdx.x + threadIdx.y * 8;

    __shared__ float2 collected_xy[BS];
    __shared__ float4 collected_co[BS];
    __shared__ float4 collected_rgb[BS];

    float T0 = 1.0f, T1 = 1.0f;
    float C0[3] = {0.0f, 0.0f, 0.0f};
    float C1[3] = {0.0f, 0.0f, 0.0f};

    for (int i = 0; i < rounds; i++, toDo -= BS) {
        bool all_done;
        if (USE_AND) all_done = __syncthreads_and(done0 && done1) != 0;
        else all_done = __syncthreads_count(done0 && done1) == BS;
        if (all_done) break;
        int progress = i * BS + rank;
        if ((int)(range.x) + progress < (int)(range.y)) {
            int cid = point_list[range.x + progress];
            collected_xy[rank] = points_xy_image[cid];
            collected_co[rank] = conic_opacity[cid];
            collected_rgb[rank] = features[cid];
        }
        __syncthreads();

        int lim = min(BS, toDo);
        if (BRANCHLESS) {
            for (int j = 0; j < lim; j++) {
                if (done0 && done1) break;
                float2 xy = collected_xy[j];
                float4 co = collected_co[j];
                float4 col = collected_rgb[j];
                if (!done0) {
                    float2 d = {xy.x - pixf0.x, xy.y - pixf0.y};
                    float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
                    float alpha = min(0.99f, co.w * exp(min(power, 0.0f)));
                    float test_T = T0 * (1 - alpha);
                    bool pass = (!(power > 0.0f)) && (!(alpha < 1.0f / 255.0f));
                    bool apply = pass && !(test_T < 0.0001f);
                    float n0 = C0[0] + col.x * alpha * T0;
                    float n1 = C0[1] + col.y * alpha * T0;
                    float n2 = C0[2] + col.z * alpha * T0;
                    C0[0] = apply ? n0 : C0[0]; C0[1] = apply ? n1 : C0[1]; C0[2] = apply ? n2 : C0[2];
                    T0 = apply ? test_T : T0;
                    done0 = (pass && test_T < 0.0001f) ? true : done0;
                }
                if (!done1) {
                    float2 d = {xy.x - pixf1.x, xy.y - pixf1.y};
                    float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
                    float alpha = min(0.99f, co.w * exp(min(power, 0.0f)));
                    float test_T = T1 * (1 - alpha);
                    bool pass = (!(power > 0.0f)) && (!(alpha < 1.0f / 255.0f));
                    bool apply = pass && !(test_T < 0.0001f);
                    float n0 = C1[0] + col.x * alpha * T1;
                    float n1 = C1[1] + col.y * alpha * T1;
                    float n2 = C1[2] + col.z * alpha * T1;
                    C1[0] = apply ? n0 : C1[0]; C1[1] = apply ? n1 : C1[1]; C1[2] = apply ? n2 : C1[2];
                    T1 = apply ? test_T : T1;
                    done1 = (pass && test_T < 0.0001f) ? true : done1;
                }
            }
        } else {
            for (int j = 0; j < lim; j++) {
                if (done0 && done1) break;
                float2 xy = collected_xy[j];
                float4 co = collected_co[j];
                if (!done0) {
                    float2 d = {xy.x - pixf0.x, xy.y - pixf0.y};
                    float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
                    if (!(power > 0.0f)) {
                        float alpha = min(0.99f, co.w * exp(power));
                        if (!(alpha < 1.0f / 255.0f)) {
                            float test_T = T0 * (1 - alpha);
                            if (test_T < 0.0001f) { done0 = true; }
                            else {
                                C0[0] += collected_rgb[j].x * alpha * T0;
                                C0[1] += collected_rgb[j].y * alpha * T0;
                                C0[2] += collected_rgb[j].z * alpha * T0;
                                T0 = test_T;
                            }
                        }
                    }
                }
                if (!done1) {
                    float2 d = {xy.x - pixf1.x, xy.y - pixf1.y};
                    float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
                    if (!(power > 0.0f)) {
                        float alpha = min(0.99f, co.w * exp(power));
                        if (!(alpha < 1.0f / 255.0f)) {
                            float test_T = T1 * (1 - alpha);
                            if (test_T < 0.0001f) { done1 = true; }
                            else {
                                C1[0] += collected_rgb[j].x * alpha * T1;
                                C1[1] += collected_rgb[j].y * alpha * T1;
                                C1[2] += collected_rgb[j].z * alpha * T1;
                                T1 = test_T;
                            }
                        }
                    }
                }
            }
        }
    }
    if (in0) {
        out_color[pid0] = C0[0] + T0 * bg_color[0];
        out_color[H*W + pid0] = C0[1] + T0 * bg_color[1];
        out_color[2*H*W + pid0] = C0[2] + T0 * bg_color[2];
    }
    if (in1) {
        out_color[pid1] = C1[0] + T1 * bg_color[0];
        out_color[H*W + pid1] = C1[1] + T1 * bg_color[1];
        out_color[2*H*W + pid1] = C1[2] + T1 * bg_color[2];
    }
}


template<bool USE_AND>
__global__ void __launch_bounds__(128)
renderPair2V(
    const uint2* __restrict__ ranges, const uint32_t* __restrict__ point_list, int W, int H,
    const float2* __restrict__ points_xy_image, const float4* __restrict__ features,
    const float4* __restrict__ conic_opacity, const float* __restrict__ bg_color, float* __restrict__ out_color)
{
    constexpr int BS = 128;
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    uint32_t tile_id = blockIdx.y * horizontal_blocks + blockIdx.x;
    uint32_t x = blockIdx.x * 16 + threadIdx.x;
    uint32_t y0 = blockIdx.y * 16 + threadIdx.y * 2;
    uint32_t y1 = y0 + 1;
    uint32_t pid0 = W * y0 + x, pid1 = W * y1 + x;
    float2 pixf0 = {(float)x, (float)y0}, pixf1 = {(float)x, (float)y1};
    bool in0 = (x < (uint32_t)W && y0 < (uint32_t)H), in1 = (x < (uint32_t)W && y1 < (uint32_t)H);
    bool done0 = !in0, done1 = !in1;
    uint2 range = ranges[tile_id];
    int toDo = range.y - range.x;
    const int rounds = (toDo + BS - 1) / BS;
    int rank = threadIdx.x + threadIdx.y * 16;
    __shared__ float2 collected_xy[BS];
    __shared__ float4 collected_co[BS];
    __shared__ float4 collected_rgb[BS];
    float T0 = 1.0f, T1 = 1.0f;
    float C0[3] = {0.0f, 0.0f, 0.0f}, C1[3] = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < rounds; i++, toDo -= BS) {
        bool all_done = USE_AND ? (__syncthreads_and(done0 && done1) != 0) : (__syncthreads_count(done0 && done1) == BS);
        if (all_done) break;
        int progress = i * BS + rank;
        if ((int)(range.x) + progress < (int)(range.y)) {
            int cid = point_list[range.x + progress];
            collected_xy[rank] = points_xy_image[cid];
            collected_co[rank] = conic_opacity[cid];
            collected_rgb[rank] = features[cid];
        }
        __syncthreads();
        int lim = min(BS, toDo);
        for (int j = 0; j < lim; j++) {
            if (done0 && done1) break;
            float2 xy = collected_xy[j];
            float4 co = collected_co[j];
            if (!done0) {
                float2 d = {xy.x - pixf0.x, xy.y - pixf0.y};
                float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
                if (!(power > 0.0f)) {
                    float alpha = min(0.99f, co.w * exp(power));
                    if (!(alpha < 1.0f / 255.0f)) {
                        float test_T = T0 * (1 - alpha);
                        if (test_T < 0.0001f) done0 = true;
                        else { C0[0] += collected_rgb[j].x * alpha * T0; C0[1] += collected_rgb[j].y * alpha * T0; C0[2] += collected_rgb[j].z * alpha * T0; T0 = test_T; }
                    }
                }
            }
            if (!done1) {
                float2 d = {xy.x - pixf1.x, xy.y - pixf1.y};
                float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
                if (!(power > 0.0f)) {
                    float alpha = min(0.99f, co.w * exp(power));
                    if (!(alpha < 1.0f / 255.0f)) {
                        float test_T = T1 * (1 - alpha);
                        if (test_T < 0.0001f) done1 = true;
                        else { C1[0] += collected_rgb[j].x * alpha * T1; C1[1] += collected_rgb[j].y * alpha * T1; C1[2] += collected_rgb[j].z * alpha * T1; T1 = test_T; }
                    }
                }
            }
        }
    }
    if (in0) { out_color[pid0] = C0[0] + T0 * bg_color[0]; out_color[H*W + pid0] = C0[1] + T0 * bg_color[1]; out_color[2*H*W + pid0] = C0[2] + T0 * bg_color[2]; }
    if (in1) { out_color[pid1] = C1[0] + T1 * bg_color[0]; out_color[H*W + pid1] = C1[1] + T1 * bg_color[1]; out_color[2*H*W + pid1] = C1[2] + T1 * bg_color[2]; }
}

static uint32_t higherMsb(uint32_t n) {
    uint32_t msb = 16, step = 16;
    while (step > 1) { step /= 2; if (n >> msb) msb += step; else msb -= step; }
    if (n >> msb) msb++;
    return msb;
}

extern "C" {
uint32_t fastgs_higher_msb(uint32_t n) { return higherMsb(n); }
void launch_cov3d_setup(const float* scales, const float* rots, float mod, float* cov, int P, cudaStream_t stream) {
    cov3DSetupKernel<<<(P+255)/256, 256, 0, stream>>>(scales, rots, mod, cov, P);
}
void launch_preprocess(int P, int D, int M, const float* xyz, const float* op, const float* dc, const float* sh, const float4* packed_sh, const float* cov, const float* vm, const float* pm, int vm_s0, int vm_s1, int pm_s0, int pm_s1, const float* cp, float mult, int W, int H, float tanx, float tany, uint2* ranges, int num_tiles, float2* m2d, float* depths, float4* rgb, float4* co, uint32_t* tt, uint32_t* aux_stats, dim3 grid, cudaStream_t stream) {
    preprocessExact<<<(P+255)/256, 256, 0, stream>>>(P, D, M, xyz, op, dc, sh, packed_sh, cov, vm, pm, vm_s0, vm_s1, pm_s0, pm_s1, cp, mult, W, H, tanx, tany, W/(2.0f*tanx), H/(2.0f*tany), ranges, num_tiles, m2d, depths, rgb, co, tt, aux_stats, grid);
}
void launch_duplicate(int P, float mult, const float2* xy, const float* depths, const uint32_t* offsets, uint64_t* keys, uint32_t* vals, const float4* co, const uint32_t* tt, uint32_t shift, uint32_t dmask, dim3 grid, cudaStream_t stream) {
    duplicateExact<<<(P+255)/256, 256, 0, stream>>>(P, mult, xy, depths, offsets, keys, vals, co, tt, shift, dmask, grid);
}
void launch_ranges(int L, const uint64_t* keys, uint2* ranges, uint32_t shift, cudaStream_t stream) {
    identifyRangesExact<<<(L+255)/256, 256, 0, stream>>>(L, keys, ranges, shift);
}
void launch_render(const uint2* ranges, const uint32_t* pl, int W, int H, const float2* xy, const float4* rgb, const float4* co, const float* bg, float* out, int mode, cudaStream_t stream) {
    if (mode == 11 || mode == 12) {
        dim3 g((W+15)/16, (H+15)/16);
        if (mode == 11) renderPair2V<true><<<g, dim3(16,8), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
        else renderPair2V<false><<<g, dim3(16,8), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
        return;
    }
    if (mode == 8 || mode == 9 || mode == 10) {
        dim3 g((W+15)/16, (H+15)/16);
        if (mode == 8) renderPair2<true, false><<<g, dim3(8,16), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
        else if (mode == 9) renderPair2<false, false><<<g, dim3(8,16), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
        else renderPair2<true, true><<<g, dim3(8,16), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
        return;
    }
    if (mode == 1) {
        dim3 g((W+15)/16, (H+7)/8); renderExact<16,8,false><<<g, dim3(16,8), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
    } else if (mode == 2) {
        dim3 g((W+7)/8, (H+15)/16); renderExact<8,16,false><<<g, dim3(8,16), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
    } else if (mode == 3) {
        dim3 g((W+7)/8, (H+7)/8); renderExact<8,8,false><<<g, dim3(8,8), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
    } else if (mode == 4) {
        dim3 g((W+15)/16, (H+15)/16); renderExact<16,16,true><<<g, dim3(16,16), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
    } else if (mode == 5) {
        dim3 g((W+15)/16, (H+7)/8); renderExact<16,8,true><<<g, dim3(16,8), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
    } else if (mode == 6) {
        dim3 g((W+7)/8, (H+15)/16); renderExact<8,16,true><<<g, dim3(8,16), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
    } else if (mode == 7) {
        dim3 g((W+7)/8, (H+7)/8); renderExact<8,8,true><<<g, dim3(8,8), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
    } else {
        dim3 g((W+15)/16, (H+15)/16); renderExact<16,16,false><<<g, dim3(16,16), 0, stream>>>(ranges, pl, W, H, xy, rgb, co, bg, out);
    }
}
}
