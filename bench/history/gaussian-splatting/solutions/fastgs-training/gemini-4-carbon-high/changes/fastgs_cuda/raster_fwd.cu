#include "api.h"
#include "common.cuh"
#include <stdexcept>

namespace fastgs {

static uint32_t getHigherMsb(uint32_t n) {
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

static void realloc_buf(char*& ptr, size_t& cap, size_t needed) {
    if (needed > cap) {
        if (ptr) cudaFree(ptr);
        size_t alloc_sz = needed + (needed >> 2) + 65536;
        if (cudaMalloc(&ptr, alloc_sz) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM in RasterWorkspace");
        }
        cap = alloc_sz;
    }
}

void RasterWorkspace::ensure_pinned() {
    if (!pinned_ints) {
        cudaHostAlloc(&pinned_ints, 8 * sizeof(int), cudaHostAllocDefault);
    }
    if (!bucket_event) {
        cudaEventCreateWithFlags(&bucket_event, cudaEventDisableTiming);
    }
    if (!d_counters) {
        if (cudaMalloc(&d_counters, 8 * sizeof(uint32_t)) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM in d_counters");
        }
    }
}

char* RasterWorkspace::ensure_geom(size_t bytes) {
    realloc_buf(geom_buf, geom_cap, bytes);
    return geom_buf;
}

char* RasterWorkspace::ensure_binning(size_t bytes) {
    realloc_buf(binning_buf, binning_cap, bytes);
    return binning_buf;
}

char* RasterWorkspace::ensure_img(size_t bytes) {
    realloc_buf(img_buf, img_cap, bytes);
    return img_buf;
}

char* RasterWorkspace::ensure_sample(size_t bytes) {
    realloc_buf(sample_buf, sample_cap, bytes);
    return sample_buf;
}

// Layout of grad_work_buf for P points:
// - double dL_dmean2D_xy[2 * P]  (16 * P bytes)
// - double dL_dconic[3 * P]      (24 * P bytes)
// - float  dL_dmean2D_abs[2 * P] ( 8 * P bytes)
// - float  dL_dopacity[P]        ( 4 * P bytes)
// - float  dL_dcolor[3 * P]      (12 * P bytes)
// Total = 64 * P bytes (16 floats/point, 16-byte aligned)
float* RasterWorkspace::ensure_grad_work(size_t P) {
    size_t needed_bytes = P * 64 + 256;
    if (needed_bytes > grad_work_cap_bytes) {
        if (grad_work_buf) cudaFree(grad_work_buf);
        size_t alloc_b = needed_bytes + (needed_bytes >> 2) + 65536;
        if (cudaMalloc(&grad_work_buf, alloc_b) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM in grad_work_buf");
        }
        grad_work_cap_bytes = alloc_b;
    }
    return grad_work_buf;
}

int* RasterWorkspace::ensure_radii(size_t P) {
    if (P > radii_cap_P) {
        if (radii_buf) cudaFree(radii_buf);
        size_t alloc_P = P + (P >> 2) + 4096;
        if (cudaMalloc(&radii_buf, alloc_P * sizeof(int)) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM in radii_buf");
        }
        radii_cap_P = alloc_P;
    }
    return radii_buf;
}

int* RasterWorkspace::ensure_visible_ids(size_t P) {
    if (P > visible_ids_cap_P) {
        if (visible_ids_buf) cudaFree(visible_ids_buf);
        size_t alloc_P = P + (P >> 2) + 4096;
        if (cudaMalloc(&visible_ids_buf, alloc_P * sizeof(int)) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM in visible_ids_buf");
        }
        visible_ids_cap_P = alloc_P;
    }
    return visible_ids_buf;
}

uint4* RasterWorkspace::ensure_active_buckets(size_t B) {
    if (B > active_buckets_cap) {
        if (active_buckets_buf) cudaFree(active_buckets_buf);
        size_t alloc_B = B + (B >> 2) + 4096;
        if (cudaMalloc(&active_buckets_buf, alloc_B * sizeof(uint4)) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM in active_buckets_buf");
        }
        active_buckets_cap = alloc_B;
    }
    return active_buckets_buf;
}

float* RasterWorkspace::ensure_img_work(size_t HW) {
    if (HW > img_work_cap_HW) {
        if (img_work_buf) cudaFree(img_work_buf);
        size_t alloc_HW = HW + 4096;
        if (cudaMalloc(&img_work_buf, alloc_HW * 15 * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM in img_work_buf");
        }
        img_work_cap_HW = alloc_HW;
    }
    return img_work_buf;
}

RasterWorkspace& get_workspace() {
    static RasterWorkspace ws;
    return ws;
}

GeometryState GeometryState::fromChunk(char*& chunk, size_t P, size_t scan_sz) {
    GeometryState geom;
    obtain(chunk, geom.depths, P, 128);
    obtain(chunk, geom.clamped, P * 3, 128);
    obtain(chunk, geom.extent2D, P, 128);
    obtain(chunk, geom.means2D, P, 128);
    obtain(chunk, geom.cov3D, P * 6, 128);
    obtain(chunk, geom.conic_opacity, P, 128);
    obtain(chunk, geom.rgb, P * 3, 128);
    obtain(chunk, geom.tiles_touched, P, 128);
    geom.scan_size = scan_sz;
    obtain(chunk, geom.scanning_space, scan_sz, 128);
    obtain(chunk, geom.point_offsets, P, 128);
    return geom;
}

ImageState ImageState::fromChunk(char*& chunk, size_t N_tiles_256, size_t num_tiles, size_t bucket_scan_sz) {
    ImageState img;
    obtain(chunk, img.ranges, num_tiles, 128);
    obtain(chunk, img.n_contrib, N_tiles_256, 128);
    obtain(chunk, img.tile_final, N_tiles_256, 128);
    obtain(chunk, img.bucket_count, num_tiles, 128);
    obtain(chunk, img.bucket_offsets, num_tiles, 128);
    img.bucket_count_scan_size = bucket_scan_sz;
    obtain(chunk, img.bucket_count_scanning_space, bucket_scan_sz, 128);
    return img;
}

BinningState BinningState::fromChunk(char*& chunk, size_t R, size_t sort_sz) {
    BinningState binning;
    obtain(chunk, binning.point_list, R, 128);
    obtain(chunk, binning.point_list_unsorted, R, 128);
    obtain(chunk, binning.point_list_keys, R, 128);
    obtain(chunk, binning.point_list_keys_unsorted, R, 128);
    binning.sorting_size = sort_sz;
    obtain(chunk, binning.list_sorting_space, sort_sz, 128);
    return binning;
}

SampleState SampleState::fromChunk(char*& chunk, size_t B) {
    SampleState sample;
    obtain(chunk, sample.Tar, B * BLOCK_SIZE, 128);
    return sample;
}

__device__ inline glm::vec3 computeColorFromSHFwd(
    int idx, int deg, int max_coeffs,
    const glm::vec3 pos, glm::vec3 campos,
    const float* dc, const float* shs, bool* clamped)
{
    glm::vec3 dir = pos - campos;
    dir = dir / glm::length(dir);

    const glm::vec3* direct_color = reinterpret_cast<const glm::vec3*>(dc) + idx;
    glm::vec3 result = SH_C0 * direct_color[0];

    if (deg > 0) {
        const glm::vec3* sh = reinterpret_cast<const glm::vec3*>(shs) + idx * max_coeffs;
        float x = dir.x, y = dir.y, z = dir.z;
        result = result - SH_C1 * y * sh[0] + SH_C1 * z * sh[1] - SH_C1 * x * sh[2];

        if (deg > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            result = result +
                SH_C2[0] * xy * sh[3] +
                SH_C2[1] * yz * sh[4] +
                SH_C2[2] * (2.0f * zz - xx - yy) * sh[5] +
                SH_C2[3] * xz * sh[6] +
                SH_C2[4] * (xx - yy) * sh[7];

            if (deg > 2) {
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

    if (clamped) {
        clamped[3 * idx + 0] = (result.x < 0.0f);
        clamped[3 * idx + 1] = (result.y < 0.0f);
        clamped[3 * idx + 2] = (result.z < 0.0f);
    }
    return glm::max(result, 0.0f);
}

__device__ inline float3 computeCov2DFwd(
    const float3& p_view_in,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    const float* cov3D,
    const float* viewmatrix)
{
    float3 t = p_view_in;
    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    const float txtz = t.x / t.z;
    const float tytz = t.y / t.z;
    t.x = fminf(limx, fmaxf(-limx, txtz)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, tytz)) * t.z;

    glm::mat3 J = glm::mat3(
        focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
        0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
        0.0f, 0.0f, 0.0f);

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

__device__ inline void computeCov3DFwd(const glm::vec3 scale, float mod, const glm::vec4 q, float* cov3D) {
    glm::mat3 S = glm::mat3(1.0f);
    S[0][0] = mod * scale.x;
    S[1][1] = mod * scale.y;
    S[2][2] = mod * scale.z;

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

template <bool SAVE_TRAIN_STATE>
__global__ void preprocessRawCUDA(
    int P, int D, int M,
    const float* __restrict__ orig_points,
    const glm::vec3* __restrict__ raw_scales,
    float scale_modifier,
    const glm::vec4* __restrict__ raw_rotations,
    const float* __restrict__ raw_opacities,
    const float* __restrict__ dc,
    const float* __restrict__ shs,
    bool* __restrict__ clamped,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const glm::vec3* __restrict__ cam_pos,
    float mult,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    int* __restrict__ radii,
    float2* __restrict__ extent2D,
    float2* __restrict__ points_xy_image,
    float* __restrict__ depths,
    float* __restrict__ cov3Ds,
    float* __restrict__ rgb,
    float4* __restrict__ conic_opacity,
    const dim3 grid,
    uint32_t* __restrict__ tiles_touched,
    int* __restrict__ visible_ids,
    uint32_t* __restrict__ d_num_visible)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tiles_count = 0;

    if (idx < P) {
        if (SAVE_TRAIN_STATE) {
            radii[idx] = 0;
        }

        do {
            float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
            float3 p_view;
            if (!in_frustum(p_orig, viewmatrix, p_view)) break;

            float raw_o = raw_opacities[idx];
            float opac = 1.0f / (1.0f + expf(-raw_o));
            if (opac < (1.0f / 255.0f)) break;

            float4 p_hom = transformPoint4x4(p_orig, projmatrix);
            float p_w = 1.0f / (p_hom.w + 0.0000001f);
            float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };

            glm::vec3 rs = raw_scales[idx];
            glm::vec3 scale = { expf(rs.x), expf(rs.y), expf(rs.z) };

            glm::vec4 rr = raw_rotations[idx];
            float n2 = rr.x * rr.x + rr.y * rr.y + rr.z * rr.z + rr.w * rr.w;
            float inv_norm = 1.0f / fmaxf(sqrtf(n2), 1e-12f);
            glm::vec4 q = rr * inv_norm;

            float local_cov3D[6];
            float* cov3D_ptr = SAVE_TRAIN_STATE ? (cov3Ds + idx * 6) : local_cov3D;
            computeCov3DFwd(scale, scale_modifier, q, cov3D_ptr);

            float3 cov = computeCov2DFwd(p_view, focal_x, focal_y, tan_fovx, tan_fovy, cov3D_ptr, viewmatrix);
            float det = cov.x * cov.z - cov.y * cov.y;
            if (det == 0.0f) break;
            float det_inv = 1.0f / det;
            float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

            float mid = 0.5f * (cov.x + cov.z);
            float disc_eig = sqrtf(fmaxf(0.1f, mid * mid - det));
            float lambda1 = mid + disc_eig;
            float lambda2 = mid - disc_eig;
            int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(lambda1, lambda2)));
            float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };

            float4 con_o = { conic.x, conic.y, conic.z, opac };
            tiles_count = duplicateToTilesTouched(point_image, con_o, grid, mult, 0, 0, 0, nullptr, nullptr);
            if (tiles_count == 0) break;

            glm::vec3 col = computeColorFromSHFwd(
                idx, D, M, glm::vec3(p_orig.x, p_orig.y, p_orig.z), *cam_pos,
                dc, shs, SAVE_TRAIN_STATE ? clamped : nullptr);
            rgb[idx * 3 + 0] = col.x;
            rgb[idx * 3 + 1] = col.y;
            rgb[idx * 3 + 2] = col.z;

            depths[idx] = p_view.z;
            if (SAVE_TRAIN_STATE) {
                radii[idx] = my_radius;
                float two_log = fmaxf(0.0f, 2.0f * logf(opac * 255.0f));
                extent2D[idx] = {
                    sqrtf(two_log * fmaxf(0.0f, cov.x)) + 1.0f,
                    sqrtf(two_log * fmaxf(0.0f, cov.z)) + 1.0f
                };
            }
            points_xy_image[idx] = point_image;
            conic_opacity[idx] = con_o;
        } while (false);

        tiles_touched[idx] = tiles_count;
    }

    if (visible_ids != nullptr) {
        uint32_t mask = __ballot_sync(0xffffffff, tiles_count > 0);
        if (mask != 0 && (threadIdx.x & 31) == 0) {
            uint32_t pos = atomicAdd(d_num_visible, 1u);
            visible_ids[pos] = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        }
    }
}

__global__ void duplicateWithKeysVisCUDA(
    int num_vis_warps,
    int P,
    const int* __restrict__ visible_warps,
    float mult,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const uint32_t* __restrict__ offsets,
    uint64_t* __restrict__ gaussian_keys_unsorted,
    uint32_t* __restrict__ gaussian_values_unsorted,
    const float4* __restrict__ con_o,
    const uint32_t* __restrict__ tiles_touched,
    dim3 grid)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int vw = tid >> 5;
    if (vw >= num_vis_warps) return;
    int idx = (visible_warps[vw] << 5) + (tid & 31);
    if (idx >= P) return;
    if (tiles_touched[idx] > 0) {
        uint32_t off = (idx == 0) ? 0u : offsets[idx - 1];
        duplicateToTilesTouched(
            points_xy[idx], con_o[idx], grid, mult,
            (uint32_t)idx, off, depths[idx],
            gaussian_keys_unsorted,
            gaussian_values_unsorted);
    }
}

__global__ void fillSlotsCUDA(int count, uint32_t* slots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) slots[i] = i;
}

__global__ void gatherPointIdsCUDA(int count, const uint32_t* ids, const uint32_t* slots, uint32_t* sorted_ids) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) sorted_ids[i] = ids[slots[i]];
}

__global__ void identifyTileRangesCUDA(int L, const uint64_t* point_list_keys, uint2* ranges) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    uint64_t key = point_list_keys[idx];
    uint32_t currtile = key >> 32;
    bool valid_tile = currtile != (uint32_t)-1;

    if (idx == 0) {
        if (valid_tile) ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = point_list_keys[idx - 1] >> 32;
        if (currtile != prevtile) {
            ranges[prevtile].y = idx;
            if (valid_tile) ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1 && valid_tile) {
        ranges[currtile].y = L;
    }
}

__global__ void perTileBucketCountCUDA(int T, const uint2* ranges, uint32_t* bucketCount) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T) return;
    uint2 range = ranges[idx];
    int num_splats = range.y - range.x;
    bucketCount[idx] = (uint32_t)((num_splats + 31) / 32);
}

__global__ void __launch_bounds__(BLOCK_SIZE)
renderTrainCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    const uint32_t* __restrict__ per_tile_bucket_offset,
    float4* __restrict__ sampled_Tar,
    int W, int H,
    const float2* __restrict__ points_xy_image,
    const float* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    uint32_t* __restrict__ n_contrib,
    float4* __restrict__ tile_final,
    uint4* __restrict__ active_buckets,
    uint32_t* __restrict__ d_active_buckets,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color)
{
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint2 pix_min = { blockIdx.x * BLOCK_X, blockIdx.y * BLOCK_Y };
    const uint2 pix = { pix_min.x + threadIdx.x, pix_min.y + threadIdx.y };
    const uint32_t pix_id = W * pix.y + pix.x;
    const float2 pixf = { (float)pix.x, (float)pix.y };
    const int tid = threadIdx.y * BLOCK_X + threadIdx.x;

    const bool inside = (pix.x < (uint32_t)W && pix.y < (uint32_t)H);
    bool done = !inside;

    const uint32_t tile_id = blockIdx.y * horizontal_blocks + blockIdx.x;
    const uint2 range = ranges[tile_id];
    const int rounds = (range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int toDo = range.y - range.x;

    const uint32_t bbm_start = (tile_id == 0) ? 0u : per_tile_bucket_offset[tile_id - 1];
    uint32_t bbm = bbm_start;

    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float3 collected_rgb[BLOCK_SIZE];

    float T = 1.0f;
    uint32_t contributor = 0;
    uint32_t last_contributor = 0;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;

    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE) {
        if (__syncthreads_count(done) == BLOCK_SIZE) break;

        int progress = i * BLOCK_SIZE + tid;
        if (range.x + progress < range.y) {
            int coll_id = point_list[range.x + progress];
            collected_xy[tid] = points_xy_image[coll_id];
            collected_conic_opacity[tid] = conic_opacity[coll_id];
            collected_rgb[tid] = {
                features[coll_id * 3 + 0],
                features[coll_id * 3 + 1],
                features[coll_id * 3 + 2]
            };
        }
        __syncthreads();

        const int batch_end = min(BLOCK_SIZE, toDo);
        for (int sub = 0; !done && sub < batch_end; sub += 32) {
            sampled_Tar[(size_t(bbm) * BLOCK_SIZE) + tid] = make_float4(T, C0, C1, C2);
            ++bbm;

            const int sub_end = min(sub + 32, batch_end);
            for (int j = sub; j < sub_end; ++j) {
                contributor++;

                float2 xy = collected_xy[j];
                float2 d = { xy.x - pixf.x, xy.y - pixf.y };
                float4 con_o = collected_conic_opacity[j];
                float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
                if (power > 0.0f || power < -5.545f) continue;

                float alpha = fminf(0.99f, con_o.w * expf(power));
                if (alpha < (1.0f / 255.0f)) continue;

                float test_T = T * (1.0f - alpha);
                if (test_T < 0.0001f) {
                    done = true;
                    break;
                }

                float w = alpha * T;
                float3 rgb_j = collected_rgb[j];
                C0 += rgb_j.x * w;
                C1 += rgb_j.y * w;
                C2 += rgb_j.z * w;

                T = test_T;
                last_contributor = contributor;
            }
        }
    }

    const size_t tile_pix_idx = size_t(tile_id) * BLOCK_SIZE + tid;
    n_contrib[tile_pix_idx] = inside ? last_contributor : 0u;
    tile_final[tile_pix_idx] = make_float4(T, C0, C1, C2);

    if (inside) {
        const int HW = H * W;
        out_color[pix_id] = C0 + T * bg_color[0];
        out_color[HW + pix_id] = C1 + T * bg_color[1];
        out_color[2 * HW + pix_id] = C2 + T * bg_color[2];
    }

    uint32_t vmax = last_contributor;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t other = __shfl_xor_sync(0xffffffff, vmax, off);
        if (other > vmax) vmax = other;
    }
    __shared__ uint32_t s_warp_max[8];
    if ((tid & 31) == 0) {
        s_warp_max[tid >> 5] = vmax;
    }
    __syncthreads();

    __shared__ uint32_t s_act_nb;
    __shared__ uint32_t s_act_base;
    if (tid == 0) {
        uint32_t tile_max_c = s_warp_max[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_warp_max[w] > tile_max_c) tile_max_c = s_warp_max[w];
        }
        s_warp_max[0] = tile_max_c;
        uint32_t act_nb = (tile_max_c + 31u) >> 5;
        s_act_nb = act_nb;
        s_act_base = (act_nb > 0u) ? atomicAdd(d_active_buckets, act_nb) : 0u;
    }
    __syncthreads();

    uint32_t tile_max_c = s_warp_max[0];
    uint32_t act_nb = s_act_nb;
    uint32_t act_base = s_act_base;
    for (uint32_t b = tid; b < act_nb; b += BLOCK_SIZE) {
        active_buckets[act_base + b] = make_uint4(
            tile_id,
            bbm_start + b,
            b << 5,
            tile_max_c);
    }
}

__global__ void __launch_bounds__(BLOCK_SIZE)
renderInferCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float2* __restrict__ points_xy_image,
    const float* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color)
{
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint2 pix_min = { blockIdx.x * BLOCK_X, blockIdx.y * BLOCK_Y };
    const uint2 pix = { pix_min.x + threadIdx.x, pix_min.y + threadIdx.y };
    const uint32_t pix_id = W * pix.y + pix.x;
    const float2 pixf = { (float)pix.x, (float)pix.y };
    const int tid = threadIdx.y * BLOCK_X + threadIdx.x;

    const bool inside = (pix.x < (uint32_t)W && pix.y < (uint32_t)H);
    bool done = !inside;

    const uint32_t tile_id = blockIdx.y * horizontal_blocks + blockIdx.x;
    const uint2 range = ranges[tile_id];
    const int rounds = (range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int toDo = range.y - range.x;

    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float3 collected_rgb[BLOCK_SIZE];

    float T = 1.0f;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;

    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE) {
        if (__syncthreads_count(done) == BLOCK_SIZE) break;

        int progress = i * BLOCK_SIZE + tid;
        if (range.x + progress < range.y) {
            int coll_id = point_list[range.x + progress];
            collected_xy[tid] = points_xy_image[coll_id];
            collected_conic_opacity[tid] = conic_opacity[coll_id];
            collected_rgb[tid] = {
                features[coll_id * 3 + 0],
                features[coll_id * 3 + 1],
                features[coll_id * 3 + 2]
            };
        }
        __syncthreads();

        const int batch_end = min(BLOCK_SIZE, toDo);
        for (int j = 0; !done && j < batch_end; ++j) {
            float2 xy = collected_xy[j];
            float2 d = { xy.x - pixf.x, xy.y - pixf.y };
            float4 con_o = collected_conic_opacity[j];
            float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power > 0.0f || power < -5.545f) continue;

            float alpha = fminf(0.99f, con_o.w * expf(power));
            if (alpha < (1.0f / 255.0f)) continue;

            float test_T = T * (1.0f - alpha);
            if (test_T < 0.0001f) {
                done = true;
                break;
            }

            float w = alpha * T;
            float3 rgb_j = collected_rgb[j];
            C0 += rgb_j.x * w;
            C1 += rgb_j.y * w;
            C2 += rgb_j.z * w;
            T = test_T;
        }
    }

    if (inside) {
        const int HW = H * W;
        out_color[pix_id] = C0 + T * bg_color[0];
        out_color[HW + pix_id] = C1 + T * bg_color[1];
        out_color[2 * HW + pix_id] = C2 + T * bg_color[2];
    }
}

__global__ void __launch_bounds__(BLOCK_SIZE)
countMetricCachedCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ conic_opacity,
    const int* __restrict__ metric_map,
    int* __restrict__ metric_counts)
{
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint2 pix_min = { blockIdx.x * BLOCK_X, blockIdx.y * BLOCK_Y };
    const uint2 pix = { pix_min.x + threadIdx.x, pix_min.y + threadIdx.y };
    const uint32_t pix_id = W * pix.y + pix.x;
    const float2 pixf = { (float)pix.x, (float)pix.y };
    const int tid = threadIdx.y * BLOCK_X + threadIdx.x;

    const bool inside = (pix.x < (uint32_t)W && pix.y < (uint32_t)H);
    const bool active_pix = inside && (metric_map[pix_id] == 1);
    bool done = !active_pix;

    // Fast whole-tile skip if no pixel in this 16x16 tile has metric_map == 1
    if (__syncthreads_count(done) == BLOCK_SIZE) return;

    const uint32_t tile_id = blockIdx.y * horizontal_blocks + blockIdx.x;
    const uint2 range = ranges[tile_id];
    const int rounds = (range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int toDo = range.y - range.x;

    __shared__ int collected_id[BLOCK_SIZE];
    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ int local_counts[BLOCK_SIZE];

    float T = 1.0f;

    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE) {
        if (i > 0 && __syncthreads_count(done) == BLOCK_SIZE) break;

        int progress = i * BLOCK_SIZE + tid;
        local_counts[tid] = 0;
        if (range.x + progress < range.y) {
            int coll_id = point_list[range.x + progress];
            collected_id[tid] = coll_id;
            collected_xy[tid] = points_xy_image[coll_id];
            collected_conic_opacity[tid] = conic_opacity[coll_id];
        }
        __syncthreads();

        const int batch_end = min(BLOCK_SIZE, toDo);
        for (int j = 0; !done && j < batch_end; ++j) {
            float2 xy = collected_xy[j];
            float2 d = { xy.x - pixf.x, xy.y - pixf.y };
            float4 con_o = collected_conic_opacity[j];
            float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power > 0.0f || power < -5.545f) continue;

            float alpha = fminf(0.99f, con_o.w * expf(power));
            if (alpha < (1.0f / 255.0f)) continue;

            float test_T = T * (1.0f - alpha);
            if (test_T < 0.0001f) {
                done = true;
                break;
            }

            atomicAdd(&local_counts[j], 1);
            T = test_T;
        }
        __syncthreads();

        if (tid < batch_end) {
            int c = local_counts[tid];
            if (c > 0) {
                atomicAdd(&metric_counts[collected_id[tid]], c);
            }
        }
    }
}

ForwardResult raster_forward_train(
    RasterWorkspace& ws,
    int P, int active_sh_deg, int max_sh_rest_coeffs,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float scale_modifier, float mult,
    const float* bg_color,
    const float* viewmatrix,
    const float* projmatrix,
    const float* cam_pos,
    const float* raw_xyz,
    const float* raw_dc,
    const float* raw_sh,
    const float* raw_opacity,
    const float* raw_scaling,
    const float* raw_rotation,
    cudaStream_t stream)
{
    ws.ensure_pinned();
    int* radii = ws.ensure_radii(P);
    int* vis_ids = ws.ensure_visible_ids(P);
    float* img_work = ws.ensure_img_work(size_t(W) * size_t(H));
    float* out_color = img_work; // first 3*H*W floats

    if (P == 0) {
        cudaMemsetAsync(out_color, 0, 3 * size_t(W) * size_t(H) * sizeof(float), stream);
        ws.cur_num_visible = 0;
        return {0, 0, out_color, radii};
    }

    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    const int num_tiles = tile_grid.x * tile_grid.y;
    const size_t N_tiles_256 = size_t(num_tiles) * BLOCK_SIZE;

    if (P != ws.last_scan_P) {
        ws.cached_geom_scan_sz = cub_inclusive_sum_u32_bytes(P);
        ws.last_scan_P = P;
    }
    size_t geom_scan_sz = ws.cached_geom_scan_sz;
    size_t geom_bytes = P * (sizeof(float) + 3 * sizeof(bool) + sizeof(float2) + sizeof(float2) + 6 * sizeof(float) + sizeof(float4) + 3 * sizeof(float) + 2 * sizeof(uint32_t)) + geom_scan_sz + 2048;
    char* geom_ptr = ws.ensure_geom(geom_bytes);
    GeometryState geomState = GeometryState::fromChunk(geom_ptr, P, geom_scan_sz);

    if (num_tiles != ws.last_scan_tiles) {
        ws.cached_bucket_scan_sz = cub_inclusive_sum_u32_bytes(num_tiles);
        ws.last_scan_tiles = num_tiles;
    }
    size_t bucket_scan_sz = ws.cached_bucket_scan_sz;
    size_t img_bytes = size_t(num_tiles) * (sizeof(uint2) + 2 * sizeof(uint32_t)) + N_tiles_256 * (sizeof(uint32_t) + sizeof(float4)) + bucket_scan_sz + 2048;
    char* img_ptr = ws.ensure_img(img_bytes);
    ImageState imgState = ImageState::fromChunk(img_ptr, N_tiles_256, num_tiles, bucket_scan_sz);

    // Zero [0]: num_visible_warps and [1]: active_buckets together
    cudaMemsetAsync(ws.d_counters, 0, 2 * sizeof(uint32_t), stream);

    preprocessRawCUDA<true><<<(P + 255) / 256, 256, 0, stream>>>(
        P, active_sh_deg, max_sh_rest_coeffs,
        raw_xyz,
        reinterpret_cast<const glm::vec3*>(raw_scaling),
        scale_modifier,
        reinterpret_cast<const glm::vec4*>(raw_rotation),
        raw_opacity,
        raw_dc, raw_sh,
        geomState.clamped,
        viewmatrix, projmatrix,
        reinterpret_cast<const glm::vec3*>(cam_pos),
        mult, W, H,
        tan_fovx, tan_fovy,
        focal_x, focal_y,
        radii,
        geomState.extent2D,
        geomState.means2D,
        geomState.depths,
        geomState.cov3D,
        geomState.rgb,
        geomState.conic_opacity,
        tile_grid,
        geomState.tiles_touched,
        vis_ids,
        &ws.d_counters[0]);

    cub_inclusive_sum_u32(
        geomState.scanning_space, geomState.scan_size,
        geomState.tiles_touched, geomState.point_offsets, P, stream);

    cudaMemcpyAsync(&ws.pinned_ints[0], geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&ws.pinned_ints[1], &ws.d_counters[0], sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    int num_rendered = ws.pinned_ints[0];
    int num_visible = ws.pinned_ints[1];

    size_t bin_R = max(1, num_rendered);
    size_t sort_sz = cub_radix_sort_pairs_u64_u32_bytes((int)bin_R);
    size_t bin_bytes = bin_R * (2 * sizeof(uint32_t) + 2 * sizeof(uint64_t)) + sort_sz + 2048;
    char* bin_ptr = ws.ensure_binning(bin_bytes);
    BinningState binningState = BinningState::fromChunk(bin_ptr, bin_R, sort_sz);

    if (num_rendered > 0 && num_visible > 0) {
        int vis_threads = num_visible * 32;
        duplicateWithKeysVisCUDA<<<(vis_threads + 255) / 256, 256, 0, stream>>>(
            num_visible, P, vis_ids, mult,
            geomState.means2D, geomState.depths, geomState.point_offsets,
            binningState.point_list_keys_unsorted,
            binningState.point_list_unsorted,
            geomState.conic_opacity,
            geomState.tiles_touched,
            tile_grid);

        int bit = getHigherMsb(num_tiles);
        cub_radix_sort_pairs_u64_u32(
            binningState.list_sorting_space, binningState.sorting_size,
            binningState.point_list_keys_unsorted, binningState.point_list_keys,
            binningState.point_list_unsorted, binningState.point_list,
            num_rendered, 0, 32 + bit, stream);
    }

    cudaMemsetAsync(imgState.ranges, 0, num_tiles * sizeof(uint2), stream);
    if (num_rendered > 0) {
        identifyTileRangesCUDA<<<(num_rendered + 255) / 256, 256, 0, stream>>>(
            num_rendered, binningState.point_list_keys, imgState.ranges);
    }

    perTileBucketCountCUDA<<<(num_tiles + 255) / 256, 256, 0, stream>>>(num_tiles, imgState.ranges, imgState.bucket_count);
    cub_inclusive_sum_u32(
        imgState.bucket_count_scanning_space, imgState.bucket_count_scan_size,
        imgState.bucket_count, imgState.bucket_offsets, num_tiles, stream);

    // Tight upper bound on bucket_sum avoids waiting on D2H sync before launching renderTrainCUDA & SSIM!
    size_t max_possible_buckets = size_t(num_rendered / 32) + size_t(num_tiles) + 2;
    size_t samp_bytes = max_possible_buckets * BLOCK_SIZE * sizeof(float4) + 1024;
    char* samp_ptr = ws.ensure_sample(samp_bytes);
    SampleState sampleState = SampleState::fromChunk(samp_ptr, max_possible_buckets);
    uint4* active_buckets = ws.ensure_active_buckets(max_possible_buckets);

    float* gwork = ws.ensure_grad_work(P);
    cudaMemsetAsync(gwork, 0, size_t(P) * 64, stream);

    renderTrainCUDA<<<tile_grid, block, 0, stream>>>(
        imgState.ranges,
        binningState.point_list,
        imgState.bucket_offsets,
        sampleState.Tar,
        W, H,
        geomState.means2D,
        geomState.rgb,
        geomState.conic_opacity,
        imgState.n_contrib,
        imgState.tile_final,
        active_buckets,
        &ws.d_counters[1],
        bg_color,
        out_color);

    // Copy actual compacted active bucket count asynchronously while SSIM fwd+bwd runs!
    cudaMemcpyAsync(&ws.pinned_ints[2], &ws.d_counters[1], sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(ws.bucket_event, stream);

    // Save direct pointers for raster_backward_accum (zero CUB headers needed in raster_bwd.cu!)
    ws.cur_num_visible = num_visible;
    ws.cur_clamped = geomState.clamped;
    ws.cur_extent2D = geomState.extent2D;
    ws.cur_means2D = geomState.means2D;
    ws.cur_cov3D = geomState.cov3D;
    ws.cur_conic_opacity = geomState.conic_opacity;
    ws.cur_rgb = geomState.rgb;
    ws.cur_point_list = binningState.point_list;
    ws.cur_ranges = imgState.ranges;
    ws.cur_n_contrib = imgState.n_contrib;
    ws.cur_tile_final = imgState.tile_final;
    ws.cur_sampled_Tar = sampleState.Tar;

    return {num_rendered, (int)max_possible_buckets, out_color, radii};
}

void raster_forward_infer(
    RasterWorkspace& ws,
    int P, int active_sh_deg, int max_sh_rest_coeffs,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float scale_modifier, float mult,
    const float* bg_color,
    const float* viewmatrix,
    const float* projmatrix,
    const float* cam_pos,
    const float* raw_xyz,
    const float* raw_dc,
    const float* raw_sh,
    const float* raw_opacity,
    const float* raw_scaling,
    const float* raw_rotation,
    float* out_color,
    cudaStream_t stream)
{
    ws.ensure_pinned();
    if (P == 0) {
        cudaMemsetAsync(out_color, 0, 3 * size_t(W) * size_t(H) * sizeof(float), stream);
        ws.cached_P = 0;
        return;
    }

    int* vis_ids = ws.ensure_visible_ids(P);
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    const int num_tiles = tile_grid.x * tile_grid.y;
    const size_t N_tiles_256 = size_t(num_tiles) * BLOCK_SIZE;

    if (P != ws.last_scan_P) {
        ws.cached_geom_scan_sz = cub_inclusive_sum_u32_bytes(P);
        ws.last_scan_P = P;
    }
    size_t geom_scan_sz = ws.cached_geom_scan_sz;
    size_t geom_bytes = P * (sizeof(float) + 3 * sizeof(bool) + sizeof(float2) + sizeof(float2) + 6 * sizeof(float) + sizeof(float4) + 3 * sizeof(float) + 2 * sizeof(uint32_t)) + geom_scan_sz + 2048;
    char* geom_ptr = ws.ensure_geom(geom_bytes);
    GeometryState geomState = GeometryState::fromChunk(geom_ptr, P, geom_scan_sz);

    if (num_tiles != ws.last_scan_tiles) {
        ws.cached_bucket_scan_sz = cub_inclusive_sum_u32_bytes(num_tiles);
        ws.last_scan_tiles = num_tiles;
    }
    size_t bucket_scan_sz = ws.cached_bucket_scan_sz;
    size_t img_bytes = size_t(num_tiles) * (sizeof(uint2) + 2 * sizeof(uint32_t)) + N_tiles_256 * (sizeof(uint32_t) + sizeof(float4)) + bucket_scan_sz + 2048;
    char* img_ptr = ws.ensure_img(img_bytes);
    ImageState imgState = ImageState::fromChunk(img_ptr, N_tiles_256, num_tiles, bucket_scan_sz);

    cudaMemsetAsync(ws.d_counters, 0, sizeof(uint32_t), stream);

    preprocessRawCUDA<false><<<(P + 255) / 256, 256, 0, stream>>>(
        P, active_sh_deg, max_sh_rest_coeffs,
        raw_xyz,
        reinterpret_cast<const glm::vec3*>(raw_scaling),
        scale_modifier,
        reinterpret_cast<const glm::vec4*>(raw_rotation),
        raw_opacity,
        raw_dc, raw_sh,
        nullptr,
        viewmatrix, projmatrix,
        reinterpret_cast<const glm::vec3*>(cam_pos),
        mult, W, H,
        tan_fovx, tan_fovy,
        focal_x, focal_y,
        nullptr,
        nullptr,
        geomState.means2D,
        geomState.depths,
        nullptr,
        geomState.rgb,
        geomState.conic_opacity,
        tile_grid,
        geomState.tiles_touched,
        vis_ids,
        &ws.d_counters[0]);

    cub_inclusive_sum_u32(
        geomState.scanning_space, geomState.scan_size,
        geomState.tiles_touched, geomState.point_offsets, P, stream);

    cudaMemcpyAsync(&ws.pinned_ints[0], geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&ws.pinned_ints[1], &ws.d_counters[0], sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    int num_rendered = ws.pinned_ints[0];
    int num_visible = ws.pinned_ints[1];

    size_t bin_R = max(1, num_rendered);
    size_t sort_sz = cub_radix_sort_pairs_u64_u32_bytes((int)bin_R);
    size_t bin_bytes = bin_R * (2 * sizeof(uint32_t) + 2 * sizeof(uint64_t)) + sort_sz + 2048;
    char* bin_ptr = ws.ensure_binning(bin_bytes);
    BinningState binningState = BinningState::fromChunk(bin_ptr, bin_R, sort_sz);

    if (num_rendered > 0 && num_visible > 0) {
        int vis_threads = num_visible * 32;
        duplicateWithKeysVisCUDA<<<(vis_threads + 255) / 256, 256, 0, stream>>>(
            num_visible, P, vis_ids, mult,
            geomState.means2D, geomState.depths, geomState.point_offsets,
            binningState.point_list_keys_unsorted,
            binningState.point_list_unsorted,
            geomState.conic_opacity,
            geomState.tiles_touched,
            tile_grid);

        int bit = getHigherMsb(num_tiles);
        cub_radix_sort_pairs_u64_u32(
            binningState.list_sorting_space, binningState.sorting_size,
            binningState.point_list_keys_unsorted, binningState.point_list_keys,
            binningState.point_list_unsorted, binningState.point_list,
            num_rendered, 0, 32 + bit, stream);
    }

    cudaMemsetAsync(imgState.ranges, 0, num_tiles * sizeof(uint2), stream);
    if (num_rendered > 0) {
        identifyTileRangesCUDA<<<(num_rendered + 255) / 256, 256, 0, stream>>>(
            num_rendered, binningState.point_list_keys, imgState.ranges);
    }

    renderInferCUDA<<<tile_grid, block, 0, stream>>>(
        imgState.ranges,
        binningState.point_list,
        W, H,
        geomState.means2D,
        geomState.rgb,
        geomState.conic_opacity,
        bg_color,
        out_color);

    ws.cached_P = P;
    ws.cached_W = W;
    ws.cached_H = H;
    ws.cached_R = num_rendered;
    ws.infer_means2D = geomState.means2D;
    ws.infer_conic_opacity = geomState.conic_opacity;
    ws.infer_point_list = binningState.point_list;
    ws.infer_ranges = imgState.ranges;
}

void raster_count_metric_cached(
    RasterWorkspace& ws,
    const int* metric_map,
    int* metric_counts_out,
    cudaStream_t stream)
{
    int P = ws.cached_P;
    if (P <= 0) return;

    cudaMemsetAsync(metric_counts_out, 0, size_t(P) * sizeof(int), stream);
    if (ws.cached_R == 0) return;

    int W = ws.cached_W;
    int H = ws.cached_H;
    dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);

    countMetricCachedCUDA<<<tile_grid, block, 0, stream>>>(
        ws.infer_ranges,
        ws.infer_point_list,
        W, H,
        ws.infer_means2D,
        ws.infer_conic_opacity,
        metric_map,
        metric_counts_out);
}

} // namespace fastgs
