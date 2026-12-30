#include "rasterizer_internal.cuh"
namespace fgs { RasterStateCache g_cache; }
using namespace fgs;
namespace {
struct GeomState {
    float* depths;
    uint8_t* clamped;
    int* internal_radii;
    float2* means2D;
    float* cov3D;
    float4* conic_opacity;
    float4* rgb4;
    uint32_t* point_offsets;
    uint32_t* tiles_touched;
    char* scanning_space;
    size_t scan_size;

    static GeomState fromChunk(char*& chunk, size_t P) {
        GeomState g;
        obtain(chunk, g.depths, P);
        obtain(chunk, g.clamped, P * 3);
        obtain(chunk, g.internal_radii, P);
        obtain(chunk, g.means2D, P);
        obtain(chunk, g.cov3D, P * 6);
        obtain(chunk, g.conic_opacity, P);
        obtain(chunk, g.rgb4, P);
        obtain(chunk, g.point_offsets, P);
        obtain(chunk, g.tiles_touched, P);
        g.scan_size = cub_scan_u32_bytes((int)P);
        obtain(chunk, g.scanning_space, g.scan_size);
        return g;
    }
};

struct ImageState {
    uint2* ranges;
    uint32_t* n_contrib;
    uint32_t* max_contrib;
    float4* pixel_color_T;
    uint32_t* bucket_count;
    uint32_t* bucket_offsets;
    char* bucket_scan_space;
    size_t bucket_scan_size;

    static ImageState fromChunk(char*& chunk, size_t N) {
        ImageState im;
        obtain(chunk, im.ranges, N);
        obtain(chunk, im.n_contrib, N);
        obtain(chunk, im.max_contrib, N);
        obtain(chunk, im.pixel_color_T, N);
        obtain(chunk, im.bucket_count, N);
        obtain(chunk, im.bucket_offsets, N);
        im.bucket_scan_size = cub_scan_u32_bytes((int)N);
        obtain(chunk, im.bucket_scan_space, im.bucket_scan_size);
        return im;
    }
};

struct BinningState {
    uint32_t* point_list;
    uint32_t* point_list_unsorted;
    void* keys;
    void* keys_unsorted;
    char* sort_space;
    size_t sort_size;

    static BinningState fromChunk(char*& chunk, size_t R, bool use_u32) {
        BinningState b;
        obtain(chunk, b.point_list, R);
        obtain(chunk, b.point_list_unsorted, R);
        b.sort_size = 0;
        if (use_u32) {
            uint32_t* ku = nullptr;
            uint32_t* ks = nullptr;
            obtain(chunk, ku, R);
            obtain(chunk, ks, R);
            b.keys_unsorted = ku;
            b.keys = ks;
            b.sort_size = cub_sort_u32_bytes((int)R);
        } else {
            uint64_t* ku = nullptr;
            uint64_t* ks = nullptr;
            obtain(chunk, ku, R);
            obtain(chunk, ks, R);
            b.keys_unsorted = ku;
            b.keys = ks;
            b.sort_size = cub_sort_u64_bytes((int)R);
        }
        obtain(chunk, b.sort_space, b.sort_size);
        return b;
    }
};

// Half4 tar (uint2 = 8 bytes vs 16 bytes float4 -> 2x less forward write & backward read bandwidth!)
struct SampleState {
    uint32_t* bucket_to_tile;
    uint2* tar_h4;

    static SampleState fromChunk(char*& chunk, size_t B) {
        SampleState s;
        obtain(chunk, s.bucket_to_tile, B);
        obtain(chunk, s.tar_h4, B * BLOCK_SIZE);
        return s;
    }
};

template<typename T>
inline size_t requiredBytes(size_t N) {
    char* p = nullptr;
    T::fromChunk(p, N);
    return reinterpret_cast<size_t>(p) + 128;
}

inline size_t requiredBinningBytes(size_t R, bool use_u32) {
    char* p = nullptr;
    BinningState::fromChunk(p, R, use_u32);
    return reinterpret_cast<size_t>(p) + 128;
}


// =========================================================================
// SoA SH [45, P] forward color evaluation (100% coalesced warp reads!)
// =========================================================================
template<int DEG>
__device__ __forceinline__ float4 computeSHColorSoA(
    int idx, int P, const float* __restrict__ orig_points,
    float3 campos, const float* __restrict__ dc, const float* __restrict__ shs_soa,
    uint8_t* __restrict__ clamped)
{
    const float* dcp = dc + size_t(idx) * 3;
    float rx = SH_C0 * dcp[0];
    float ry = SH_C0 * dcp[1];
    float rz = SH_C0 * dcp[2];

    if constexpr (DEG > 0) {
        float px = orig_points[3 * idx + 0];
        float py = orig_points[3 * idx + 1];
        float pz = orig_points[3 * idx + 2];
        float dx = px - campos.x;
        float dy = py - campos.y;
        float dz = pz - campos.z;
        float inv_len = rsqrtf(dx * dx + dy * dy + dz * dz);
        float x = dx * inv_len;
        float y = dy * inv_len;
        float z = dz * inv_len;

        const float* s = shs_soa + idx;
        const size_t st = (size_t)P;
        float c0 = -SH_C1 * y, c1 = SH_C1 * z, c2 = -SH_C1 * x;
        rx += c0 * s[0 * st] + c1 * s[3 * st] + c2 * s[6 * st];
        ry += c0 * s[1 * st] + c1 * s[4 * st] + c2 * s[7 * st];
        rz += c0 * s[2 * st] + c1 * s[5 * st] + c2 * s[8 * st];

        if constexpr (DEG > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            float b3 = SH_C2[0] * xy;
            float b4 = SH_C2[1] * yz;
            float b5 = SH_C2[2] * (2.0f * zz - xx - yy);
            float b6 = SH_C2[3] * xz;
            float b7 = SH_C2[4] * (xx - yy);
            rx += b3 * s[9  * st] + b4 * s[12 * st] + b5 * s[15 * st] + b6 * s[18 * st] + b7 * s[21 * st];
            ry += b3 * s[10 * st] + b4 * s[13 * st] + b5 * s[16 * st] + b6 * s[19 * st] + b7 * s[22 * st];
            rz += b3 * s[11 * st] + b4 * s[14 * st] + b5 * s[17 * st] + b6 * s[20 * st] + b7 * s[23 * st];

            if constexpr (DEG > 2) {
                float d8  = SH_C3[0] * y * (3.0f * xx - yy);
                float d9  = SH_C3[1] * xy * z;
                float d10 = SH_C3[2] * y * (4.0f * zz - xx - yy);
                float d11 = SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
                float d12 = SH_C3[4] * x * (4.0f * zz - xx - yy);
                float d13 = SH_C3[5] * z * (xx - yy);
                float d14 = SH_C3[6] * x * (xx - 3.0f * yy);
                rx += d8*s[24*st] + d9*s[27*st] + d10*s[30*st] + d11*s[33*st] + d12*s[36*st] + d13*s[39*st] + d14*s[42*st];
                ry += d8*s[25*st] + d9*s[28*st] + d10*s[31*st] + d11*s[34*st] + d12*s[37*st] + d13*s[40*st] + d14*s[43*st];
                rz += d8*s[26*st] + d9*s[29*st] + d10*s[32*st] + d11*s[35*st] + d12*s[38*st] + d13*s[41*st] + d14*s[44*st];
            }
        }
    }
    rx += 0.5f; ry += 0.5f; rz += 0.5f;
    clamped[3 * idx + 0] = (rx < 0.0f);
    clamped[3 * idx + 1] = (ry < 0.0f);
    clamped[3 * idx + 2] = (rz < 0.0f);
    return make_float4(fmaxf(rx, 0.0f), fmaxf(ry, 0.0f), fmaxf(rz, 0.0f), 0.0f);
}

__device__ __forceinline__ void computeCov3DScalar(
    float3 sc, float mod, float4 q, float* cov3D)
{
    float sx = mod * sc.x, sy = mod * sc.y, sz = mod * sc.z;
    float r = q.x, x = q.y, y = q.z, z = q.w;
    float r00 = 1.f - 2.f*(y*y + z*z), r01 = 2.f*(x*y - r*z),       r02 = 2.f*(x*z + r*y);
    float r10 = 2.f*(x*y + r*z),       r11 = 1.f - 2.f*(x*x + z*z), r12 = 2.f*(y*z - r*x);
    float r20 = 2.f*(x*z - r*y),       r21 = 2.f*(y*z + r*x),       r22 = 1.f - 2.f*(x*x + y*y);
    float m00 = sx*r00, m10 = sy*r01, m20 = sz*r02;
    float m01 = sx*r10, m11 = sy*r11, m21 = sz*r12;
    float m02 = sx*r20, m12 = sy*r21, m22 = sz*r22;
    cov3D[0] = m00*m00 + m10*m10 + m20*m20;
    cov3D[1] = m00*m01 + m10*m11 + m20*m21;
    cov3D[2] = m00*m02 + m10*m12 + m20*m22;
    cov3D[3] = m01*m01 + m11*m11 + m21*m21;
    cov3D[4] = m01*m02 + m11*m12 + m21*m22;
    cov3D[5] = m02*m02 + m12*m12 + m22*m22;
}

__device__ __forceinline__ float3 computeCov2DScalar(
    float3 mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy,
    const float* cov3D, const float* vm)
{
    float3 t = transformPoint4x3(mean, vm);
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    float inv_tz = 1.0f / t.z;
    float txtz = t.x * inv_tz;
    float tytz = t.y * inv_tz;
    t.x = fminf(limx, fmaxf(-limx, txtz)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, tytz)) * t.z;

    float j00 = focal_x * inv_tz;
    float j02 = -(focal_x * t.x) * (inv_tz * inv_tz);
    float j11 = focal_y * inv_tz;
    float j12 = -(focal_y * t.y) * (inv_tz * inv_tz);

    float t00 = vm[0]*j00 + vm[2]*j02;
    float t01 = vm[4]*j00 + vm[6]*j02;
    float t02 = vm[8]*j00 + vm[10]*j02;
    float t10 = vm[1]*j11 + vm[2]*j12;
    float t11 = vm[5]*j11 + vm[6]*j12;
    float t12 = vm[9]*j11 + vm[10]*j12;

    float c0 = cov3D[0], c1 = cov3D[1], c2 = cov3D[2], c3 = cov3D[3], c4 = cov3D[4], c5 = cov3D[5];
    float v00 = c0*t00 + c1*t01 + c2*t02;
    float v01 = c1*t00 + c3*t01 + c4*t02;
    float v02 = c2*t00 + c4*t01 + c5*t02;
    float v10 = c0*t10 + c1*t11 + c2*t12;
    float v11 = c1*t10 + c3*t11 + c4*t12;
    float v12 = c2*t10 + c4*t11 + c5*t12;

    float a = t00*v00 + t01*v01 + t02*v02 + 0.3f;
    float b = t00*v10 + t01*v11 + t02*v12;
    float c = t10*v10 + t11*v11 + t12*v12 + 0.3f;
    return {a, b, c};
}

// Forward preprocess with fused sigmoid/exp/normalize + SoA SH [45, P]!
template<int DEG>
__global__ void __launch_bounds__(256, 4)
preprocessFwdRawSoACUDA(
    int P,
    const float* __restrict__ orig_points,
    const float* __restrict__ raw_scales,
    float scale_modifier,
    const float* __restrict__ raw_rotations,
    const float* __restrict__ raw_opacities,
    const float* __restrict__ dc,
    const float* __restrict__ shs_soa,
    uint8_t* __restrict__ clamped,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float3* __restrict__ cam_pos,
    float mult, int W_full, int H_full, float crop_ox, float crop_oy,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    int* __restrict__ radii,
    float2* __restrict__ points_xy_image,
    float* __restrict__ depths,
    float* __restrict__ cov3Ds,
    float4* __restrict__ rgb4,
    float4* __restrict__ conic_opacity,
    const dim3 grid,
    uint32_t* __restrict__ tiles_touched)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    radii[idx] = 0;
    tiles_touched[idx] = 0;

    float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
    float3 p_view = transformPoint4x3(p_orig, viewmatrix);
    if (p_view.z <= 0.2f) return;

    float op = 1.0f / (1.0f + expf(-raw_opacities[idx]));
    if (op < (1.0f / 255.0f)) return;

    float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float p_proj_x = p_hom.x * p_w;
    float p_proj_y = p_hom.y * p_w;

    float* cov3D = cov3Ds + size_t(idx) * 6;
    float3 sc = { expf(raw_scales[3 * idx]), expf(raw_scales[3 * idx + 1]), expf(raw_scales[3 * idx + 2]) };
    float4 qr = reinterpret_cast<const float4*>(raw_rotations)[idx];
    float q2 = qr.x * qr.x + qr.y * qr.y + qr.z * qr.z + qr.w * qr.w;
    float q_inv = rsqrtf(fmaxf(q2, 1e-24f));
    float4 rot = { qr.x * q_inv, qr.y * q_inv, qr.z * q_inv, qr.w * q_inv };
    computeCov3DScalar(sc, scale_modifier, rot, cov3D);

    float3 cov = computeCov2DScalar(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) return;
    float det_inv = 1.0f / det;
    float4 con_o = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv, op };

    float2 point_image = { ndc2Pix(p_proj_x, W_full) - crop_ox, ndc2Pix(p_proj_y, H_full) - crop_oy };
    uint32_t tiles_count = duplicateToTilesTouchedT<uint32_t, true>(
        point_image, con_o, grid, mult, 0, 0, 0.0f, 18, nullptr, nullptr);
    if (tiles_count == 0) return;

    float mid = 0.5f * (cov.x + cov.z);
    float lambda1 = mid + sqrtf(fmaxf(0.1f, mid * mid - det));
    float lambda2 = mid - sqrtf(fmaxf(0.1f, mid * mid - det));
    int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(lambda1, lambda2)));

    rgb4[idx] = computeSHColorSoA<DEG>(idx, P, orig_points, *cam_pos, dc, shs_soa, clamped);
    depths[idx] = p_view.z;
    radii[idx] = my_radius;
    points_xy_image[idx] = point_image;
    conic_opacity[idx] = con_o;
    tiles_touched[idx] = tiles_count;
}

template<typename KeyT, bool USE_U32>
__global__ void duplicateWithKeysCUDA(
    int P, float mult, int depth_bits,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const uint32_t* __restrict__ offsets,
    const float4* __restrict__ con_o,
    const uint32_t* __restrict__ tiles_touched,
    dim3 grid,
    KeyT* __restrict__ keys_unsorted,
    uint32_t* __restrict__ vals_unsorted)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;
    if (tiles_touched[idx] > 0) {
        uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
        duplicateToTilesTouchedT<KeyT, USE_U32>(
            points_xy[idx], con_o[idx], grid, mult, (uint32_t)idx, off, depths[idx], depth_bits,
            keys_unsorted, vals_unsorted);
    }
}

template<typename KeyT, bool USE_U32>
__global__ void identifyTileRangesCUDA(int L, const KeyT* __restrict__ keys, uint2* __restrict__ ranges, int depth_bits) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;
    uint32_t currtile = USE_U32 ? (uint32_t)(keys[idx] >> depth_bits) : (uint32_t)(uint64_t(keys[idx]) >> 32);
    if (idx == 0) {
        ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = USE_U32 ? (uint32_t)(keys[idx - 1] >> depth_bits) : (uint32_t)(uint64_t(keys[idx - 1]) >> 32);
        if (currtile != prevtile) {
            ranges[prevtile].y = (uint32_t)idx;
            ranges[currtile].x = (uint32_t)idx;
        }
    }
    if (idx == L - 1) {
        ranges[currtile].y = (uint32_t)L;
    }
}

__global__ void perTileBucketCountCUDA(int T, const uint2* __restrict__ ranges, uint32_t* __restrict__ bucketCount) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T) return;
    uint2 r = ranges[idx];
    int n = (int)(r.y - r.x);
    bucketCount[idx] = (uint32_t)((n + 31) >> 5);
}

// =========================================================================
// Forward Render: precomputed power_min early skip + half4 tar!
// =========================================================================
template<bool SAVE_SAMPLE_STATE>
__global__ void __launch_bounds__(BLOCK_SIZE)
renderFwdCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    const uint32_t* __restrict__ per_tile_bucket_offset,
    uint32_t* __restrict__ bucket_to_tile,
    uint2* __restrict__ tar_h4,
    int W, int H,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ rgb4,
    const float4* __restrict__ conic_opacity,
    float4* __restrict__ pixel_color_T,
    uint32_t* __restrict__ n_contrib,
    uint32_t* __restrict__ max_contrib,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color,
    float t_thresh)
{
    uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t rank = ty * BLOCK_X + tx;
    uint32_t pix_x = blockIdx.x * BLOCK_X + tx;
    uint32_t pix_y = blockIdx.y * BLOCK_Y + ty;
    uint32_t pix_id = pix_y * W + pix_x;
    float2 pixf = { (float)pix_x, (float)pix_y };
    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);
    bool done = !inside;

    uint32_t tile_id = blockIdx.y * horizontal_blocks + blockIdx.x;
    uint2 range = ranges[tile_id];
    int toDo = (int)(range.y - range.x);
    int rounds = (toDo + BLOCK_SIZE - 1) / BLOCK_SIZE;

    uint32_t bbm = 0;
    if constexpr (SAVE_SAMPLE_STATE) {
        bbm = (tile_id == 0) ? 0 : per_tile_bucket_offset[tile_id - 1];
        int num_buckets = (toDo + 31) >> 5;
        for (int b = rank; b < num_buckets; b += BLOCK_SIZE) {
            bucket_to_tile[bbm + b] = tile_id;
        }
    }

    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_co[BLOCK_SIZE];
    __shared__ float4 collected_rgb[BLOCK_SIZE];
    __shared__ float collected_pmin[BLOCK_SIZE];

    float T = 1.0f;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;
    uint32_t contributor = 0;
    uint32_t last_contributor = 0;

    for (int i = 0; i < rounds; ++i, toDo -= BLOCK_SIZE) {
        if (__syncthreads_count(done) == BLOCK_SIZE) break;

        int progress = i * BLOCK_SIZE + (int)rank;
        if (progress < (int)(range.y - range.x)) {
            uint32_t coll_id = point_list[range.x + progress];
            collected_xy[rank] = __ldg(&points_xy_image[coll_id]);
            float4 co = __ldg(&conic_opacity[coll_id]);
            collected_co[rank] = co;
            collected_rgb[rank] = __ldg(&rgb4[coll_id]);
            collected_pmin[rank] = (co.w >= (1.0f / 255.0f)) ? (-__logf(co.w * 255.0f) - 1e-3f) : 1.0f;
        }
        __syncthreads();

        int batch_len = min(BLOCK_SIZE, toDo);
        int num_sb = (batch_len + 31) >> 5;
        for (int sb = 0; sb < num_sb; ++sb) {
            int j0 = sb << 5;
            if constexpr (SAVE_SAMPLE_STATE) {
                if (!done) {
                    tar_h4[size_t(bbm) * BLOCK_SIZE + rank] = pack_h4(C0, C1, C2, T);
                }
                ++bbm;
            }
            if (!done) {
                int j_end = min(j0 + 32, batch_len);
                for (int j = j0; j < j_end; ++j) {
                    ++contributor;
                    float2 xy = collected_xy[j];
                    float dx = xy.x - pixf.x;
                    float dy = xy.y - pixf.y;
                    float4 co = collected_co[j];
                    float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
                    if (power > 0.0f || power < collected_pmin[j]) continue;
                    float alpha = fminf(0.99f, co.w * __expf(power));
                    if (alpha < (1.0f / 255.0f)) continue;
                    float test_T = T * (1.0f - alpha);
                    if (test_T < t_thresh) {
                        done = true;
                        break;
                    }
                    float4 col = collected_rgb[j];
                    float w = alpha * T;
                    C0 += col.x * w;
                    C1 += col.y * w;
                    C2 += col.z * w;
                    T = test_T;
                    last_contributor = contributor;
                }
            }
        }
    }

    if (inside) {
        size_t hw = size_t(H) * W;
        out_color[pix_id] = C0 + T * bg_color[0];
        out_color[hw + pix_id] = C1 + T * bg_color[1];
        out_color[2 * hw + pix_id] = C2 + T * bg_color[2];
        n_contrib[pix_id] = last_contributor;
        if constexpr (SAVE_SAMPLE_STATE) {
            pixel_color_T[pix_id] = make_float4(C0, C1, C2, T);
        }
    }

    if constexpr (SAVE_SAMPLE_STATE) {
        uint32_t m = last_contributor;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            m = max(m, __shfl_down_sync(0xffffffff, m, off));
        __shared__ uint32_t wmax[8];
        int lane = rank & 31;
        int warp = rank >> 5;
        if (lane == 0) wmax[warp] = m;
        __syncthreads();
        if (warp == 0) {
            uint32_t v = (lane < 8) ? wmax[lane] : 0u;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                v = max(v, __shfl_down_sync(0xffffffff, v, off));
            if (lane == 0) max_contrib[tile_id] = v;
        }
    }
}

__global__ void __launch_bounds__(BLOCK_SIZE)
accumMetricFromCachedCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ conic_opacity,
    const uint32_t* __restrict__ n_contrib,
    const int* __restrict__ metric_map,
    int* __restrict__ metric_count)
{
    uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t rank = ty * BLOCK_X + tx;
    uint32_t pix_x = blockIdx.x * BLOCK_X + tx;
    uint32_t pix_y = blockIdx.y * BLOCK_Y + ty;
    uint32_t pix_id = pix_y * W + pix_x;
    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);
    bool flag = inside && (metric_map[pix_id] != 0);

    if (!__syncthreads_or(flag)) return;

    uint32_t tile_id = blockIdx.y * horizontal_blocks + blockIdx.x;
    uint2 range = ranges[tile_id];
    int total = (int)(range.y - range.x);
    if (total <= 0) return;

    uint32_t lc = flag ? n_contrib[pix_id] : 0u;
    if (!__syncthreads_or(lc > 0u)) return;

    float2 pixf = { (float)pix_x, (float)pix_y };
    int lane = rank & 31;

    __shared__ uint32_t collected_id[BLOCK_SIZE];
    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_co[BLOCK_SIZE];
    __shared__ float collected_pmin[BLOCK_SIZE];

    int rounds = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    for (int i = 0; i < rounds; ++i) {
        int base = i * BLOCK_SIZE;
        if (!__syncthreads_or(lc > (uint32_t)base)) break;

        int progress = base + (int)rank;
        if (progress < total) {
            uint32_t cid = point_list[range.x + progress];
            collected_id[rank] = cid;
            collected_xy[rank] = __ldg(&points_xy_image[cid]);
            float4 co = __ldg(&conic_opacity[cid]);
            collected_co[rank] = co;
            collected_pmin[rank] = (co.w >= (1.0f / 255.0f)) ? (-__logf(co.w * 255.0f) - 1e-3f) : 1.0f;
        }
        __syncthreads();

        int batch_len = min(BLOCK_SIZE, total - base);
        for (int j = 0; j < batch_len; ++j) {
            uint32_t contrib = (uint32_t)(base + j + 1);
            bool hit = false;
            if (flag && contrib <= lc) {
                float2 xy = collected_xy[j];
                float dx = xy.x - pixf.x;
                float dy = xy.y - pixf.y;
                float4 co = collected_co[j];
                float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
                if (power <= 0.0f && power >= collected_pmin[j]) {
                    float alpha = fminf(0.99f, co.w * __expf(power));
                    if (alpha >= (1.0f / 255.0f)) hit = true;
                }
            }
            uint32_t mask = __ballot_sync(0xffffffff, hit);
            if (lane == 0 && mask) {
                atomicAdd(&metric_count[collected_id[j]], __popc(mask));
            }
        }
        __syncthreads();
    }
}

} // anonymous namespace

extern "C" void launch_raster_forward_raw_crop(
    int P, int degree, int W, int H,
    int W_full, int H_full, float crop_ox, float crop_oy, float t_thresh,
    const float* bg, const float* means3D, const float* dc, const float* shs_soa,
    const float* raw_opacity, const float* raw_scales, float scale_modifier,
    const float* raw_rotations, const float* viewmatrix, const float* projmatrix,
    const float* campos, float mult, float tan_fovx, float tan_fovy,
    bool save_sample_state,
    float* out_color, int* radii,
    void* stream_ptr)
{
    if (P == 0) return;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    g_cache.ensure_pinned();
    const float focal_y = H_full / (2.0f * tan_fovy);
    const float focal_x = W_full / (2.0f * tan_fovx);
    dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    int num_tiles = (int)(tile_grid.x * tile_grid.y);
    bool use_u32 = (num_tiles <= 16384);
    int tile_bits = (int)getHigherMsb((uint32_t)num_tiles);
    int depth_bits = use_u32 ? (32 - tile_bits) : 32;

    g_cache.geom_ws.ensure(requiredBytes<GeomState>(P));
    char* gptr = (char*)g_cache.geom_ws.ptr;
    GeomState geom = GeomState::fromChunk(gptr, P);

    g_cache.img_ws.ensure(requiredBytes<ImageState>((size_t)W * H));
    char* iptr = (char*)g_cache.img_ws.ptr;
    ImageState img = ImageState::fromChunk(iptr, (size_t)W * H);

    int p_blocks = (P + 255) / 256;
    #define LAUNCH_PREP(D) preprocessFwdRawSoACUDA<D><<<p_blocks, 256, 0, stream>>>( \
        P, means3D, raw_scales, scale_modifier, raw_rotations, raw_opacity, dc, shs_soa, \
        geom.clamped, viewmatrix, projmatrix, (const float3*)campos, mult, \
        W_full, H_full, crop_ox, crop_oy, tan_fovx, tan_fovy, focal_x, focal_y, radii, \
        geom.means2D, geom.depths, geom.cov3D, geom.rgb4, geom.conic_opacity, \
        tile_grid, geom.tiles_touched)
    switch (degree) {
        case 0: LAUNCH_PREP(0); break;
        case 1: LAUNCH_PREP(1); break;
        case 2: LAUNCH_PREP(2); break;
        default: LAUNCH_PREP(3); break;
    }
    #undef LAUNCH_PREP

    cub_scan_u32(geom.scanning_space, geom.scan_size, geom.tiles_touched, geom.point_offsets, P, stream);
    cudaMemcpyAsync(g_cache.h_pinned_int, geom.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    int R = g_cache.h_pinned_int[0];

    cudaMemsetAsync(img.ranges, 0, num_tiles * sizeof(uint2), stream);
    int B = 0;
    if (R > 0) {
        g_cache.bin_ws.ensure(requiredBinningBytes(R, use_u32));
        char* bptr = (char*)g_cache.bin_ws.ptr;
        BinningState bin = BinningState::fromChunk(bptr, R, use_u32);
        if (use_u32) {
            duplicateWithKeysCUDA<uint32_t, true><<<p_blocks, 256, 0, stream>>>(
                P, mult, depth_bits, geom.means2D, geom.depths, geom.point_offsets,
                geom.conic_opacity, geom.tiles_touched, tile_grid,
                (uint32_t*)bin.keys_unsorted, bin.point_list_unsorted);
            cub_sort_u32(bin.sort_space, bin.sort_size,
                (uint32_t*)bin.keys_unsorted, (uint32_t*)bin.keys,
                bin.point_list_unsorted, bin.point_list, R, 32, stream);
            identifyTileRangesCUDA<uint32_t, true><<<(R + 255) / 256, 256, 0, stream>>>(
                R, (uint32_t*)bin.keys, img.ranges, depth_bits);
        } else {
            duplicateWithKeysCUDA<uint64_t, false><<<p_blocks, 256, 0, stream>>>(
                P, mult, 32, geom.means2D, geom.depths, geom.point_offsets,
                geom.conic_opacity, geom.tiles_touched, tile_grid,
                (uint64_t*)bin.keys_unsorted, bin.point_list_unsorted);
            cub_sort_u64(bin.sort_space, bin.sort_size,
                (uint64_t*)bin.keys_unsorted, (uint64_t*)bin.keys,
                bin.point_list_unsorted, bin.point_list, R, 32 + tile_bits, stream);
            identifyTileRangesCUDA<uint64_t, false><<<(R + 255) / 256, 256, 0, stream>>>(
                R, (uint64_t*)bin.keys, img.ranges, 32);
        }

        if (save_sample_state) {
            perTileBucketCountCUDA<<<(num_tiles + 255) / 256, 256, 0, stream>>>(num_tiles, img.ranges, img.bucket_count);
            cub_scan_u32(img.bucket_scan_space, img.bucket_scan_size, img.bucket_count, img.bucket_offsets, num_tiles, stream);
            cudaMemcpyAsync(g_cache.h_pinned_int + 1, img.bucket_offsets + num_tiles - 1, sizeof(int), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            B = g_cache.h_pinned_int[1];
            if (B > 0) {
                g_cache.sample_ws.ensure(requiredBytes<SampleState>(B));
            }
        }
    }

    char* bptr2 = (char*)g_cache.bin_ws.ptr;
    BinningState bin2 = R > 0 ? BinningState::fromChunk(bptr2, R, use_u32) : BinningState{};
    char* sptr = (char*)g_cache.sample_ws.ptr;
    SampleState samp = (save_sample_state && B > 0) ? SampleState::fromChunk(sptr, B) : SampleState{};

    if (save_sample_state) {
        renderFwdCUDA<true><<<tile_grid, block, 0, stream>>>(
            img.ranges, bin2.point_list, img.bucket_offsets, samp.bucket_to_tile, samp.tar_h4,
            W, H, geom.means2D, geom.rgb4, geom.conic_opacity,
            img.pixel_color_T, img.n_contrib, img.max_contrib, bg, out_color, t_thresh);
    } else {
        renderFwdCUDA<false><<<tile_grid, block, 0, stream>>>(
            img.ranges, bin2.point_list, nullptr, nullptr, nullptr,
            W, H, geom.means2D, geom.rgb4, geom.conic_opacity,
            nullptr, img.n_contrib, nullptr, bg, out_color, t_thresh);
    }

    g_cache.ptrs = {
        geom.means2D, geom.cov3D, geom.conic_opacity, geom.rgb4, geom.clamped,
        img.ranges, img.n_contrib, img.max_contrib, img.pixel_color_T, img.bucket_offsets,
        bin2.point_list, samp.bucket_to_tile, samp.tar_h4
    };
    g_cache.last_P = P;
    g_cache.last_R = R;
    g_cache.last_B = B;
    g_cache.last_W = W;
    g_cache.last_H = H;
    g_cache.last_W_full = W_full;
    g_cache.last_H_full = H_full;
    g_cache.last_u32 = use_u32;
    g_cache.last_depth_bits = depth_bits;
}

extern "C" void launch_raster_forward_raw(
    int P, int degree, int W, int H,
    const float* bg, const float* means3D, const float* dc, const float* shs_soa,
    const float* raw_opacity, const float* raw_scales, float scale_modifier,
    const float* raw_rotations, const float* viewmatrix, const float* projmatrix,
    const float* campos, float mult, float tan_fovx, float tan_fovy,
    bool save_sample_state,
    float* out_color, int* radii,
    void* stream_ptr)
{
    launch_raster_forward_raw_crop(
        P, degree, W, H, W, H, 0.0f, 0.0f, 0.0001f,
        bg, means3D, dc, shs_soa, raw_opacity, raw_scales, scale_modifier,
        raw_rotations, viewmatrix, projmatrix, campos, mult, tan_fovx, tan_fovy,
        save_sample_state, out_color, radii, stream_ptr);
}

extern "C" void launch_accum_metric_cached(
    const int* metric_map, int* metric_count, void* stream_ptr)
{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int P = g_cache.last_P, R = g_cache.last_R, W = g_cache.last_W, H = g_cache.last_H;
    if (P == 0) return;
    cudaMemsetAsync(metric_count, 0, size_t(P) * sizeof(int), stream);
    if (R == 0) return;
    dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    accumMetricFromCachedCUDA<<<tile_grid, block, 0, stream>>>(
        g_cache.ptrs.ranges, g_cache.ptrs.point_list, W, H,
        g_cache.ptrs.means2D, g_cache.ptrs.conic_opacity,
        g_cache.ptrs.n_contrib, metric_map, metric_count);
}

extern "C" float* get_ssim_workspace(size_t bytes) {
    g_cache.ssim_ws.ensure(bytes);
    return (float*)g_cache.ssim_ws.ptr;
}
