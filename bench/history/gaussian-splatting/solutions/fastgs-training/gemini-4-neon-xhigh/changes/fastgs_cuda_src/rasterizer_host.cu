#include "fastgs_common.cuh"
#include <cub/device/device_scan.cuh>
#include <stdexcept>
#include <string>

namespace fastgs {

size_t cubRadixSortTempBytes(int count);
void cubRadixSortPairs(
    void* temp_storage, size_t temp_bytes,
    const uint64_t* keys_in, uint64_t* keys_out,
    const uint32_t* vals_in, uint32_t* vals_out,
    int count, int begin_bit, int end_bit,
    cudaStream_t stream);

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

struct GrowBuf {
    char* ptr = nullptr;
    size_t cap = 0;

    char* ensure(size_t need) {
        if (need > cap) {
            if (ptr) cudaFree(ptr);
            size_t alloc_sz = (need < 65536) ? 65536 : (need + (need >> 2));
            cudaError_t err = cudaMalloc(&ptr, alloc_sz);
            if (err != cudaSuccess) {
                err = cudaMalloc(&ptr, need);
                if (err != cudaSuccess) {
                    cap = 0; ptr = nullptr;
                    throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
                }
                cap = need;
            } else {
                cap = alloc_sz;
            }
        }
        return ptr;
    }
};

struct Workspace {
    GrowBuf geom_buf;
    GrowBuf img_buf;
    GrowBuf binning_buf;
    GrowBuf sample_buf;
    GrowBuf bwd_scratch;
    GrowBuf ssim_scratch;
    GrowBuf score_scratch;

    int* h_num_rendered = nullptr;
    uint32_t* h_bucket_sum = nullptr;
    float* h_scalars = nullptr;
    cudaEvent_t bucket_event = nullptr;

    GeometryState geom{};
    ImageState img{};
    BinningState binning{};
    SampleState sample{};
    int last_P = 0;
    int last_R = 0;
    int last_W = 0;
    int last_H = 0;
    int last_num_tiles = 0;
    bool bucket_sum_pending = false;

    void init_pinned() {
        if (!h_num_rendered) {
            cudaHostAlloc(&h_num_rendered, sizeof(int), cudaHostAllocDefault);
            cudaHostAlloc(&h_bucket_sum, sizeof(uint32_t), cudaHostAllocDefault);
            cudaHostAlloc(&h_scalars, 2 * sizeof(float), cudaHostAllocDefault);
            cudaEventCreateWithFlags(&bucket_event, cudaEventDisableTiming);
        }
    }
};

static Workspace& ws() {
    static Workspace w;
    w.init_pinned();
    return w;
}

static size_t layoutGeometry(char* chunk, size_t P, GeometryState& g) {
    char* base = chunk;
    obtain(chunk, g.depths, P);
    obtain(chunk, g.clamped, P);
    obtain(chunk, g.means2D, P);
    obtain(chunk, g.cov3D, P * 6);
    obtain(chunk, g.conic_opacity, P);
    obtain(chunk, g.rgb, P * 3);
    obtain(chunk, g.tiles_touched, P);
    obtain(chunk, g.tile_rects, P);
    obtain(chunk, g.point_offsets, P);
    g.scan_size = 0;
    cub::DeviceScan::InclusiveSum(nullptr, g.scan_size, g.tiles_touched, g.point_offsets, (int)P);
    obtain(chunk, g.scanning_space, g.scan_size);
    return (size_t)(chunk - base) + 128;
}

static size_t layoutImage(char* chunk, size_t Npix, size_t Ntiles, ImageState& im) {
    char* base = chunk;
    obtain(chunk, im.accum_alpha, Npix);
    obtain(chunk, im.n_contrib, Npix);
    obtain(chunk, im.pixel_colors, Npix * 3);
    obtain(chunk, im.ranges, Ntiles);
    obtain(chunk, im.max_contrib, Ntiles);
    obtain(chunk, im.bucket_count, Ntiles);
    obtain(chunk, im.bucket_offsets, Ntiles);
    im.bucket_scan_size = 0;
    cub::DeviceScan::InclusiveSum(nullptr, im.bucket_scan_size, im.bucket_count, im.bucket_offsets, (int)Ntiles);
    obtain(chunk, im.bucket_scan_space, im.bucket_scan_size);
    return (size_t)(chunk - base) + 128;
}

static size_t layoutBinning(char* chunk, size_t R, BinningState& b) {
    char* base = chunk;
    obtain(chunk, b.keys_unsorted, R);
    obtain(chunk, b.keys_sorted, R);
    obtain(chunk, b.vals_unsorted, R);
    obtain(chunk, b.vals_sorted, R);
    b.sort_size = cubRadixSortTempBytes((int)R);
    obtain(chunk, b.sort_space, b.sort_size);
    return (size_t)(chunk - base) + 128;
}

static size_t layoutSample(char* chunk, size_t B, SampleState& s) {
    char* base = chunk;
    obtain(chunk, s.bucket_to_tile, B);
    obtain(chunk, s.sampled_tar, B * BLOCK_SIZE);
    return (size_t)(chunk - base) + 128;
}

ForwardResult runForward(
    int P, int D, int M,
    const float* bg,
    int W, int H,
    int W_full, int H_full,
    int crop_x0, int crop_y0,
    const float* means3D,
    const float* dc,
    const float* shs,
    const float* opacities_raw,
    const float* scales_raw,
    float scale_modifier,
    const float* rotations_raw,
    const float* viewmatrix,
    const float* projmatrix,
    const float* campos,
    float mult,
    float tan_fovx, float tan_fovy,
    float* out_color,
    int* radii,
    bool save_for_backward,
    bool bg_nonzero,
    cudaStream_t stream)
{
    Workspace& w = ws();
    dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    int num_tiles = (int)(tile_grid.x * tile_grid.y);

    if (P == 0) {
        w.last_P = 0; w.last_R = 0; w.last_W = W; w.last_H = H; w.last_num_tiles = num_tiles;
        w.bucket_sum_pending = false;
        return {0, num_tiles};
    }

    const float focal_y = (float)H_full / (2.0f * tan_fovy);
    const float focal_x = (float)W_full / (2.0f * tan_fovx);

    GeometryState gtmp{};
    size_t g_sz = layoutGeometry(nullptr, (size_t)P, gtmp);
    layoutGeometry(w.geom_buf.ensure(g_sz), (size_t)P, w.geom);

    ImageState itmp{};
    size_t i_sz = layoutImage(nullptr, (size_t)W * H, (size_t)num_tiles, itmp);
    layoutImage(w.img_buf.ensure(i_sz), (size_t)W * H, (size_t)num_tiles, w.img);

    launchPreprocessForward(
        P, D, M, means3D, scales_raw, scale_modifier, rotations_raw, opacities_raw,
        dc, shs, viewmatrix, projmatrix, campos, mult,
        W_full, H_full, crop_x0, crop_y0, focal_x, focal_y, tan_fovx, tan_fovy,
        radii, w.geom.means2D, w.geom.depths, w.geom.cov3D, w.geom.rgb,
        w.geom.conic_opacity, w.geom.clamped, tile_grid, w.geom.tiles_touched, w.geom.tile_rects, stream);

    cub::DeviceScan::InclusiveSum(
        w.geom.scanning_space, w.geom.scan_size,
        w.geom.tiles_touched, w.geom.point_offsets, P, stream);

    cudaMemcpyAsync(w.h_num_rendered, w.geom.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    int num_rendered = *w.h_num_rendered;

    cudaMemsetAsync(w.img.ranges, 0, (size_t)num_tiles * sizeof(uint2), stream);

    if (num_rendered > 0) {
        BinningState btmp{};
        size_t b_sz = layoutBinning(nullptr, (size_t)num_rendered, btmp);
        layoutBinning(w.binning_buf.ensure(b_sz), (size_t)num_rendered, w.binning);

        launchDuplicateWithKeys(
            P, mult, w.geom.means2D, w.geom.depths, w.geom.point_offsets,
            w.binning.keys_unsorted, w.binning.vals_unsorted,
            w.geom.conic_opacity, w.geom.tiles_touched, w.geom.tile_rects, tile_grid, stream);

        int bit = (int)getHigherMsb((uint32_t)num_tiles);
        // begin_bit=8 keeps 15 mantissa + 8 exponent bits (0.003% depth precision) while saving 1 full radix pass!
        cubRadixSortPairs(
            w.binning.sort_space, w.binning.sort_size,
            w.binning.keys_unsorted, w.binning.keys_sorted,
            w.binning.vals_unsorted, w.binning.vals_sorted,
            num_rendered, 8, 32 + bit, stream);

        launchIdentifyTileRanges(num_rendered, w.binning.keys_sorted, w.img.ranges, stream);
    }

    w.bucket_sum_pending = false;
    if (save_for_backward) {
        launchPerTileBucketCount(num_tiles, w.img.ranges, w.img.bucket_count, stream);
        cub::DeviceScan::InclusiveSum(
            w.img.bucket_scan_space, w.img.bucket_scan_size,
            w.img.bucket_count, w.img.bucket_offsets, num_tiles, stream);

        size_t max_buckets = (size_t)(num_rendered >> 5) + (size_t)num_tiles + 1;
        SampleState stmp{};
        size_t s_sz = layoutSample(nullptr, max_buckets, stmp);
        layoutSample(w.sample_buf.ensure(s_sz), max_buckets, w.sample);

        cudaMemcpyAsync(w.h_bucket_sum, w.img.bucket_offsets + num_tiles - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(w.bucket_event, stream);
        w.bucket_sum_pending = true;
    }

    launchRenderForward(
        tile_grid, block,
        w.img.ranges,
        num_rendered > 0 ? w.binning.vals_sorted : nullptr,
        w.img.bucket_offsets,
        save_for_backward ? w.sample.bucket_to_tile : nullptr,
        save_for_backward ? w.sample.sampled_tar : nullptr,
        W, H,
        w.geom.means2D,
        w.geom.rgb,
        w.geom.conic_opacity,
        w.img.accum_alpha,
        w.img.n_contrib,
        w.img.max_contrib,
        w.img.pixel_colors,
        bg,
        out_color,
        save_for_backward,
        bg_nonzero,
        stream);

    w.last_P = P;
    w.last_R = num_rendered;
    w.last_W = W;
    w.last_H = H;
    w.last_num_tiles = num_tiles;
    return {num_rendered, num_tiles};
}

void runBackward(
    int P, int D, int M,
    const float* bg,
    int W, int H,
    int W_full, int H_full,
    const float* means3D,
    const float* dc,
    const float* shs,
    const float* scales_raw,
    float scale_modifier,
    const float* rotations_raw,
    const float* viewmatrix,
    const float* projmatrix,
    const float* campos,
    float tan_fovx, float tan_fovy,
    const int* radii,
    const float* out_color,
    const float* dL_dpix,
    float* grad_xyz,
    float* grad_dc,
    float* grad_sh,
    float* grad_scales_raw,
    float* grad_rotations_raw,
    float* grad_opacity_raw,
    bool record_stats,
    bool bg_nonzero,
    float sh_grad_scale,
    bool skip_sh_pos_grad,
    float* max_radii2D,
    float* xyz_grad_accum,
    float* xyz_grad_accum_abs,
    float* denom,
    cudaStream_t stream)
{
    Workspace& w = ws();
    if (P == 0 || w.last_R == 0) return;

    uint32_t bucket_sum = 0;
    if (w.bucket_sum_pending) {
        cudaEventSynchronize(w.bucket_event);
        bucket_sum = *w.h_bucket_sum;
        w.bucket_sum_pending = false;
    }
    if (bucket_sum == 0) return;

    size_t scratch_bytes = (size_t)P * 12 * sizeof(float) + 512;
    char* sptr = w.bwd_scratch.ensure(scratch_bytes);
    float4* dL_dmean2D; float4* dL_dconic; float* dL_dopacity; float* dL_dcolor;
    char* cur = sptr;
    obtain(cur, dL_dmean2D, (size_t)P);
    obtain(cur, dL_dconic, (size_t)P);
    obtain(cur, dL_dopacity, (size_t)P);
    obtain(cur, dL_dcolor, (size_t)P * 3);
    cudaMemsetAsync(sptr, 0, (size_t)(cur - sptr), stream);

    // When bg == 0, out_color IS pixel_colors (saves 19.9MB write in forward!)
    const float* pcol_ptr = bg_nonzero ? w.img.pixel_colors : out_color;

    launchRenderBackward(
        W, H, W_full, H_full, (int)bucket_sum,
        w.img.ranges,
        w.binning.vals_sorted,
        w.img.bucket_offsets,
        w.sample.bucket_to_tile,
        w.sample.sampled_tar,
        bg,
        w.geom.means2D,
        w.geom.conic_opacity,
        w.geom.rgb,
        w.img.accum_alpha,
        w.img.n_contrib,
        w.img.max_contrib,
        pcol_ptr,
        dL_dpix,
        dL_dmean2D,
        dL_dconic,
        dL_dopacity,
        dL_dcolor,
        record_stats,
        bg_nonzero,
        stream);

    const float focal_y = (float)H_full / (2.0f * tan_fovy);
    const float focal_x = (float)W_full / (2.0f * tan_fovx);
    const float stat_scale = (float)((double)W * H / ((double)W_full * H_full));

    launchFusedBackwardPreprocess(
        P, D, M,
        means3D, radii, dc, shs, w.geom.clamped,
        scales_raw, rotations_raw, scale_modifier,
        w.geom.cov3D, w.geom.conic_opacity,
        viewmatrix, projmatrix,
        focal_x, focal_y, tan_fovx, tan_fovy, campos,
        dL_dmean2D, dL_dconic, dL_dopacity, dL_dcolor,
        grad_xyz, grad_dc, grad_sh, grad_scales_raw, grad_rotations_raw, grad_opacity_raw,
        record_stats, stat_scale, sh_grad_scale, skip_sh_pos_grad,
        max_radii2D, xyz_grad_accum, xyz_grad_accum_abs, denom,
        stream);
}

void runFusedL1SSIMBackward(
    int H, int W,
    int H_full, int W_full,
    int crop_x0, int crop_y0,
    float lambda_dssim,
    const float* img1,
    const float* img2,
    float* dL_dimg1,
    cudaStream_t stream)
{
    Workspace& w = ws();
    size_t plane3 = (size_t)3 * H * W;
    char* cur = w.ssim_scratch.ensure(plane3 * 3 * sizeof(float) + 512);
    float *dm_dmu1, *dm_dsig1, *dm_dsig12;
    obtain(cur, dm_dmu1, plane3);
    obtain(cur, dm_dsig1, plane3);
    obtain(cur, dm_dsig12, plane3);

    launchFusedL1SSIMGrad(
        H, W, H_full, W_full, crop_x0, crop_y0,
        lambda_dssim, img1, img2, dL_dimg1, dm_dmu1, dm_dsig1, dm_dsig12, stream);
}

float runSinglePassMetricScore(
    int P, int D, int M,
    const float* bg,
    int W, int H,
    const float* means3D,
    const float* dc,
    const float* shs,
    const float* opacities_raw,
    const float* scales_raw,
    float scale_modifier,
    const float* rotations_raw,
    const float* viewmatrix,
    const float* projmatrix,
    const float* campos,
    float mult,
    float tan_fovx, float tan_fovy,
    const float* gt_image,
    float loss_thresh,
    int* metric_count,
    bool bg_nonzero,
    cudaStream_t stream)
{
    Workspace& w = ws();
    size_t N = (size_t)W * H;
    size_t need = (3 * N + N + 4) * sizeof(float) + N + (size_t)P * sizeof(int) + 1024;
    char* cur = w.score_scratch.ensure(need);
    float* out_color; float* l1_per_pix; float* d_scalars; float* d_minmax; uint8_t* metric_map; int* tmp_radii;
    obtain(cur, out_color, 3 * N);
    obtain(cur, l1_per_pix, N);
    obtain(cur, d_scalars, 2);
    obtain(cur, d_minmax, 2);
    obtain(cur, metric_map, N);
    obtain(cur, tmp_radii, (size_t)P);

    ForwardResult fr = runForward(
        P, D, M, bg, W, H, W, H, 0, 0,
        means3D, dc, shs, opacities_raw, scales_raw, scale_modifier, rotations_raw,
        viewmatrix, projmatrix, campos, mult, tan_fovx, tan_fovy,
        out_color, tmp_radii, false /*save_for_backward*/, bg_nonzero, stream);

    cudaMemsetAsync(d_scalars, 0, 2 * sizeof(float), stream);
    float init_mm[2] = { 1e30f, -1e30f };
    cudaMemcpyAsync(d_minmax, init_mm, 2 * sizeof(float), cudaMemcpyHostToDevice, stream);

    launchFastMetricAndLoss(
        H, W, loss_thresh, out_color, gt_image,
        l1_per_pix, &d_scalars[0], &d_scalars[1], d_minmax, metric_map, stream);

    cudaMemcpyAsync(w.h_scalars, d_scalars, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream);

    if (fr.num_rendered > 0) {
        dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
        dim3 block(BLOCK_X, BLOCK_Y, 1);
        launchCountMetric(
            tile_grid, block,
            w.img.ranges, w.binning.vals_sorted, W, H,
            w.geom.means2D, w.geom.conic_opacity, w.img.max_contrib,
            metric_map, metric_count, stream);
    }

    cudaStreamSynchronize(stream);
    float ssim_mean = w.h_scalars[0] / (float)(3 * N);
    float l1_mean = w.h_scalars[1] / (float)N;
    return 0.8f * l1_mean + 0.2f * (1.0f - ssim_mean);
}

} // namespace fastgs
