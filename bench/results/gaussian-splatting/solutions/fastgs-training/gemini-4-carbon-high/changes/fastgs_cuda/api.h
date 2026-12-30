#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

namespace fastgs {

struct MultiAdamArgs {
    float* param[6];
    float* grad[6];
    float* exp_avg[6];
    float* exp_avg_sq[6];
    float step_size[6];
    float bc2_sqrt[6];
    int offset[7];      // 4-aligned virtual start offset for each tensor
    int len[6];         // actual numel of each tensor
    int n_tensors;
    float beta1;
    float beta2;
    float eps;
};

void launch_multi_tensor_adam(const MultiAdamArgs& args, cudaStream_t stream);

size_t cub_inclusive_sum_u32_bytes(int num_items);
void cub_inclusive_sum_u32(
    void* d_temp, size_t temp_bytes,
    const uint32_t* d_in, uint32_t* d_out,
    int num_items, cudaStream_t stream);

size_t cub_radix_sort_pairs_u64_u32_bytes(int num_items);
void cub_radix_sort_pairs_u64_u32(
    void* d_temp, size_t temp_bytes,
    const uint64_t* d_keys_in, uint64_t* d_keys_out,
    const uint32_t* d_vals_in, uint32_t* d_vals_out,
    int num_items, int begin_bit, int end_bit,
    cudaStream_t stream);

void fused_l1_ssim_fwd_bwd(
    int H, int W,
    float lambda_dssim,
    float grad_scale,
    const float* img1,
    const float* img2,
    float* dm_dmu1,
    float* dm_dsigma1_sq,
    float* dm_dsigma12,
    float* dL_dimg1,
    cudaStream_t stream);

void fused_ssim_infer_map(
    int H, int W,
    const float* img1,
    const float* img2,
    float* ssim_map,
    cudaStream_t stream);

struct RasterWorkspace {
    char* geom_buf = nullptr;
    size_t geom_cap = 0;

    char* binning_buf = nullptr;
    size_t binning_cap = 0;

    char* img_buf = nullptr;
    size_t img_cap = 0;

    char* sample_buf = nullptr;
    size_t sample_cap = 0;

    float* grad_work_buf = nullptr;
    size_t grad_work_cap_bytes = 0;

    int* radii_buf = nullptr;
    size_t radii_cap_P = 0;

    int* visible_ids_buf = nullptr;
    size_t visible_ids_cap_P = 0;

    uint4* active_buckets_buf = nullptr;
    size_t active_buckets_cap = 0;

    uint32_t* d_counters = nullptr; // [0]: num_visible, [1]: active_buckets

    float* img_work_buf = nullptr; // out_color(3HW) + dm_dmu1(3HW) + dm_dsigma1_sq(3HW) + dm_dsigma12(3HW) + dL_dimg(3HW) = 15HW floats
    size_t img_work_cap_HW = 0;

    int* pinned_ints = nullptr; // [0]: num_rendered, [1]: num_visible_warps, [2]: active_buckets
    cudaEvent_t bucket_event = nullptr;

    // Cached CUB temp sizes
    int last_scan_P = -1;
    size_t cached_geom_scan_sz = 0;
    int last_scan_tiles = -1;
    size_t cached_bucket_scan_sz = 0;

    // Direct pointers saved by raster_forward_train for raster_backward_accum (avoids CUB headers in raster_bwd.cu!)
    int cur_num_visible = 0;
    bool* cur_clamped = nullptr;
    float2* cur_extent2D = nullptr;
    float2* cur_means2D = nullptr;
    float* cur_cov3D = nullptr;
    float4* cur_conic_opacity = nullptr;
    float* cur_rgb = nullptr;
    uint32_t* cur_point_list = nullptr;
    uint2* cur_ranges = nullptr;
    uint32_t* cur_n_contrib = nullptr;
    float4* cur_tile_final = nullptr; // tile-linear (T_final, C0, C1, C2)
    float4* cur_sampled_Tar = nullptr; // bucket-tile-linear (T, C0, C1, C2)

    // Cached metadata from last forwardInfer for fast metric counting reuse
    int cached_P = 0;
    int cached_W = 0;
    int cached_H = 0;
    int cached_R = 0;
    float2* infer_means2D = nullptr;
    float4* infer_conic_opacity = nullptr;
    uint32_t* infer_point_list = nullptr;
    uint2* infer_ranges = nullptr;

    void ensure_pinned();
    char* ensure_geom(size_t bytes);
    char* ensure_binning(size_t bytes);
    char* ensure_img(size_t bytes);
    char* ensure_sample(size_t bytes);
    float* ensure_grad_work(size_t P);
    int* ensure_radii(size_t P);
    int* ensure_visible_ids(size_t P);
    uint4* ensure_active_buckets(size_t B);
    float* ensure_img_work(size_t HW);
};

RasterWorkspace& get_workspace();

struct ForwardResult {
    int num_rendered;
    int num_buckets_cap;
    float* out_color;
    int* radii;
};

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
    cudaStream_t stream);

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
    cudaStream_t stream);

void raster_count_metric_cached(
    RasterWorkspace& ws,
    const int* metric_map,
    int* metric_counts_out,
    cudaStream_t stream);

void raster_backward_accum(
    RasterWorkspace& ws,
    int P, int active_sh_deg, int max_sh_rest_coeffs,
    int R, int B_cap,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float scale_modifier,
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
    const float* dL_dpix,
    float* grad_xyz,
    float* grad_dc,
    float* grad_sh,
    float* grad_opacity,
    float* grad_scaling,
    float* grad_rotation,
    bool accum_densify_stats,
    float* max_radii2D,
    float* xyz_grad_accum,
    float* xyz_grad_accum_abs,
    float* denom,
    cudaStream_t stream);

} // namespace fastgs
