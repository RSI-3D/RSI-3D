#pragma once

#include <cuda_runtime.h>
#include <cstdint>

struct FastGSProfile {
    int P_orig = 0;
    int P_alive = 0;
    int n_clusters = 0;
    int n_large = 0;
    int num_vis = 0;
    int num_pairs = 0;
    int num_large_vis = 0;
    int num_heavy_tiles = 0;
    int overflow = 0;
    float t_prep_ms = 0.0f;
    float t_large_ms = 0.0f;
    float t_scan_scatter_ms = 0.0f;
    float t_sort_tiles_ms = 0.0f;
    float t_sh_ms = 0.0f;
    float t_heavy_ms = 0.0f;
    float t_render_ms = 0.0f;
    float t_total_ms = 0.0f;
};

bool fastgs_opt_model_matches(
    uintptr_t xyz_ptr, uintptr_t sc_ptr, uintptr_t rt_ptr, uintptr_t op_ptr, uintptr_t dc_ptr, uintptr_t sh_ptr,
    int64_t xyz_ver, int64_t sc_ver, int64_t rt_ver, int64_t op_ver, int64_t dc_ver, int64_t sh_ver,
    int P, int sh_deg, int M, float scale_modifier);

void fastgs_opt_prepare_model(
    const float* xyz,
    const float* scales,
    const float* rots,
    const float* opacities,
    const float* dc,
    const float* shs,
    int P,
    int sh_deg,
    int M,
    float scale_modifier,
    uintptr_t xyz_ptr, uintptr_t sc_ptr, uintptr_t rt_ptr, uintptr_t op_ptr, uintptr_t dc_ptr, uintptr_t sh_ptr,
    int64_t xyz_ver, int64_t sc_ver, int64_t rt_ver, int64_t op_ver, int64_t dc_ver, int64_t sh_ver,
    cudaStream_t stream);

void fastgs_opt_render(
    const float* dc,
    const float* shs,
    const float* viewmatrix,
    const float* projmatrix,
    const float* cam_pos,
    const float* bg_color,
    float mult,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float* out_color,
    cudaStream_t stream,
    FastGSProfile* prof);
