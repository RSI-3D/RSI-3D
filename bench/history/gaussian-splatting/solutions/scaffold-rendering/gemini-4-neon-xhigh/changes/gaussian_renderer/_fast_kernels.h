#pragma once
#include <cuda_runtime.h>
#include <cstdint>

struct MLPWeightsHost {
    float W1_op_v[32][4];
    float W1_col_v[32][4];
    float W1_cov_v[32][4];
    float W2_op[10][32];
    float b2_op[10];
    float W2_col[30][32];
    float b2_col[30];
    float W2_cov[70][32];
    float b2_cov[70];
    int add_op_dist;
    int add_col_dist;
    int add_cov_dist;
    int pad;
};

void launch_compute_anchor_cov3d(
    cudaStream_t stream,
    int N,
    const float* scales,
    const float* rotations,
    float* out_cov3d
);

void upload_mlp_weights(cudaStream_t stream, const MLPWeightsHost& w);

void launch_prefilter_anchors(
    cudaStream_t stream,
    int N,
    const float* anchor,
    const float* anchor_cov3d,
    const float* viewmatrix,
    const float* projmatrix,
    float tan_fovx,
    float tan_fovy,
    float scale_modifier,
    int H, int W,
    uint8_t* out_mask,
    uint64_t mask_ptr_key
);

// tile_mode:
//   3 = 16x16, 4 warps (128t), 2x1/t, exact 4-bit 8x8 qmask
//   5 = 16x16, 8 warps (256t), 1x1/t, exact 8-bit 8x4 omask
//   6 = 16x16, 4 warps (128t), 2x1/t, exact 4-bit 8x8 qmask + FP16 L2 (__hfma2)
//   7 = 16x16, 8 warps (256t), 1x1/t, exact 8-bit 8x4 omask + FP16 L2 (__hfma2)
void launch_fused_scaffold_render_v2(
    cudaStream_t stream,
    int N_total,
    const float* anchor,
    const float* static_xyz,
    const float* static_scale_base,
    const void* s_op_fp16,
    const void* s_col_fp16,
    const void* s_cov_fp16,
    const uint8_t* visible_mask,
    uint64_t mask_ptr_key,
    const float* bg_color,
    const float* cam_pos,
    const float* viewmatrix,
    const float* projmatrix,
    float tan_fovx,
    float tan_fovy,
    float scale_modifier,
    int H, int W,
    int tile_mode,
    int sort_bits,
    float* out_color,
    bool do_profile,
    float* prof_times
);

void launch_fast_rasterize_only(
    cudaStream_t stream,
    int P, int H, int W,
    const float* bg,
    const float* means3D,
    const float* colors,
    const float* opacity,
    const float* scales,
    const float* rotations,
    float scale_modifier,
    const float* viewmatrix,
    const float* projmatrix,
    float tan_fovx,
    float tan_fovy,
    float* out_color,
    int* radii
);
