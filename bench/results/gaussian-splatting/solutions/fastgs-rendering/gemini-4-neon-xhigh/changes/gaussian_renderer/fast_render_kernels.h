#pragma once
#include <cuda_runtime.h>
#include <cstdint>

void fast_prepare_model(
    int P, int M,
    const float* xyz,
    const float* dc,
    const float* shs,
    const float* raw_opacity,
    const float* raw_scaling,
    const float* raw_rotation,
    const float* bbox_min,
    const float* bbox_max,
    float scale_modifier,
    float* out_xyz_op,       // (P, 4) float4: x, y, z, opacity
    float* out_cov3D_t,      // (P, 8) 2x float4: c0,c1,c2,c3, c4,c5,t_base,r3d_base
    float* out_dc,           // (P, 4) float4: dc0,dc1,dc2,0
    uint16_t* out_sh_h16,    // (P, 48) 6x uint4 half
    float* out_cluster_aabb, // (num_clusters, 8) 2x float4: min_xyz+pad, max_xyz+max_r3d
    cudaStream_t stream);

void fast_render_forward(
    int P, int sh_degree,
    const float* xyz_op,
    const float* cov3D_t,
    const float* dc,
    const uint16_t* sh_h16,
    const float* cluster_aabb,
    const float* bg_color,
    const float* viewmatrix,
    const float* projmatrix,
    const float* campos,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float mult,
    float* out_color,
    bool profile,
    cudaStream_t stream);
