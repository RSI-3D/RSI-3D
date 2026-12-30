#pragma once

#include <cstdint>
#include <functional>

void launch_fastgs_infer(
    int P,
    int D,
    const float* background,
    int W,
    int H,
    const float* means3D,
    const float* base_rgb,
    const uint16_t* sh_coeff,
    const float* opacities,
    const float* cov3D,
    const float* viewmatrix,
    const float* projmatrix,
    const float* cam_pos,
    float mult,
    float tan_fovx,
    float tan_fovy,
    float* out_color,
    std::function<char*(size_t)> geometry_buffer,
    std::function<char*(size_t)> binning_buffer,
    std::function<char*(size_t)> image_buffer);
