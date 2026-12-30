#pragma once

#include <torch/extension.h>
#include <tuple>

std::tuple<torch::Tensor, torch::Tensor> PrecomputeCov3DCUDA(
    const torch::Tensor& scales,
    const torch::Tensor& rotations);

torch::Tensor ComputeMortonCodesCUDA(
    const torch::Tensor& normed_xyz);

torch::Tensor RasterizeGaussiansInferCUDA(
    const torch::Tensor& background,
    const torch::Tensor& xyz_op,
    const torch::Tensor& cov3d_a,
    const torch::Tensor& cov3d_b,
    const torch::Tensor& dc_tensor,
    const torch::Tensor& sh_rest_fp16,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const torch::Tensor& campos,
    const float tan_fovx,
    const float tan_fovy,
    const int image_height,
    const int image_width,
    const int degree,
    const int max_coeffs,
    const float mult);
