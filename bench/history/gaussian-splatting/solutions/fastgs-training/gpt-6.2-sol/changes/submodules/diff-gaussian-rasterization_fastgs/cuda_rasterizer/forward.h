/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "raster_math.h"
#include <functional>

namespace FORWARD
{
    void covariance(int points, const float* scales, const float* rotations, float* output);

	// Perform initial steps for each Gaussian prior to rasterization.
	void preprocess(
		int P, int D, int M,
		const float* orig_points,
		const raster_math::vec3* scales,
		const float scale_modifier,
		const raster_math::vec4* rotations,
		const float* opacities,
		const float* dc,
		const float* shs,
		bool* clamped,
		const float* cov3D_precomp,
		const float* colors_precomp,
		const float* viewmatrix,
		const float* projmatrix,
		const raster_math::vec3* cam_pos,
        const float mult,
		const int W, int H,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		int* radii,
		float2* points_xy_image,
		float* depths,
		float* cov3Ds,
		float* colors,
		float4* conic_opacity,
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered);

	// Main rasterization method.
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		const uint32_t* per_tile_bucket_offset, uint32_t* bucket_to_tile,
		float* sampled_T, float* sampled_ar,
		int W, int H,
		const float2* points_xy_image,
		const float* features,
		const float4* conic_opacity,
		float* final_T,
		uint32_t* n_contrib,
		uint32_t* max_contrib,
		float* pixel_colors,
		const float* bg_color,
		float* out_color,
		const int* metric_map,
		bool get_flag,
		int* metricCount, int lattice_phase, int sample_stride, int compact_axis);

	void countMetric(
		dim3 grid, dim3 block, const uint2* ranges, const uint32_t* point_list,
		int width, int height, const float2* points, const float4* conic_opacity,
		const uint32_t* last_contributor, const int* metric_map, int* counts);
}


#endif
