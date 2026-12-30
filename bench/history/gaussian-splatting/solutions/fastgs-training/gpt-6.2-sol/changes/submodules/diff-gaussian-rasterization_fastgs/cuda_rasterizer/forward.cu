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

#include "forward.h"
#include "auxiliary.h"
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cub/block/block_reduce.cuh>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ raster_math::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const raster_math::vec3* means, raster_math::vec3 campos, const float* dc, const float* shs, bool* clamped)
{
	// The implementation is loosely based on code for 
	// "Differentiable Point-Based Radiance Fields for 
	// Efficient View Synthesis" by Zhang et al. (2022)
	raster_math::vec3 pos = means[idx];
	raster_math::vec3 dir = pos - campos;
	dir = dir / raster_math::length(dir);

	raster_math::vec3* direct_color = ((raster_math::vec3*)dc) + idx;
	raster_math::vec3* sh = ((raster_math::vec3*)shs) + idx * max_coeffs;
	raster_math::vec3 result = SH_C0 * direct_color[0];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * sh[0] + SH_C1 * z * sh[1] - SH_C1 * x * sh[2];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * sh[3] +
				SH_C2[1] * yz * sh[4] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh[5] +
				SH_C2[3] * xz * sh[6] +
				SH_C2[4] * (xx - yy) * sh[7];

			if (deg > 2)
			{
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

	// RGB colors are clamped to positive values. If values are
	// clamped, we need to keep track of this for the backward pass.
	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return raster_math::max(result, 0.0f);
}

// Forward version of 2D covariance matrix computation
__device__ float3 computeCov2D(const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float* cov3D, const float* viewmatrix)
{
	// The following models the steps outlined by equations 29
	// and 31 in "EWA Splatting" (Zwicker et al., 2002). 
	// Additionally considers aspect / scaling of viewport.
	// Transposes used to account for row-/column-major conventions.
	float3 t = transformPoint4x3(mean, viewmatrix);

	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;

	raster_math::mat3 J = raster_math::mat3(
		focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
		0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
		0, 0, 0);

	raster_math::mat3 W = raster_math::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	raster_math::mat3 T = W * J;

	raster_math::mat3 Vrk = raster_math::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	raster_math::mat3 cov = raster_math::transpose(T) * raster_math::transpose(Vrk) * T;

	// Apply low-pass filter: every Gaussian should be at least
	// one pixel wide/high. Discard 3rd row and column.
	cov[0][0] += 0.3f;
	cov[1][1] += 0.3f;
	return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

// Forward method for converting scale and rotation properties of each
// Gaussian to a 3D covariance matrix in world space. Also takes care
// of quaternion normalization.
__device__ void computeCov3D(const raster_math::vec3 scale, float mod, const raster_math::vec4 rot, float* cov3D)
{
	// Create scaling matrix
	raster_math::mat3 S = raster_math::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	// Normalize quaternion to get valid rotation
	raster_math::vec4 q = rot;// / raster_math::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	// Compute rotation matrix from quaternion
	raster_math::mat3 R = raster_math::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	raster_math::mat3 M = S * R;

	// Compute 3D world covariance matrix Sigma
	raster_math::mat3 Sigma = raster_math::transpose(M) * M;

	// Covariance is symmetric, only store upper right
	cov3D[0] = Sigma[0][0];
	cov3D[1] = Sigma[0][1];
	cov3D[2] = Sigma[0][2];
	cov3D[3] = Sigma[1][1];
	cov3D[4] = Sigma[1][2];
	cov3D[5] = Sigma[2][2];
}

// Perform initial steps for each Gaussian prior to rasterization.
__global__ void covarianceCUDA(
    int points, const raster_math::vec3* scales, const raster_math::vec4* rotations, float* output)
{
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point < points)
        computeCov3D(scales[point], 1.0f, rotations[point], output + size_t(point) * 6);
}

void FORWARD::covariance(int points, const float* scales, const float* rotations, float* output)
{
    if (points)
        covarianceCUDA<<<(points + 255) / 256, 256>>>(points,
            reinterpret_cast<const raster_math::vec3*>(scales),
            reinterpret_cast<const raster_math::vec4*>(rotations), output);
}

template<int C>
__global__ void preprocessCUDA(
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
	const float tan_fovx, float tan_fovy,
	const float focal_x, float focal_y,
	int* radii,
	float2* points_xy_image,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Initialize radius and touched tiles to 0. If this isn't changed,
	// this Gaussian will not be processed further.
	radii[idx] = 0;
	tiles_touched[idx] = 0;

	// Perform near culling, quit if outside.
	float3 p_view;
	if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
		return;

	// Transform point by projecting
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };

	// Bound an off-screen ellipse using its largest world-space scale and
	// the worst Jacobian allowed by the projection clamp. Keep a tile of
	// padding for the discrete bounding box.
	if (!prefiltered && scales != nullptr
		&& (fabsf(p_proj.x) > 1.0f || fabsf(p_proj.y) > 1.0f)) {
		const auto scale = scales[idx];
		const float largest = fmaxf(fmaxf(fabsf(scale.x), fabsf(scale.y)), fabsf(scale.z));
		const float spread = 1.01f * largest * fabsf(scale_modifier) / p_view.z;
		const float support = sqrtf(fmaxf(0.0f, 11.082528f * mult));
		const float margin_x = support * (spread * focal_x * (1.0f + 1.3f * tan_fovx) + 0.55f) + BLOCK_X;
		const float margin_y = support * (spread * focal_y * (1.0f + 1.3f * tan_fovy) + 0.55f) + BLOCK_Y;
		if (fabsf(p_proj.x) * (0.5f * W) > 0.5f * W + margin_x
			|| fabsf(p_proj.y) * (0.5f * H) > 0.5f * H + margin_y)
			return;
	}

	// If 3D covariance matrix is precomputed, use it, otherwise compute
	// from scaling and rotation parameters. 
	const float* cov3D;
	if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
	}
	else
	{
		computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
		cov3D = cov3Ds + idx * 6;
	}

	// Compute 2D screen-space covariance matrix
	float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);

	// Invert covariance (EWA algorithm)
	float det = (cov.x * cov.z - cov.y * cov.y);
	if (det == 0.0f)
		return;
	float det_inv = 1.f / det;
	float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

	// Compute extent in screen space (by finding eigenvalues of
	// 2D covariance matrix). Use extent to compute a bounding rectangle
	// of screen-space tiles that this Gaussian overlaps with. Quit if
	// rectangle covers 0 tiles. 
	float mid = 0.5f * (cov.x + cov.z);
	float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
	float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
	float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };

	float4 con_o = { conic.x, conic.y, conic.z, opacities[idx] };
    // Only counts tiles touched when nullptr is passed as array argment. 
	// This is built upon Speedy-Splat — many thanks for their excellent work.
    uint32_t tiles_count = duplicateToTilesTouched(point_image, con_o, grid, mult, 0, 0, 0, nullptr, nullptr);
    if (tiles_count == 0)
        return;

	// If colors have been precomputed, use them, otherwise convert
	// spherical harmonics coefficients to RGB color.
	if (colors_precomp == nullptr)
	{
		raster_math::vec3 result = computeColorFromSH(idx, D, M, (raster_math::vec3*)orig_points, *cam_pos, dc, shs, clamped);
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}

	// Store some useful helper data for the next steps.
	depths[idx] = p_view.z;
	radii[idx] = my_radius;
	points_xy_image[idx] = point_image;

	// Inverse 2D covariance and opacity neatly pack into one float4
	conic_opacity[idx] = con_o;
	tiles_touched[idx] = tiles_count;
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching 
// and rasterizing data.
template <uint32_t CHANNELS, bool TRAINING, int StepX = 1, int StepY = 1>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	const uint32_t* __restrict__ per_tile_bucket_offset, uint32_t* __restrict__ bucket_to_tile,
	float* __restrict__ sampled_T, float* __restrict__ sampled_ar,
	int W, int H, int phase,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float4* __restrict__ conic_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	uint32_t* __restrict__ max_contrib,
	float* __restrict__ pixel_colors,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	const int* __restrict__ metric_map,
	bool get_flag,
	int* __restrict__ metricCount)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
    constexpr int spacing_x = StepX;
    constexpr int spacing_y = StepY;
    constexpr int pixels_x = BLOCK_X / spacing_x, pixels_y = BLOCK_Y / spacing_y;
    constexpr int threads = pixels_x * pixels_y;
    const int phase_x = StepX == 2 ? phase & 1 : 0;
    const int phase_y = StepY == 2 ? (StepX == 2 ? phase >> 1 : phase & 1) : 0;
    const int local_x = spacing_x * block.thread_index().x + phase_x;
    const int local_y = spacing_y * block.thread_index().y + phase_y;
    const uint2 pix = {pix_min.x + local_x, pix_min.y + local_y};
    const int pixel_in_tile = local_y * BLOCK_X + local_x;
    const uint32_t pix_id = W * pix.y + pix.x;
    const int output_w = (W + spacing_x - 1 - phase_x) / spacing_x;
    const int output_h = (H + spacing_y - 1 - phase_y) / spacing_y;
    const int output_pixel = (pix.y / spacing_y) * output_w + pix.x / spacing_x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint32_t tile_id = block.group_index().y * horizontal_blocks + block.group_index().x;
	uint2 range = ranges[tile_id];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// what is the number of buckets before me? what is my offset?
	uint32_t bbm = 0;
	if constexpr (TRAINING) {
		bbm = tile_id == 0 ? 0 : per_tile_bucket_offset[tile_id - 1];
		const int num_buckets = (toDo + 31) / 32;
		for (int bucket_idx = block.thread_rank(); bucket_idx < num_buckets; bucket_idx += threads) {
			bucket_to_tile[bbm + bucket_idx] = tile_id;
		}
	}
	
	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	__shared__ float collected_color[CHANNELS][BLOCK_SIZE];

	// Initialize helper variables
	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };

	int contribs = 0;
	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == threads)
			break;

		// Collectively fetch per-Gaussian data from global to shared
        for (int slot = block.thread_rank(); slot < BLOCK_SIZE; slot += threads) {
            const uint32_t position = range.x + i * BLOCK_SIZE + slot;
            if (position < range.y) {
                const int id = point_list[position];
                collected_id[slot] = id;
                collected_xy[slot] = points_xy_image[id];
                collected_conic_opacity[slot] = conic_opacity[id];
                #pragma unroll
                for (int ch = 0; ch < CHANNELS; ++ch)
                    collected_color[ch][slot] = features[id * CHANNELS + ch];
            }
        }
		block.sync();
        
		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// add incoming T value for every 32nd gaussian
			if constexpr (TRAINING) {
				if (j % 32 == 0) {
					sampled_T[size_t(bbm) * BLOCK_SIZE + pixel_in_tile] = T;
					for (int ch = 0; ch < CHANNELS; ++ch) {
						sampled_ar[(size_t(bbm) * CHANNELS + ch) * BLOCK_SIZE + pixel_in_tile] = C[ch];
					}
					++bbm;
				}
			}

			// Keep track of current position in range
			contributor++;

			// Resample using conic matrix (cf. "Surface 
			// Splatting" by Zwicker et al., 2001)
			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix). 
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}

			// Eq. (3) from 3D Gaussian splatting paper.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += collected_color[ch][j] * alpha * T;

			if(get_flag)
			{
				if(metric_map[pix_id] == 1)
	            {
		            atomicAdd(&(metricCount[collected_id[j]]), 1);
	            }
			}
            
			T = test_T;

			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;
			contribs++;
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		if constexpr (TRAINING)
			final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
		{
			if constexpr (TRAINING)
				pixel_colors[ch * H * W + pix_id] = C[ch];
			out_color[ch * output_h * output_w + output_pixel] = C[ch] + T * bg_color[ch];
		}
	}

	// max reduce the last contributor
	if constexpr (TRAINING) {
		using BlockReduce = cub::BlockReduce<uint32_t, pixels_x, cub::BLOCK_REDUCE_WARP_REDUCTIONS, pixels_y>;
		__shared__ typename BlockReduce::TempStorage temp_storage;
		last_contributor = BlockReduce(temp_storage).Reduce(last_contributor, cub::Max());
		if (block.thread_rank() == 0)
			max_contrib[tile_id] = last_contributor;
	}
}

__global__ void countMetricCUDA(
	const uint2* __restrict__ ranges, const uint32_t* __restrict__ point_list,
	int width, int height, const float2* __restrict__ points,
	const float4* __restrict__ conic_opacity, const uint32_t* __restrict__ last_contributor,
	const int* __restrict__ metric_map, int* __restrict__ counts)
{
	const auto block = cg::this_thread_block();
	const int x = blockIdx.x * BLOCK_X + threadIdx.x;
	const int y = blockIdx.y * BLOCK_Y + threadIdx.y;
	const int pixel = y * width + x;
	const int limit = (x < width && y < height && metric_map[pixel] == 1)
		? last_contributor[pixel] : 0;
	const uint2 range = ranges[blockIdx.y * gridDim.x + blockIdx.x];
	__shared__ uint32_t ids[BLOCK_SIZE];
	__shared__ float2 centers[BLOCK_SIZE];
	__shared__ float4 conics[BLOCK_SIZE];
	for (int begin = 0; begin < int(range.y - range.x); begin += BLOCK_SIZE) {
		if (__syncthreads_count(begin >= limit) == BLOCK_SIZE)
			break;
		const uint32_t offset = range.x + begin + block.thread_rank();
		if (offset < range.y) {
			const uint32_t id = point_list[offset];
			ids[block.thread_rank()] = id;
			centers[block.thread_rank()] = points[id];
			conics[block.thread_rank()] = conic_opacity[id];
		}
		block.sync();
		for (int j = 0; j < min(BLOCK_SIZE, limit - begin); ++j) {
			const float2 center = centers[j];
			const float2 d = {center.x - float(x), center.y - float(y)};
			const float4 conic = conics[j];
			const float power = -0.5f * (conic.x * d.x * d.x + conic.z * d.y * d.y) - conic.y * d.x * d.y;
			if (power > 0.0f)
				continue;
			const float alpha = min(0.99f, conic.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;
			const uint32_t id = ids[j];
			const unsigned matching = __match_any_sync(__activemask(), id);
			if (int(block.thread_rank() & 31) == __ffs(matching) - 1)
				atomicAdd(counts + id, __popc(matching));
		}
	}
}

void FORWARD::countMetric(
	dim3 grid, dim3 block, const uint2* ranges, const uint32_t* point_list,
	int width, int height, const float2* points, const float4* conic_opacity,
	const uint32_t* last_contributor, const int* metric_map, int* counts)
{
	countMetricCUDA<<<grid, block>>>(ranges, point_list, width, height,
		points, conic_opacity, last_contributor, metric_map, counts);
}

void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	const uint32_t* per_tile_bucket_offset, uint32_t* bucket_to_tile,
	float* sampled_T, float* sampled_ar,
	int W, int H,
	const float2* means2D,
	const float* colors,
	const float4* conic_opacity,
	float* final_T,
	uint32_t* n_contrib,
	uint32_t* max_contrib,
	float* pixel_colors,
	const float* bg_color,
	float* out_color,
	const int* metric_map,
	bool get_flag,
	int* metricCount,
	int lattice_phase, int sample_stride, int compact_axis)
{
    if (sampled_T && lattice_phase >= 0 && sample_stride == 2 && compact_axis == 1) {
        renderCUDA<NUM_CHAFFELS, true, 1, 2><<<grid, dim3(BLOCK_X, BLOCK_Y / 2)>>>(
            ranges, point_list, per_tile_bucket_offset, bucket_to_tile, sampled_T, sampled_ar,
            W, H, lattice_phase, means2D, colors, conic_opacity, final_T, n_contrib, max_contrib,
            pixel_colors, bg_color, out_color, metric_map, get_flag, metricCount);
    } else if (sampled_T && lattice_phase >= 0 && sample_stride == 2) {
        renderCUDA<NUM_CHAFFELS, true, 2, 1><<<grid, dim3(BLOCK_X / 2, BLOCK_Y)>>>(
            ranges, point_list, per_tile_bucket_offset, bucket_to_tile, sampled_T, sampled_ar,
            W, H, lattice_phase, means2D, colors, conic_opacity, final_T, n_contrib, max_contrib,
            pixel_colors, bg_color, out_color, metric_map, get_flag, metricCount);
    } else if (sampled_T && lattice_phase >= 0) {
        renderCUDA<NUM_CHAFFELS, true, 2, 2><<<grid, dim3(BLOCK_X / 2, BLOCK_Y / 2)>>>(
            ranges, point_list, per_tile_bucket_offset, bucket_to_tile, sampled_T, sampled_ar,
            W, H, lattice_phase, means2D, colors, conic_opacity, final_T, n_contrib, max_contrib,
            pixel_colors, bg_color, out_color, metric_map, get_flag, metricCount);
    } else if (sampled_T) {
		renderCUDA<NUM_CHAFFELS, true><<<grid, block>>>(
			ranges, point_list, per_tile_bucket_offset, bucket_to_tile, sampled_T, sampled_ar,
			W, H, -1, means2D, colors, conic_opacity, final_T, n_contrib, max_contrib,
			pixel_colors, bg_color, out_color, metric_map, get_flag, metricCount);
	} else {
		renderCUDA<NUM_CHAFFELS, false><<<grid, block>>>(
			ranges, point_list, nullptr, nullptr, nullptr, nullptr,
			W, H, -1, means2D, colors, conic_opacity, nullptr, n_contrib, nullptr,
			nullptr, bg_color, out_color, metric_map, get_flag, metricCount);
	}
}

void FORWARD::preprocess(
	int P, int D, int M,
	const float* means3D,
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
	float2* means2D,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	preprocessCUDA<NUM_CHAFFELS> << <(P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		scales,
		scale_modifier,
		rotations,
		opacities,
		dc,
		shs,
		clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, 
		projmatrix,
		cam_pos,
        mult,
		W, H,
		tan_fovx, tan_fovy,
		focal_x, focal_y,
		radii,
		means2D,
		depths,
		cov3Ds,
		rgb,
		conic_opacity,
		grid,
		tiles_touched,
		prefiltered);
}
