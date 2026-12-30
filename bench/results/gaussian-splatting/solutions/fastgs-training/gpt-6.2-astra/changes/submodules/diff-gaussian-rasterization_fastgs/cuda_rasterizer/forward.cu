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

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ fitmath::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const fitmath::vec3* means, fitmath::vec3 campos, const float* dc, const float* shs, bool* clamped)
{
	// The implementation is loosely based on code for 
	// "Differentiable Point-Based Radiance Fields for 
	// Efficient View Synthesis" by Zhang et al. (2022)
	fitmath::vec3 pos = means[idx];
	fitmath::vec3 dir = pos - campos;
	dir = dir / fitmath::length(dir);

	fitmath::vec3* direct_color = ((fitmath::vec3*)dc) + idx;
	fitmath::vec3* sh = ((fitmath::vec3*)shs) + idx * max_coeffs;
	fitmath::vec3 result = SH_C0 * direct_color[0];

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
	return fitmath::max(result, 0.0f);
}

// Forward version of 2D covariance matrix computation
__device__ float3 computeCov2D(const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float* cov3D, const float* viewmatrix, float variance)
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

	fitmath::mat3 J = fitmath::mat3(
		focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
		0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
		0, 0, 0);

	fitmath::mat3 W = fitmath::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	fitmath::mat3 T = W * J;

	fitmath::mat3 Vrk = fitmath::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	fitmath::mat3 cov = fitmath::transpose(T) * fitmath::transpose(Vrk) * T;

	// Apply low-pass filter: every Gaussian should be at least
	// one pixel wide/high. Discard 3rd row and column.
	cov[0][0] += variance;
	cov[1][1] += variance;
	return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

// Forward method for converting scale and rotation properties of each
// Gaussian to a 3D covariance matrix in world space. Also takes care
// of quaternion normalization.
__device__ void computeCov3D(const fitmath::vec3 scale, float mod, const fitmath::vec4 rot, float* cov3D)
{
	// Create scaling matrix
	fitmath::mat3 S = fitmath::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	// Normalize quaternion to get valid rotation
	fitmath::vec4 q = rot;// / fitmath::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	// Compute rotation matrix from quaternion
	fitmath::mat3 R = fitmath::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	fitmath::mat3 M = S * R;

	// Compute 3D world covariance matrix Sigma
	fitmath::mat3 Sigma = fitmath::transpose(M) * M;

	// Covariance is symmetric, only store upper right
	cov3D[0] = Sigma[0][0];
	cov3D[1] = Sigma[0][1];
	cov3D[2] = Sigma[0][2];
	cov3D[3] = Sigma[1][1];
	cov3D[4] = Sigma[1][2];
	cov3D[5] = Sigma[2][2];
}

#ifdef FIT_RAW_PARAMETERS
__global__ void prepare_world_covariance(int n,const fitmath::vec3* logs,const fitmath::vec4* rotations,float* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    fitmath::vec3 s=logs[i];
    fitmath::vec4 q=rotations[i];
    computeCov3D(fitmath::vec3(__expf(s.x),__expf(s.y),__expf(s.z)),1.f,
        q*rsqrtf(fmaxf(fitmath::dot(q,q),1.e-24f)),output+6*i);
}
extern "C" void fit_covariances(int n,const fitmath::vec3* logs,const fitmath::vec4* rotations,
                               float* out,cudaStream_t stream) {
    prepare_world_covariance<<<(n+255)/256,256,0,stream>>>(n,logs,rotations,out);
}
#endif

// Perform initial steps for each Gaussian prior to rasterization.
template<int C>
__global__ void preprocessCUDA(
	int P, int D, int M,
	const float* orig_points,
	const fitmath::vec3* scales,
	const float scale_modifier,
	const fitmath::vec4* rotations,
	const float* opacities,
	const float* dc,
	const float* shs,
	bool* clamped,
	const float* cov3D_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const fitmath::vec3* cam_pos,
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
	uint32_t* tiles_touched, uint32_t* first_tiles,
	bool prefiltered, float variance)
{
	auto idx = (blockIdx.x * blockDim.x + threadIdx.x);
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

    // A conservative sphere bound cheaply rejects distant off-screen centers.
#ifdef FIT_RAW_PARAMETERS
    if (fabsf(p_proj.x)>1.04f || fabsf(p_proj.y)>1.04f) {
        const auto logs=scales[idx];
        float sigma=__expf(fmaxf(logs.x,fmaxf(logs.y,logs.z))) * scale_modifier/p_view.z;
        float ru=4.f*(sigma*focal_x*sqrtf(1.f+1.69f*tan_fovx*tan_fovx)+1.f)+BLOCK_X;
        float rv=4.f*(sigma*focal_y*sqrtf(1.f+1.69f*tan_fovy*tan_fovy)+1.f)+BLOCK_Y;
        if ((fabsf(p_proj.x)-1.f)*W*0.5f>ru || (fabsf(p_proj.y)-1.f)*H*0.5f>rv) return;
    }
#endif

	// If 3D covariance matrix is precomputed, use it, otherwise compute
	// from scaling and rotation parameters. 
	const float* cov3D;
	if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
	}
	else
	{
		#ifdef FIT_RAW_PARAMETERS
        const fitmath::vec3 raw = scales[idx];
        const fitmath::vec3 scale(expf(raw.x), expf(raw.y), expf(raw.z));
        const fitmath::vec4 q = rotations[idx];
        computeCov3D(scale, scale_modifier, q * rsqrtf(fmaxf(fitmath::dot(q, q), 1.e-24f)), cov3Ds + idx * 6);
#else
        computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
#endif
		cov3D = cov3Ds + idx * 6;
	}

	// Compute 2D screen-space covariance matrix
	float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix, variance);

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

	#ifdef FIT_RAW_PARAMETERS
    float alpha = sigmoid(opacities[idx]);
    if (variance>.13f && variance<.14f) {
        float base_det=(cov.x-.0625f)*(cov.z-.0625f)-cov.y*cov.y;
        alpha*=sqrtf(fmaxf(.01f,base_det*det_inv));
    }
#else
    const float alpha = opacities[idx];
#endif
    float4 con_o = { conic.x, conic.y, conic.z, alpha };
    // Only counts tiles touched when nullptr is passed as array argment. 
	// This is built upon Speedy-Splat — many thanks for their excellent work.
    uint32_t tiles_count = duplicateToTilesTouched(point_image, con_o, grid, mult, 0, 0, 0, nullptr, nullptr, first_tiles + 4*idx);
    if (tiles_count == 0)
        return;

	// If colors have been precomputed, use them, otherwise convert
	// spherical harmonics coefficients to RGB color.
	if (colors_precomp == nullptr)
	{
		fitmath::vec3 result = computeColorFromSH(idx, D, M, (fitmath::vec3*)orig_points, *cam_pos, dc, shs, clamped);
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
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	const uint32_t* __restrict__ per_tile_bucket_offset, uint32_t* __restrict__ bucket_to_tile,
	FitCheckpoint* __restrict__ sampled_T, FitCheckpoint* __restrict__ sampled_ar,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float4* __restrict__ conic_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	uint32_t* __restrict__ max_contrib,
	float* __restrict__ pixel_colors,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	int* __restrict__ radii,
	const int* __restrict__ metric_map,
	bool get_flag,
	int* __restrict__ metricCount,float transmittance_limit)
{
	// Identify current tile and associated min/max pixel range.
	const unsigned local_rank=threadIdx.y*blockDim.x+threadIdx.x;
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { blockIdx.x * BLOCK_X, blockIdx.y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + threadIdx.x, pix_min.y + threadIdx.y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint32_t tile_id = blockIdx.y * horizontal_blocks + blockIdx.x;
	uint2 range = ranges[tile_id];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// what is the number of buckets before me? what is my offset?
	uint32_t bbm = tile_id == 0 ? 0 : per_tile_bucket_offset[tile_id - 1];
	// let's first quickly also write the bucket-to-tile mapping
	int num_buckets = (toDo + 31) / 32;
	for (int i = 0; i < (num_buckets + BLOCK_SIZE - 1) / BLOCK_SIZE; ++i) {
		int bucket_idx = i * BLOCK_SIZE + local_rank;
		if (bucket_idx < num_buckets) {
			bucket_to_tile[bbm + bucket_idx] = tile_id;
		}
	}
	
	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
    __shared__ float3 collected_color[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	// __shared__ float collected_radius2[BLOCK_SIZE];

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
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + local_rank;
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[local_rank] = coll_id;
            collected_color[local_rank]=reinterpret_cast<const float3*>(features)[coll_id];
			collected_xy[local_rank] = points_xy_image[coll_id];
			collected_conic_opacity[local_rank] = conic_opacity[coll_id];
			// collected_radius2[local_rank] = radii[coll_id] * radii[coll_id];
		}
		__syncthreads();
        
		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// add incoming T value for every 32nd gaussian
			if (j % 32 == 0) {
				sampled_T[(bbm * BLOCK_SIZE) + local_rank] = T;
				for (int ch = 0; ch < CHANNELS; ++ch) {
					sampled_ar[(bbm * BLOCK_SIZE * CHANNELS) + ch * BLOCK_SIZE + local_rank] = C[ch];
				}
				++bbm;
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
            if(test_T<transmittance_limit) {
                done=true;
                if(transmittance_limit<=.0001f) continue;
            }

			// Eq. (3) from 3D Gaussian splatting paper.
			float3 rgb=collected_color[j];
            C[0]+=rgb.x*alpha*T; C[1]+=rgb.y*alpha*T; C[2]+=rgb.z*alpha*T;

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
		#ifndef FIT_RAW_PARAMETERS
		final_T[pix_id] = T;
#endif
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
		{
			#ifndef FIT_RAW_PARAMETERS
			pixel_colors[ch * H * W + pix_id] = C[ch];
#endif
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
		}
	}

	// max reduce the last contributor
    constexpr int warps=(BLOCK_SIZE+31)/32;
    __shared__ unsigned warp_max[warps];
    unsigned lane=local_rank&31;
    unsigned warp=local_rank>>5;
#if __CUDA_ARCH__ >= 800
    unsigned largest=__reduce_max_sync(0xffffffff,last_contributor);
#else
    unsigned largest=last_contributor;
    for(int stride=16;stride;stride>>=1) largest=max(largest,__shfl_down_sync(0xffffffff,largest,stride));
#endif
    if(lane==0) warp_max[warp]=largest;
    __syncthreads();
    if(local_rank==0) {
        largest=warp_max[0];
        #pragma unroll
        for(int i=1;i<warps;++i) largest=max(largest,warp_max[i]);
        max_contrib[tile_id]=largest;
    }
}


void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	const uint32_t* per_tile_bucket_offset, uint32_t* bucket_to_tile,
	FitCheckpoint* sampled_T, FitCheckpoint* sampled_ar,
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
	char* img_contrib_scan,
	size_t scan_size,
	int* radii,
	const int* metric_map,
	bool get_flag,
	int* metricCount,float transmittance_limit)
{
	renderCUDA<NUM_CHAFFELS> << <grid, block >> > (
		ranges,
		point_list,
		per_tile_bucket_offset, bucket_to_tile,
		sampled_T, sampled_ar,
		W, H,
		means2D,
		colors,
		conic_opacity,
		final_T,
		n_contrib,
		max_contrib,
		pixel_colors,
		bg_color,
		out_color,
		radii,
		metric_map,
		get_flag,
		metricCount,transmittance_limit
		);
}

void FORWARD::preprocess(
	int P, int D, int M,
	const float* means3D,
	const fitmath::vec3* scales,
	const float scale_modifier,
	const fitmath::vec4* rotations,
	const float* opacities,
	const float* dc,
	const float* shs,
	bool* clamped,
	const float* cov3D_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const fitmath::vec3* cam_pos,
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
	uint32_t* tiles_touched, uint32_t* first_tiles,
	bool prefiltered, float variance)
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
		tiles_touched, first_tiles,
		prefiltered, variance);
}
