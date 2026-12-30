#include "infer_ops.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>

#include "../submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/auxiliary.h"

namespace
{
	static constexpr int FAST_BLOCK_X = 16;
	static constexpr int FAST_BLOCK_Y = 16;
	static constexpr int FAST_BLOCK_SIZE = FAST_BLOCK_X * FAST_BLOCK_Y;

	template <typename T>
	void obtain(char*& chunk, T*& ptr, size_t count, size_t alignment)
	{
		const size_t offset =
			(reinterpret_cast<uintptr_t>(chunk) + alignment - 1) & ~(alignment - 1);
		ptr = reinterpret_cast<T*>(offset);
		chunk = reinterpret_cast<char*>(ptr + count);
	}

	template <typename T>
	size_t required(size_t count)
	{
		char* chunk = nullptr;
		T::fromChunk(chunk, count);
		return reinterpret_cast<size_t>(chunk) + 128;
	}

	struct GeometryState
	{
		size_t scan_size;
		float* depths;
		char* scanning_space;
		float2* means2D;
		float4* conic_opacity;
		float* rgb;
		uint32_t* point_offsets;
		uint32_t* tiles_touched;

		static GeometryState fromChunk(char*& chunk, size_t P)
		{
			GeometryState g;
			obtain(chunk, g.depths, P, 128);
			obtain(chunk, g.means2D, P, 128);
			obtain(chunk, g.conic_opacity, P, 128);
			obtain(chunk, g.rgb, P * NUM_CHAFFELS, 128);
			obtain(chunk, g.tiles_touched, P, 128);
			cub::DeviceScan::InclusiveSum(
				nullptr, g.scan_size, g.tiles_touched, g.tiles_touched, P);
			obtain(chunk, g.scanning_space, g.scan_size, 128);
			obtain(chunk, g.point_offsets, P, 128);
			return g;
		}
	};

	struct ImageState
	{
		uint2* ranges;

		static ImageState fromChunk(char*& chunk, size_t tiles)
		{
			ImageState img;
			obtain(chunk, img.ranges, tiles, 128);
			return img;
		}
	};

	struct BinningState
	{
		size_t sorting_size;
		uint64_t* keys_unsorted;
		uint64_t* keys;
		uint32_t* list_unsorted;
		uint32_t* list;
		char* sorting_space;

		static BinningState fromChunk(char*& chunk, size_t count)
		{
			BinningState b;
			obtain(chunk, b.list_unsorted, count, 128);
			obtain(chunk, b.list, count, 128);
			obtain(chunk, b.keys_unsorted, count, 128);
			obtain(chunk, b.keys, count, 128);
			cub::DeviceRadixSort::SortPairs(
				nullptr,
				b.sorting_size,
				b.keys_unsorted,
				b.keys,
				b.list_unsorted,
				b.list,
				count);
			obtain(chunk, b.sorting_space, b.sorting_size, 128);
			return b;
		}
	};

	struct BinningState32
	{
		size_t sorting_size;
		uint32_t* keys_unsorted;
		uint32_t* keys;
		uint32_t* list_unsorted;
		uint32_t* list;
		char* sorting_space;

		static BinningState32 fromChunk(char*& chunk, size_t count)
		{
			BinningState32 b;
			obtain(chunk, b.list_unsorted, count, 128);
			obtain(chunk, b.list, count, 128);
			obtain(chunk, b.keys_unsorted, count, 128);
			obtain(chunk, b.keys, count, 128);
			cub::DeviceRadixSort::SortPairs(
				nullptr,
				b.sorting_size,
				b.keys_unsorted,
				b.keys,
				b.list_unsorted,
				b.list,
				count);
			obtain(chunk, b.sorting_space, b.sorting_size, 128);
			return b;
		}
	};

	__device__ __forceinline__ float read_half(const __half* values, int offset)
	{
		return __half2float(values[offset]);
	}

	__device__ __forceinline__ float3 compute_color_from_packed_sh(
		int idx,
		int deg,
		int P,
		const float* means,
		const float3 campos,
		const float* base_rgb,
		const __half* coeff)
	{
		const float3 pos =
			reinterpret_cast<const float3*>(means)[idx];
		float3 dir = {
			pos.x - campos.x,
			pos.y - campos.y,
			pos.z - campos.z
		};
		const float inv_len = rsqrtf(
			dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
		dir.x *= inv_len;
		dir.y *= inv_len;
		dir.z *= inv_len;

		float3 result = {
			base_rgb[idx],
			base_rgb[P + idx],
			base_rgb[2 * P + idx]
		};

		if (deg > 0)
		{
			const float x = dir.x;
			const float y = dir.y;
			const float z = dir.z;
			result.x = result.x
				- y * read_half(coeff, (0 * 3 + 0) * P + idx)
				+ z * read_half(coeff, (1 * 3 + 0) * P + idx)
				- x * read_half(coeff, (2 * 3 + 0) * P + idx);
			result.y = result.y
				- y * read_half(coeff, (0 * 3 + 1) * P + idx)
				+ z * read_half(coeff, (1 * 3 + 1) * P + idx)
				- x * read_half(coeff, (2 * 3 + 1) * P + idx);
			result.z = result.z
				- y * read_half(coeff, (0 * 3 + 2) * P + idx)
				+ z * read_half(coeff, (1 * 3 + 2) * P + idx)
				- x * read_half(coeff, (2 * 3 + 2) * P + idx);

			if (deg > 1)
			{
				const float xx = x * x;
				const float yy = y * y;
				const float zz = z * z;
				const float xy = x * y;
				const float yz = y * z;
				const float xz = x * z;
				const float b2_0 = xy;
				const float b2_1 = yz;
				const float b2_2 = 2.0f * zz - xx - yy;
				const float b2_3 = xz;
				const float b2_4 = xx - yy;
				result.x = result.x
					+ b2_0 * read_half(coeff, (3 * 3 + 0) * P + idx)
					+ b2_1 * read_half(coeff, (4 * 3 + 0) * P + idx)
					+ b2_2 * read_half(coeff, (5 * 3 + 0) * P + idx)
					+ b2_3 * read_half(coeff, (6 * 3 + 0) * P + idx)
					+ b2_4 * read_half(coeff, (7 * 3 + 0) * P + idx);
				result.y = result.y
					+ b2_0 * read_half(coeff, (3 * 3 + 1) * P + idx)
					+ b2_1 * read_half(coeff, (4 * 3 + 1) * P + idx)
					+ b2_2 * read_half(coeff, (5 * 3 + 1) * P + idx)
					+ b2_3 * read_half(coeff, (6 * 3 + 1) * P + idx)
					+ b2_4 * read_half(coeff, (7 * 3 + 1) * P + idx);
				result.z = result.z
					+ b2_0 * read_half(coeff, (3 * 3 + 2) * P + idx)
					+ b2_1 * read_half(coeff, (4 * 3 + 2) * P + idx)
					+ b2_2 * read_half(coeff, (5 * 3 + 2) * P + idx)
					+ b2_3 * read_half(coeff, (6 * 3 + 2) * P + idx)
					+ b2_4 * read_half(coeff, (7 * 3 + 2) * P + idx);

				if (deg > 2)
				{
					const float b3_0 = y * (3.0f * xx - yy);
					const float b3_1 = xy * z;
					const float b3_2 = y * (4.0f * zz - xx - yy);
					const float b3_3 = z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
					const float b3_4 = x * (4.0f * zz - xx - yy);
					const float b3_5 = z * (xx - yy);
					const float b3_6 = x * (xx - 3.0f * yy);
					result.x = result.x
						+ b3_0 * read_half(coeff, (8 * 3 + 0) * P + idx)
						+ b3_1 * read_half(coeff, (9 * 3 + 0) * P + idx)
						+ b3_2 * read_half(coeff, (10 * 3 + 0) * P + idx)
						+ b3_3 * read_half(coeff, (11 * 3 + 0) * P + idx)
						+ b3_4 * read_half(coeff, (12 * 3 + 0) * P + idx)
						+ b3_5 * read_half(coeff, (13 * 3 + 0) * P + idx)
						+ b3_6 * read_half(coeff, (14 * 3 + 0) * P + idx);
					result.y = result.y
						+ b3_0 * read_half(coeff, (8 * 3 + 1) * P + idx)
						+ b3_1 * read_half(coeff, (9 * 3 + 1) * P + idx)
						+ b3_2 * read_half(coeff, (10 * 3 + 1) * P + idx)
						+ b3_3 * read_half(coeff, (11 * 3 + 1) * P + idx)
						+ b3_4 * read_half(coeff, (12 * 3 + 1) * P + idx)
						+ b3_5 * read_half(coeff, (13 * 3 + 1) * P + idx)
						+ b3_6 * read_half(coeff, (14 * 3 + 1) * P + idx);
					result.z = result.z
						+ b3_0 * read_half(coeff, (8 * 3 + 2) * P + idx)
						+ b3_1 * read_half(coeff, (9 * 3 + 2) * P + idx)
						+ b3_2 * read_half(coeff, (10 * 3 + 2) * P + idx)
						+ b3_3 * read_half(coeff, (11 * 3 + 2) * P + idx)
						+ b3_4 * read_half(coeff, (12 * 3 + 2) * P + idx)
						+ b3_5 * read_half(coeff, (13 * 3 + 2) * P + idx)
						+ b3_6 * read_half(coeff, (14 * 3 + 2) * P + idx);
				}
			}
		}
		result.x = fmaxf(result.x + 0.5f, 0.0f);
		result.y = fmaxf(result.y + 0.5f, 0.0f);
		result.z = fmaxf(result.z + 0.5f, 0.0f);
		return result;
	}

	struct PackedHalfColor
	{
		float2 rg;
		float b;
	};

	__device__ __forceinline__ PackedHalfColor load_packed_coeff(
		const __half2* pairs,
		const __half* blue,
		int P,
		int idx,
		int basis)
	{
		const int offset = basis * P + idx;
		return {
			__half22float2(pairs[offset]),
			__half2float(blue[offset])
		};
	}

	__device__ __forceinline__ void accumulate_basis(
		float3& result,
		float weight,
		const PackedHalfColor& color)
	{
		result.x += weight * color.rg.x;
		result.y += weight * color.rg.y;
		result.z += weight * color.b;
	}

	__device__ __forceinline__ float3 compute_color_from_pairs(
		int idx,
		int deg,
		int P,
		const float* means,
		const float3 campos,
		const float* base_rgb,
		const __half* packed_coeff)
	{
		const float3 pos =
			reinterpret_cast<const float3*>(means)[idx];
		float3 dir = {
			pos.x - campos.x,
			pos.y - campos.y,
			pos.z - campos.z
		};
		const float inv_len = rsqrtf(
			dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
		dir.x *= inv_len;
		dir.y *= inv_len;
		dir.z *= inv_len;

		float3 result = {
			base_rgb[idx],
			base_rgb[P + idx],
			base_rgb[2 * P + idx]
		};
		if (deg <= 0)
		{
			result.x = fmaxf(result.x + 0.5f, 0.0f);
			result.y = fmaxf(result.y + 0.5f, 0.0f);
			result.z = fmaxf(result.z + 0.5f, 0.0f);
			return result;
		}

		const __half2* pairs =
			reinterpret_cast<const __half2*>(packed_coeff);
		const __half* blue = packed_coeff + 30 * P;
		const float x = dir.x;
		const float y = dir.y;
		const float z = dir.z;
		accumulate_basis(
			result, -y, load_packed_coeff(pairs, blue, P, idx, 0));
		accumulate_basis(
			result, z, load_packed_coeff(pairs, blue, P, idx, 1));
		accumulate_basis(
			result, -x, load_packed_coeff(pairs, blue, P, idx, 2));

		if (deg > 1)
		{
			const float xx = x * x;
			const float yy = y * y;
			const float zz = z * z;
			const float xy = x * y;
			const float yz = y * z;
			const float xz = x * z;
			accumulate_basis(
				result, xy, load_packed_coeff(pairs, blue, P, idx, 3));
			accumulate_basis(
				result, yz, load_packed_coeff(pairs, blue, P, idx, 4));
			accumulate_basis(
				result,
				2.0f * zz - xx - yy,
				load_packed_coeff(pairs, blue, P, idx, 5));
			accumulate_basis(
				result, xz, load_packed_coeff(pairs, blue, P, idx, 6));
			accumulate_basis(
				result,
				xx - yy,
				load_packed_coeff(pairs, blue, P, idx, 7));

			if (deg > 2)
			{
				accumulate_basis(
					result,
					y * (3.0f * xx - yy),
					load_packed_coeff(pairs, blue, P, idx, 8));
				accumulate_basis(
					result,
					xy * z,
					load_packed_coeff(pairs, blue, P, idx, 9));
				accumulate_basis(
					result,
					y * (4.0f * zz - xx - yy),
					load_packed_coeff(pairs, blue, P, idx, 10));
				accumulate_basis(
					result,
					z * (2.0f * zz - 3.0f * xx - 3.0f * yy),
					load_packed_coeff(pairs, blue, P, idx, 11));
				accumulate_basis(
					result,
					x * (4.0f * zz - xx - yy),
					load_packed_coeff(pairs, blue, P, idx, 12));
				accumulate_basis(
					result,
					z * (xx - yy),
					load_packed_coeff(pairs, blue, P, idx, 13));
				accumulate_basis(
					result,
					x * (xx - 3.0f * yy),
					load_packed_coeff(pairs, blue, P, idx, 14));
			}
		}
		result.x = fmaxf(result.x + 0.5f, 0.0f);
		result.y = fmaxf(result.y + 0.5f, 0.0f);
		result.z = fmaxf(result.z + 0.5f, 0.0f);
		return result;
	}

	__device__ __forceinline__ float3 compute_cov2d(
		const float3& mean,
		float focal_x,
		float focal_y,
		float tan_fovx,
		float tan_fovy,
		const float* cov3D,
		const float* viewmatrix)
	{
		float3 t = transformPoint4x3(mean, viewmatrix);
		const float limx = 1.3f * tan_fovx;
		const float limy = 1.3f * tan_fovy;
		const float txtz = t.x / t.z;
		const float tytz = t.y / t.z;
		t.x = min(limx, max(-limx, txtz)) * t.z;
		t.y = min(limy, max(-limy, tytz)) * t.z;

		const float j00 = focal_x / t.z;
		const float j02 = -(focal_x * t.x) / (t.z * t.z);
		const float j11 = focal_y / t.z;
		const float j12 = -(focal_y * t.y) / (t.z * t.z);

		const float t00 = viewmatrix[0] * j00 + viewmatrix[2] * j02;
		const float t10 = viewmatrix[4] * j00 + viewmatrix[6] * j02;
		const float t20 = viewmatrix[8] * j00 + viewmatrix[10] * j02;
		const float t01 = viewmatrix[1] * j11 + viewmatrix[2] * j12;
		const float t11 = viewmatrix[5] * j11 + viewmatrix[6] * j12;
		const float t21 = viewmatrix[9] * j11 + viewmatrix[10] * j12;

		const float v00 = cov3D[0];
		const float v01 = cov3D[1];
		const float v02 = cov3D[2];
		const float v11 = cov3D[3];
		const float v12 = cov3D[4];
		const float v22 = cov3D[5];
		const float vt00 = v00 * t00 + v01 * t10 + v02 * t20;
		const float vt10 = v01 * t00 + v11 * t10 + v12 * t20;
		const float vt20 = v02 * t00 + v12 * t10 + v22 * t20;
		const float vt01 = v00 * t01 + v01 * t11 + v02 * t21;
		const float vt11 = v01 * t01 + v11 * t11 + v12 * t21;
		const float vt21 = v02 * t01 + v12 * t11 + v22 * t21;
		const float cov00 = t00 * vt00 + t10 * vt10 + t20 * vt20;
		const float cov01 = t00 * vt01 + t10 * vt11 + t20 * vt21;
		const float cov11 = t01 * vt01 + t11 * vt11 + t21 * vt21;
		return {
			cov00 + 0.3f,
			cov01,
			cov11 + 0.3f
		};
	}

	static constexpr int DEPTH_KEY_BITS = 19;
	static constexpr int DEPTH_EXP_BITS = 5;
	static constexpr int DEPTH_MANT_BITS =
		DEPTH_KEY_BITS - DEPTH_EXP_BITS;
	static constexpr int DEPTH_MANT_SHIFT = 23 - DEPTH_MANT_BITS;
	static constexpr uint32_t DEPTH_MANT_MASK =
		(1u << DEPTH_MANT_BITS) - 1u;
	static constexpr size_t MAX_32BIT_TILES =
		size_t(1) << (32 - DEPTH_KEY_BITS);

	__device__ __forceinline__ uint32_t pack_tile_depth_key(
		uint32_t tile_id,
		float depth)
	{
		// View-space depths are strictly positive. Map exponents 108..139
		// (about 2e-6 m through 4 km) into five bits and retain the leading
		// mantissa bits. This preserves monotonic depth order while fitting
		// alongside the tile ID in a 32-bit radix-sort key.
		const uint32_t bits = __float_as_uint(depth);
		const int exponent = static_cast<int>((bits >> 23) & 0xffu) - 108;
		uint32_t compact_exponent;
		if (exponent <= 0)
			compact_exponent = 0;
		else if (exponent >= 31)
			compact_exponent = 31;
		else
			compact_exponent = static_cast<uint32_t>(exponent);
		const uint32_t mantissa =
			(bits >> DEPTH_MANT_SHIFT) & DEPTH_MANT_MASK;
		const uint32_t depth_key =
			(compact_exponent << DEPTH_MANT_BITS) | mantissa;
		return (tile_id << DEPTH_KEY_BITS) | depth_key;
	}

	__device__ __forceinline__ uint32_t process_tiles32(
		const float4 con_o,
		const float disc,
		const float t,
		const float2 p,
		float2 bbox_min,
		float2 bbox_max,
		float2 bbox_argmin,
		float2 bbox_argmax,
		int2 rect_min,
		int2 rect_max,
		const dim3 grid,
		const bool is_y,
		uint32_t idx,
		uint32_t off,
		float depth,
		uint32_t* keys_unsorted,
		uint32_t* values_unsorted)
	{
		const float block_u = is_y ? FAST_BLOCK_Y : FAST_BLOCK_X;
		const float block_v = is_y ? FAST_BLOCK_X : FAST_BLOCK_Y;
		if (is_y)
		{
			rect_min = {rect_min.y, rect_min.x};
			rect_max = {rect_max.y, rect_max.x};
			bbox_min = {bbox_min.y, bbox_min.x};
			bbox_max = {bbox_max.y, bbox_max.x};
			bbox_argmin = {bbox_argmin.y, bbox_argmin.x};
			bbox_argmax = {bbox_argmax.y, bbox_argmax.x};
		}

		uint32_t tiles_count = 0;
		float2 intersect_max_line = {bbox_max.y, bbox_min.y};
		float min_line = rect_min.x * block_u;
		float2 intersect_min_line;
		if (bbox_min.x <= min_line)
		{
			intersect_min_line = computeEllipseIntersection(
				con_o, disc, t, p, is_y, rect_min.x * block_u);
		}
		else
		{
			intersect_min_line = intersect_max_line;
		}

		for (int u = rect_min.x; u < rect_max.x; ++u)
		{
			const float max_line = min_line + block_u;
			if (max_line <= bbox_max.x)
			{
				intersect_max_line = computeEllipseIntersection(
					con_o, disc, t, p, is_y, max_line);
			}

			float ellipse_min;
			if (min_line <= bbox_argmin.y && bbox_argmin.y < max_line)
				ellipse_min = bbox_min.y;
			else
				ellipse_min = min(intersect_min_line.x, intersect_max_line.x);

			float ellipse_max;
			if (min_line <= bbox_argmax.y && bbox_argmax.y < max_line)
				ellipse_max = bbox_max.y;
			else
				ellipse_max = max(intersect_min_line.y, intersect_max_line.y);

			const int min_tile_v = max(
				rect_min.y,
				min(rect_max.y, static_cast<int>(ellipse_min / block_v)));
			const int max_tile_v = min(
				rect_max.y,
				max(rect_min.y, static_cast<int>(ellipse_max / block_v + 1.0f)));
			tiles_count += max_tile_v - min_tile_v;

			if (keys_unsorted != nullptr)
			{
				for (int v = min_tile_v; v < max_tile_v; ++v)
				{
					const uint32_t tile_id = is_y
						? static_cast<uint32_t>(u * grid.x + v)
						: static_cast<uint32_t>(v * grid.x + u);
					keys_unsorted[off] = pack_tile_depth_key(tile_id, depth);
					values_unsorted[off] = idx;
					++off;
				}
			}
			intersect_min_line = intersect_max_line;
			min_line = max_line;
		}
		return tiles_count;
	}

	__device__ __forceinline__ uint32_t duplicate_to_tiles32(
		const float2 p,
		const float4 con_o,
		const dim3 grid,
		const float mult,
		uint32_t idx,
		uint32_t off,
		float depth,
		uint32_t* keys_unsorted,
		uint32_t* values_unsorted)
	{
		const float disc = con_o.y * con_o.y - con_o.x * con_o.z;
		if (con_o.x <= 0.0f || con_o.z <= 0.0f || disc >= 0.0f)
			return 0;

		float t = 2.0f * __logf(con_o.w * 255.0f);
		if (static_cast<size_t>(grid.x) * grid.y <= MAX_32BIT_TILES)
		{
			const float opacity_factor = fminf(
				fmaxf((con_o.w - 0.2f) / 0.7f, 0.0f), 1.0f);
			t *= mult * (0.75f + 0.25f * opacity_factor);
		}
		else
		{
			t *= mult;
		}
		float x_term = sqrt(
			-(con_o.y * con_o.y * t) / (disc * con_o.x));
		x_term = (con_o.y < 0.0f) ? x_term : -x_term;
		float y_term = sqrt(
			-(con_o.y * con_o.y * t) / (disc * con_o.z));
		y_term = (con_o.y < 0.0f) ? y_term : -y_term;

		const float2 bbox_argmin = {p.y - y_term, p.x - x_term};
		const float2 bbox_argmax = {p.y + y_term, p.x + x_term};
		const float2 bbox_min = {
			computeEllipseIntersection(
				con_o, disc, t, p, true, bbox_argmin.x).x,
			computeEllipseIntersection(
				con_o, disc, t, p, false, bbox_argmin.y).x
		};
		const float2 bbox_max = {
			computeEllipseIntersection(
				con_o, disc, t, p, true, bbox_argmax.x).y,
			computeEllipseIntersection(
				con_o, disc, t, p, false, bbox_argmax.y).y
		};

		int2 rect_min = {
			max(0, min(static_cast<int>(grid.x),
				static_cast<int>(bbox_min.x / FAST_BLOCK_X))),
			max(0, min(static_cast<int>(grid.y),
				static_cast<int>(bbox_min.y / FAST_BLOCK_Y)))
		};
		int2 rect_max = {
			max(0, min(static_cast<int>(grid.x),
				static_cast<int>(bbox_max.x / FAST_BLOCK_X + 1.0f))),
			max(0, min(static_cast<int>(grid.y),
				static_cast<int>(bbox_max.y / FAST_BLOCK_Y + 1.0f)))
		};

		const int y_span = rect_max.y - rect_min.y;
		const int x_span = rect_max.x - rect_min.x;
		if (y_span * x_span == 0)
			return 0;
		const bool is_y = y_span < x_span;
		return process_tiles32(
			con_o,
			disc,
			t,
			p,
			bbox_min,
			bbox_max,
			bbox_argmin,
			bbox_argmax,
			rect_min,
			rect_max,
			grid,
			is_y,
			idx,
			off,
			depth,
			keys_unsorted,
			values_unsorted);
	}

	__global__ void __launch_bounds__(256, 5) preprocess_cuda(
		int P,
		int D,
		const float* __restrict__ orig_points,
		const float* __restrict__ opacities,
		const float* __restrict__ cov3D,
		const float* __restrict__ base_rgb,
		const __half* __restrict__ sh_coeff,
		const float* __restrict__ viewmatrix,
		const float* __restrict__ projmatrix,
		const float* __restrict__ cam_pos_ptr,
		float mult,
		int W,
		int H,
		float tan_fovx,
		float tan_fovy,
		float focal_x,
		float focal_y,
		float2* __restrict__ points_xy_image,
		float* __restrict__ depths,
		float* __restrict__ rgb,
		float4* __restrict__ conic_opacity,
		const dim3 grid,
		uint32_t* __restrict__ tiles_touched)
	{
		const int idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= P)
			return;
		const float3 cam_pos = {
			cam_pos_ptr[0],
			cam_pos_ptr[1],
			cam_pos_ptr[2]
		};

		tiles_touched[idx] = 0;

		const float3 p_orig = {
			orig_points[3 * idx],
			orig_points[3 * idx + 1],
			orig_points[3 * idx + 2]
		};
		const float3 p_view = transformPoint4x3(p_orig, viewmatrix);
		if (p_view.z <= 0.2f)
			return;

		const float4 p_hom = transformPoint4x4(p_orig, projmatrix);
		const float p_w = 1.0f / (p_hom.w + 0.0000001f);
		const float3 p_proj = {
			p_hom.x * p_w,
			p_hom.y * p_w,
			p_hom.z * p_w
		};

		const float3 cov2d = compute_cov2d(
			p_orig,
			focal_x,
			focal_y,
			tan_fovx,
			tan_fovy,
			cov3D + idx * 6,
			viewmatrix);
		const float det = cov2d.x * cov2d.z - cov2d.y * cov2d.y;
		if (det == 0.0f)
			return;
		const float det_inv = 1.0f / det;
		const float3 conic = {
			cov2d.z * det_inv,
			-cov2d.y * det_inv,
			cov2d.x * det_inv
		};
		const float2 point_image = {
			ndc2Pix(p_proj.x, W),
			ndc2Pix(p_proj.y, H)
		};
		const float4 con_o = {
			conic.x,
			conic.y,
			conic.z,
			opacities[idx]
		};
		const uint32_t tiles_count = duplicate_to_tiles32(
			point_image,
			con_o,
			grid,
			mult,
			0,
			0,
			0.0f,
			nullptr,
			nullptr);
		if (tiles_count == 0)
			return;

		const float3 color = compute_color_from_pairs(
			idx, D, P, orig_points, cam_pos, base_rgb, sh_coeff);
		rgb[idx * NUM_CHAFFELS + 0] = color.x;
		rgb[idx * NUM_CHAFFELS + 1] = color.y;
		rgb[idx * NUM_CHAFFELS + 2] = color.z;

		depths[idx] = p_view.z;
		points_xy_image[idx] = point_image;
		conic_opacity[idx] = con_o;
		tiles_touched[idx] = tiles_count;
	}

	__global__ void duplicate_with_keys(
		int P,
		float mult,
		const float2* __restrict__ points_xy,
		const float* __restrict__ depths,
		const uint32_t* __restrict__ offsets,
		uint64_t* __restrict__ keys_unsorted,
		uint32_t* __restrict__ values_unsorted,
		const float4* __restrict__ con_o,
		const uint32_t* __restrict__ tiles_touched,
		dim3 grid)
	{
		const int idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= P || tiles_touched[idx] == 0)
			return;

		const uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		duplicateToTilesTouched(
			points_xy[idx],
			con_o[idx],
			grid,
			mult,
			idx,
			off,
			depths[idx],
			keys_unsorted,
			values_unsorted);
	}

	__global__ void duplicate_with_keys32(
		int P,
		float mult,
		const float2* __restrict__ points_xy,
		const float* __restrict__ depths,
		const uint32_t* __restrict__ offsets,
		uint32_t* __restrict__ keys_unsorted,
		uint32_t* __restrict__ values_unsorted,
		const float4* __restrict__ con_o,
		const uint32_t* __restrict__ tiles_touched,
		dim3 grid)
	{
		const int idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= P || tiles_touched[idx] == 0)
			return;

		const uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		duplicate_to_tiles32(
			points_xy[idx],
			con_o[idx],
			grid,
			mult,
			idx,
			off,
			depths[idx],
			keys_unsorted,
			values_unsorted);
	}

	__global__ void identify_tile_ranges(
		int L,
		const uint64_t* __restrict__ keys,
		uint2* __restrict__ ranges)
	{
		const int idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= L)
			return;

		const uint64_t key = keys[idx];
		const uint32_t current_tile = key >> 32;
		const bool valid_tile = current_tile != static_cast<uint32_t>(-1);
		if (idx == 0)
		{
			if (valid_tile)
				ranges[current_tile].x = 0;
		}
		else
		{
			const uint32_t previous_tile = keys[idx - 1] >> 32;
			if (current_tile != previous_tile)
			{
				ranges[previous_tile].y = idx;
				if (valid_tile)
					ranges[current_tile].x = idx;
			}
		}
		if (idx == L - 1 && valid_tile)
			ranges[current_tile].y = L;
	}

	__global__ void identify_tile_ranges32(
		int L,
		const uint32_t* __restrict__ keys,
		uint2* __restrict__ ranges)
	{
		const int idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= L)
			return;

		const uint32_t current_tile = keys[idx] >> DEPTH_KEY_BITS;
		if (idx == 0)
		{
			ranges[current_tile].x = 0;
		}
		else
		{
			const uint32_t previous_tile =
				keys[idx - 1] >> DEPTH_KEY_BITS;
			if (current_tile != previous_tile)
			{
				ranges[previous_tile].y = idx;
				ranges[current_tile].x = idx;
			}
		}
		if (idx == L - 1)
			ranges[current_tile].y = L;
	}

	__global__ void __launch_bounds__(FAST_BLOCK_SIZE) render_infer_cuda(
		const uint2* __restrict__ ranges,
		const uint32_t* __restrict__ point_list,
		int W,
		int H,
		const float2* __restrict__ points_xy_image,
		const float* __restrict__ features,
		const float4* __restrict__ conic_opacity,
		const float* __restrict__ bg_color,
		float* __restrict__ out_color)
	{
		const int tid = threadIdx.x;
		const int local_x = tid & (FAST_BLOCK_X - 1);
		const int local_y = tid / FAST_BLOCK_X;
		const uint32_t horizontal_blocks =
			(W + FAST_BLOCK_X - 1) / FAST_BLOCK_X;
		const uint2 pix_min = {
			blockIdx.x * FAST_BLOCK_X,
			blockIdx.y * FAST_BLOCK_Y
		};
		const uint2 pix = {
			pix_min.x + local_x,
			pix_min.y + local_y
		};
		const bool inside = pix.x < static_cast<uint32_t>(W)
			&& pix.y < static_cast<uint32_t>(H);
		bool done = !inside;

		const uint32_t tile_id = blockIdx.y * horizontal_blocks + blockIdx.x;
		const uint2 range = ranges[tile_id];
		int to_do = static_cast<int>(range.y - range.x);
		const int rounds =
			(to_do + FAST_BLOCK_SIZE - 1) / FAST_BLOCK_SIZE;
		const float2 pixf = {
			static_cast<float>(pix.x),
			static_cast<float>(pix.y)
		};

		__shared__ float2 collected_xy[FAST_BLOCK_SIZE];
		__shared__ float4 collected_conic_opacity[FAST_BLOCK_SIZE];
		__shared__ float4 collected_rgb[FAST_BLOCK_SIZE];

		float T = 1.0f;
		float C0 = 0.0f;
		float C1 = 0.0f;
		float C2 = 0.0f;

		for (int i = 0; i < rounds; ++i, to_do -= FAST_BLOCK_SIZE)
		{
			if (__syncthreads_count(done) == FAST_BLOCK_SIZE)
				break;

			const int progress = i * FAST_BLOCK_SIZE + tid;
			if (range.x + progress < range.y)
			{
				const int coll_id = point_list[range.x + progress];
				collected_xy[tid] = points_xy_image[coll_id];
				collected_conic_opacity[tid] = conic_opacity[coll_id];
				const int color_idx = coll_id * NUM_CHAFFELS;
				collected_rgb[tid] = {
					features[color_idx + 0],
					features[color_idx + 1],
					features[color_idx + 2],
					0.0f
				};
			}
			__syncthreads();

			const int batch = min(FAST_BLOCK_SIZE, to_do);
			for (int j = 0; j < batch && !done; ++j)
			{
				const float2 d = {
					collected_xy[j].x - pixf.x,
					collected_xy[j].y - pixf.y
				};
				const float4 con_o = collected_conic_opacity[j];
				const float power = -0.5f
					* (con_o.x * d.x * d.x + con_o.z * d.y * d.y)
					- con_o.y * d.x * d.y;
				if (power > 0.0f)
					continue;

				const float alpha = min(0.99f, con_o.w * __expf(power));
				if (alpha < 1.0f / 255.0f)
					continue;
				const float test_T = T * (1.0f - alpha);
				if (test_T < 0.0001f)
				{
					done = true;
					continue;
				}

				const float4 color = collected_rgb[j];
				C0 += color.x * alpha * T;
				C1 += color.y * alpha * T;
				C2 += color.z * alpha * T;
				T = test_T;
			}
		}

		if (inside)
		{
			const uint32_t pix_id = W * pix.y + pix.x;
			const int plane = H * W;
			out_color[pix_id] = C0 + T * bg_color[0];
			out_color[plane + pix_id] = C1 + T * bg_color[1];
			out_color[2 * plane + pix_id] = C2 + T * bg_color[2];
		}
	}

	uint32_t higher_msb(uint32_t n)
	{
		uint32_t msb = sizeof(n) * 4;
		uint32_t step = msb;
		while (step > 1)
		{
			step /= 2;
			if (n >> msb)
				msb += step;
			else
				msb -= step;
		}
		if (n >> msb)
			msb++;
		return msb;
	}

	void check_cuda(cudaError_t error, const char* what)
	{
		if (error != cudaSuccess)
		{
			throw std::runtime_error(
				std::string(what) + ": " + cudaGetErrorString(error));
		}
	}

}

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
	std::function<char*(size_t)> image_buffer)
{
	if (P == 0)
		return;

	const float focal_y = H / (2.0f * tan_fovy);
	const float focal_x = W / (2.0f * tan_fovx);
	const dim3 tile_grid(
		(W + FAST_BLOCK_X - 1) / FAST_BLOCK_X,
		(H + FAST_BLOCK_Y - 1) / FAST_BLOCK_Y,
		1);

	const size_t geometry_size = required<GeometryState>(P);
	char* geometry_ptr = geometry_buffer(geometry_size);
	GeometryState geometry = GeometryState::fromChunk(geometry_ptr, P);

	const size_t image_size = required<ImageState>(
		static_cast<size_t>(tile_grid.x) * tile_grid.y);
	char* image_ptr = image_buffer(image_size);
	ImageState image = ImageState::fromChunk(
		image_ptr, static_cast<size_t>(tile_grid.x) * tile_grid.y);

	preprocess_cuda<<<(P + 255) / 256, 256>>>(
		P,
		D,
		means3D,
		opacities,
		cov3D,
		base_rgb,
		reinterpret_cast<const __half*>(sh_coeff),
		viewmatrix,
		projmatrix,
		cam_pos,
		mult,
		W,
		H,
		tan_fovx,
		tan_fovy,
		focal_x,
		focal_y,
		geometry.means2D,
		geometry.depths,
		geometry.rgb,
		geometry.conic_opacity,
		tile_grid,
		geometry.tiles_touched);
	check_cuda(cudaGetLastError(), "preprocess_cuda");

	check_cuda(
		cub::DeviceScan::InclusiveSum(
			geometry.scanning_space,
			geometry.scan_size,
			geometry.tiles_touched,
			geometry.point_offsets,
			P),
		"InclusiveSum");

	int num_rendered = 0;
	check_cuda(
		cudaMemcpy(
			&num_rendered,
			geometry.point_offsets + P - 1,
			sizeof(int),
			cudaMemcpyDeviceToHost),
		"num_rendered copy");

	const size_t num_tiles =
		static_cast<size_t>(tile_grid.x) * tile_grid.y;
	check_cuda(
		cudaMemset(
			image.ranges,
			0,
			num_tiles * sizeof(uint2)),
		"ranges memset");

	const uint32_t* point_list = nullptr;
	if (num_rendered > 0)
	{
		if (num_tiles <= MAX_32BIT_TILES)
		{
			const size_t binning_size =
				required<BinningState32>(
					static_cast<size_t>(num_rendered));
			char* binning_ptr = binning_buffer(binning_size);
			BinningState32 binning = BinningState32::fromChunk(
				binning_ptr, static_cast<size_t>(num_rendered));

			duplicate_with_keys32<<<(P + 255) / 256, 256>>>(
				P,
				mult,
				geometry.means2D,
				geometry.depths,
				geometry.point_offsets,
				binning.keys_unsorted,
				binning.list_unsorted,
				geometry.conic_opacity,
				geometry.tiles_touched,
				tile_grid);
			check_cuda(
				cudaGetLastError(), "duplicate_with_keys32");

			check_cuda(
				cub::DeviceRadixSort::SortPairs(
					binning.sorting_space,
					binning.sorting_size,
					binning.keys_unsorted,
					binning.keys,
					binning.list_unsorted,
					binning.list,
					num_rendered),
				"SortPairs32");

			identify_tile_ranges32<<<
				(num_rendered + 255) / 256, 256>>>(
				num_rendered,
				binning.keys,
				image.ranges);
			check_cuda(
				cudaGetLastError(), "identify_tile_ranges32");
			point_list = binning.list;
		}
		else
		{
			const size_t binning_size =
				required<BinningState>(
					static_cast<size_t>(num_rendered));
			char* binning_ptr = binning_buffer(binning_size);
			BinningState binning = BinningState::fromChunk(
				binning_ptr, static_cast<size_t>(num_rendered));

			duplicate_with_keys<<<(P + 255) / 256, 256>>>(
				P,
				mult,
				geometry.means2D,
				geometry.depths,
				geometry.point_offsets,
				binning.keys_unsorted,
				binning.list_unsorted,
				geometry.conic_opacity,
				geometry.tiles_touched,
				tile_grid);
			check_cuda(cudaGetLastError(), "duplicate_with_keys");

			const int bit =
				higher_msb(tile_grid.x * tile_grid.y);
			check_cuda(
				cub::DeviceRadixSort::SortPairs(
					binning.sorting_space,
					binning.sorting_size,
					binning.keys_unsorted,
					binning.keys,
					binning.list_unsorted,
					binning.list,
					num_rendered,
					0,
					32 + bit),
				"SortPairs");

			identify_tile_ranges<<<
				(num_rendered + 255) / 256, 256>>>(
				num_rendered,
				binning.keys,
				image.ranges);
			check_cuda(
				cudaGetLastError(), "identify_tile_ranges");
			point_list = binning.list;
		}
	}

	render_infer_cuda<<<tile_grid, FAST_BLOCK_SIZE>>>(
		image.ranges,
		point_list,
		W,
		H,
		geometry.means2D,
		geometry.rgb,
		geometry.conic_opacity,
		background,
		out_color);
	check_cuda(cudaGetLastError(), "render_infer_cuda");
}
