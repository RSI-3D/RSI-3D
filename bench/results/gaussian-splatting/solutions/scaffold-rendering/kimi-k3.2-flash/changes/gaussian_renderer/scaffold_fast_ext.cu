#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

torch::Tensor scaffold_prefilter(
    torch::Tensor anchor, torch::Tensor scaling, torch::Tensor rotations,
    double scale_modifier, torch::Tensor viewmatrix, torch::Tensor projmatrix,
    double tan_fovx, double tan_fovy, int64_t image_height, int64_t image_width);
torch::Tensor scaffold_render(
    torch::Tensor anchor, torch::Tensor anchor_feat, torch::Tensor grid_offset, torch::Tensor grid_scaling,
    torch::Tensor visible_mask, int64_t has_visible_mask, torch::Tensor cam_center,
    torch::Tensor viewmatrix, torch::Tensor projmatrix, double tan_fovx, double tan_fovy,
    int64_t image_height, int64_t image_width, double scale_modifier, torch::Tensor bg_color,
    std::vector<torch::Tensor> weights, std::vector<int64_t> cfg);

#define BLOCK_X 16
#define BLOCK_Y 16
#define BLOCK_SIZE 256
#define WARPS_PER_BLOCK 8
#define THREADS_PER_BLOCK 256

namespace SCF {

__device__ __forceinline__ float ndc2Pix(float v, int S)
{
	return ((v + 1.0) * S - 1.0) * 0.5;
}

__device__ __forceinline__ void getRect(const float2 p, int max_radius, uint2& rect_min, uint2& rect_max, dim3 grid)
{
	rect_min = {
		min(grid.x, max((int)0, (int)((p.x - max_radius) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y - max_radius) / BLOCK_Y)))
	};
	rect_max = {
		min(grid.x, max((int)0, (int)((p.x + max_radius + BLOCK_X - 1) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y + max_radius + BLOCK_Y - 1) / BLOCK_Y)))
	};
}

__device__ __forceinline__ float3 transformPoint4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
	};
	return transformed;
}

__device__ __forceinline__ float4 transformPoint4x4(const float3& p, const float* matrix)
{
	float4 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
		matrix[3] * p.x + matrix[7] * p.y + matrix[11] * p.z + matrix[15]
	};
	return transformed;
}

__device__ __forceinline__ bool in_frustum(int idx,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool prefiltered,
	float3& p_view)
{
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	p_view = transformPoint4x3(p_orig, viewmatrix);
	if (p_view.z <= 0.2f) return false;
	return true;
}



__device__ void computeCov3D(const glm::vec3 scale, float mod, const glm::vec4 rot, float* cov3D)
{
	glm::mat3 S = glm::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	glm::vec4 q = rot;
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 M = S * R;
	glm::mat3 Sigma = glm::transpose(M) * M;

	cov3D[0] = Sigma[0][0];
	cov3D[1] = Sigma[0][1];
	cov3D[2] = Sigma[0][2];
	cov3D[3] = Sigma[1][1];
	cov3D[4] = Sigma[1][2];
	cov3D[5] = Sigma[2][2];
}

__device__ float3 computeCov2D(const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float* cov3D, const float* viewmatrix)
{
	float3 t = transformPoint4x3(mean, viewmatrix);

	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;

	glm::mat3 J = glm::mat3(
		focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
		0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	glm::mat3 T = W * J;
	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;

	cov[0][0] += 0.3f;
	cov[1][1] += 0.3f;
	return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

__device__ __forceinline__ float act_fn(float x, int code) {
    switch (code) {
        case 1: return x > 0.0f ? x : 0.0f;
        case 2: return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
        case 3: return tanhf(x);
        default: return x;
    }
}

__global__ void prefilter_kernel(
    int N,
    const float* __restrict__ anchor,
    const float* __restrict__ scales,
    const float* __restrict__ rotations,
    const float scale_modifier,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const int W, int H,
    const float tan_fovx, float tan_fovy,
    const float focal_x, float focal_y,
    bool* __restrict__ out_vis)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    out_vis[idx] = false;
    float3 p_view;
    if (!in_frustum(idx, anchor, viewmatrix, projmatrix, false, p_view)) return;
    float3 p_orig = { anchor[3 * idx], anchor[3 * idx + 1], anchor[3 * idx + 2] };
    float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
    float cov3D[6];
    glm::vec3 sc(scales[6*idx], scales[6*idx+1], scales[6*idx+2]);
    glm::vec4 rt(rotations[4*idx], rotations[4*idx+1], rotations[4*idx+2], rotations[4*idx+3]);
    computeCov3D(sc, scale_modifier, rt, cov3D);
    float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);
    float det = (cov.x * cov.z - cov.y * cov.y);
    if (det == 0.0f) return;
    float mid = 0.5f * (cov.x + cov.z);
    float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
    float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
    float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
    float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
    dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    uint2 rect_min, rect_max;
    getRect(point_image, my_radius, rect_min, rect_max, grid);
    if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0) return;
    if (my_radius > 0.0f) out_vis[idx] = true;
}

__global__ void fb_kernel(
    int N, const float* __restrict__ anchor, const float* __restrict__ cam_center,
    const float* __restrict__ w1, const float* __restrict__ b1,
    const float* __restrict__ w2, const float* __restrict__ b2,
    int H_fb, int act1, int act2, float* __restrict__ fb_out)
{
    extern __shared__ float s_fb[];
    float* sh_w1 = s_fb;
    float* sh_w2 = sh_w1 + 4 * H_fb;
    __shared__ float sh_h[WARPS_PER_BLOCK][64];
    __shared__ float sh_cv[WARPS_PER_BLOCK][4];
    for (int i = threadIdx.x; i < 4 * H_fb; i += THREADS_PER_BLOCK) sh_w1[i] = w1[i];
    for (int i = threadIdx.x; i < H_fb * 3; i += THREADS_PER_BLOCK) sh_w2[i] = w2[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float cx = cam_center[0], cy = cam_center[1], cz = cam_center[2];

    for (int a = blockIdx.x * WARPS_PER_BLOCK + warp; a < N; a += gridDim.x * WARPS_PER_BLOCK) {
        float ox = __fsub_rn(anchor[3*a+0], cx);
        float oy = __fsub_rn(anchor[3*a+1], cy);
        float oz = __fsub_rn(anchor[3*a+2], cz);
        float dist = sqrtf(__fadd_rn(__fadd_rn(__fmul_rn(ox, ox), __fmul_rn(oz, oz)), __fmul_rn(oy, oy)));
        if (lane < 3) {
            float oc = (lane == 0) ? ox : (lane == 1 ? oy : oz);
            sh_cv[warp][lane] = __fdiv_rn(oc, dist);
        } else if (lane == 3) {
            sh_cv[warp][3] = dist;
        }
        if (lane == 0) { /* cv written */ }
        __syncwarp();
        if (lane < H_fb) {
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) acc = __fmaf_rn(sh_cv[warp][k], sh_w1[k*H_fb + lane], acc);
            sh_h[warp][lane] = act_fn(__fadd_rn(acc, b1[lane]), act1);
        }
        __syncwarp();
        if (lane < 3) {
            float acc = 0.0f;
            #pragma unroll 4
            for (int h = 0; h < H_fb; h++) acc = __fmaf_rn(sh_h[warp][h], sh_w2[h*3 + lane], acc);
            float v = __fadd_rn(acc, b2[lane]);
            fb_out[a*3 + lane] = (act2 == 4) ? v : act_fn(v, act2);
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void compute_cat_local_sh(
    int a, int lane, int F,
    const float* __restrict__ anchor, const float* __restrict__ anchor_feat,
    float cx, float cy, float cz, const float* __restrict__ bank_weight,
    int use_feat_bank, float* sh_cat_row, const int2* __restrict__ sh_fidx)
{
    float ox = __fsub_rn(anchor[3*a+0], cx);
    float oy = __fsub_rn(anchor[3*a+1], cy);
    float oz = __fsub_rn(anchor[3*a+2], cz);
    float dist = sqrtf(__fadd_rn(__fadd_rn(__fmul_rn(ox, ox), __fmul_rn(oz, oz)), __fmul_rn(oy, oy)));
    if (lane < 3) {
        float oc = (lane == 0) ? ox : (lane == 1 ? oy : oz);
        sh_cat_row[F + lane] = __fdiv_rn(oc, dist);
    } else if (lane == 3) {
        sh_cat_row[F + 3] = dist;
    }
    if (use_feat_bank) {
        float bw0 = bank_weight[3*a + 0], bw1 = bank_weight[3*a + 1], bw2 = bank_weight[3*a + 2];
        for (int c = lane; c < F; c += 32) {
            int2 ix = sh_fidx[c];
            float fa = anchor_feat[a*F + ix.x];
            float fb = anchor_feat[a*F + ix.y];
            float fc = anchor_feat[a*F + c];
            sh_cat_row[c] = __fadd_rn(__fadd_rn(__fmul_rn(fa, bw0), __fmul_rn(fb, bw1)), __fmul_rn(fc, bw2));
        }
    } else {
        for (int c = lane; c < F; c += 32) sh_cat_row[c] = anchor_feat[a*F + c];
    }
}

__global__ __launch_bounds__(256, 4) void mask_kernel(
    int N, int F, int C_stride, int K,
    const float* __restrict__ anchor, const float* __restrict__ anchor_feat,
    const float* __restrict__ grid_offset, const float* __restrict__ grid_scaling,
    const float* __restrict__ bank_weight, int use_feat_bank,
    const bool* __restrict__ visible_mask, int has_vm,
    const float* __restrict__ cam_center, const float* __restrict__ viewmatrix,
    const float* __restrict__ w1_op, const float* __restrict__ b1_op,
    const float* __restrict__ w2_op, const float* __restrict__ b2_op,
    int H_op, int in_op, int act1_op, int act2_op, int prune_alpha,
    uint32_t* __restrict__ surv_mask, int* __restrict__ anchor_cnt,
    float* __restrict__ d_cat, float* __restrict__ d_op_dense, const int2* __restrict__ feat_idx_g)
{
    extern __shared__ float s_mk[];
    float* sh_w1_op = s_mk;
    float* sh_w2_op = sh_w1_op + in_op * H_op;
    __shared__ float sh_cat[WARPS_PER_BLOCK][72];
    __shared__ float sh_h_op[WARPS_PER_BLOCK][64];
    __shared__ int2 sh_fidx[72];
    for (int i = threadIdx.x; i < F; i += THREADS_PER_BLOCK) sh_fidx[i] = feat_idx_g[i];
    for (int i = threadIdx.x; i < in_op * H_op; i += THREADS_PER_BLOCK) sh_w1_op[i] = w1_op[i];
    for (int i = threadIdx.x; i < H_op * K; i += THREADS_PER_BLOCK) sh_w2_op[i] = w2_op[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float cx = cam_center[0], cy = cam_center[1], cz = cam_center[2];
    float vm2 = viewmatrix[2], vm6 = viewmatrix[6], vm10 = viewmatrix[10], vm14 = viewmatrix[14];

    for (int a = blockIdx.x * WARPS_PER_BLOCK + warp; a < N; a += gridDim.x * WARPS_PER_BLOCK) {
        if (has_vm && !visible_mask[a]) {
            if (lane == 0) { surv_mask[a] = 0u; anchor_cnt[a] = 0; }
            continue;
        }
        compute_cat_local_sh(a, lane, F, anchor, anchor_feat, cx, cy, cz, bank_weight, use_feat_bank, sh_cat[warp], sh_fidx);
        __syncwarp();
        for (int k = lane; k < F + 4; k += 32) d_cat[a*C_stride + k] = sh_cat[warp][k];
        for (int h = lane; h < H_op; h += 32) {
            float acc = 0.0f;
            #pragma unroll 4
            for (int k = 0; k < in_op; k++) acc = __fmaf_rn(sh_cat[warp][k], sh_w1_op[k*H_op + h], acc);
            sh_h_op[warp][h] = act_fn(__fadd_rn(acc, b1_op[h]), act1_op);
        }
        __syncwarp();
        bool keep = false;
        if (lane < K) {
            float acc = 0.0f;
            #pragma unroll 4
            for (int j = 0; j < H_op; j++) acc = __fmaf_rn(sh_h_op[warp][j], sh_w2_op[j*K + lane], acc);
            float op_val = act_fn(__fadd_rn(acc, b2_op[lane]), act2_op);
            d_op_dense[a*K + lane] = op_val;
            keep = (op_val > 0.0f);
            if (prune_alpha) keep = keep && (op_val >= 0.003921568859368563f);
            if (keep) {
                float gx = __fadd_rn(anchor[3*a+0], __fmul_rn(grid_offset[(a*K+lane)*3+0], grid_scaling[6*a+0]));
                float gy = __fadd_rn(anchor[3*a+1], __fmul_rn(grid_offset[(a*K+lane)*3+1], grid_scaling[6*a+1]));
                float gz = __fadd_rn(anchor[3*a+2], __fmul_rn(grid_offset[(a*K+lane)*3+2], grid_scaling[6*a+2]));
                float pz = vm2 * gx + vm6 * gy + vm10 * gz + vm14;
                keep = (pz > 0.19f);
            }
        }
        uint32_t full_mask = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) {
            surv_mask[a] = full_mask;
            anchor_cnt[a] = __popc(full_mask);
        }
    }
}

__global__ void write_total_m_kernel(const int* __restrict__ anchor_offsets, const int* __restrict__ anchor_cnt, int N, int* __restrict__ d_counts) {
    if (threadIdx.x == 0) {
        d_counts[0] = (N > 0) ? (anchor_offsets[N-1] + anchor_cnt[N-1]) : 0;
    }
}

__global__ __launch_bounds__(256, 4) void emit_kernel(
    int N, int F, int C_stride, int K, int M_cap,
    const float* __restrict__ anchor, const float* __restrict__ grid_offset, const float* __restrict__ grid_scaling,
    const float* __restrict__ viewmatrix, const float* __restrict__ projmatrix,
    const float tan_fovx, const float tan_fovy, const int W, const int H, const float scale_modifier,
    const float* __restrict__ w1_col, const float* __restrict__ b1_col, const float* __restrict__ w2_col, const float* __restrict__ b2_col,
    int H_col, int col_in, int col_act1, int col_act2,
    const float* __restrict__ w1_cov, const float* __restrict__ b1_cov, const float* __restrict__ w2_cov, const float* __restrict__ b2_cov,
    int H_cov, int cov_in, int cov_act1, int cov_act2,
    const float* __restrict__ d_op_dense,
    const uint32_t* __restrict__ surv_mask, const int* __restrict__ anchor_offsets,
    const float* __restrict__ d_cat,
    float2* __restrict__ d_means2D, float* __restrict__ d_depths, float4* __restrict__ d_conic_opacity,
    float* __restrict__ d_rgb, int* __restrict__ d_tiles, int* __restrict__ d_radii)
{
    extern __shared__ float s_em[];
    float* sh_w1_col = s_em;
    float* sh_w1_cov = sh_w1_col + col_in * H_col;
    float* sh_w2_all = sh_w1_cov + cov_in * H_cov;
    float* sh_w2_col = sh_w2_all;
    float* sh_w2_cov = sh_w2_all + H_col * 3 * K;
    for (int i = threadIdx.x; i < col_in * H_col; i += THREADS_PER_BLOCK) sh_w1_col[i] = w1_col[i];
    for (int i = threadIdx.x; i < cov_in * H_cov; i += THREADS_PER_BLOCK) sh_w1_cov[i] = w1_cov[i];
    for (int i = threadIdx.x; i < H_col * 3 * K; i += THREADS_PER_BLOCK) sh_w2_col[i] = w2_col[i];
    for (int i = threadIdx.x; i < H_cov * 7 * K; i += THREADS_PER_BLOCK) sh_w2_cov[i] = w2_cov[i];
    __syncthreads();

    __shared__ float sh_cat[WARPS_PER_BLOCK][72];
    __shared__ float sh_h_all[WARPS_PER_BLOCK][132]; // col at 0..H_col-1, cov at 64..64+H_cov-1

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const float focal_x = W / (2.0f * tan_fovx);
    const float focal_y = H / (2.0f * tan_fovy);
    dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);

    // Precompute per-lane constants for merged second-layer loop
    int h_base = (lane < 3) ? 0 : 64;
    int h_len = (lane < 3) ? H_col : H_cov;
    int o_stride = (lane < 3) ? 3 : 7;
    int out_col_off = (lane < 3) ? lane : (lane - 3);
    int w2_head_off = (lane < 3) ? 0 : (H_col * 3 * K);
    int w_row_stride = o_stride * K;
    int bias_head_off = (lane < 3) ? 0 : (3 * K);
    int my_act2 = (lane < 3) ? col_act2 : cov_act2;
    // b2_cat pointer: pass via b2_col? We pass b2_col and b2_cov separately; build shared bias? Use shared b2_all loaded once:
    __shared__ float sh_b2[320];
    for (int i = threadIdx.x; i < 3*K; i += THREADS_PER_BLOCK) sh_b2[i] = b2_col[i];
    for (int i = threadIdx.x; i < 7*K; i += THREADS_PER_BLOCK) sh_b2[3*K + i] = b2_cov[i];
    __syncthreads();

    for (int a = blockIdx.x * WARPS_PER_BLOCK + warp; a < N; a += gridDim.x * WARPS_PER_BLOCK) {
        uint32_t mask = surv_mask[a];
        if (mask == 0u) continue;
        int base = anchor_offsets[a];

        for (int k = lane; k < F + 4; k += 32) sh_cat[warp][k] = d_cat[a*C_stride + k];
        __syncwarp();
        float* hc_w = sh_h_all[warp];
        float* hk_w = sh_h_all[warp] + 64;
        for (int h = lane; h < H_col; h += 32) {
            float acc = 0.0f;
            #pragma unroll 4
            for (int k = 0; k < col_in; k++) acc = __fmaf_rn(sh_cat[warp][k], sh_w1_col[k*H_col + h], acc);
            hc_w[h] = act_fn(__fadd_rn(acc, b1_col[h]), col_act1);
        }
        for (int h = lane; h < H_cov; h += 32) {
            float acc = 0.0f;
            #pragma unroll 4
            for (int k = 0; k < cov_in; k++) acc = __fmaf_rn(sh_cat[warp][k], sh_w1_cov[k*H_cov + h], acc);
            hk_w[h] = act_fn(__fadd_rn(acc, b1_cov[h]), cov_act1);
        }
        __syncwarp();

        float ax = anchor[3*a+0], ay = anchor[3*a+1], az = anchor[3*a+2];
        float gs0 = grid_scaling[6*a+3], gs1 = grid_scaling[6*a+4], gs2 = grid_scaling[6*a+5];
        float go0 = grid_scaling[6*a+0], go1 = grid_scaling[6*a+1], go2 = grid_scaling[6*a+2];

        int local_rank = 0;
        while (mask) {
            int o = __ffs(mask) - 1;
            mask &= (mask - 1);
            int g = base + local_rank;
            local_rank++;

            float val = 0.0f;
            if (lane < 10) {
                int out_idx = o_stride * o + out_col_off;
                int w_idx = w2_head_off + out_idx;
                float acc = 0.0f;
                #pragma unroll 4
                for (int j = 0; j < h_len; j++) {
                    acc = __fmaf_rn(hc_w[h_base + j], sh_w2_all[w_idx], acc);
                    w_idx += w_row_stride;
                }
                val = act_fn(__fadd_rn(acc, sh_b2[bias_head_off + out_idx]), my_act2);
            }
            float c0 = __shfl_sync(0xffffffffu, val, 0);
            float c1 = __shfl_sync(0xffffffffu, val, 1);
            float c2 = __shfl_sync(0xffffffffu, val, 2);
            float sr0 = __shfl_sync(0xffffffffu, val, 3);
            float sr1 = __shfl_sync(0xffffffffu, val, 4);
            float sr2 = __shfl_sync(0xffffffffu, val, 5);
            float sr3 = __shfl_sync(0xffffffffu, val, 6);
            float sr4 = __shfl_sync(0xffffffffu, val, 7);
            float sr5 = __shfl_sync(0xffffffffu, val, 8);
            float sr6 = __shfl_sync(0xffffffffu, val, 9);
            float op_val = d_op_dense[a*K + o];

            if (g >= M_cap) continue;

            float sc0 = __fmul_rn(gs0, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-sr0))));
            float sc1 = __fmul_rn(gs1, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-sr1))));
            float sc2 = __fmul_rn(gs2, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-sr2))));
            float sq0 = __fmul_rn(sr3, sr3), sq1 = __fmul_rn(sr4, sr4), sq2 = __fmul_rn(sr5, sr5), sq3 = __fmul_rn(sr6, sr6);
            float qnorm = fmaxf(sqrtf(__fadd_rn(__fadd_rn(sq0, sq1), __fadd_rn(sq2, sq3))), 1e-12f);
            float r0 = __fdiv_rn(sr3, qnorm), r1 = __fdiv_rn(sr4, qnorm), r2 = __fdiv_rn(sr5, qnorm), r3 = __fdiv_rn(sr6, qnorm);

            float off0 = __fmul_rn(grid_offset[(a*K+o)*3+0], go0);
            float off1 = __fmul_rn(grid_offset[(a*K+o)*3+1], go1);
            float off2 = __fmul_rn(grid_offset[(a*K+o)*3+2], go2);
            float3 p_orig = { __fadd_rn(ax, off0), __fadd_rn(ay, off1), __fadd_rn(az, off2) };

            d_radii[g] = 0;
            d_tiles[g] = 0;
            float3 p_view = transformPoint4x3(p_orig, viewmatrix);
            if (p_view.z <= 0.2f) continue;
            float4 p_hom = transformPoint4x4(p_orig, projmatrix);
            float p_w = 1.0f / (p_hom.w + 0.0000001f);
            float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };

            float cov3D[6];
            computeCov3D(glm::vec3(sc0, sc1, sc2), scale_modifier, glm::vec4(r0, r1, r2, r3), cov3D);
            float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);
            float det = (cov.x * cov.z - cov.y * cov.y);
            if (det == 0.0f) continue;
            float det_inv = 1.f / det;
            float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };
            float mid = 0.5f * (cov.x + cov.z);
            float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
            float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
            float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
            float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
            uint2 rect_min, rect_max;
            getRect(point_image, my_radius, rect_min, rect_max, grid);
            if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0) continue;

            d_means2D[g] = point_image;
            d_depths[g] = p_view.z;
            d_conic_opacity[g] = make_float4(conic.x, conic.y, conic.z, op_val);
            d_rgb[3*g + 0] = c0;
            d_rgb[3*g + 1] = c1;
            d_rgb[3*g + 2] = c2;
            d_radii[g] = (int)my_radius;
            d_tiles[g] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
        }
        __syncwarp();
    }
}

__global__ void duplicateWithKeys(
    int P,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const int* __restrict__ point_offsets,
    uint64_t* __restrict__ gaussian_keys_unsorted,
    uint32_t* __restrict__ gaussian_values_unsorted,
    const int* __restrict__ radii,
    dim3 grid)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= P) return;
    if (radii[idx] > 0)
    {
        uint32_t off = (idx == 0) ? 0 : point_offsets[idx - 1];
        uint2 rect_min, rect_max;
        getRect(points_xy[idx], radii[idx], rect_min, rect_max, grid);
        for (int y = rect_min.y; y < rect_max.y; y++)
        {
            for (int x = rect_min.x; x < rect_max.x; x++)
            {
                uint64_t key = y * grid.x + x;
                key <<= 32;
                key |= *((uint32_t*)&depths[idx]);
                gaussian_keys_unsorted[off] = key;
                gaussian_values_unsorted[off] = idx;
                off++;
            }
        }
    }
}

__global__ void identifyTileRanges(int L, uint64_t* __restrict__ point_list_keys, uint2* __restrict__ ranges)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= L) return;
    uint64_t key = point_list_keys[idx];
    uint32_t currtile = key >> 32;
    if (idx == 0) ranges[currtile].x = 0;
    else
    {
        uint32_t prevtile = point_list_keys[idx - 1] >> 32;
        if (currtile != prevtile)
        {
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1) ranges[currtile].y = L;
}

__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA_fast(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float2* __restrict__ points_xy_image,
    const float* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color)
{
    auto block = cg::this_thread_block();
    uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
    uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
    uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
    uint32_t pix_id = W * pix.y + pix.x;
    float2 pixf = { (float)pix.x, (float)pix.y };

    bool inside = pix.x < W && pix.y < H;
    bool done = !inside;

    uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;

    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float3 collected_rgb[BLOCK_SIZE];

    float T = 1.0f;
    float C[3] = { 0 };

    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        int num_done = __syncthreads_count(done);
        if (num_done == BLOCK_SIZE) break;

        int progress = i * BLOCK_SIZE + block.thread_rank();
        if (range.x + progress < range.y)
        {
            int coll_id = point_list[range.x + progress];
            collected_xy[block.thread_rank()] = points_xy_image[coll_id];
            collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
            collected_rgb[block.thread_rank()] = make_float3(features[3*coll_id], features[3*coll_id+1], features[3*coll_id+2]);
        }
        block.sync();

        for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
        {
            float2 xy = collected_xy[j];
            float2 d = { xy.x - pixf.x, xy.y - pixf.y };
            float4 con_o = collected_conic_opacity[j];
            float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power > 0.0f) continue;
            float alpha = min(0.99f, con_o.w * exp(power));
            if (alpha < 1.0f / 255.0f) continue;
            float test_T = T * (1 - alpha);
            if (test_T < 0.0001f) { done = true; continue; }

            float3 col = collected_rgb[j];
            C[0] += col.x * alpha * T;
            C[1] += col.y * alpha * T;
            C[2] += col.z * alpha * T;
            T = test_T;
        }
    }

    if (inside)
    {
        for (int ch = 0; ch < 3; ch++)
            out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
    }
}

struct FastBuffers {
    int N_cap = 0, M_cap = 0, L_cap = 0;
    size_t scan_temp_bytes = 0, sort_temp_bytes = 0;
    torch::Tensor cat_buf, surv_mask, anchor_cnt, anchor_offsets, counts, fb_buf, op_dense;
    torch::Tensor means2D, depths, conic_opacity, rgb, tiles, point_offsets, radii;
    torch::Tensor keys_uns, keys_s, vals_uns, vals_s, ranges_buf, scan_temp, sort_temp;
    uint32_t* h_pinned = nullptr;
    cudaEvent_t ev1 = nullptr, ev2 = nullptr;
    FastBuffers() {
        cudaHostAlloc((void**)&h_pinned, 64, cudaHostAllocDefault);
        cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev2, cudaEventDisableTiming);
    }
};
static FastBuffers g_buf;


} // namespace SCF


torch::Tensor scaffold_prefilter(
    torch::Tensor anchor, torch::Tensor scaling, torch::Tensor rotations,
    double scale_modifier, torch::Tensor viewmatrix, torch::Tensor projmatrix,
    double tan_fovx, double tan_fovy, int64_t image_height, int64_t image_width)
{
    const at::cuda::CUDAGuard guard(anchor.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int N = anchor.size(0), W = (int)image_width, H = (int)image_height;
    auto out = torch::empty({N}, anchor.options().dtype(torch::kBool));
    if (N == 0) return out;
    anchor = anchor.contiguous(); scaling = scaling.contiguous(); rotations = rotations.contiguous();
    viewmatrix = viewmatrix.contiguous(); projmatrix = projmatrix.contiguous();
    float fx = W / (2.0f * (float)tan_fovx), fy = H / (2.0f * (float)tan_fovy);
    SCF::prefilter_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
        N, anchor.data_ptr<float>(), scaling.data_ptr<float>(), rotations.data_ptr<float>(),
        (float)scale_modifier, viewmatrix.data_ptr<float>(), projmatrix.data_ptr<float>(),
        W, H, (float)tan_fovx, (float)tan_fovy, fx, fy, out.data_ptr<bool>());
    return out;
}

torch::Tensor scaffold_render(
    torch::Tensor anchor, torch::Tensor anchor_feat, torch::Tensor grid_offset, torch::Tensor grid_scaling,
    torch::Tensor visible_mask, int64_t has_visible_mask, torch::Tensor cam_center,
    torch::Tensor viewmatrix, torch::Tensor projmatrix, double tan_fovx, double tan_fovy,
    int64_t image_height, int64_t image_width, double scale_modifier, torch::Tensor bg_color,
    std::vector<torch::Tensor> weights, std::vector<int64_t> cfg)
{
    const at::cuda::CUDAGuard guard(anchor.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto& B = SCF::g_buf;
    anchor = anchor.contiguous(); anchor_feat = anchor_feat.contiguous();
    grid_offset = grid_offset.contiguous(); grid_scaling = grid_scaling.contiguous();
    cam_center = cam_center.contiguous(); viewmatrix = viewmatrix.contiguous();
    projmatrix = projmatrix.contiguous(); bg_color = bg_color.contiguous();

    int N = anchor.size(0), F = (int)cfg[1], K = (int)cfg[2];
    int C_stride = ((F + 7) / 4) * 4;
    int use_fb = (int)cfg[0];

    auto fopts = anchor.options();
    auto iopts = anchor.options().dtype(torch::kInt32);
    auto u8opts = anchor.options().dtype(torch::kUInt8);
    auto u64opts = anchor.options().dtype(torch::kInt64);

    int grid_blocks = std::min((N + 7) / 8, 1024);

    if (N > B.N_cap) {
        int nc = std::max(N, std::max(512*1024, B.N_cap * 2));
        B.cat_buf = torch::empty({(int64_t)nc * C_stride}, fopts);
        B.surv_mask = torch::empty({nc}, iopts);
        B.anchor_cnt = torch::empty({nc}, iopts);
        B.anchor_offsets = torch::empty({nc}, iopts);
        B.counts = torch::empty({8}, iopts);
        B.fb_buf = torch::empty({(int64_t)nc * 3}, fopts);
        B.op_dense = torch::empty({(int64_t)nc * K}, fopts);
        B.N_cap = nc;
    }

    size_t temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, (const int*)B.anchor_offsets.data_ptr<int>(), (int*)B.anchor_offsets.data_ptr<int>(), N, stream);
    if (!B.scan_temp.defined() || B.scan_temp_bytes < temp_bytes) {
        B.scan_temp = torch::empty({(int64_t)std::max(temp_bytes, (size_t)(16*1024*1024))}, u8opts);
        B.scan_temp_bytes = B.scan_temp.size(0);
    }

    torch::Tensor bank_weight;
    int woff = 0;
    if (use_fb) {
        int H_fb = (int)cfg[3];
        size_t sh_fb = (4 * H_fb + H_fb * 3) * sizeof(float);
        SCF::fb_kernel<<<grid_blocks, THREADS_PER_BLOCK, sh_fb, stream>>>(
            N, anchor.data_ptr<float>(), cam_center.data_ptr<float>(),
            weights[0].data_ptr<float>(), weights[1].data_ptr<float>(),
            weights[2].data_ptr<float>(), weights[3].data_ptr<float>(),
            H_fb, (int)cfg[4], (int)cfg[5], B.fb_buf.data_ptr<float>());
        if ((int)cfg[5] == 4) {
            bank_weight = torch::softmax(B.fb_buf.narrow(0, 0, (int64_t)N * 3).view({N, 3}), -1);
        } else {
            bank_weight = B.fb_buf.narrow(0, 0, (int64_t)N * 3);
        }
        woff = 4;
    } else {
        bank_weight = B.fb_buf;
    }

    int H_op = cfg[6], in_op = cfg[7], act1_op = cfg[8], act2_op = cfg[9];
    int H_col = cfg[10], in_col = cfg[11], act1_col = cfg[12], act2_col = cfg[13];
    int H_cov = cfg[14], in_cov = cfg[15], act1_cov = cfg[16], act2_cov = cfg[17];
    int prune_alpha = (int)cfg[18];

    const float *W1_op = weights[woff+0].data_ptr<float>(), *b1_op = weights[woff+1].data_ptr<float>();
    const float *W2_op = weights[woff+2].data_ptr<float>(), *b2_op = weights[woff+3].data_ptr<float>();
    const float *W1_col = weights[woff+4].data_ptr<float>(), *b1_col = weights[woff+5].data_ptr<float>();
    const float *W2_col = weights[woff+6].data_ptr<float>(), *b2_col = weights[woff+7].data_ptr<float>();
    const float *W1_cov = weights[woff+8].data_ptr<float>(), *b1_cov = weights[woff+9].data_ptr<float>();
    const float *W2_cov = weights[woff+10].data_ptr<float>(), *b2_cov = weights[woff+11].data_ptr<float>();

    const bool* vm_ptr = has_visible_mask ? visible_mask.data_ptr<bool>() : nullptr;
    uint32_t* surv_ptr = (uint32_t*)B.surv_mask.data_ptr<int>();

    size_t sh_mk = (in_op * H_op + H_op * K) * sizeof(float);
    SCF::mask_kernel<<<grid_blocks, THREADS_PER_BLOCK, sh_mk, stream>>>(
        N, F, C_stride, K,
        anchor.data_ptr<float>(), anchor_feat.data_ptr<float>(), grid_offset.data_ptr<float>(), grid_scaling.data_ptr<float>(),
        bank_weight.data_ptr<float>(), use_fb, vm_ptr, (int)has_visible_mask,
        cam_center.data_ptr<float>(), viewmatrix.data_ptr<float>(),
        W1_op, b1_op, W2_op, b2_op, H_op, in_op, act1_op, act2_op, prune_alpha,
        surv_ptr, B.anchor_cnt.data_ptr<int>(), B.cat_buf.data_ptr<float>(), B.op_dense.data_ptr<float>(), (const int2*)weights[woff+12].data_ptr<int>());

    cub::DeviceScan::ExclusiveSum(B.scan_temp.data_ptr<uint8_t>(), B.scan_temp_bytes, B.anchor_cnt.data_ptr<int>(), B.anchor_offsets.data_ptr<int>(), N, stream);
    SCF::write_total_m_kernel<<<1, 32, 0, stream>>>(B.anchor_offsets.data_ptr<int>(), B.anchor_cnt.data_ptr<int>(), N, B.counts.data_ptr<int>());
    cudaMemcpyAsync(B.h_pinned, B.counts.data_ptr<int>(), sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(B.ev1, stream);

    if (B.M_cap == 0) B.M_cap = 4 * 1024 * 1024;
    auto ensure_m_bufs = [&](int mc) {
        if (!B.means2D.defined() || B.means2D.size(0) < mc) {
            B.means2D = torch::empty({mc, 2}, fopts);
            B.depths = torch::empty({mc}, fopts);
            B.conic_opacity = torch::empty({mc, 4}, fopts);
            B.rgb = torch::empty({mc, 3}, fopts);
            B.tiles = torch::empty({mc}, iopts);
            B.point_offsets = torch::empty({mc}, iopts);
            B.radii = torch::empty({mc}, iopts);
        }
    };
    ensure_m_bufs(B.M_cap);

    size_t sh_em = (in_col * H_col + H_col * 3 * K + in_cov * H_cov + H_cov * 7 * K) * sizeof(float);
    auto launch_emit = [&](int mc_cap) {
        SCF::emit_kernel<<<grid_blocks, THREADS_PER_BLOCK, sh_em, stream>>>(
            N, F, C_stride, K, mc_cap,
            anchor.data_ptr<float>(), grid_offset.data_ptr<float>(), grid_scaling.data_ptr<float>(),
            viewmatrix.data_ptr<float>(), projmatrix.data_ptr<float>(),
            (float)tan_fovx, (float)tan_fovy, (int)image_width, (int)image_height, (float)scale_modifier,
            W1_col, b1_col, W2_col, b2_col, H_col, in_col, act1_col, act2_col,
            W1_cov, b1_cov, W2_cov, b2_cov, H_cov, in_cov, act1_cov, act2_cov,
            B.op_dense.data_ptr<float>(),
            surv_ptr, B.anchor_offsets.data_ptr<int>(), B.cat_buf.data_ptr<float>(),
            (float2*)B.means2D.data_ptr<float>(), B.depths.data_ptr<float>(), (float4*)B.conic_opacity.data_ptr<float>(),
            B.rgb.data_ptr<float>(), B.tiles.data_ptr<int>(), B.radii.data_ptr<int>());
    };
    launch_emit(B.M_cap);

    cudaEventSynchronize(B.ev1);
    int M = B.h_pinned[0];
    if (M > B.M_cap) {
        cudaStreamSynchronize(stream);
        B.M_cap = std::max(M, B.M_cap * 2);
        ensure_m_bufs(B.M_cap);
        launch_emit(B.M_cap);
    }

    auto out_color = torch::empty({3, image_height, image_width}, fopts);
    if (M == 0) {
        out_color.fill_(0.0f);
        return out_color;
    }

    size_t scan_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, B.tiles.data_ptr<int>(), B.point_offsets.data_ptr<int>(), M, stream);
    if (!B.scan_temp.defined() || B.scan_temp_bytes < scan_bytes) {
        B.scan_temp = torch::empty({(int64_t)(scan_bytes + 16*1024*1024)}, u8opts);
        B.scan_temp_bytes = B.scan_temp.size(0);
    }
    cub::DeviceScan::InclusiveSum(B.scan_temp.data_ptr<uint8_t>(), B.scan_temp_bytes, B.tiles.data_ptr<int>(), B.point_offsets.data_ptr<int>(), M, stream);
    cudaMemcpyAsync(B.h_pinned + 1, B.point_offsets.data_ptr<int>() + (M - 1), sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(B.ev2, stream);
    cudaEventSynchronize(B.ev2);
    int L = B.h_pinned[1];

    int W = (int)image_width, H = (int)image_height;
    dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    int num_tiles = tile_grid.x * tile_grid.y;

    if (L > B.L_cap || !B.keys_uns.defined()) {
        int lc = std::max(L, std::max(4 * 1024 * 1024, B.L_cap * 2));
        B.keys_uns = torch::empty({lc}, u64opts); B.keys_s = torch::empty({lc}, u64opts);
        B.vals_uns = torch::empty({lc}, iopts); B.vals_s = torch::empty({lc}, iopts);
        B.L_cap = lc; B.sort_temp_bytes = 0;
    }
    if (!B.ranges_buf.defined() || B.ranges_buf.numel() < num_tiles * 2) {
        B.ranges_buf = torch::empty({num_tiles * 2}, iopts);
    }

    auto sc_getHigherMsb = [](uint32_t n) {
        uint32_t msb = sizeof(n) * 4, step = msb;
        while (step > 1) { step /= 2; if (n >> msb) msb += step; else msb -= step; }
        if (n >> msb) msb++;
        return (int)msb;
    };
    int bit = sc_getHigherMsb((uint32_t)(tile_grid.x * tile_grid.y));
    size_t sort_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes,
        (const uint64_t*)B.keys_uns.data_ptr<int64_t>(), (uint64_t*)B.keys_s.data_ptr<int64_t>(),
        (const uint32_t*)B.vals_uns.data_ptr<int>(), (uint32_t*)B.vals_s.data_ptr<int>(),
        L, 0, 32 + bit, stream);
    if (!B.sort_temp.defined() || B.sort_temp_bytes < sort_bytes) {
        B.sort_temp = torch::empty({(int64_t)(sort_bytes * 2 + 16*1024*1024)}, u8opts);
        B.sort_temp_bytes = B.sort_temp.size(0);
    }

    cudaMemsetAsync(B.ranges_buf.data_ptr<int>(), 0, num_tiles * sizeof(uint2), stream);
    SCF::duplicateWithKeys<<<(M + 255) / 256, 256, 0, stream>>>(
        M, (const float2*)B.means2D.data_ptr<float>(), B.depths.data_ptr<float>(), B.point_offsets.data_ptr<int>(),
        (uint64_t*)B.keys_uns.data_ptr<int64_t>(), (uint32_t*)B.vals_uns.data_ptr<int>(), B.radii.data_ptr<int>(), tile_grid);
    cub::DeviceRadixSort::SortPairs(B.sort_temp.data_ptr<uint8_t>(), B.sort_temp_bytes,
        (const uint64_t*)B.keys_uns.data_ptr<int64_t>(), (uint64_t*)B.keys_s.data_ptr<int64_t>(),
        (const uint32_t*)B.vals_uns.data_ptr<int>(), (uint32_t*)B.vals_s.data_ptr<int>(),
        L, 0, 32 + bit, stream);
    SCF::identifyTileRanges<<<(L + 255) / 256, 256, 0, stream>>>(L, (uint64_t*)B.keys_s.data_ptr<int64_t>(), (uint2*)B.ranges_buf.data_ptr<int>());
    SCF::renderCUDA_fast<<<tile_grid, dim3(BLOCK_X, BLOCK_Y), 0, stream>>>(
        (const uint2*)B.ranges_buf.data_ptr<int>(), (const uint32_t*)B.vals_s.data_ptr<int>(),
        W, H, (const float2*)B.means2D.data_ptr<float>(), B.rgb.data_ptr<float>(), (const float4*)B.conic_opacity.data_ptr<float>(),
        bg_color.data_ptr<float>(), out_color.data_ptr<float>());

    return out_color;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scaffold_prefilter", &scaffold_prefilter);
    m.def("scaffold_render", &scaffold_render);
}
