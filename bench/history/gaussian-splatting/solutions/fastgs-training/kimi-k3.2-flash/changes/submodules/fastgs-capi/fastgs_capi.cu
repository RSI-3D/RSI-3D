#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cooperative_groups.h>
#include <algorithm>

__global__ void adam_vec4_kernel(
    float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v,
    long n, float lr, float b1, float b2, float eps, float step_size, float bc2_sqrt)
{
    long n4 = n >> 2;
    long stride = (long)gridDim.x * blockDim.x;
    float inv_bc2 = 1.0f / bc2_sqrt;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 pv = reinterpret_cast<float4*>(p)[i];
        float4 gv = reinterpret_cast<const float4*>(g)[i];
        float4 mv = reinterpret_cast<float4*>(m)[i];
        float4 vv = reinterpret_cast<float4*>(v)[i];
        mv.x = b1 * mv.x + (1.0f - b1) * gv.x;
        mv.y = b1 * mv.y + (1.0f - b1) * gv.y;
        mv.z = b1 * mv.z + (1.0f - b1) * gv.z;
        mv.w = b1 * mv.w + (1.0f - b1) * gv.w;
        vv.x = b2 * vv.x + (1.0f - b2) * gv.x * gv.x;
        vv.y = b2 * vv.y + (1.0f - b2) * gv.y * gv.y;
        vv.z = b2 * vv.z + (1.0f - b2) * gv.z * gv.z;
        vv.w = b2 * vv.w + (1.0f - b2) * gv.w * gv.w;
        pv.x -= step_size * mv.x / (sqrtf(vv.x) * inv_bc2 + eps);
        pv.y -= step_size * mv.y / (sqrtf(vv.y) * inv_bc2 + eps);
        pv.z -= step_size * mv.z / (sqrtf(vv.z) * inv_bc2 + eps);
        pv.w -= step_size * mv.w / (sqrtf(vv.w) * inv_bc2 + eps);
        reinterpret_cast<float4*>(m)[i] = mv;
        reinterpret_cast<float4*>(v)[i] = vv;
        reinterpret_cast<float4*>(p)[i] = pv;
    }
    if (blockIdx.x == 0 && threadIdx.x < (n & 3)) {
        long idx = (n & ~3L) + threadIdx.x;
        float mval = b1 * m[idx] + (1.0f - b1) * g[idx];
        float vval = b2 * v[idx] + (1.0f - b2) * g[idx] * g[idx];
        m[idx] = mval; v[idx] = vval;
        p[idx] -= step_size * mval / (sqrtf(vval) * inv_bc2 + eps);
    }
}

extern "C" void fastgs_adam_batch_n(
    const uint64_t* ps, const uint64_t* gs, const uint64_t* ms, const uint64_t* vs,
    const int64_t* ns, const float* lrs, const int64_t* ts, int ngrp, float b1, float b2, float eps, uint64_t stream)
{
    cudaStream_t st = (cudaStream_t)stream;
    for (int i = 0; i < ngrp; ++i) {
        float lr = lrs[i];
        if (lr == 0.0f) continue;
        long n = ns[i];
        double bc1 = 1.0 - std::pow((double)b1, (double)ts[i]);
        double bc2s = std::sqrt(1.0 - std::pow((double)b2, (double)ts[i]));
        float step_size = (float)((double)lr / bc1);
        float bc2_sqrt = (float)bc2s;
        long n4 = (n + 3) / 4;
        int blocks = (int)((n4 + 255) / 256);
        if (blocks > 32768) blocks = 32768;
        if (blocks < 1) blocks = 1;
        adam_vec4_kernel<<<blocks, 256, 0, st>>>((float*)ps[i], (const float*)gs[i], (float*)ms[i], (float*)vs[i],
                                                n, lr, b1, b2, eps, step_size, bc2_sqrt);
    }
}

__global__ void densify_stats_kernel(
    float* __restrict__ max_radii2D, const int* __restrict__ radii, const float* __restrict__ g2d,
    float* __restrict__ accum, float* __restrict__ accum_abs, float* __restrict__ denom, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int r = radii[i];
    if (r > 0) {
        float mr = max_radii2D[i];
        if ((float)r > mr) max_radii2D[i] = (float)r;
        float4 g = reinterpret_cast<const float4*>(g2d)[i];
        accum[i] += sqrtf(g.x * g.x + g.y * g.y);
        accum_abs[i] += sqrtf(g.z * g.z + g.w * g.w);
        denom[i] += 1.0f;
    }
}

extern "C" void fastgs_densify_stats(uint64_t max_r, uint64_t radii, uint64_t g2d, uint64_t acc, uint64_t acca, uint64_t den, int n, uint64_t stream)
{
    if (n <= 0) return;
    int blocks = (n + 255) / 256;
    densify_stats_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>((float*)max_r, (const int*)radii, (const float*)g2d, (float*)acc, (float*)acca, (float*)den, n);
}

__global__ void l1_block_reduce_kernel(
    const float* __restrict__ image, const float* __restrict__ gt, float* __restrict__ l1_map, int* __restrict__ stats, int P)
{
    __shared__ float s_min[256];
    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    int tid = threadIdx.x;
    float local_min = 1e30f, local_max = 0.0f, local_sum = 0.0f;
    for (int p = blockIdx.x * blockDim.x + tid; p < P; p += gridDim.x * blockDim.x) {
        float dr = fabsf(image[p] - gt[p]);
        float dg = fabsf(image[P + p] - gt[P + p]);
        float db = fabsf(image[2 * P + p] - gt[2 * P + p]);
        float l1 = (dr + dg + db) * (1.0f / 3.0f);
        l1_map[p] = l1;
        local_min = fminf(local_min, l1);
        local_max = fmaxf(local_max, l1);
        local_sum += l1;
    }
    s_min[tid] = local_min; s_max[tid] = local_max; s_sum[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + s]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicMin(&stats[0], (int)__float_as_uint(s_min[0]));
        atomicMax(&stats[1], (int)__float_as_uint(s_max[0]));
        atomicAdd(reinterpret_cast<float*>(&stats[2]), s_sum[0]);
    }
}

__global__ void metric_thresh_kernel(const float* __restrict__ l1_map, const int* __restrict__ stats,
                                     int* __restrict__ metric_map, float loss_thresh, int P, float* __restrict__ mean_out)
{
    float mn = __uint_as_float((uint32_t)stats[0]);
    float mx = __uint_as_float((uint32_t)stats[1]);
    float denom = mx - mn;
    if (denom < 1e-12f) denom = 1e-12f;
    if (mean_out != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        *mean_out = __uint_as_float((uint32_t)stats[2]) / (float)P;
    }
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < P; p += gridDim.x * blockDim.x) {
        float v = (l1_map[p] - mn) / denom;
        metric_map[p] = (v > loss_thresh) ? 1 : 0;
    }
}

extern "C" void fastgs_metric_prep(uint64_t image, uint64_t gt, uint64_t l1_map, uint64_t stats, uint64_t metric_map, uint64_t mean_out, float thresh, int P, uint64_t stream)
{
    cudaStream_t st = (cudaStream_t)stream;
    cudaMemsetAsync((void*)stats, 0x7f, 4, st);
    cudaMemsetAsync((void*)(stats + 4), 0, 8, st);
    int blocks = (P + 255) / 256; if (blocks > 2048) blocks = 2048;
    l1_block_reduce_kernel<<<blocks, 256, 0, st>>>((const float*)image, (const float*)gt, (float*)l1_map, (int*)stats, P);
    int blocks2 = (P + 255) / 256;
    metric_thresh_kernel<<<blocks2, 256, 0, st>>>((const float*)l1_map, (const int*)stats, (int*)metric_map, thresh, P, (float*)mean_out);
}

__global__ void l1_sum_kernel(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ out, long n)
{
    float s = 0.0f;
    long stride = (long)gridDim.x * blockDim.x;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) s += fabsf(x[i] - y[i]);
    __shared__ float sm[256];
    sm[threadIdx.x] = s;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) { if (threadIdx.x < k) sm[threadIdx.x] += sm[threadIdx.x + k]; __syncthreads(); }
    if (threadIdx.x == 0) atomicAdd(out, sm[0]);
}

__global__ void scale_scalar_kernel(float* __restrict__ out, float scale)
{
    *out = (*out) * scale;
}

extern "C" void fastgs_l1_mean(uint64_t x, uint64_t y, uint64_t out, int64_t n, uint64_t stream)
{
    cudaStream_t st = (cudaStream_t)stream;
    cudaMemsetAsync((void*)out, 0, 4, st);
    long blocks = (n + 255) / 256; if (blocks > 2048) blocks = 2048; if (blocks < 1) blocks = 1;
    l1_sum_kernel<<<blocks, 256, 0, st>>>((const float*)x, (const float*)y, (float*)out, n);
    scale_scalar_kernel<<<1, 1, 0, st>>>((float*)out, 1.0f / (float)n);
}

__global__ void fill_scalar_kernel(float* __restrict__ dst, const float* __restrict__ s, float mult, long n)
{
    long stride = (long)gridDim.x * blockDim.x;
    float v = s[0] * mult;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[i] = v;
}

extern "C" void fastgs_fill_from_scalar(uint64_t dst, uint64_t s, double mult, int64_t n, uint64_t stream)
{
    long blocks = (n + 255) / 256; if (blocks > 4096) blocks = 4096; if (blocks < 1) blocks = 1;
    fill_scalar_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>((float*)dst, (const float*)s, (float)mult, n);
}

__global__ void combine_l1_grad_kernel(const float* __restrict__ x, const float* __restrict__ y,
                                       const float* __restrict__ g_ssim, float* __restrict__ out,
                                       const float* __restrict__ gout_ptr, float w1, long n)
{
    long stride = (long)gridDim.x * blockDim.x;
    float g = gout_ptr[0] * w1;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float d = (x[i] > y[i]) ? 1.0f : ((x[i] < y[i]) ? -1.0f : 0.0f);
        out[i] = g * d + g_ssim[i];
    }
}

extern "C" void fastgs_combine_l1_grad(uint64_t x, uint64_t y, uint64_t g_ssim, uint64_t out, uint64_t gout, float w1, int64_t n, uint64_t stream)
{
    long blocks = (n + 255) / 256; if (blocks < 1) blocks = 1;
    combine_l1_grad_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>((const float*)x, (const float*)y, (const float*)g_ssim, (float*)out, (const float*)gout, w1, n);
}

namespace cg = cooperative_groups;
#define G_00 0.001028380123898387f
#define G_01 0.0075987582094967365f
#define G_02 0.036000773310661316f
#define G_03 0.10936068743467331f
#define G_04 0.21300552785396576f
#define G_05 0.26601171493530273f
#define G_06 0.21300552785396576f
#define G_07 0.10936068743467331f
#define G_08 0.036000773310661316f
#define G_09 0.0075987582094967365f
#define G_10 0.001028380123898387f

// block size
#define BX 32
#define BY 32

// shared memory size
#define SX (BX + 10)
#define SSX (BX + 10)
#define SY (BY + 10)

// convolution scratchpad size
#define CX (BX)
#define CCX (BX + 0)
#define CY (BY + 10)


__device__ float get_pix_value(const float* img, const int b, const int c, const int y, const int x, const int CH, const int H, const int W) {
  if (x >= W || y >= H || x < 0 || y < 0) {
    return 0.0f;
  } else {
    return img[b * CH * H * W + c * H * W + y * W + x];
  }
}

__device__ void load_into_shared(float pixels[SY][SSX], const float *inp, const int CH, const int H, const int W, const int i) {
  auto block = cg::this_thread_block();
  const int batch = block.group_index().z;
  const int start_y = block.group_index().y * BY;
  const int start_x = block.group_index().x * BX;

  const int cnt = SY * SX;
  const int num_blocks = (cnt + BX * BY - 1) / (BX * BY);
  for (int b = 0; b < num_blocks; ++b) {
    int tid = b * (BX * BY) + block.thread_rank();
    if (tid < cnt) {
      int local_y = tid / SX;
      int local_x = tid % SX;
      int y = start_y + local_y;
      int x = start_x + local_x;
      float one = get_pix_value(inp, batch, i, y - 5, x - 5, CH, H, W);
      pixels[local_y][local_x] = one;
    }
  }
}

__device__ void multiply_shared_mem(float pix1[SY][SSX], float pix2[SY][SSX]) {
  auto block = cg::this_thread_block();
  const int cnt = SY * SX;
  const int num_blocks = (cnt + BX * BY - 1) / (BX * BY);
  for (int b = 0; b < num_blocks; ++b) {
    int tid = b * (BX * BY) + block.thread_rank();
    if (tid < cnt) {
      int local_y = tid / SX;
      int local_x = tid % SX;
      float one = pix1[local_y][local_x];
      float two = pix2[local_y][local_x];
      pix1[local_y][local_x] = one * two;
    }
  }
}

__device__ inline float do_sq(float val) {
  return val * val;
}

__device__ void
flush_conv_scratch(float buf[CY][CCX]) {
  auto block = cg::this_thread_block();
  const int cnt = CY * CX;
  const int num_blocks = (cnt + BX * BY - 1) / (BX * BY);
  for (int b = 0; b < num_blocks; ++b) {
    const int tid = b * (BX * BY) + block.thread_rank();
    if (tid < cnt) {
      const int local_y = tid / CX;
      const int local_x = tid % CX;
      buf[local_y][local_x] = 0.0f;
    }
  }
}

__device__ void do_separable_conv_x(float pixels[SY][SSX], float opt[CY][CCX], int H, int W, bool sq = false) {
  auto block = cg::this_thread_block();

  int local_y = block.thread_index().y;
  int local_x = block.thread_index().x + 5;
  float val = 0.0f;

  if (sq) {
    val += G_00 * do_sq(pixels[local_y][local_x - 5]);
    val += G_01 * do_sq(pixels[local_y][local_x - 4]);
    val += G_02 * do_sq(pixels[local_y][local_x - 3]);
    val += G_03 * do_sq(pixels[local_y][local_x - 2]);
    val += G_04 * do_sq(pixels[local_y][local_x - 1]);
    val += G_05 * do_sq(pixels[local_y][local_x    ]);
    val += G_06 * do_sq(pixels[local_y][local_x + 1]);
    val += G_07 * do_sq(pixels[local_y][local_x + 2]);
    val += G_08 * do_sq(pixels[local_y][local_x + 3]);
    val += G_09 * do_sq(pixels[local_y][local_x + 4]);
    val += G_10 * do_sq(pixels[local_y][local_x + 5]);
  } else {
    val += G_00 * pixels[local_y][local_x - 5];
    val += G_01 * pixels[local_y][local_x - 4];
    val += G_02 * pixels[local_y][local_x - 3];
    val += G_03 * pixels[local_y][local_x - 2];
    val += G_04 * pixels[local_y][local_x - 1];
    val += G_05 * pixels[local_y][local_x    ];
    val += G_06 * pixels[local_y][local_x + 1];
    val += G_07 * pixels[local_y][local_x + 2];
    val += G_08 * pixels[local_y][local_x + 3];
    val += G_09 * pixels[local_y][local_x + 4];
    val += G_10 * pixels[local_y][local_x + 5];
  }
  opt[local_y][local_x] = val;

  val = 0.0f;
  local_y = block.thread_index().y + BY;
  if (local_y < SY) {
    if (sq) {
      val += G_00 * do_sq(pixels[local_y][local_x - 5]);
      val += G_01 * do_sq(pixels[local_y][local_x - 4]);
      val += G_02 * do_sq(pixels[local_y][local_x - 3]);
      val += G_03 * do_sq(pixels[local_y][local_x - 2]);
      val += G_04 * do_sq(pixels[local_y][local_x - 1]);
      val += G_05 * do_sq(pixels[local_y][local_x    ]);
      val += G_06 * do_sq(pixels[local_y][local_x + 1]);
      val += G_07 * do_sq(pixels[local_y][local_x + 2]);
      val += G_08 * do_sq(pixels[local_y][local_x + 3]);
      val += G_09 * do_sq(pixels[local_y][local_x + 4]);
      val += G_10 * do_sq(pixels[local_y][local_x + 5]);
    } else {
      val += G_00 * pixels[local_y][local_x - 5];
      val += G_01 * pixels[local_y][local_x - 4];
      val += G_02 * pixels[local_y][local_x - 3];
      val += G_03 * pixels[local_y][local_x - 2];
      val += G_04 * pixels[local_y][local_x - 1];
      val += G_05 * pixels[local_y][local_x    ];
      val += G_06 * pixels[local_y][local_x + 1];
      val += G_07 * pixels[local_y][local_x + 2];
      val += G_08 * pixels[local_y][local_x + 3];
      val += G_09 * pixels[local_y][local_x + 4];
      val += G_10 * pixels[local_y][local_x + 5];
    }
    opt[local_y][local_x] = val;
  }
}

__device__ float do_separable_conv_y(float pixels[CY][CCX], int H, int W, bool sq = false) {
  auto block = cg::this_thread_block();
  int local_y = block.thread_index().y + 5;
  int local_x = block.thread_index().x + 5;
  float val = 0.0f;

  val += G_00 * pixels[local_y - 5][local_x];
  val += G_01 * pixels[local_y - 4][local_x];
  val += G_02 * pixels[local_y - 3][local_x];
  val += G_03 * pixels[local_y - 2][local_x];
  val += G_04 * pixels[local_y - 1][local_x];
  val += G_05 * pixels[local_y    ][local_x];
  val += G_06 * pixels[local_y + 1][local_x];
  val += G_07 * pixels[local_y + 2][local_x];
  val += G_08 * pixels[local_y + 3][local_x];
  val += G_09 * pixels[local_y + 4][local_x];
  val += G_10 * pixels[local_y + 5][local_x];

  return val;
}

__global__ void fusedssimCUDA(
  int H,
  int W,
  int CH,
  float C1,
  float C2,
  float* img1,
  float* img2,
  float* ssim_map,
  float* dm_dmu1 = nullptr,
  float* dm_dsigma1_sq = nullptr,
  float* dm_dsigma12 = nullptr
)
{
  auto block = cg::this_thread_block();
  const int pix_y = block.group_index().y * BY + block.thread_index().y;
  const int pix_x = block.group_index().x * BX + block.thread_index().x;
  const int pix_id = pix_y * W + pix_x;
  const int num_pix = H * W;
  const int batch = block.group_index().z;

  // shared memory that will be used to load pixels temporarily
  __shared__ float buf1[SY][SSX];
  __shared__ float buf2[SY][SSX];
  __shared__ float buf3[CY][CCX];

  for (int i = 0; i < CH; ++i) {
    // load into shared
    load_into_shared(buf1, img1, CH, H, W, i);
    block.sync();

    // calculate mu1
    flush_conv_scratch(buf3);
    block.sync();
    do_separable_conv_x(buf1, buf3, H, W);
    block.sync();
    float mu1 = do_separable_conv_y(buf3, H, W);
    block.sync();

    // calculate sigma1_sq
    flush_conv_scratch(buf3);
    block.sync();
    do_separable_conv_x(buf1, buf3, H, W, true);
    block.sync();
    float sigma1_sq = do_separable_conv_y(buf3, H, W) - mu1 * mu1;
    block.sync();

    // calculate mu2
    load_into_shared(buf2, img2, CH, H, W, i);
    block.sync();
    flush_conv_scratch(buf3);
    block.sync();
    do_separable_conv_x(buf2, buf3, H, W);
    block.sync();
    float mu2 = do_separable_conv_y(buf3, H, W);
    block.sync();

    // calculate sigma2_sq
    flush_conv_scratch(buf3);
    block.sync();
    do_separable_conv_x(buf2, buf3, H, W, true);
    block.sync();
    float sigma2_sq = do_separable_conv_y(buf3, H, W) - mu2 * mu2;
    block.sync();

    // calculate sigma12
    multiply_shared_mem(buf1, buf2);
    block.sync();
    flush_conv_scratch(buf3);
    block.sync();
    do_separable_conv_x(buf1, buf3, H, W);
    block.sync();
    float sigma12 = do_separable_conv_y(buf3, H, W) - mu1 * mu2;
    block.sync();

    float mu1_sq = mu1 * mu1;
    float mu2_sq = mu2 * mu2;
    float mu1_mu2 = mu1 * mu2;
    float C = (2.0f * mu1_mu2 + C1);
    float D = (2.0f * sigma12 + C2);
    float A = (mu1_sq + mu2_sq + C1);
    float B = (sigma1_sq + sigma2_sq + C2);
    float m = (C * D) / (A * B);
    if (pix_x < W && pix_y < H) {
      const int global_idx = batch * CH * num_pix + i * num_pix + pix_id;
      ssim_map[global_idx] = m;

      if (dm_dmu1) {
        dm_dmu1[global_idx] = (
          (mu2 * 2.0f * D) / (A * B)
          -(mu2 * 2.0f * C) / (A * B)
          -(mu1 * 2.0f * C * D) / ( A * A * B)
          +(mu1 * 2.0f * C * D) / (A * B * B)
        );
        dm_dsigma1_sq[global_idx] = ((-C * D) / (A * B * B));
        dm_dsigma12[global_idx] = ((2 * C) / (A * B));
      }
    }
  }
}

__global__ void fusedssim_backwardCUDA(
  int H,
  int W,
  int CH,
  float C1,
  float C2,
  float* img1,
  float* img2,
  float *dL_dmap,
  float *dL_dimg1,
  float* dm_dmu1 = nullptr,
  float* dm_dsigma1_sq = nullptr,
  float* dm_dsigma12 = nullptr
)
{
  auto block = cg::this_thread_block();
  const int pix_y = block.group_index().y * BY + block.thread_index().y;
  const int pix_x = block.group_index().x * BX + block.thread_index().x;
  const int pix_id = pix_y * W + pix_x;
  const int num_pix = H * W;
  const int batch = block.group_index().z;

  // shared memory that will be used to load pixels temporarily
  __shared__ float buf1[SY][SSX];
  __shared__ float buf2[SY][SSX];
  __shared__ float buf3[CY][CCX];

  for (int i = 0; i < CH; ++i) {
    float dL_dpix = 0.0f;
    float tmp = 0.0f;
    float pix1 = get_pix_value(img1, batch, i, pix_y, pix_x, CH, H, W);
    float pix2 = get_pix_value(img2, batch, i, pix_y, pix_x, CH, H, W);
    load_into_shared(buf1, dL_dmap, CH, H, W, i);

    // gradient from mu1
    load_into_shared(buf2, dm_dmu1, CH, H, W, i);
    block.sync();
    multiply_shared_mem(buf2, buf1);
    block.sync();
    flush_conv_scratch(buf3);
    block.sync();
    do_separable_conv_x(buf2, buf3, H, W);
    block.sync();
    tmp = do_separable_conv_y(buf3, H, W);
    block.sync();
    dL_dpix += tmp;

    // gradient from sigma1_sq
    load_into_shared(buf2, dm_dsigma1_sq, CH, H, W, i);
    block.sync();
    multiply_shared_mem(buf2, buf1);
    block.sync();
    flush_conv_scratch(buf3);
    block.sync();
    do_separable_conv_x(buf2, buf3, H, W);
    block.sync();
    tmp = pix1 * 2.0f * do_separable_conv_y(buf3, H, W);
    block.sync();
    dL_dpix += tmp;

    // gradient from sigma12
    load_into_shared(buf2, dm_dsigma12, CH, H, W, i);
    block.sync();
    multiply_shared_mem(buf2, buf1);
    block.sync();
    flush_conv_scratch(buf3);
    block.sync();
    do_separable_conv_x(buf2, buf3, H, W);
    block.sync();
    tmp = pix2 * do_separable_conv_y(buf3, H, W);
    block.sync();
    dL_dpix += tmp;

    if (pix_x < W && pix_y < H) {
      const int global_idx = batch * CH * num_pix + i * num_pix + pix_id;
      dL_dimg1[global_idx] = dL_dpix;
    }
  }
}


extern "C" void fastgs_ssim_fwd(float C1, float C2, uint64_t img1, uint64_t img2, uint64_t out, uint64_t dm1, uint64_t dm2, uint64_t dm3, int H, int W, uint64_t stream)
{
    dim3 grid((W + BX - 1) / BX, (H + BY - 1) / BY, 1);
    dim3 block(BX, BY, 1);
    fusedssimCUDA<<<grid, block, 0, (cudaStream_t)stream>>>(H, W, 3, C1, C2, (float*)img1, (float*)img2, (float*)out, (float*)dm1, (float*)dm2, (float*)dm3);
}

extern "C" void fastgs_ssim_bwd(float C1, float C2, uint64_t img1, uint64_t img2, uint64_t dmap, uint64_t out, uint64_t dm1, uint64_t dm2, uint64_t dm3, int H, int W, uint64_t stream)
{
    dim3 grid((W + BX - 1) / BX, (H + BY - 1) / BY, 1);
    dim3 block(BX, BY, 1);
    fusedssim_backwardCUDA<<<grid, block, 0, (cudaStream_t)stream>>>(H, W, 3, C1, C2, (float*)img1, (float*)img2, (float*)dmap, (float*)out, (float*)dm1, (float*)dm2, (float*)dm3);
}
