// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void u8_hwc_to_f32_chw_kernel(
    const uint8_t* __restrict__ src_hwc,
    float* __restrict__ dst_chw,
    int P
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    int base = p * 3;
    const float inv255 = 1.0f / 255.0f;
    dst_chw[p] = static_cast<float>(src_hwc[base + 0]) * inv255;
    dst_chw[P + p] = static_cast<float>(src_hwc[base + 1]) * inv255;
    dst_chw[2 * P + p] = static_cast<float>(src_hwc[base + 2]) * inv255;
}

__global__ void u8_hwc_to_f32_chw_down2_kernel(
    const uint8_t* __restrict__ src_hwc,
    float* __restrict__ dst_chw,
    int H_in,
    int W_in,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int P_out = H_out * W_out;
    if (idx >= P_out) return;
    int y = idx / W_out;
    int x = idx - y * W_out;
    int y0 = y * 2;
    int x0 = x * 2;
    int r0 = (y0 * W_in + x0) * 3;
    int r1 = r0 + 3;
    int r2 = ((y0 + 1) * W_in + x0) * 3;
    int r3 = r2 + 3;
    const float scale = 0.25f / 255.0f;
    dst_chw[idx] = (src_hwc[r0 + 0] + src_hwc[r1 + 0] + src_hwc[r2 + 0] + src_hwc[r3 + 0]) * scale;
    dst_chw[P_out + idx] = (src_hwc[r0 + 1] + src_hwc[r1 + 1] + src_hwc[r2 + 1] + src_hwc[r3 + 1]) * scale;
    dst_chw[2 * P_out + idx] = (src_hwc[r0 + 2] + src_hwc[r1 + 2] + src_hwc[r2 + 2] + src_hwc[r3 + 2]) * scale;
}

__global__ void clamp_cc_chw_fwd_kernel(
    const float* __restrict__ raw_chw,
    const float* __restrict__ mat3x3,
    const float* __restrict__ vec3,
    int use_cc,
    int P,
    float* __restrict__ out_chw
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    float r = fminf(fmaxf(raw_chw[p], 0.0f), 1.0f);
    float g = fminf(fmaxf(raw_chw[P + p], 0.0f), 1.0f);
    float b = fminf(fmaxf(raw_chw[2 * P + p], 0.0f), 1.0f);
    if (use_cc) {
        out_chw[p] = r * mat3x3[0] + g * mat3x3[3] + b * mat3x3[6] + vec3[0];
        out_chw[P + p] = r * mat3x3[1] + g * mat3x3[4] + b * mat3x3[7] + vec3[1];
        out_chw[2 * P + p] = r * mat3x3[2] + g * mat3x3[5] + b * mat3x3[8] + vec3[2];
    } else {
        out_chw[p] = r;
        out_chw[P + p] = g;
        out_chw[2 * P + p] = b;
    }
}

__global__ void clamp_cc_chw_bwd_stage1_kernel(
    const float* __restrict__ raw_chw,
    const float* __restrict__ d_out_chw,
    const float* __restrict__ mat3x3,
    int use_cc,
    int P,
    float* __restrict__ d_raw_chw,
    float* __restrict__ partial_mv
) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    int p = blockIdx.x * blockDim.x + tid;

    float lm[12];
    #pragma unroll
    for (int k = 0; k < 12; ++k) lm[k] = 0.0f;

    if (p < P) {
        float x0 = raw_chw[p];
        float x1 = raw_chw[P + p];
        float x2 = raw_chw[2 * P + p];
        float dy0 = d_out_chw[p];
        float dy1 = d_out_chw[P + p];
        float dy2 = d_out_chw[2 * P + p];

        if (use_cc) {
            float r = fminf(fmaxf(x0, 0.0f), 1.0f);
            float g = fminf(fmaxf(x1, 0.0f), 1.0f);
            float b = fminf(fmaxf(x2, 0.0f), 1.0f);
            lm[0] = r * dy0; lm[1] = r * dy1; lm[2] = r * dy2;
            lm[3] = g * dy0; lm[4] = g * dy1; lm[5] = g * dy2;
            lm[6] = b * dy0; lm[7] = b * dy1; lm[8] = b * dy2;
            lm[9] = dy0; lm[10] = dy1; lm[11] = dy2;
            float dr = dy0 * mat3x3[0] + dy1 * mat3x3[1] + dy2 * mat3x3[2];
            float dg = dy0 * mat3x3[3] + dy1 * mat3x3[4] + dy2 * mat3x3[5];
            float db = dy0 * mat3x3[6] + dy1 * mat3x3[7] + dy2 * mat3x3[8];
            d_raw_chw[p] = (x0 >= 0.0f && x0 <= 1.0f) ? dr : 0.0f;
            d_raw_chw[P + p] = (x1 >= 0.0f && x1 <= 1.0f) ? dg : 0.0f;
            d_raw_chw[2 * P + p] = (x2 >= 0.0f && x2 <= 1.0f) ? db : 0.0f;
        } else {
            d_raw_chw[p] = (x0 >= 0.0f && x0 <= 1.0f) ? dy0 : 0.0f;
            d_raw_chw[P + p] = (x1 >= 0.0f && x1 <= 1.0f) ? dy1 : 0.0f;
            d_raw_chw[2 * P + p] = (x2 >= 0.0f && x2 <= 1.0f) ? dy2 : 0.0f;
        }
    }

    if (!use_cc) return;

    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        smem[tid] = lm[k];
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            partial_mv[blockIdx.x * 12 + k] = smem[0];
        }
        __syncthreads();
    }
}

__global__ void clamp_cc_chw_bwd_stage2_kernel(
    const float* __restrict__ partial_mv,
    int num_blocks,
    float* __restrict__ d_mat3x3,
    float* __restrict__ d_vec3
) {
    int k = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float smem[256];
    float acc = 0.0f;
    for (int b = tid; b < num_blocks; b += blockDim.x) {
        acc += partial_mv[b * 12 + k];
    }
    smem[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        if (k < 9) d_mat3x3[k] = smem[0];
        else d_vec3[k - 9] = smem[0];
    }
}

__global__ void u8_hwc_crop_to_f32_chw_kernel(
    const uint8_t* __restrict__ src_hwc,
    float* __restrict__ dst_chw,
    int W_in,
    int y0,
    int x0,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int P_out = H_out * W_out;
    if (idx >= P_out) return;
    int y = idx / W_out;
    int x = idx - y * W_out;
    int base = ((y0 + y) * W_in + (x0 + x)) * 3;
    const float inv255 = 1.0f / 255.0f;
    dst_chw[idx] = static_cast<float>(src_hwc[base + 0]) * inv255;
    dst_chw[P_out + idx] = static_cast<float>(src_hwc[base + 1]) * inv255;
    dst_chw[2 * P_out + idx] = static_cast<float>(src_hwc[base + 2]) * inv255;
}

__global__ void compute_l1_grad_chw_kernel(
    const float* __restrict__ pred_chw,
    const float* __restrict__ gt_chw,
    float* __restrict__ grad_chw,
    float scale_l1,
    float scale_mse,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float d = pred_chw[idx] - gt_chw[idx];
    float g;
    if (scale_mse < 0.0f) {
        // Negative scale_mse encodes Charbonnier eps = -scale_mse: d / sqrt(d^2 + eps^2)
        float eps = -scale_mse;
        g = scale_l1 * d * rsqrtf(d * d + eps * eps);
    } else {
        g = (d > 0.0f) ? scale_l1 : ((d < 0.0f) ? -scale_l1 : 0.0f);
        if (scale_mse > 0.0f) {
            g += scale_mse * d;
        }
    }
    grad_chw[idx] = g;
}

// Bit-exact match to gsplat/cuda/csrc/RelocationCUDA.cu Equation (9)
__global__ void compute_relocation_kernel(
    int N,
    const float* __restrict__ opacities,
    const float* __restrict__ scales,
    const int* __restrict__ ratios,
    const float* __restrict__ binoms,
    int n_max,
    float* __restrict__ new_opacities,
    float* __restrict__ new_scales
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= N) return;

    int n_idx = ratios[idx];
    if (n_idx < 1) n_idx = 1;
    if (n_idx > n_max) n_idx = n_max;
    float denom_sum = 0.0f;

    float new_op = 1.0f - powf(1.0f - opacities[idx], 1.0f / static_cast<float>(n_idx));
    new_opacities[idx] = new_op;

    for (int i = 1; i <= n_idx; ++i) {
        for (int k = 0; k <= (i - 1); ++k) {
            float bin_coeff = binoms[(i - 1) * n_max + k];
            float sign_k = (k & 1) ? -1.0f : 1.0f;
            float term = (sign_k / sqrtf(static_cast<float>(k + 1))) *
                         powf(new_op, static_cast<float>(k + 1));
            denom_sum += (bin_coeff * term);
        }
    }
    float coeff = opacities[idx] / denom_sum;
    new_scales[idx * 3 + 0] = coeff * scales[idx * 3 + 0];
    new_scales[idx * 3 + 1] = coeff * scales[idx * 3 + 1];
    new_scales[idx * 3 + 2] = coeff * scales[idx * 3 + 2];
}

__global__ void gaussian_prep_fwd_kernel(
    const float* __restrict__ means,
    const float* __restrict__ vel,
    const float* __restrict__ times,
    const float* __restrict__ durations,
    const float* __restrict__ opacities,
    const float* __restrict__ marginal_gates,
    const float* __restrict__ scales,
    const float* __restrict__ quats,
    const float* __restrict__ t_ptr,
    float max_duration,
    int inf_duration,
    const bool* __restrict__ static_mask,
    int has_static_mask,
    int N,
    float* __restrict__ means_t,
    float* __restrict__ opacities_t,
    float* __restrict__ scales_exp,
    float* __restrict__ quats_norm
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float t = t_ptr[0];
    bool is_static = (has_static_mask != 0) && static_mask[i];
    float dt = t - times[i];

    int i3 = i * 3;
    float mx = means[i3 + 0];
    float my = means[i3 + 1];
    float mz = means[i3 + 2];
    if (!is_static) {
        mx += dt * vel[i3 + 0];
        my += dt * vel[i3 + 1];
        mz += dt * vel[i3 + 2];
    }
    means_t[i3 + 0] = mx;
    means_t[i3 + 1] = my;
    means_t[i3 + 2] = mz;

    float op_sig = sigmoidf_fast(opacities[i]);
    float temp_op;
    if (is_static) {
        temp_op = 1.0f;
    } else {
        float g = sigmoidf_fast(20.0f * marginal_gates[i]);
        float dur = durations[i];
        float tscale = inf_duration ? expf(dur) : ((max_duration / 6.0f) * sigmoidf_fast(dur));
        float u = dt / tscale;
        float e = expf(-0.5f * u * u);
        temp_op = g + (1.0f - g) * e;
    }
    opacities_t[i] = op_sig * temp_op;

    scales_exp[i3 + 0] = expf(scales[i3 + 0]);
    scales_exp[i3 + 1] = expf(scales[i3 + 1]);
    scales_exp[i3 + 2] = expf(scales[i3 + 2]);

    float4 q = reinterpret_cast<const float4*>(quats)[i];
    float q2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    float inv_norm = 1.0f / fmaxf(sqrtf(q2), 1e-12f);
    reinterpret_cast<float4*>(quats_norm)[i] = make_float4(
        q.x * inv_norm, q.y * inv_norm, q.z * inv_norm, q.w * inv_norm
    );
}

__global__ void gaussian_prep_bwd_kernel(
    const float* __restrict__ vel,
    const float* __restrict__ times,
    const float* __restrict__ durations,
    const float* __restrict__ opacities,
    const float* __restrict__ marginal_gates,
    const float* __restrict__ scales_exp,
    const float* __restrict__ quats,
    const float* __restrict__ t_ptr,
    float max_duration,
    int inf_duration,
    const bool* __restrict__ static_mask,
    int has_static_mask,
    const int* __restrict__ radii,
    int has_radii,
    float w_reg_op,
    float w_reg_scale,
    float w_gate,
    int gate_requires_grad,
    const float* __restrict__ d_means_t,
    const float* __restrict__ d_op_t,
    const float* __restrict__ d_scales_exp,
    const float* __restrict__ d_quats_norm,
    int N,
    float* __restrict__ g_means,
    float* __restrict__ g_vel,
    float* __restrict__ g_times,
    float* __restrict__ g_durations,
    float* __restrict__ g_opacities,
    float* __restrict__ g_marginal_gates,
    float* __restrict__ g_scales,
    float* __restrict__ g_quats
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    bool visible = (has_radii == 0) || (radii[i] > 0);
    bool is_static = (has_static_mask != 0) && static_mask[i];

    float invN = 1.0f / static_cast<float>(N);
    float inv3N = 1.0f / static_cast<float>(3 * N);
    float t = t_ptr[0];
    float dt = t - times[i];

    float g = sigmoidf_fast(20.0f * marginal_gates[i]);
    float op_sig = sigmoidf_fast(opacities[i]);
    float dur = durations[i];
    float sd = 0.0f;
    float tscale = 0.0f;
    float u = 0.0f;
    float e = 0.0f;
    float temp_op = 1.0f;
    if (!is_static) {
        if (inf_duration) {
            tscale = expf(dur);
        } else {
            sd = sigmoidf_fast(dur);
            tscale = (max_duration / 6.0f) * sd;
        }
        u = dt / tscale;
        e = expf(-0.5f * u * u);
        temp_op = g + (1.0f - g) * e;
    }

    int i3 = i * 3;
    if (!visible) {
        g_means[i3 + 0] = 0.0f;
        g_means[i3 + 1] = 0.0f;
        g_means[i3 + 2] = 0.0f;
        g_vel[i3 + 0] = 0.0f;
        g_vel[i3 + 1] = 0.0f;
        g_vel[i3 + 2] = 0.0f;
        g_times[i] = 0.0f;
        g_durations[i] = 0.0f;
        g_opacities[i] = (w_reg_op * invN * temp_op) * op_sig * (1.0f - op_sig);
        if (gate_requires_grad) {
            g_marginal_gates[i] = (-w_gate * invN) * 20.0f * g * (1.0f - g);
        }
        float reg_s = w_reg_scale * inv3N;
        g_scales[i3 + 0] = reg_s * scales_exp[i3 + 0];
        g_scales[i3 + 1] = reg_s * scales_exp[i3 + 1];
        g_scales[i3 + 2] = reg_s * scales_exp[i3 + 2];
        reinterpret_cast<float4*>(g_quats)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float dmx = d_means_t[i3 + 0];
    float dmy = d_means_t[i3 + 1];
    float dmz = d_means_t[i3 + 2];
    g_means[i3 + 0] = dmx;
    g_means[i3 + 1] = dmy;
    g_means[i3 + 2] = dmz;

    float d_dt_means = 0.0f;
    if (!is_static) {
        g_vel[i3 + 0] = dmx * dt;
        g_vel[i3 + 1] = dmy * dt;
        g_vel[i3 + 2] = dmz * dt;
        d_dt_means = dmx * vel[i3 + 0] + dmy * vel[i3 + 1] + dmz * vel[i3 + 2];
    } else {
        g_vel[i3 + 0] = 0.0f;
        g_vel[i3 + 1] = 0.0f;
        g_vel[i3 + 2] = 0.0f;
    }

    float dop = d_op_t[i];
    float d_op_sig = dop * temp_op + (w_reg_op * invN) * temp_op;
    g_opacities[i] = d_op_sig * op_sig * (1.0f - op_sig);

    float d_g = -w_gate * invN;
    if (!is_static) {
        float d_temp_op = dop * op_sig;
        d_g += d_temp_op * (1.0f - e);
        float d_e = d_temp_op * (1.0f - g);
        float d_u = d_e * e * (-u);
        float inv_ts = 1.0f / tscale;
        float d_dt_op = d_u * inv_ts;
        float d_tscale = d_u * (-u * inv_ts);
        g_times[i] = -(d_dt_means + d_dt_op);
        float dtscale_ddur = inf_duration ? tscale : (tscale * (1.0f - sd));
        g_durations[i] = d_tscale * dtscale_ddur;
    } else {
        g_times[i] = 0.0f;
        g_durations[i] = 0.0f;
    }
    if (gate_requires_grad) {
        g_marginal_gates[i] = d_g * 20.0f * g * (1.0f - g);
    }

    float reg_s = w_reg_scale * inv3N;
    g_scales[i3 + 0] = (d_scales_exp[i3 + 0] + reg_s) * scales_exp[i3 + 0];
    g_scales[i3 + 1] = (d_scales_exp[i3 + 1] + reg_s) * scales_exp[i3 + 1];
    g_scales[i3 + 2] = (d_scales_exp[i3 + 2] + reg_s) * scales_exp[i3 + 2];

    float4 q = reinterpret_cast<const float4*>(quats)[i];
    float4 dq = reinterpret_cast<const float4*>(d_quats_norm)[i];
    float q2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    float norm = sqrtf(q2);
    float4 gq;
    if (norm >= 1e-12f) {
        float inv_n = 1.0f / norm;
        float qnx = q.x * inv_n, qny = q.y * inv_n, qnz = q.z * inv_n, qnw = q.w * inv_n;
        float dot = dq.x * qnx + dq.y * qny + dq.z * qnz + dq.w * qnw;
        gq = make_float4(
            (dq.x - qnx * dot) * inv_n,
            (dq.y - qny * dot) * inv_n,
            (dq.z - qnz * dot) * inv_n,
            (dq.w - qnw * dot) * inv_n
        );
    } else {
        const float inv_eps = 1e12f;
        gq = make_float4(dq.x * inv_eps, dq.y * inv_eps, dq.z * inv_eps, dq.w * inv_eps);
    }
    reinterpret_cast<float4*>(g_quats)[i] = gq;
}

__global__ void dense_adam_vec4_kernel(
    float4* __restrict__ param,
    const float4* __restrict__ grad,
    float4* __restrict__ exp_avg,
    float4* __restrict__ exp_avg_sq,
    int n4,
    float lr,
    float beta1,
    float beta2,
    float inv_bc1,
    float inv_sqrt_bc2,
    float eps,
    float grad_scale,
    float decay_mult
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    float4 p = param[idx];
    float4 g = grad[idx];
    float4 m = exp_avg[idx];
    float4 v = exp_avg_sq[idx];
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    float step_size = lr * inv_bc1;
    #define UC(c) do { \
        float gc = g.c * grad_scale; \
        float mc = beta1 * m.c + one_m_b1 * gc; \
        float vc = beta2 * v.c + one_m_b2 * gc * gc; \
        p.c = p.c * decay_mult - step_size * mc / (sqrtf(vc) * inv_sqrt_bc2 + eps); \
        m.c = mc; v.c = vc; \
    } while (0)
    UC(x); UC(y); UC(z); UC(w);
    #undef UC
    param[idx] = p;
    exp_avg[idx] = m;
    exp_avg_sq[idx] = v;
}

__global__ void dense_adam_scalar_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    int offset,
    int numel,
    float lr,
    float beta1,
    float beta2,
    float inv_bc1,
    float inv_sqrt_bc2,
    float eps,
    float grad_scale,
    float decay_mult
) {
    int idx = offset + blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float g = grad[idx] * grad_scale;
    float m = beta1 * exp_avg[idx] + (1.0f - beta1) * g;
    float v = beta2 * exp_avg_sq[idx] + (1.0f - beta2) * g * g;
    param[idx] = param[idx] * decay_mult - (lr * inv_bc1) * m / (sqrtf(v) * inv_sqrt_bc2 + eps);
    exp_avg[idx] = m;
    exp_avg_sq[idx] = v;
}

__global__ void sparse_adam_row_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const int* __restrict__ radii,
    int N,
    int M,
    float lr,
    float beta1,
    float beta2,
    float inv_bc1,
    float inv_sqrt_bc2,
    float eps,
    float grad_scale
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || radii[row] <= 0) return;
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    float step_size = lr * inv_bc1;
    int base = row * M;
    for (int c = 0; c < M; ++c) {
        int idx = base + c;
        float g = grad[idx] * grad_scale;
        float m = beta1 * exp_avg[idx] + one_m_b1 * g;
        float v = beta2 * exp_avg_sq[idx] + one_m_b2 * g * g;
        param[idx] -= step_size * m / (sqrtf(v) * inv_sqrt_bc2 + eps);
        exp_avg[idx] = m;
        exp_avg_sq[idx] = v;
    }
}

__global__ void sparse_adam_warp_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const int* __restrict__ radii,
    int N,
    int M,
    float lr,
    float beta1,
    float beta2,
    float inv_bc1,
    float inv_sqrt_bc2,
    float eps,
    float grad_scale
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N || radii[warp_id] <= 0) return;
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    float step_size = lr * inv_bc1;
    size_t base = static_cast<size_t>(warp_id) * M;
    for (int c = lane; c < M; c += 32) {
        size_t idx = base + c;
        float g = grad[idx] * grad_scale;
        float m = beta1 * exp_avg[idx] + one_m_b1 * g;
        float v = beta2 * exp_avg_sq[idx] + one_m_b2 * g * g;
        param[idx] -= step_size * m / (sqrtf(v) * inv_sqrt_bc2 + eps);
        exp_avg[idx] = m;
        exp_avg_sq[idx] = v;
    }
}

__global__ void sparse_adam_per_row_small_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const int* __restrict__ radii,
    const int* __restrict__ row_steps,
    int N,
    int M,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float grad_scale
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || radii[row] <= 0) return;
    float st = static_cast<float>(row_steps[row]);
    float inv_bc1 = 1.0f / (1.0f - powf(beta1, st));
    float inv_sqrt_bc2 = rsqrtf(1.0f - powf(beta2, st));
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    float step_size = lr * inv_bc1;
    int base = row * M;
    for (int c = 0; c < M; ++c) {
        int idx = base + c;
        float g = grad[idx] * grad_scale;
        float m = beta1 * exp_avg[idx] + one_m_b1 * g;
        float v = beta2 * exp_avg_sq[idx] + one_m_b2 * g * g;
        param[idx] -= step_size * m / (sqrtf(v) * inv_sqrt_bc2 + eps);
        exp_avg[idx] = m;
        exp_avg_sq[idx] = v;
    }
}

__global__ void sparse_adam_per_row_warp_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const int* __restrict__ radii,
    const int* __restrict__ row_steps,
    int N,
    int M,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float grad_scale
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N || radii[warp_id] <= 0) return;
    float st = static_cast<float>(row_steps[warp_id]);
    float inv_bc1 = 1.0f / (1.0f - powf(beta1, st));
    float inv_sqrt_bc2 = rsqrtf(1.0f - powf(beta2, st));
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    float step_size = lr * inv_bc1;
    size_t base = static_cast<size_t>(warp_id) * M;
    for (int c = lane; c < M; c += 32) {
        size_t idx = base + c;
        float g = grad[idx] * grad_scale;
        float m = beta1 * exp_avg[idx] + one_m_b1 * g;
        float v = beta2 * exp_avg_sq[idx] + one_m_b2 * g * g;
        param[idx] -= step_size * m / (sqrtf(v) * inv_sqrt_bc2 + eps);
        exp_avg[idx] = m;
        exp_avg_sq[idx] = v;
    }
}

__device__ __forceinline__ float compute_lazy_catchup_w_k(
    int s, int k, float r_ratio, const float* __restrict__ alpha_table
) {
    int lim = min(k, 160);
    float W = 0.0f;
    float rp = r_ratio;
    for (int j = 1; j <= lim; ++j) {
        W += alpha_table[s + j] * rp;
        rp *= r_ratio;
    }
    return W;
}

__device__ __forceinline__ void lazy_adam_elem(
    float* __restrict__ p_ptr,
    float* __restrict__ m_ptr,
    float* __restrict__ v_ptr,
    float g,
    int do_catchup,
    float W_lr,
    float b1_k,
    float b2_k,
    float step_size_t,
    float beta1,
    float beta2,
    float inv_sqrt_bc2_t,
    float eps
) {
    float p = *p_ptr;
    float m = *m_ptr;
    float v = *v_ptr;
    if (do_catchup && v > 1e-30f) {
        p -= W_lr * (m * rsqrtf(v));
        m *= b1_k;
        v *= b2_k;
    }
    m = beta1 * m + (1.0f - beta1) * g;
    v = beta2 * v + (1.0f - beta2) * g * g;
    p -= step_size_t * m / (sqrtf(v) * inv_sqrt_bc2_t + eps);
    *p_ptr = p;
    *m_ptr = m;
    *v_ptr = v;
}

__device__ __forceinline__ void dense_adam_elem(
    float* __restrict__ p_ptr,
    float* __restrict__ m_ptr,
    float* __restrict__ v_ptr,
    float g,
    float step_size_t,
    float beta1,
    float beta2,
    float inv_sqrt_bc2_t,
    float eps
) {
    float m = beta1 * (*m_ptr) + (1.0f - beta1) * g;
    float v = beta2 * (*v_ptr) + (1.0f - beta2) * g * g;
    *p_ptr -= step_size_t * m / (sqrtf(v) * inv_sqrt_bc2_t + eps);
    *m_ptr = m;
    *v_ptr = v;
}

__device__ __forceinline__ void flush_lazy_elem(
    float* __restrict__ p_ptr,
    float* __restrict__ m_ptr,
    float* __restrict__ v_ptr,
    float W_lr,
    float b1_k,
    float b2_k
) {
    float v = *v_ptr;
    if (v > 1e-30f) {
        float m = *m_ptr;
        *p_ptr -= W_lr * (m * rsqrtf(v));
        *m_ptr = m * b1_k;
        *v_ptr = v * b2_k;
    }
}

// Single fused CUDA kernel updating ALL non-sh_n Gaussian parameters!
// non_sh_mode: 0 = exact DENSE Adam on all 9 params; 1 = SelectiveAdam (visible-only, no invisible drift); 2 = LazyAdam (with catchup)
__global__ void fused_non_sh_lazy_adam_kernel(
    int N,
    int non_sh_mode,
    const int* __restrict__ radii,
    int* __restrict__ last_step,
    const float* __restrict__ alpha_const,
    const float* __restrict__ alpha_exp_means,
    const float* __restrict__ alpha_exp_vel,
    int step_t,
    float beta1,
    float beta2,
    float inv_bc1_t,
    float inv_sqrt_bc2_t,
    float eps,
    float r_ratio,
    // Always-dense regularized params (opacities[1], scales[3], optional gate[1])
    float* __restrict__ op_p, const float* __restrict__ op_g, float* __restrict__ op_m, float* __restrict__ op_v, float lr_op,
    float* __restrict__ sc_p, const float* __restrict__ sc_g, float* __restrict__ sc_m, float* __restrict__ sc_v, float lr_sc,
    float* __restrict__ gt_p, const float* __restrict__ gt_g, float* __restrict__ gt_m, float* __restrict__ gt_v, float lr_gt, int gate_mode, // 0=none, 1=dense, 2=lazy
    // Visible-only lazy params: means[3], vel[3], quats[4], sh_0[3], times[1], durations[1]
    float* __restrict__ mn_p, const float* __restrict__ mn_g, float* __restrict__ mn_m, float* __restrict__ mn_v, float lr_mn_cur, float lr_mn_init,
    float* __restrict__ vl_p, const float* __restrict__ vl_g, float* __restrict__ vl_m, float* __restrict__ vl_v, float lr_vl_cur, float lr_vl_init,
    float* __restrict__ qt_p, const float* __restrict__ qt_g, float* __restrict__ qt_m, float* __restrict__ qt_v, float lr_qt,
    float* __restrict__ s0_p, const float* __restrict__ s0_g, float* __restrict__ s0_m, float* __restrict__ s0_v, float lr_s0,
    float* __restrict__ tm_p, const float* __restrict__ tm_g, float* __restrict__ tm_m, float* __restrict__ tm_v, float lr_tm,
    float* __restrict__ dr_p, const float* __restrict__ dr_g, float* __restrict__ dr_m, float* __restrict__ dr_v, float lr_dr
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // 1. Dense updates for regularized params (only 4-5 floats per Gaussian)
    dense_adam_elem(op_p + i, op_m + i, op_v + i, op_g[i], lr_op * inv_bc1_t, beta1, beta2, inv_sqrt_bc2_t, eps);
    int i3 = i * 3;
    float ss_sc = lr_sc * inv_bc1_t;
    dense_adam_elem(sc_p + i3 + 0, sc_m + i3 + 0, sc_v + i3 + 0, sc_g[i3 + 0], ss_sc, beta1, beta2, inv_sqrt_bc2_t, eps);
    dense_adam_elem(sc_p + i3 + 1, sc_m + i3 + 1, sc_v + i3 + 1, sc_g[i3 + 1], ss_sc, beta1, beta2, inv_sqrt_bc2_t, eps);
    dense_adam_elem(sc_p + i3 + 2, sc_m + i3 + 2, sc_v + i3 + 2, sc_g[i3 + 2], ss_sc, beta1, beta2, inv_sqrt_bc2_t, eps);
    if (gate_mode == 1 || (gate_mode == 2 && non_sh_mode == 0)) {
        dense_adam_elem(gt_p + i, gt_m + i, gt_v + i, gt_g[i], lr_gt * inv_bc1_t, beta1, beta2, inv_sqrt_bc2_t, eps);
    }

    if (non_sh_mode == 0) {
        // Exact DENSE Adam for all remaining 15 floats (zero stale-momentum overshoot!)
        float ss_mn = lr_mn_cur * inv_bc1_t;
        #pragma unroll
        for (int c = 0; c < 3; ++c) dense_adam_elem(mn_p + i3 + c, mn_m + i3 + c, mn_v + i3 + c, mn_g[i3 + c], ss_mn, beta1, beta2, inv_sqrt_bc2_t, eps);
        float ss_vl = lr_vl_cur * inv_bc1_t;
        #pragma unroll
        for (int c = 0; c < 3; ++c) dense_adam_elem(vl_p + i3 + c, vl_m + i3 + c, vl_v + i3 + c, vl_g[i3 + c], ss_vl, beta1, beta2, inv_sqrt_bc2_t, eps);
        int i4 = i * 4;
        float ss_qt = lr_qt * inv_bc1_t;
        #pragma unroll
        for (int c = 0; c < 4; ++c) dense_adam_elem(qt_p + i4 + c, qt_m + i4 + c, qt_v + i4 + c, qt_g[i4 + c], ss_qt, beta1, beta2, inv_sqrt_bc2_t, eps);
        float ss_s0 = lr_s0 * inv_bc1_t;
        #pragma unroll
        for (int c = 0; c < 3; ++c) dense_adam_elem(s0_p + i3 + c, s0_m + i3 + c, s0_v + i3 + c, s0_g[i3 + c], ss_s0, beta1, beta2, inv_sqrt_bc2_t, eps);
        dense_adam_elem(tm_p + i, tm_m + i, tm_v + i, tm_g[i], lr_tm * inv_bc1_t, beta1, beta2, inv_sqrt_bc2_t, eps);
        dense_adam_elem(dr_p + i, dr_m + i, dr_v + i, dr_g[i], lr_dr * inv_bc1_t, beta1, beta2, inv_sqrt_bc2_t, eps);
        return;
    }

    // 2. Visible-only Adam (mode 1 = SelectiveAdam, mode 2 = LazyAdam with catchup)
    if (radii[i] <= 0) return;

    int do_catchup = 0;
    float W_const = 0.0f, W_mn = 0.0f, W_vl = 0.0f;
    float b1_k = 1.0f, b2_k = 1.0f;
    if (non_sh_mode == 2) {
        int s = last_step[i];
        int k = step_t - 1 - s;
        if (k > 0 && s > 0) {
            do_catchup = 1;
            W_const = compute_lazy_catchup_w_k(s, k, r_ratio, alpha_const);
            W_mn = (alpha_exp_means != nullptr) ? (lr_mn_init * compute_lazy_catchup_w_k(s, k, r_ratio, alpha_exp_means)) : (lr_mn_init * W_const);
            if (alpha_exp_vel == alpha_exp_means) {
                W_vl = (alpha_exp_means != nullptr) ? (W_mn * (lr_vl_init / fmaxf(lr_mn_init, 1e-30f))) : (lr_vl_init * W_const);
            } else {
                W_vl = (alpha_exp_vel != nullptr) ? (lr_vl_init * compute_lazy_catchup_w_k(s, k, r_ratio, alpha_exp_vel)) : (lr_vl_init * W_const);
            }
            b1_k = powf(beta1, static_cast<float>(k));
            b2_k = powf(beta2, static_cast<float>(k));
        }
    }

    float ss_mn = lr_mn_cur * inv_bc1_t;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        lazy_adam_elem(mn_p + i3 + c, mn_m + i3 + c, mn_v + i3 + c, mn_g[i3 + c], do_catchup, W_mn, b1_k, b2_k, ss_mn, beta1, beta2, inv_sqrt_bc2_t, eps);
    }
    float ss_vl = lr_vl_cur * inv_bc1_t;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        lazy_adam_elem(vl_p + i3 + c, vl_m + i3 + c, vl_v + i3 + c, vl_g[i3 + c], do_catchup, W_vl, b1_k, b2_k, ss_vl, beta1, beta2, inv_sqrt_bc2_t, eps);
    }
    int i4 = i * 4;
    float W_qt = lr_qt * W_const, ss_qt = lr_qt * inv_bc1_t;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        lazy_adam_elem(qt_p + i4 + c, qt_m + i4 + c, qt_v + i4 + c, qt_g[i4 + c], do_catchup, W_qt, b1_k, b2_k, ss_qt, beta1, beta2, inv_sqrt_bc2_t, eps);
    }
    float W_s0 = lr_s0 * W_const, ss_s0 = lr_s0 * inv_bc1_t;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        lazy_adam_elem(s0_p + i3 + c, s0_m + i3 + c, s0_v + i3 + c, s0_g[i3 + c], do_catchup, W_s0, b1_k, b2_k, ss_s0, beta1, beta2, inv_sqrt_bc2_t, eps);
    }
    lazy_adam_elem(tm_p + i, tm_m + i, tm_v + i, tm_g[i], do_catchup, lr_tm * W_const, b1_k, b2_k, lr_tm * inv_bc1_t, beta1, beta2, inv_sqrt_bc2_t, eps);
    lazy_adam_elem(dr_p + i, dr_m + i, dr_v + i, dr_g[i], do_catchup, lr_dr * W_const, b1_k, b2_k, lr_dr * inv_bc1_t, beta1, beta2, inv_sqrt_bc2_t, eps);
    if (gate_mode == 2) {
        lazy_adam_elem(gt_p + i, gt_m + i, gt_v + i, gt_g[i], do_catchup, lr_gt * W_const, b1_k, b2_k, lr_gt * inv_bc1_t, beta1, beta2, inv_sqrt_bc2_t, eps);
    }
    last_step[i] = step_t;
}

__global__ void flush_non_sh_lazy_adam_kernel(
    int N,
    int* __restrict__ last_step,
    const float* __restrict__ alpha_const,
    const float* __restrict__ alpha_exp_means,
    const float* __restrict__ alpha_exp_vel,
    int step_t,
    float beta1,
    float beta2,
    float r_ratio,
    float* __restrict__ gt_p, float* __restrict__ gt_m, float* __restrict__ gt_v, float lr_gt, int gate_lazy,
    float* __restrict__ mn_p, float* __restrict__ mn_m, float* __restrict__ mn_v, float lr_mn_init,
    float* __restrict__ vl_p, float* __restrict__ vl_m, float* __restrict__ vl_v, float lr_vl_init,
    float* __restrict__ qt_p, float* __restrict__ qt_m, float* __restrict__ qt_v, float lr_qt,
    float* __restrict__ s0_p, float* __restrict__ s0_m, float* __restrict__ s0_v, float lr_s0,
    float* __restrict__ tm_p, float* __restrict__ tm_m, float* __restrict__ tm_v, float lr_tm,
    float* __restrict__ dr_p, float* __restrict__ dr_m, float* __restrict__ dr_v, float lr_dr
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int s = last_step[i];
    if (s >= step_t) return;
    last_step[i] = step_t;
    if (s <= 0) return;

    int k = step_t - s;
    float W_const = compute_lazy_catchup_w_k(s, k, r_ratio, alpha_const);
    float W_mn = (alpha_exp_means != nullptr) ? (lr_mn_init * compute_lazy_catchup_w_k(s, k, r_ratio, alpha_exp_means)) : (lr_mn_init * W_const);
    float W_vl;
    if (alpha_exp_vel == alpha_exp_means) {
        W_vl = (alpha_exp_means != nullptr) ? (W_mn * (lr_vl_init / fmaxf(lr_mn_init, 1e-30f))) : (lr_vl_init * W_const);
    } else {
        W_vl = (alpha_exp_vel != nullptr) ? (lr_vl_init * compute_lazy_catchup_w_k(s, k, r_ratio, alpha_exp_vel)) : (lr_vl_init * W_const);
    }
    float b1_k = powf(beta1, static_cast<float>(k));
    float b2_k = powf(beta2, static_cast<float>(k));

    int i3 = i * 3;
    int i4 = i * 4;
    #pragma unroll
    for (int c = 0; c < 3; ++c) flush_lazy_elem(mn_p + i3 + c, mn_m + i3 + c, mn_v + i3 + c, W_mn, b1_k, b2_k);
    #pragma unroll
    for (int c = 0; c < 3; ++c) flush_lazy_elem(vl_p + i3 + c, vl_m + i3 + c, vl_v + i3 + c, W_vl, b1_k, b2_k);
    #pragma unroll
    for (int c = 0; c < 4; ++c) flush_lazy_elem(qt_p + i4 + c, qt_m + i4 + c, qt_v + i4 + c, lr_qt * W_const, b1_k, b2_k);
    #pragma unroll
    for (int c = 0; c < 3; ++c) flush_lazy_elem(s0_p + i3 + c, s0_m + i3 + c, s0_v + i3 + c, lr_s0 * W_const, b1_k, b2_k);
    flush_lazy_elem(tm_p + i, tm_m + i, tm_v + i, lr_tm * W_const, b1_k, b2_k);
    flush_lazy_elem(dr_p + i, dr_m + i, dr_v + i, lr_dr * W_const, b1_k, b2_k);
    if (gate_lazy) {
        flush_lazy_elem(gt_p + i, gt_m + i, gt_v + i, lr_gt * W_const, b1_k, b2_k);
    }
}

__global__ void inc_visible_steps_kernel(const int* __restrict__ radii, int* __restrict__ row_steps, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N && radii[i] > 0) row_steps[i] += 1;
}

__global__ void update_train_state_kernel(
    const float* __restrict__ means2d_grad, const int* __restrict__ radii,
    float* __restrict__ grad2d_acc, float* __restrict__ count_acc, int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N && radii[i] > 0) {
        float gx = means2d_grad[i * 4 + 0];
        float gy = means2d_grad[i * 4 + 1];
        grad2d_acc[i] += sqrtf(gx * gx + gy * gy);
        count_acc[i] += 1.0f;
    }
}

__global__ void lpips_prep_b2_nhwc_fp16_kernel(
    const float* __restrict__ pred_chw,
    const float* __restrict__ gt_chw,
    __half* __restrict__ out_b2_nhwc,
    float sh0, float sh1, float sh2,
    float is0, float is1, float is2,
    int P
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    float r0 = fminf(fmaxf(pred_chw[p], 0.0f), 1.0f);
    float g0 = fminf(fmaxf(pred_chw[P + p], 0.0f), 1.0f);
    float b0 = fminf(fmaxf(pred_chw[2 * P + p], 0.0f), 1.0f);
    float r1 = gt_chw[p];
    float g1 = gt_chw[P + p];
    float b1 = gt_chw[2 * P + p];
    size_t idx0 = static_cast<size_t>(p) * 3;
    size_t idx1 = static_cast<size_t>(P + p) * 3;
    out_b2_nhwc[idx0 + 0] = __float2half((2.0f * r0 - 1.0f - sh0) * is0);
    out_b2_nhwc[idx0 + 1] = __float2half((2.0f * g0 - 1.0f - sh1) * is1);
    out_b2_nhwc[idx0 + 2] = __float2half((2.0f * b0 - 1.0f - sh2) * is2);
    out_b2_nhwc[idx1 + 0] = __float2half((2.0f * r1 - 1.0f - sh0) * is0);
    out_b2_nhwc[idx1 + 1] = __float2half((2.0f * g1 - 1.0f - sh1) * is1);
    out_b2_nhwc[idx1 + 2] = __float2half((2.0f * b1 - 1.0f - sh2) * is2);
}

// Direct fused conv1 backward (stride 4, 11x11, padding 2, 64->3) with smem tile — ZERO 62 MB cols buffer!
// w1_k3c layout: (11, 11, 3, 64) fp16 contiguous
__global__ void conv1_bwd_direct_s4_11x11_chw_f32_kernel(
    const __half* __restrict__ d1_nhwc,
    const __half* __restrict__ w1_k3c,
    const float* __restrict__ pred_chw,
    float s0, float s1, float s2,
    int H, int W, int H1, int W1,
    float* __restrict__ grad_pred_chw
) {
    int x0 = blockIdx.x * 16;
    int y0 = blockIdx.y * 16;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int oy_tile_min = (y0 >= 9) ? ((y0 - 5) >> 2) : 0;
    int oy_tile_max = min(H1 - 1, (y0 + 17) >> 2);
    int ox_tile_min = (x0 >= 9) ? ((x0 - 5) >> 2) : 0;
    int ox_tile_max = min(W1 - 1, (x0 + 17) >> 2);
    int ny = oy_tile_max - oy_tile_min + 1;
    int nx = ox_tile_max - ox_tile_min + 1;

    __shared__ __half s_d1[7][7][64];
    int total_f4 = ny * nx * 8; // 64 halfs = 8 float4 per cell
    for (int idx = tid; idx < total_f4; idx += 256) {
        int f4_c = idx & 7;
        int cell = idx >> 3;
        int dy_c = cell / nx;
        int dx_c = cell - dy_c * nx;
        int oy = oy_tile_min + dy_c;
        int ox = ox_tile_min + dx_c;
        const float4* src = reinterpret_cast<const float4*>(
            d1_nhwc + (static_cast<size_t>(oy) * W1 + ox) * 64
        );
        reinterpret_cast<float4*>(&s_d1[dy_c][dx_c][0])[f4_c] = src[f4_c];
    }
    __syncthreads();

    int y = y0 + ty;
    int x = x0 + tx;
    if (y >= H || x >= W) return;

    int oy_min = (y >= 9) ? ((y - 5) >> 2) : 0;
    int oy_max = min(H1 - 1, (y + 2) >> 2);
    int ox_min = (x >= 9) ? ((x - 5) >> 2) : 0;
    int ox_max = min(W1 - 1, (x + 2) >> 2);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int oy = oy_min; oy <= oy_max; ++oy) {
        int ky = y + 2 - (oy << 2);
        int sy_i = oy - oy_tile_min;
        int ky11 = ky * 11;
        for (int ox = ox_min; ox <= ox_max; ++ox) {
            int kx = x + 2 - (ox << 2);
            int sx_i = ox - ox_tile_min;
            const __half2* d_ptr = reinterpret_cast<const __half2*>(&s_d1[sy_i][sx_i][0]);
            const __half2* w_base = reinterpret_cast<const __half2*>(
                w1_k3c + static_cast<size_t>(ky11 + kx) * 192
            );
            const __half2* w0 = w_base;
            const __half2* w1 = w_base + 32;
            const __half2* w2 = w_base + 64;
            #pragma unroll
            for (int c2 = 0; c2 < 32; ++c2) {
                float2 dv = __half22float2(d_ptr[c2]);
                float2 wv0 = __half22float2(w0[c2]);
                float2 wv1 = __half22float2(w1[c2]);
                float2 wv2 = __half22float2(w2[c2]);
                a0 += dv.x * wv0.x + dv.y * wv0.y;
                a1 += dv.x * wv1.x + dv.y * wv1.y;
                a2 += dv.x * wv2.x + dv.y * wv2.y;
            }
        }
    }

    int p = y * W + x;
    int P = H * W;
    float p0 = pred_chw[p];
    float p1 = pred_chw[P + p];
    float p2 = pred_chw[2 * P + p];
    grad_pred_chw[p] = (p0 >= 0.0f && p0 <= 1.0f) ? (a0 * s0) : 0.0f;
    grad_pred_chw[P + p] = (p1 >= 0.0f && p1 <= 1.0f) ? (a1 * s1) : 0.0f;
    grad_pred_chw[2 * P + p] = (p2 >= 0.0f && p2 <= 1.0f) ? (a2 * s2) : 0.0f;
}

// Fused ReLU + MaxPool3x3 stride 2 for B=2 NHWC fp16; writes uint8 argmax (0..8) ONLY for batch 0!
__global__ void relu_maxpool3x3_s2_b2_nhwc_fp16_kernel(
    const __half* __restrict__ in_b2,
    __half* __restrict__ out_b2,
    uint8_t* __restrict__ argmax_b0,
    int H_in, int W_in, int H_out, int W_out, int C
) {
    int total_c = 2 * H_out * W_out * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_c) return;
    int c = idx % C;
    int tmp = idx / C;
    int ox = tmp % W_out;
    tmp /= W_out;
    int oy = tmp % H_out;
    int b = tmp / H_out;

    int iy0 = oy << 1;
    int ix0 = ox << 1;
    size_t b_off = static_cast<size_t>(b) * H_in * W_in;
    float best = 0.0f;
    uint8_t best_k = 0;
    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        size_t row_off = (b_off + static_cast<size_t>(iy0 + ky) * W_in + ix0) * C + c;
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            float v = __half2float(in_b2[row_off + kx * C]);
            if (v > best) {
                best = v;
                best_k = static_cast<uint8_t>(ky * 3 + kx);
            }
        }
    }
    out_b2[idx] = __float2half(best);
    if (b == 0) {
        argmax_b0[idx] = best_k;
    }
}

// Gather-based atomic-free MaxPool3x3 stride 2 backward using uint8 argmax (B=1 NHWC fp16)
__global__ void maxpool3x3_s2_bwd_u8_nhwc_fp16_kernel(
    const __half* __restrict__ d_pool,
    const uint8_t* __restrict__ argmax_b0,
    __half* __restrict__ d_in,
    int H_in, int W_in, int H_out, int W_out, int C
) {
    int total = H_in * W_in * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    int tmp = idx / C;
    int ix = tmp % W_in;
    int iy = tmp / W_in;

    int oy_min = (iy >= 2) ? ((iy - 1) >> 1) : 0;
    int oy_max = min(H_out - 1, iy >> 1);
    int ox_min = (ix >= 2) ? ((ix - 1) >> 1) : 0;
    int ox_max = min(W_out - 1, ix >> 1);

    float acc = 0.0f;
    for (int oy = oy_min; oy <= oy_max; ++oy) {
        int ky3 = (iy - (oy << 1)) * 3;
        size_t row_off = static_cast<size_t>(oy) * W_out;
        for (int ox = ox_min; ox <= ox_max; ++ox) {
            uint8_t expected = static_cast<uint8_t>(ky3 + (ix - (ox << 1)));
            size_t p_idx = (row_off + ox) * C + c;
            if (argmax_b0[p_idx] == expected) {
                acc += __half2float(d_pool[p_idx]);
            }
        }
    }
    d_in[idx] = __float2half(acc);
}

__global__ void conv1_col2im_s4_11x11_chw_f32_kernel(
    const __half* __restrict__ cols_fp16,
    const float* __restrict__ pred_chw,
    float s0, float s1, float s2,
    int H, int W, int H1, int W1,
    float* __restrict__ grad_pred_chw
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int P = H * W;
    if (p >= P) return;
    int y = p / W;
    int x = p - y * W;
    int oy_min = (y >= 9) ? ((y - 5) >> 2) : 0;
    int oy_max = min(H1 - 1, (y + 2) >> 2);
    int ox_min = (x >= 9) ? ((x - 5) >> 2) : 0;
    int ox_max = min(W1 - 1, (x + 2) >> 2);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int oy = oy_min; oy <= oy_max; ++oy) {
        int ky = y + 2 - (oy << 2);
        int row_base = oy * W1;
        int ky11 = ky * 11;
        for (int ox = ox_min; ox <= ox_max; ++ox) {
            int kx = x + 2 - (ox << 2);
            const __half* src = cols_fp16 + static_cast<size_t>(row_base + ox) * 363 + (ky11 + kx) * 3;
            a0 += __half2float(src[0]);
            a1 += __half2float(src[1]);
            a2 += __half2float(src[2]);
        }
    }
    float p0 = pred_chw[p];
    float p1 = pred_chw[P + p];
    float p2 = pred_chw[2 * P + p];
    grad_pred_chw[p] = (p0 >= 0.0f && p0 <= 1.0f) ? (a0 * s0) : 0.0f;
    grad_pred_chw[P + p] = (p1 >= 0.0f && p1 <= 1.0f) ? (a1 * s1) : 0.0f;
    grad_pred_chw[2 * P + p] = (p2 >= 0.0f && p2 <= 1.0f) ? (a2 * s2) : 0.0f;
}

__global__ void lpips_norm_diff_grad_nhwc_fp16_kernel(
    const __half* __restrict__ o0, const __half* __restrict__ o1,
    const __half* __restrict__ d_in, int has_d_in, int apply_relu,
    const float* __restrict__ w, __half* __restrict__ grad_o0,
    int P, int C, float grad_scale
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    const __half* row0 = o0 + static_cast<size_t>(p) * C;
    const __half* row1 = o1 + static_cast<size_t>(p) * C;
    const __half* rdin = has_d_in ? (d_in + static_cast<size_t>(p) * C) : nullptr;
    __half* grow0 = grad_o0 + static_cast<size_t>(p) * C;
    float s0 = 0.0f, s1 = 0.0f;
    for (int c = 0; c < C; ++c) {
        float v0 = __half2float(row0[c]), v1 = __half2float(row1[c]);
        if (apply_relu) { v0 = fmaxf(0.0f, v0); v1 = fmaxf(0.0f, v1); }
        s0 += v0 * v0; s1 += v1 * v1;
    }
    float inv0 = rsqrtf(s0 + 1e-8f), inv1 = rsqrtf(s1 + 1e-8f);
    float factor = (2.0f * grad_scale) / static_cast<float>(P);
    float dot = 0.0f;
    for (int c = 0; c < C; ++c) {
        float v0 = __half2float(row0[c]), v1 = __half2float(row1[c]);
        if (apply_relu) { v0 = fmaxf(0.0f, v0); v1 = fmaxf(0.0f, v1); }
        float f0 = v0 * inv0;
        float f1 = v1 * inv1;
        dot += (factor * w[c] * (f0 - f1)) * f0;
    }
    for (int c = 0; c < C; ++c) {
        float raw0 = __half2float(row0[c]);
        float v0 = apply_relu ? fmaxf(0.0f, raw0) : raw0;
        float v1 = __half2float(row1[c]);
        if (apply_relu) v1 = fmaxf(0.0f, v1);
        float f0 = v0 * inv0;
        float f1 = v1 * inv1;
        float g_f0 = factor * w[c] * (f0 - f1);
        float out = (g_f0 - f0 * dot) * inv0;
        if (has_d_in) out += __half2float(rdin[c]);
        if (apply_relu && raw0 <= 0.0f) out = 0.0f;
        grow0[c] = __float2half(out);
    }
}

__global__ void lpips_norm_diff_grad_warp_nhwc_fp16_kernel(
    const __half* __restrict__ o0, const __half* __restrict__ o1,
    const __half* __restrict__ d_in, int has_d_in, int apply_relu,
    const float* __restrict__ w, __half* __restrict__ grad_o0,
    int P, int C, float grad_scale
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= P) return;
    const __half* row0 = o0 + static_cast<size_t>(warp_id) * C;
    const __half* row1 = o1 + static_cast<size_t>(warp_id) * C;
    const __half* rdin = has_d_in ? (d_in + static_cast<size_t>(warp_id) * C) : nullptr;
    __half* grow0 = grad_o0 + static_cast<size_t>(warp_id) * C;
    float v0_reg[12], v1_reg[12];
    float s0 = 0.0f, s1 = 0.0f;
    int k = 0;
    for (int c = lane; c < C; c += 32) {
        float a = __half2float(row0[c]), b = __half2float(row1[c]);
        if (apply_relu) { a = fmaxf(0.0f, a); b = fmaxf(0.0f, b); }
        v0_reg[k] = a; v1_reg[k] = b;
        s0 += a * a; s1 += b * b;
        ++k;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        s0 += __shfl_xor_sync(0xffffffff, s0, offset);
        s1 += __shfl_xor_sync(0xffffffff, s1, offset);
    }
    float inv0 = rsqrtf(s0 + 1e-8f), inv1 = rsqrtf(s1 + 1e-8f);
    float factor = (2.0f * grad_scale) / static_cast<float>(P);
    float g_f0_reg[12];
    float dot = 0.0f;
    k = 0;
    for (int c = lane; c < C; c += 32) {
        float f0 = v0_reg[k] * inv0, f1 = v1_reg[k] * inv1;
        float g_f0 = factor * w[c] * (f0 - f1);
        g_f0_reg[k] = g_f0;
        dot += g_f0 * f0;
        ++k;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xffffffff, dot, offset);
    }
    k = 0;
    for (int c = lane; c < C; c += 32) {
        float f0 = v0_reg[k] * inv0;
        float out = (g_f0_reg[k] - f0 * dot) * inv0;
        if (has_d_in) out += __half2float(rdin[c]);
        if (apply_relu && v0_reg[k] <= 0.0f) out = 0.0f;
        grow0[c] = __float2half(out);
        ++k;
    }
}

} // namespace

extern "C" {

void launch_u8_hwc_to_f32_chw(const uint8_t* src_hwc, float* dst_chw, int P, cudaStream_t stream) {
    int threads = 256;
    int blocks = (P + threads - 1) / threads;
    u8_hwc_to_f32_chw_kernel<<<blocks, threads, 0, stream>>>(src_hwc, dst_chw, P);
}

void launch_u8_hwc_to_f32_chw_down2(
    const uint8_t* src_hwc, float* dst_chw, int H_in, int W_in, int H_out, int W_out, cudaStream_t stream
) {
    int P = H_out * W_out;
    int threads = 256;
    int blocks = (P + threads - 1) / threads;
    u8_hwc_to_f32_chw_down2_kernel<<<blocks, threads, 0, stream>>>(
        src_hwc, dst_chw, H_in, W_in, H_out, W_out
    );
}

void launch_clamp_cc_chw_fwd(
    const float* raw_chw, const float* mat3x3, const float* vec3,
    int use_cc, int P, float* out_chw, cudaStream_t stream
) {
    int threads = 256;
    int blocks = (P + threads - 1) / threads;
    clamp_cc_chw_fwd_kernel<<<blocks, threads, 0, stream>>>(
        raw_chw, mat3x3, vec3, use_cc, P, out_chw
    );
}

void launch_clamp_cc_chw_bwd(
    const float* raw_chw, const float* d_out_chw, const float* mat3x3,
    int use_cc, int P, float* d_raw_chw, float* partial_mv,
    float* d_mat3x3, float* d_vec3, cudaStream_t stream
) {
    int threads = 256;
    int blocks = (P + threads - 1) / threads;
    clamp_cc_chw_bwd_stage1_kernel<<<blocks, threads, 0, stream>>>(
        raw_chw, d_out_chw, mat3x3, use_cc, P, d_raw_chw, partial_mv
    );
    if (use_cc) {
        clamp_cc_chw_bwd_stage2_kernel<<<12, 256, 0, stream>>>(
            partial_mv, blocks, d_mat3x3, d_vec3
        );
    }
}

void launch_u8_hwc_crop_to_f32_chw(
    const uint8_t* src_hwc, float* dst_chw,
    int W_in, int y0, int x0, int H_out, int W_out, cudaStream_t stream
) {
    int P_out = H_out * W_out;
    int threads = 256;
    int blocks = (P_out + threads - 1) / threads;
    u8_hwc_crop_to_f32_chw_kernel<<<blocks, threads, 0, stream>>>(
        src_hwc, dst_chw, W_in, y0, x0, H_out, W_out
    );
}

void launch_compute_l1_grad_chw(
    const float* pred_chw, const float* gt_chw, float* grad_chw,
    float scale_l1, float scale_mse, int total, cudaStream_t stream
) {
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    compute_l1_grad_chw_kernel<<<blocks, threads, 0, stream>>>(
        pred_chw, gt_chw, grad_chw, scale_l1, scale_mse, total
    );
}

void launch_compute_relocation(
    int N, const float* opacities, const float* scales,
    const int* ratios, const float* binoms, int n_max,
    float* new_opacities, float* new_scales, cudaStream_t stream
) {
    if (N == 0) return;
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    compute_relocation_kernel<<<blocks, threads, 0, stream>>>(
        N, opacities, scales, ratios, binoms, n_max, new_opacities, new_scales
    );
}

void launch_gaussian_prep_fwd(
    const float* means, const float* vel, const float* times, const float* durations,
    const float* opacities, const float* marginal_gates, const float* scales, const float* quats,
    const float* t_ptr, float max_duration, int inf_duration,
    const bool* static_mask, int has_static_mask, int N,
    float* means_t, float* opacities_t, float* scales_exp, float* quats_norm,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    gaussian_prep_fwd_kernel<<<blocks, threads, 0, stream>>>(
        means, vel, times, durations, opacities, marginal_gates, scales, quats,
        t_ptr, max_duration, inf_duration, static_mask, has_static_mask, N,
        means_t, opacities_t, scales_exp, quats_norm
    );
}

void launch_gaussian_prep_bwd(
    const float* vel, const float* times, const float* durations,
    const float* opacities, const float* marginal_gates, const float* scales_exp, const float* quats,
    const float* t_ptr, float max_duration, int inf_duration,
    const bool* static_mask, int has_static_mask,
    const int* radii, int has_radii,
    float w_reg_op, float w_reg_scale, float w_gate, int gate_requires_grad,
    const float* d_means_t, const float* d_op_t, const float* d_scales_exp, const float* d_quats_norm,
    int N,
    float* g_means, float* g_vel, float* g_times, float* g_durations,
    float* g_opacities, float* g_marginal_gates, float* g_scales, float* g_quats,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    gaussian_prep_bwd_kernel<<<blocks, threads, 0, stream>>>(
        vel, times, durations, opacities, marginal_gates, scales_exp, quats,
        t_ptr, max_duration, inf_duration, static_mask, has_static_mask,
        radii, has_radii, w_reg_op, w_reg_scale, w_gate, gate_requires_grad,
        d_means_t, d_op_t, d_scales_exp, d_quats_norm, N,
        g_means, g_vel, g_times, g_durations, g_opacities, g_marginal_gates, g_scales, g_quats
    );
}

void launch_dense_adam(
    float* param, const float* grad, float* exp_avg, float* exp_avg_sq,
    int numel, float lr, float beta1, float beta2, float eps, int64_t step, float grad_scale,
    float weight_decay, cudaStream_t stream
) {
    if (numel == 0) return;
    float bc1 = 1.0f - powf(beta1, static_cast<float>(step));
    float bc2 = 1.0f - powf(beta2, static_cast<float>(step));
    float inv_bc1 = 1.0f / bc1;
    float inv_sqrt_bc2 = 1.0f / sqrtf(bc2);
    float decay_mult = (weight_decay > 0.0f) ? (1.0f - lr * weight_decay) : 1.0f;
    bool aligned = ((reinterpret_cast<uintptr_t>(param) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(grad) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(exp_avg) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(exp_avg_sq) & 15) == 0);
    int threads = 256;
    if (aligned && numel >= 4) {
        int n4 = numel / 4;
        int blocks = (n4 + threads - 1) / threads;
        dense_adam_vec4_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<float4*>(param), reinterpret_cast<const float4*>(grad),
            reinterpret_cast<float4*>(exp_avg), reinterpret_cast<float4*>(exp_avg_sq),
            n4, lr, beta1, beta2, inv_bc1, inv_sqrt_bc2, eps, grad_scale, decay_mult
        );
        int rem = n4 * 4;
        if (rem < numel) {
            dense_adam_scalar_kernel<<<1, numel - rem, 0, stream>>>(
                param, grad, exp_avg, exp_avg_sq, rem, numel,
                lr, beta1, beta2, inv_bc1, inv_sqrt_bc2, eps, grad_scale, decay_mult
            );
        }
    } else {
        int blocks = (numel + threads - 1) / threads;
        dense_adam_scalar_kernel<<<blocks, threads, 0, stream>>>(
            param, grad, exp_avg, exp_avg_sq, 0, numel,
            lr, beta1, beta2, inv_bc1, inv_sqrt_bc2, eps, grad_scale, decay_mult
        );
    }
}

void launch_sparse_adam(
    float* param, const float* grad, float* exp_avg, float* exp_avg_sq,
    const int* radii, int N, int M,
    float lr, float beta1, float beta2, float eps, int64_t step, float grad_scale,
    cudaStream_t stream
) {
    if (N == 0 || M == 0) return;
    float bc1 = 1.0f - powf(beta1, static_cast<float>(step));
    float bc2 = 1.0f - powf(beta2, static_cast<float>(step));
    float inv_bc1 = 1.0f / bc1;
    float inv_sqrt_bc2 = 1.0f / sqrtf(bc2);
    int threads = 256;
    if (M >= 16) {
        int blocks = (N + (threads / 32) - 1) / (threads / 32);
        sparse_adam_warp_kernel<<<blocks, threads, 0, stream>>>(
            param, grad, exp_avg, exp_avg_sq, radii, N, M,
            lr, beta1, beta2, inv_bc1, inv_sqrt_bc2, eps, grad_scale
        );
    } else {
        int blocks = (N + threads - 1) / threads;
        sparse_adam_row_kernel<<<blocks, threads, 0, stream>>>(
            param, grad, exp_avg, exp_avg_sq, radii, N, M,
            lr, beta1, beta2, inv_bc1, inv_sqrt_bc2, eps, grad_scale
        );
    }
}

void launch_sparse_adam_per_row(
    float* param, const float* grad, float* exp_avg, float* exp_avg_sq,
    const int* radii, const int* row_steps, int N, int M,
    float lr, float beta1, float beta2, float eps, float grad_scale,
    cudaStream_t stream
) {
    if (N == 0 || M == 0) return;
    int threads = 256;
    if (M >= 16) {
        int blocks = (N + (threads / 32) - 1) / (threads / 32);
        sparse_adam_per_row_warp_kernel<<<blocks, threads, 0, stream>>>(
            param, grad, exp_avg, exp_avg_sq, radii, row_steps, N, M,
            lr, beta1, beta2, eps, grad_scale
        );
    } else {
        int blocks = (N + threads - 1) / threads;
        sparse_adam_per_row_small_kernel<<<blocks, threads, 0, stream>>>(
            param, grad, exp_avg, exp_avg_sq, radii, row_steps, N, M,
            lr, beta1, beta2, eps, grad_scale
        );
    }
}

void launch_fused_non_sh_lazy_adam(
    int N, int non_sh_mode, const int* radii, int* last_step,
    const float* alpha_const, const float* alpha_exp_means, const float* alpha_exp_vel,
    int step_t, float beta1, float beta2, float eps,
    float* op_p, const float* op_g, float* op_m, float* op_v, float lr_op,
    float* sc_p, const float* sc_g, float* sc_m, float* sc_v, float lr_sc,
    float* gt_p, const float* gt_g, float* gt_m, float* gt_v, float lr_gt, int gate_mode,
    float* mn_p, const float* mn_g, float* mn_m, float* mn_v, float lr_mn_cur, float lr_mn_init,
    float* vl_p, const float* vl_g, float* vl_m, float* vl_v, float lr_vl_cur, float lr_vl_init,
    float* qt_p, const float* qt_g, float* qt_m, float* qt_v, float lr_qt,
    float* s0_p, const float* s0_g, float* s0_m, float* s0_v, float lr_s0,
    float* tm_p, const float* tm_g, float* tm_m, float* tm_v, float lr_tm,
    float* dr_p, const float* dr_g, float* dr_m, float* dr_v, float lr_dr,
    cudaStream_t stream
) {
    if (N <= 0) return;
    float inv_bc1_t = 1.0f / (1.0f - powf(beta1, static_cast<float>(step_t)));
    float inv_sqrt_bc2_t = 1.0f / sqrtf(1.0f - powf(beta2, static_cast<float>(step_t)));
    float r_ratio = beta1 / sqrtf(beta2);
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    fused_non_sh_lazy_adam_kernel<<<blocks, threads, 0, stream>>>(
        N, non_sh_mode, radii, last_step, alpha_const, alpha_exp_means, alpha_exp_vel,
        step_t, beta1, beta2, inv_bc1_t, inv_sqrt_bc2_t, eps, r_ratio,
        op_p, op_g, op_m, op_v, lr_op,
        sc_p, sc_g, sc_m, sc_v, lr_sc,
        gt_p, gt_g, gt_m, gt_v, lr_gt, gate_mode,
        mn_p, mn_g, mn_m, mn_v, lr_mn_cur, lr_mn_init,
        vl_p, vl_g, vl_m, vl_v, lr_vl_cur, lr_vl_init,
        qt_p, qt_g, qt_m, qt_v, lr_qt,
        s0_p, s0_g, s0_m, s0_v, lr_s0,
        tm_p, tm_g, tm_m, tm_v, lr_tm,
        dr_p, dr_g, dr_m, dr_v, lr_dr
    );
}

void launch_flush_non_sh_lazy_adam(
    int N, int* last_step,
    const float* alpha_const, const float* alpha_exp_means, const float* alpha_exp_vel,
    int step_t, float beta1, float beta2,
    float* gt_p, float* gt_m, float* gt_v, float lr_gt, int gate_lazy,
    float* mn_p, float* mn_m, float* mn_v, float lr_mn_init,
    float* vl_p, float* vl_m, float* vl_v, float lr_vl_init,
    float* qt_p, float* qt_m, float* qt_v, float lr_qt,
    float* s0_p, float* s0_m, float* s0_v, float lr_s0,
    float* tm_p, float* tm_m, float* tm_v, float lr_tm,
    float* dr_p, float* dr_m, float* dr_v, float lr_dr,
    cudaStream_t stream
) {
    if (N <= 0) return;
    float r_ratio = beta1 / sqrtf(beta2);
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    flush_non_sh_lazy_adam_kernel<<<blocks, threads, 0, stream>>>(
        N, last_step, alpha_const, alpha_exp_means, alpha_exp_vel,
        step_t, beta1, beta2, r_ratio,
        gt_p, gt_m, gt_v, lr_gt, gate_lazy,
        mn_p, mn_m, mn_v, lr_mn_init,
        vl_p, vl_m, vl_v, lr_vl_init,
        qt_p, qt_m, qt_v, lr_qt,
        s0_p, s0_m, s0_v, lr_s0,
        tm_p, tm_m, tm_v, lr_tm,
        dr_p, dr_m, dr_v, lr_dr
    );
}

void launch_conv1_bwd_direct_s4_11x11_chw_f32(
    const void* d1_nhwc, const void* w1_k3c, const float* pred_chw,
    float s0, float s1, float s2, int H, int W, int H1, int W1,
    float* grad_pred_chw, cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid((W + 15) / 16, (H + 15) / 16);
    conv1_bwd_direct_s4_11x11_chw_f32_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(d1_nhwc),
        reinterpret_cast<const __half*>(w1_k3c),
        pred_chw, s0, s1, s2, H, W, H1, W1, grad_pred_chw
    );
}

void launch_relu_maxpool3x3_s2_b2_nhwc_fp16(
    const void* in_b2, void* out_b2, void* argmax_b0,
    int H_in, int W_in, int H_out, int W_out, int C, cudaStream_t stream
) {
    int total = 2 * H_out * W_out * C;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    relu_maxpool3x3_s2_b2_nhwc_fp16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(in_b2),
        reinterpret_cast<__half*>(out_b2),
        reinterpret_cast<uint8_t*>(argmax_b0),
        H_in, W_in, H_out, W_out, C
    );
}

void launch_maxpool3x3_s2_bwd_u8_nhwc_fp16(
    const void* d_pool, const void* argmax_b0, void* d_in,
    int H_in, int W_in, int H_out, int W_out, int C, cudaStream_t stream
) {
    int total = H_in * W_in * C;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    maxpool3x3_s2_bwd_u8_nhwc_fp16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(d_pool),
        reinterpret_cast<const uint8_t*>(argmax_b0),
        reinterpret_cast<__half*>(d_in),
        H_in, W_in, H_out, W_out, C
    );
}

void launch_inc_visible_steps(const int* radii, int* row_steps, int N, cudaStream_t stream) {
    if (N == 0) return;
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    inc_visible_steps_kernel<<<blocks, threads, 0, stream>>>(radii, row_steps, N);
}

void launch_update_train_state(
    const float* means2d_grad, const int* radii,
    float* grad2d_acc, float* count_acc, int N, cudaStream_t stream
) {
    if (N == 0) return;
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    update_train_state_kernel<<<blocks, threads, 0, stream>>>(
        means2d_grad, radii, grad2d_acc, count_acc, N
    );
}

void launch_lpips_prep_b2_nhwc_fp16(
    const float* pred_chw, const float* gt_chw, void* out_b2_nhwc,
    float sh0, float sh1, float sh2, float is0, float is1, float is2,
    int P, cudaStream_t stream
) {
    int threads = 256;
    int blocks = (P + threads - 1) / threads;
    lpips_prep_b2_nhwc_fp16_kernel<<<blocks, threads, 0, stream>>>(
        pred_chw, gt_chw, reinterpret_cast<__half*>(out_b2_nhwc),
        sh0, sh1, sh2, is0, is1, is2, P
    );
}

void launch_conv1_col2im_s4_11x11_chw_f32(
    const void* cols_fp16, const float* pred_chw,
    float s0, float s1, float s2, int H, int W, int H1, int W1,
    float* grad_pred_chw, cudaStream_t stream
) {
    int P = H * W;
    int threads = 256;
    int blocks = (P + threads - 1) / threads;
    conv1_col2im_s4_11x11_chw_f32_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(cols_fp16), pred_chw,
        s0, s1, s2, H, W, H1, W1, grad_pred_chw
    );
}

void launch_lpips_norm_diff_grad_nhwc_fp16(
    const void* o0, const void* o1, const void* d_in, int has_d_in, int apply_relu,
    const float* w, void* grad_o0,
    int P, int C, float grad_scale, cudaStream_t stream
) {
    const __half* p0 = reinterpret_cast<const __half*>(o0);
    const __half* p1 = reinterpret_cast<const __half*>(o1);
    const __half* pd = reinterpret_cast<const __half*>(d_in);
    __half* pg = reinterpret_cast<__half*>(grad_o0);
    int threads = 256;
    if (C <= 384 && (C % 32 == 0)) {
        int blocks = (P + (threads / 32) - 1) / (threads / 32);
        lpips_norm_diff_grad_warp_nhwc_fp16_kernel<<<blocks, threads, 0, stream>>>(
            p0, p1, pd, has_d_in, apply_relu, w, pg, P, C, grad_scale
        );
    } else {
        int blocks = (P + threads - 1) / threads;
        lpips_norm_diff_grad_nhwc_fp16_kernel<<<blocks, threads, 0, stream>>>(
            p0, p1, pd, has_d_in, apply_relu, w, pg, P, C, grad_scale
        );
    }
}

} // extern "C"
