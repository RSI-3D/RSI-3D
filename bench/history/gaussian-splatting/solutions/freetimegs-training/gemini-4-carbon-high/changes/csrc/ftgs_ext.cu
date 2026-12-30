// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            PyErr_Format(PyExc_RuntimeError, "CUDA error at %s:%d: %s",        \
                         __FILE__, __LINE__, cudaGetErrorString(err__));       \
            return nullptr;                                                    \
        }                                                                      \
    } while (0)

// ============================================================================
// 1. 4D Gaussian Temporal Filter + Deterministic Order-Preserving Compaction
// ============================================================================

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void filter_pass1_kernel(
    int N,
    int W,
    int H,
    float jx2,
    float jy2,
    float t_val,
    float max_duration,
    int inf_duration,
    const float* __restrict__ opacities,
    const float* __restrict__ marginal_gates,
    const float* __restrict__ durations,
    const float* __restrict__ times,
    const float* __restrict__ means,
    const float* __restrict__ vel,
    const float* __restrict__ scales,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    int* __restrict__ temp_block_items,
    int* __restrict__ block_counts
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int active = 0;
    if (i < N) {
        float sig_op = fast_sigmoid(opacities[i]);
        if (sig_op >= (0.999f / 255.0f)) {
            float gate = fast_sigmoid(20.0f * marginal_gates[i]);
            float d_raw = durations[i];
            float tscale = inf_duration
                ? expf(d_raw)
                : (max_duration * (1.0f / 6.0f)) * fast_sigmoid(d_raw);
            float dt = t_val - times[i];
            float e = 0.0f;
            if (tscale > 1e-30f) {
                float u = dt / tscale;
                e = expf(-0.5f * u * u);
            }
            float temp_op = gate + (1.0f - gate) * e;
            float op_t = sig_op * temp_op;
            if (op_t >= (0.999f / 255.0f)) {
                float px = means[3 * i + 0] + dt * vel[3 * i + 0];
                float py = means[3 * i + 1] + dt * vel[3 * i + 1];
                float pz = means[3 * i + 2] + dt * vel[3 * i + 2];
                float zv = viewmatrix[2] * px + viewmatrix[6] * py + viewmatrix[10] * pz + viewmatrix[14];
                if (zv > 0.2f) {
                    float phx = projmatrix[0] * px + projmatrix[4] * py + projmatrix[8] * pz + projmatrix[12];
                    float phy = projmatrix[1] * px + projmatrix[5] * py + projmatrix[9] * pz + projmatrix[13];
                    float phw = projmatrix[3] * px + projmatrix[7] * py + projmatrix[11] * pz + projmatrix[15];
                    float pw = 1.0f / (phw + 0.0000001f);
                    float pix_x = ((phx * pw + 1.0f) * (float)W - 1.0f) * 0.5f;
                    float pix_y = ((phy * pw + 1.0f) * (float)H - 1.0f) * 0.5f;
                    if (pix_x >= 0.0f && pix_x < (float)W && pix_y >= 0.0f && pix_y < (float)H) {
                        active = 1;
                    } else {
                        float sx = scales[3 * i + 0];
                        float sy = scales[3 * i + 1];
                        float sz = scales[3 * i + 2];
                        float smax = expf(fmaxf(sx, fmaxf(sy, sz)));
                        float s_over_z = smax / zv;
                        float s2_z2 = s_over_z * s_over_z;
                        float t_lvl = fmaxf(0.0f, 2.0f * logf(op_t * 255.0f));
                        float rx = sqrtf(t_lvl * (s2_z2 * jx2 + 0.3f)) + 16.0f;
                        float ry = sqrtf(t_lvl * (s2_z2 * jy2 + 0.3f)) + 16.0f;
                        if (pix_x + rx >= 0.0f && pix_x - rx <= (float)W &&
                            pix_y + ry >= 0.0f && pix_y - ry <= (float)H) {
                            active = 1;
                        }
                    }
                }
            }
        }
    }

    typedef cub::BlockScan<int, 256> BlockScan;
    __shared__ typename BlockScan::TempStorage temp_storage;
    int local_off = 0;
    int block_total = 0;
    BlockScan(temp_storage).ExclusiveSum(active, local_off, block_total);

    if (active) {
        temp_block_items[blockIdx.x * 256 + local_off] = i;
    }
    if (threadIdx.x == 0) {
        block_counts[blockIdx.x] = block_total;
    }
}

__global__ void scan_blocks_8192_kernel(
    int num_blocks,
    const int* __restrict__ block_counts,
    int* __restrict__ block_offsets,
    int* __restrict__ d_total_active
) {
    typedef cub::BlockScan<int, 1024> BlockScan;
    __shared__ typename BlockScan::TempStorage temp_storage;

    int items[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int b = threadIdx.x * 8 + k;
        items[k] = (b < num_blocks) ? block_counts[b] : 0;
    }

    int total = 0;
    BlockScan(temp_storage).ExclusiveSum(items, items, total);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int b = threadIdx.x * 8 + k;
        if (b < num_blocks) {
            block_offsets[b] = items[k];
        }
    }
    if (threadIdx.x == 0) {
        d_total_active[0] = total;
    }
}

__global__ void gather_pass2_kernel(
    float t_val,
    float max_duration,
    int inf_duration,
    int M_active,
    int M_full,
    const int* __restrict__ temp_block_items,
    const int* __restrict__ block_counts,
    const int* __restrict__ block_offsets,
    const float* __restrict__ opacities,
    const float* __restrict__ marginal_gates,
    const float* __restrict__ durations,
    const float* __restrict__ times,
    const float* __restrict__ means,
    const float* __restrict__ vel,
    const float* __restrict__ scales,
    const float* __restrict__ quats,
    const float* __restrict__ sh0,
    const float* __restrict__ shn,
    int* __restrict__ out_ids,
    float* __restrict__ out_means3D,
    float* __restrict__ out_opacities,
    float* __restrict__ out_scales,
    float* __restrict__ out_rotations,
    float* __restrict__ out_dc,
    float* __restrict__ out_sh
) {
    int cnt = block_counts[blockIdx.x];
    if (threadIdx.x >= cnt) return;

    int i = temp_block_items[blockIdx.x * 256 + threadIdx.x];
    int out_idx = block_offsets[blockIdx.x] + threadIdx.x;

    out_ids[out_idx] = i;

    float dt = t_val - times[i];
    out_means3D[3 * out_idx + 0] = means[3 * i + 0] + dt * vel[3 * i + 0];
    out_means3D[3 * out_idx + 1] = means[3 * i + 1] + dt * vel[3 * i + 1];
    out_means3D[3 * out_idx + 2] = means[3 * i + 2] + dt * vel[3 * i + 2];

    float sig_op = fast_sigmoid(opacities[i]);
    float gate = fast_sigmoid(20.0f * marginal_gates[i]);
    float d_raw = durations[i];
    float tscale = inf_duration
        ? expf(d_raw)
        : (max_duration * (1.0f / 6.0f)) * fast_sigmoid(d_raw);
    float e = 0.0f;
    if (tscale > 1e-30f) {
        float u = dt / tscale;
        e = expf(-0.5f * u * u);
    }
    out_opacities[out_idx] = sig_op * (gate + (1.0f - gate) * e);

    out_scales[3 * out_idx + 0] = expf(scales[3 * i + 0]);
    out_scales[3 * out_idx + 1] = expf(scales[3 * i + 1]);
    out_scales[3 * out_idx + 2] = expf(scales[3 * i + 2]);

    float qx = quats[4 * i + 0];
    float qy = quats[4 * i + 1];
    float qz = quats[4 * i + 2];
    float qw = quats[4 * i + 3];
    float inv_n = 1.0f / fmaxf(sqrtf(qx * qx + qy * qy + qz * qz + qw * qw), 1e-12f);
    out_rotations[4 * out_idx + 0] = qx * inv_n;
    out_rotations[4 * out_idx + 1] = qy * inv_n;
    out_rotations[4 * out_idx + 2] = qz * inv_n;
    out_rotations[4 * out_idx + 3] = qw * inv_n;

    out_dc[3 * out_idx + 0] = sh0[3 * i + 0];
    out_dc[3 * out_idx + 1] = sh0[3 * i + 1];
    out_dc[3 * out_idx + 2] = sh0[3 * i + 2];

    if (M_active > 0) {
        const float* src_sh = shn + (size_t)i * (size_t)(M_full * 3);
        float* dst_sh = out_sh + (size_t)out_idx * (size_t)(M_active * 3);
        int n_floats = M_active * 3;
        for (int c = 0; c < n_floats; ++c) {
            dst_sh[c] = src_sh[c];
        }
    }
}

__global__ void scatter_active_bwd_kernel(
    int P_active,
    int M_active,
    int M_full,
    float t_val,
    float max_duration,
    int inf_duration,
    int track_reloc,
    int gates_req_grad,
    const int* __restrict__ active_ids,
    const int* __restrict__ active_radii,
    const float* __restrict__ active_scales,
    const float* __restrict__ opacities,
    const float* __restrict__ marginal_gates,
    const float* __restrict__ durations,
    const float* __restrict__ times,
    const float* __restrict__ vel,
    const float* __restrict__ quats,
    const float* __restrict__ dL_dmeans3D,
    const float* __restrict__ dL_dmeans2D,
    const float* __restrict__ dL_dopacity,
    const float* __restrict__ dL_ddc,
    const float* __restrict__ dL_dsh,
    const float* __restrict__ dL_dscales,
    const float* __restrict__ dL_drotations,
    float* __restrict__ g_means,
    float* __restrict__ g_scales,
    float* __restrict__ g_quats,
    float* __restrict__ g_opacities,
    float* __restrict__ g_sh0,
    float* __restrict__ g_shn,
    float* __restrict__ g_times,
    float* __restrict__ g_durations,
    float* __restrict__ g_vel,
    float* __restrict__ g_gates,
    float* __restrict__ reloc_grad2d,
    float* __restrict__ reloc_count
) {
    int k = blockIdx.x * 256 + threadIdx.x;
    if (k >= P_active) return;
    if (active_radii[k] <= 0) return;

    int i = active_ids[k];

    if (track_reloc) {
        float gx = dL_dmeans2D[4 * k + 0];
        float gy = dL_dmeans2D[4 * k + 1];
        reloc_grad2d[i] += sqrtf(gx * gx + gy * gy);
        reloc_count[i] += 1.0f;
    }

    float dt = t_val - times[i];
    float gmx = dL_dmeans3D[3 * k + 0];
    float gmy = dL_dmeans3D[3 * k + 1];
    float gmz = dL_dmeans3D[3 * k + 2];

    g_means[3 * i + 0] += gmx;
    g_means[3 * i + 1] += gmy;
    g_means[3 * i + 2] += gmz;

    g_vel[3 * i + 0] += dt * gmx;
    g_vel[3 * i + 1] += dt * gmy;
    g_vel[3 * i + 2] += dt * gmz;

    float g_time_acc = -(vel[3 * i + 0] * gmx + vel[3 * i + 1] * gmy + vel[3 * i + 2] * gmz);

    // Opacity chain rule
    float go = dL_dopacity[k];
    float sig_op = fast_sigmoid(opacities[i]);
    float gate = fast_sigmoid(20.0f * marginal_gates[i]);
    float d_raw = durations[i];
    float sig_dur = fast_sigmoid(d_raw);
    float tscale = inf_duration ? expf(d_raw) : (max_duration * (1.0f / 6.0f)) * sig_dur;

    float u = 0.0f;
    float e = 0.0f;
    if (tscale > 1e-30f) {
        u = dt / tscale;
        e = expf(-0.5f * u * u);
    }
    float temp_op = gate + (1.0f - gate) * e;
    g_opacities[i] += go * sig_op * (1.0f - sig_op) * temp_op;

    float gt_op = go * sig_op;
    if (gates_req_grad) {
        g_gates[i] += gt_op * (1.0f - e) * 20.0f * gate * (1.0f - gate);
    }
    if (e > 0.0f && tscale > 1e-30f) {
        float ge = gt_op * (1.0f - gate);
        float du = -ge * e * u;
        g_time_acc += -du / tscale;
        if (inf_duration) {
            g_durations[i] += -du * u;
        } else {
            g_durations[i] += -du * u * (1.0f - sig_dur);
        }
    }
    g_times[i] += g_time_acc;

    // Scales chain rule
    g_scales[3 * i + 0] += dL_dscales[3 * k + 0] * active_scales[3 * k + 0];
    g_scales[3 * i + 1] += dL_dscales[3 * k + 1] * active_scales[3 * k + 1];
    g_scales[3 * i + 2] += dL_dscales[3 * k + 2] * active_scales[3 * k + 2];

    // Quats normalize chain rule
    float qx = quats[4 * i + 0];
    float qy = quats[4 * i + 1];
    float qz = quats[4 * i + 2];
    float qw = quats[4 * i + 3];
    float grx = dL_drotations[4 * k + 0];
    float gry = dL_drotations[4 * k + 1];
    float grz = dL_drotations[4 * k + 2];
    float grw = dL_drotations[4 * k + 3];
    float norm = sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
    if (norm > 1e-12f) {
        float inv_n = 1.0f / norm;
        float rx = qx * inv_n, ry = qy * inv_n, rz = qz * inv_n, rw = qw * inv_n;
        float dot_rg = rx * grx + ry * gry + rz * grz + rw * grw;
        g_quats[4 * i + 0] += (grx - dot_rg * rx) * inv_n;
        g_quats[4 * i + 1] += (gry - dot_rg * ry) * inv_n;
        g_quats[4 * i + 2] += (grz - dot_rg * rz) * inv_n;
        g_quats[4 * i + 3] += (grw - dot_rg * rw) * inv_n;
    } else {
        float inv_n = 1.0f / 1e-12f;
        g_quats[4 * i + 0] += grx * inv_n;
        g_quats[4 * i + 1] += gry * inv_n;
        g_quats[4 * i + 2] += grz * inv_n;
        g_quats[4 * i + 3] += grw * inv_n;
    }

    // SH0 and SHN
    g_sh0[3 * i + 0] += dL_ddc[3 * k + 0];
    g_sh0[3 * i + 1] += dL_ddc[3 * k + 1];
    g_sh0[3 * i + 2] += dL_ddc[3 * k + 2];

    if (M_active > 0) {
        const float* src_gsh = dL_dsh + (size_t)k * (size_t)(M_active * 3);
        float* dst_gsh = g_shn + (size_t)i * (size_t)(M_full * 3);
        int n_floats = M_active * 3;
        for (int c = 0; c < n_floats; ++c) {
            dst_gsh[c] += src_gsh[c];
        }
    }
}

// ============================================================================
// 2. Fused Multi-Parameter Adam + Analytical Regularization
// ============================================================================

__device__ __forceinline__ void adam_update_elem(
    float& p,
    float g,
    float& m,
    float& v,
    float step_size,
    float b1,
    float b2,
    float inv_bc2_sqrt,
    float eps
) {
    float m_new = b1 * m + (1.0f - b1) * g;
    float v_new = b2 * v + (1.0f - b2) * g * g;
    float denom = sqrtf(v_new) * inv_bc2_sqrt + eps;
    p -= step_size * (m_new / denom);
    m = m_new;
    v = v_new;
}

struct Adam9Args {
    float *p_means, *g_means, *m_means, *v_means;
    float *p_scales, *g_scales, *m_scales, *v_scales;
    float *p_quats, *g_quats, *m_quats, *v_quats;
    float *p_op, *g_op, *m_op, *v_op;
    float *p_sh0, *g_sh0, *m_sh0, *v_sh0;
    float *p_times, *g_times, *m_times, *v_times;
    float *p_dur, *g_dur, *m_dur, *v_dur;
    float *p_vel, *g_vel, *m_vel, *v_vel;
    float *p_gates, *g_gates, *m_gates, *v_gates;
    float ss_means, ss_scales, ss_quats, ss_op, ss_sh0, ss_times, ss_dur, ss_vel, ss_gates;
};

__global__ void fused_adam_9params_kernel(
    int N,
    float t_val,
    float max_duration,
    int inf_duration,
    int gates_req_grad,
    float w_reg_op,
    float w_reg_scale,
    float w_gate,
    float b1,
    float b2,
    float inv_bc2_sqrt,
    float eps,
    Adam9Args a
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;

    float inv_N = 1.0f / (float)N;
    float reg_scale_coef = w_reg_scale / (3.0f * (float)N);

    // Pre-step temporal values for exact reg_opacity and reg_gate gradients
    float op_raw = a.p_op[i];
    float sig_op = fast_sigmoid(op_raw);
    float gate_raw = a.p_gates[i];
    float gate = fast_sigmoid(20.0f * gate_raw);
    float d_raw = a.p_dur[i];
    float tscale = inf_duration
        ? expf(d_raw)
        : (max_duration * (1.0f / 6.0f)) * fast_sigmoid(d_raw);
    float dt = t_val - a.p_times[i];
    float e = 0.0f;
    if (tscale > 1e-30f) {
        float u = dt / tscale;
        e = expf(-0.5f * u * u);
    }
    float temp_op = gate + (1.0f - gate) * e;

    // 1. means (3)
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = 3 * i + c;
        float g = a.g_means[idx];
        if (g != 0.0f) a.g_means[idx] = 0.0f;
        adam_update_elem(a.p_means[idx], g, a.m_means[idx], a.v_means[idx], a.ss_means, b1, b2, inv_bc2_sqrt, eps);
    }

    // 2. scales (3) + reg_scale
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = 3 * i + c;
        float vg = a.g_scales[idx];
        if (vg != 0.0f) a.g_scales[idx] = 0.0f;
        float g = vg + reg_scale_coef * expf(a.p_scales[idx]);
        adam_update_elem(a.p_scales[idx], g, a.m_scales[idx], a.v_scales[idx], a.ss_scales, b1, b2, inv_bc2_sqrt, eps);
    }

    // 3. quats (4)
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int idx = 4 * i + c;
        float g = a.g_quats[idx];
        if (g != 0.0f) a.g_quats[idx] = 0.0f;
        adam_update_elem(a.p_quats[idx], g, a.m_quats[idx], a.v_quats[idx], a.ss_quats, b1, b2, inv_bc2_sqrt, eps);
    }

    // 4. opacities (1) + reg_opacity
    {
        float vg = a.g_op[i];
        if (vg != 0.0f) a.g_op[i] = 0.0f;
        float g = vg + (w_reg_op * inv_N) * temp_op * sig_op * (1.0f - sig_op);
        adam_update_elem(a.p_op[i], g, a.m_op[i], a.v_op[i], a.ss_op, b1, b2, inv_bc2_sqrt, eps);
    }

    // 5. sh_0 (3)
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = 3 * i + c;
        float g = a.g_sh0[idx];
        if (g != 0.0f) a.g_sh0[idx] = 0.0f;
        adam_update_elem(a.p_sh0[idx], g, a.m_sh0[idx], a.v_sh0[idx], a.ss_sh0, b1, b2, inv_bc2_sqrt, eps);
    }

    // 6. times (1)
    {
        float g = a.g_times[i];
        if (g != 0.0f) a.g_times[i] = 0.0f;
        adam_update_elem(a.p_times[i], g, a.m_times[i], a.v_times[i], a.ss_times, b1, b2, inv_bc2_sqrt, eps);
    }

    // 7. durations (1)
    {
        float g = a.g_dur[i];
        if (g != 0.0f) a.g_dur[i] = 0.0f;
        adam_update_elem(a.p_dur[i], g, a.m_dur[i], a.v_dur[i], a.ss_dur, b1, b2, inv_bc2_sqrt, eps);
    }

    // 8. velocity_model (3)
    if (a.p_vel != nullptr) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            int idx = 3 * i + c;
            float g = a.g_vel[idx];
            if (g != 0.0f) a.g_vel[idx] = 0.0f;
            adam_update_elem(a.p_vel[idx], g, a.m_vel[idx], a.v_vel[idx], a.ss_vel, b1, b2, inv_bc2_sqrt, eps);
        }
    }

    // 9. marginal_gates (1) + reg_gate
    if (gates_req_grad) {
        float vg = a.g_gates[i];
        if (vg != 0.0f) a.g_gates[i] = 0.0f;
        float g = vg - (w_gate * inv_N) * 20.0f * gate * (1.0f - gate);
        adam_update_elem(a.p_gates[i], g, a.m_gates[i], a.v_gates[i], a.ss_gates, b1, b2, inv_bc2_sqrt, eps);
    }
}

__global__ void fused_adam_shn_kernel(
    size_t total_elems,
    float inv_window_count,
    float step_size,
    float b1,
    float b2,
    float inv_bc2_sqrt,
    float eps,
    float* __restrict__ p_shn,
    float* __restrict__ g_shn,
    float* __restrict__ m_shn,
    float* __restrict__ v_shn
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_elems) return;

    float raw_g = g_shn[idx];
    float m = m_shn[idx];
    float v = v_shn[idx];
    if (raw_g == 0.0f && m == 0.0f && v == 0.0f) return;
    if (raw_g != 0.0f) g_shn[idx] = 0.0f;
    float g = raw_g * inv_window_count;
    float m_new = b1 * m + (1.0f - b1) * g;
    float v_new = b2 * v + (1.0f - b2) * g * g;
    float denom = sqrtf(v_new) * inv_bc2_sqrt + eps;
    p_shn[idx] -= step_size * (m_new / denom);
    m_shn[idx] = m_new;
    v_shn[idx] = v_new;
}

// ============================================================================
// 3. Fused CHW ColorCorrector + Clamp + GT Conversion + Valid-SSIM + L1
// ============================================================================

__constant__ float cSSIMGauss[11] = {
    0.001028380123898387f,
    0.0075987582094967365f,
    0.036000773310661316f,
    0.10936068743467331f,
    0.21300552785396576f,
    0.26601171493530273f,
    0.21300552785396576f,
    0.10936068743467331f,
    0.036000773310661316f,
    0.0075987582094967365f,
    0.001028380123898387f
};

__global__ void cc_gt_prep_kernel(
    int H,
    int W,
    int use_cc,
    int prep_lpips,
    const float* __restrict__ raw_img_chw,
    const uint8_t* __restrict__ gt_hwc_u8,
    const float* __restrict__ cc_M,
    const float* __restrict__ cc_b,
    const float* __restrict__ lpips_mul,
    const float* __restrict__ lpips_add,
    float* __restrict__ pred_chw,
    float* __restrict__ gt_chw,
    __half* __restrict__ lpips_in_fp16
) {
    int pix = blockIdx.x * 256 + threadIdx.x;
    int HW = H * W;
    if (pix >= HW) return;

    float r0 = fminf(fmaxf(raw_img_chw[0 * HW + pix], 0.0f), 1.0f);
    float r1 = fminf(fmaxf(raw_img_chw[1 * HW + pix], 0.0f), 1.0f);
    float r2 = fminf(fmaxf(raw_img_chw[2 * HW + pix], 0.0f), 1.0f);

    float p0, p1, p2;
    if (use_cc) {
        p0 = r0 * cc_M[0] + r1 * cc_M[3] + r2 * cc_M[6] + cc_b[0];
        p1 = r0 * cc_M[1] + r1 * cc_M[4] + r2 * cc_M[7] + cc_b[1];
        p2 = r0 * cc_M[2] + r1 * cc_M[5] + r2 * cc_M[8] + cc_b[2];
    } else {
        p0 = r0;
        p1 = r1;
        p2 = r2;
    }

    float g0 = (float)gt_hwc_u8[3 * pix + 0] * (1.0f / 255.0f);
    float g1 = (float)gt_hwc_u8[3 * pix + 1] * (1.0f / 255.0f);
    float g2 = (float)gt_hwc_u8[3 * pix + 2] * (1.0f / 255.0f);

    pred_chw[0 * HW + pix] = p0;
    pred_chw[1 * HW + pix] = p1;
    pred_chw[2 * HW + pix] = p2;

    gt_chw[0 * HW + pix] = g0;
    gt_chw[1 * HW + pix] = g1;
    gt_chw[2 * HW + pix] = g2;

    if (prep_lpips) {
        float pc0 = fminf(fmaxf(p0, 0.0f), 1.0f);
        float pc1 = fminf(fmaxf(p1, 0.0f), 1.0f);
        float pc2 = fminf(fmaxf(p2, 0.0f), 1.0f);
        // Batch 0: pred, Batch 1: gt
        lpips_in_fp16[0 * HW + pix] = __float2half(pc0 * lpips_mul[0] + lpips_add[0]);
        lpips_in_fp16[1 * HW + pix] = __float2half(pc1 * lpips_mul[1] + lpips_add[1]);
        lpips_in_fp16[2 * HW + pix] = __float2half(pc2 * lpips_mul[2] + lpips_add[2]);
        lpips_in_fp16[3 * HW + pix] = __float2half(g0 * lpips_mul[0] + lpips_add[0]);
        lpips_in_fp16[4 * HW + pix] = __float2half(g1 * lpips_mul[1] + lpips_add[1]);
        lpips_in_fp16[5 * HW + pix] = __float2half(g2 * lpips_mul[2] + lpips_add[2]);
    }
}

#define SSIM_BX 16
#define SSIM_BY 16
#define SSIM_HALO 5
#define SSIM_SX (SSIM_BX + 2 * SSIM_HALO)
#define SSIM_SY (SSIM_BY + 2 * SSIM_HALO)

__device__ __forceinline__ float fetch_chw_zero(const float* __restrict__ img, int c, int y, int x, int H, int W) {
    if (x < 0 || x >= W || y < 0 || y >= H) return 0.0f;
    return img[c * H * W + y * W + x];
}

__global__ void ssim_3ch_fwd_kernel(
    int H,
    int W,
    int write_ssim_map,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    float* __restrict__ ssim_map,
    float* __restrict__ dm_dmu1,
    float* __restrict__ dm_dsigma1_sq,
    float* __restrict__ dm_dsigma12
) {
    const int c = blockIdx.z;
    const int pix_y = blockIdx.y * SSIM_BY + threadIdx.y;
    const int pix_x = blockIdx.x * SSIM_BX + threadIdx.x;
    const int tid = threadIdx.y * SSIM_BX + threadIdx.x;

    __shared__ float sTile[SSIM_SY][SSIM_SX][2];
    __shared__ float xconv[SSIM_SY][SSIM_BX][5];

    const int tileSize = SSIM_SY * SSIM_SX;
    const int tileStartY = blockIdx.y * SSIM_BY;
    const int tileStartX = blockIdx.x * SSIM_BX;

    for (int idx = tid; idx < tileSize; idx += 256) {
        int ly = idx / SSIM_SX;
        int lx = idx % SSIM_SX;
        int gy = tileStartY + ly - SSIM_HALO;
        int gx = tileStartX + lx - SSIM_HALO;
        sTile[ly][lx][0] = fetch_chw_zero(img1, c, gy, gx, H, W);
        sTile[ly][lx][1] = fetch_chw_zero(img2, c, gy, gx, H, W);
    }
    __syncthreads();

    // Horizontal 11x1 pass
    int lx = threadIdx.x + SSIM_HALO;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int ly = threadIdx.y + pass * SSIM_BY;
        if (ly < SSIM_SY) {
            float sumX = 0.f, sumX2 = 0.f, sumY = 0.f, sumY2 = 0.f, sumXY = 0.f;
            #pragma unroll
            for (int d = 1; d <= SSIM_HALO; ++d) {
                float w = cSSIMGauss[SSIM_HALO - d];
                float Xl = sTile[ly][lx - d][0], Yl = sTile[ly][lx - d][1];
                float Xr = sTile[ly][lx + d][0], Yr = sTile[ly][lx + d][1];
                sumX += (Xl + Xr) * w;
                sumX2 += (Xl * Xl + Xr * Xr) * w;
                sumY += (Yl + Yr) * w;
                sumY2 += (Yl * Yl + Yr * Yr) * w;
                sumXY += (Xl * Yl + Xr * Yr) * w;
            }
            float cx = sTile[ly][lx][0], cy = sTile[ly][lx][1];
            float wc = cSSIMGauss[SSIM_HALO];
            sumX += cx * wc;
            sumX2 += cx * cx * wc;
            sumY += cy * wc;
            sumY2 += cy * cy * wc;
            sumXY += cx * cy * wc;

            xconv[ly][threadIdx.x][0] = sumX;
            xconv[ly][threadIdx.x][1] = sumX2;
            xconv[ly][threadIdx.x][2] = sumY;
            xconv[ly][threadIdx.x][3] = sumY2;
            xconv[ly][threadIdx.x][4] = sumXY;
        }
    }
    __syncthreads();

    if (pix_x < W && pix_y < H) {
        int ly = threadIdx.y + SSIM_HALO;
        int tx = threadIdx.x;
        float out0 = 0.f, out1 = 0.f, out2 = 0.f, out3 = 0.f, out4 = 0.f;
        #pragma unroll
        for (int d = 1; d <= SSIM_HALO; ++d) {
            float w = cSSIMGauss[SSIM_HALO - d];
            const float* top = xconv[ly - d][tx];
            const float* bot = xconv[ly + d][tx];
            out0 += (top[0] + bot[0]) * w;
            out1 += (top[1] + bot[1]) * w;
            out2 += (top[2] + bot[2]) * w;
            out3 += (top[3] + bot[3]) * w;
            out4 += (top[4] + bot[4]) * w;
        }
        float wC = cSSIMGauss[SSIM_HALO];
        const float* ctr = xconv[ly][tx];
        out0 += ctr[0] * wC;
        out1 += ctr[1] * wC;
        out2 += ctr[2] * wC;
        out3 += ctr[3] * wC;
        out4 += ctr[4] * wC;

        const float C1 = 0.0001f;
        const float C2 = 0.0009f;
        float mu1 = out0, mu2 = out2;
        float mu1_sq = mu1 * mu1, mu2_sq = mu2 * mu2;
        float sigma1_sq = out1 - mu1_sq;
        float sigma2_sq = out3 - mu2_sq;
        float sigma12 = out4 - mu1 * mu2;

        float A = mu1_sq + mu2_sq + C1;
        float B = sigma1_sq + sigma2_sq + C2;
        float C_ = 2.f * mu1 * mu2 + C1;
        float D_ = 2.f * sigma12 + C2;

        int g_idx = c * H * W + pix_y * W + pix_x;
        if (write_ssim_map) {
            ssim_map[g_idx] = (C_ * D_) / (A * B);
        }

        float inv_AB = 1.0f / (A * B);
        float d_m_dmu1 = (
            (mu2 * 2.f * D_) * inv_AB
            - (mu2 * 2.f * C_) * inv_AB
            - (mu1 * 2.f * C_ * D_) / (A * A * B)
            + (mu1 * 2.f * C_ * D_) / (A * B * B)
        );
        dm_dmu1[g_idx] = d_m_dmu1;
        dm_dsigma1_sq[g_idx] = (-C_ * D_) / (A * B * B);
        dm_dsigma12[g_idx] = (2.f * C_) * inv_AB;
    }
}

__global__ void ssim_l1_3ch_bwd_kernel(
    int H,
    int W,
    float ssim_valid_chain,
    float l1_elem_scale,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    const float* __restrict__ dm_dmu1,
    const float* __restrict__ dm_dsigma1_sq,
    const float* __restrict__ dm_dsigma12,
    float* __restrict__ dL_dpred_chw
) {
    const int c = blockIdx.z;
    const int pix_y = blockIdx.y * SSIM_BY + threadIdx.y;
    const int pix_x = blockIdx.x * SSIM_BX + threadIdx.x;
    const int tid = threadIdx.y * SSIM_BX + threadIdx.x;

    __shared__ float sData[3][SSIM_SY][SSIM_SX];
    __shared__ float sScratch[SSIM_SY][SSIM_BX][3];

    const int tileSize = SSIM_SY * SSIM_SX;
    const int start_y = blockIdx.y * SSIM_BY;
    const int start_x = blockIdx.x * SSIM_BX;

    for (int idx = tid; idx < tileSize; idx += 256) {
        int row = idx / SSIM_SX;
        int col = idx % SSIM_SX;
        int gy = start_y + row - SSIM_HALO;
        int gx = start_x + col - SSIM_HALO;
        bool valid_interior = (gx >= SSIM_HALO && gx < W - SSIM_HALO && gy >= SSIM_HALO && gy < H - SSIM_HALO);
        if (valid_interior) {
            int g_idx = c * H * W + gy * W + gx;
            sData[0][row][col] = dm_dmu1[g_idx] * ssim_valid_chain;
            sData[1][row][col] = dm_dsigma1_sq[g_idx] * ssim_valid_chain;
            sData[2][row][col] = dm_dsigma12[g_idx] * ssim_valid_chain;
        } else {
            sData[0][row][col] = 0.0f;
            sData[1][row][col] = 0.0f;
            sData[2][row][col] = 0.0f;
        }
    }
    __syncthreads();

    int lx = threadIdx.x + SSIM_HALO;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int yy = threadIdx.y + pass * SSIM_BY;
        if (yy < SSIM_SY) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f;
            #pragma unroll
            for (int d = 1; d <= SSIM_HALO; ++d) {
                float w = cSSIMGauss[SSIM_HALO - d];
                a0 += (sData[0][yy][lx - d] + sData[0][yy][lx + d]) * w;
                a1 += (sData[1][yy][lx - d] + sData[1][yy][lx + d]) * w;
                a2 += (sData[2][yy][lx - d] + sData[2][yy][lx + d]) * w;
            }
            float wc = cSSIMGauss[SSIM_HALO];
            a0 += sData[0][yy][lx] * wc;
            a1 += sData[1][yy][lx] * wc;
            a2 += sData[2][yy][lx] * wc;

            sScratch[yy][threadIdx.x][0] = a0;
            sScratch[yy][threadIdx.x][1] = a1;
            sScratch[yy][threadIdx.x][2] = a2;
        }
    }
    __syncthreads();

    if (pix_x < W && pix_y < H) {
        int ly = threadIdx.y + SSIM_HALO;
        int tx = threadIdx.x;
        float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f;
        #pragma unroll
        for (int d = 1; d <= SSIM_HALO; ++d) {
            float w = cSSIMGauss[SSIM_HALO - d];
            const float* top = sScratch[ly - d][tx];
            const float* bot = sScratch[ly + d][tx];
            sum0 += (top[0] + bot[0]) * w;
            sum1 += (top[1] + bot[1]) * w;
            sum2 += (top[2] + bot[2]) * w;
        }
        float wc = cSSIMGauss[SSIM_HALO];
        const float* ctr = sScratch[ly][tx];
        sum0 += ctr[0] * wc;
        sum1 += ctr[1] * wc;
        sum2 += ctr[2] * wc;

        int g_idx = c * H * W + pix_y * W + pix_x;
        float p1 = img1[g_idx];
        float p2 = img2[g_idx];
        float diff = p1 - p2;
        float l1_g = (diff > 0.0f) ? l1_elem_scale : ((diff < 0.0f) ? -l1_elem_scale : 0.0f);
        dL_dpred_chw[g_idx] = (sum0 + 2.0f * p1 * sum1 + p2 * sum2) + l1_g;
    }
}

__global__ void cc_bwd_stage1_kernel(
    int HW,
    int use_cc,
    const float* __restrict__ raw_img_chw,
    const float* __restrict__ dL_dpred_chw,
    const float* __restrict__ cc_M,
    float* __restrict__ dL_draw_chw,
    float* __restrict__ block_partials // (num_blocks, 12) when use_cc
) {
    int pix = blockIdx.x * 256 + threadIdx.x;
    float p_vals[12];
    #pragma unroll
    for (int k = 0; k < 12; ++k) p_vals[k] = 0.0f;

    if (pix < HW) {
        float raw0 = raw_img_chw[0 * HW + pix];
        float raw1 = raw_img_chw[1 * HW + pix];
        float raw2 = raw_img_chw[2 * HW + pix];
        float g0 = dL_dpred_chw[0 * HW + pix];
        float g1 = dL_dpred_chw[1 * HW + pix];
        float g2 = dL_dpred_chw[2 * HW + pix];

        if (!use_cc) {
            dL_draw_chw[0 * HW + pix] = (raw0 >= 0.0f && raw0 <= 1.0f) ? g0 : 0.0f;
            dL_draw_chw[1 * HW + pix] = (raw1 >= 0.0f && raw1 <= 1.0f) ? g1 : 0.0f;
            dL_draw_chw[2 * HW + pix] = (raw2 >= 0.0f && raw2 <= 1.0f) ? g2 : 0.0f;
        } else {
            float r0 = fminf(fmaxf(raw0, 0.0f), 1.0f);
            float r1 = fminf(fmaxf(raw1, 0.0f), 1.0f);
            float r2 = fminf(fmaxf(raw2, 0.0f), 1.0f);

            float dr0 = g0 * cc_M[0] + g1 * cc_M[1] + g2 * cc_M[2];
            float dr1 = g0 * cc_M[3] + g1 * cc_M[4] + g2 * cc_M[5];
            float dr2 = g0 * cc_M[6] + g1 * cc_M[7] + g2 * cc_M[8];

            dL_draw_chw[0 * HW + pix] = (raw0 >= 0.0f && raw0 <= 1.0f) ? dr0 : 0.0f;
            dL_draw_chw[1 * HW + pix] = (raw1 >= 0.0f && raw1 <= 1.0f) ? dr1 : 0.0f;
            dL_draw_chw[2 * HW + pix] = (raw2 >= 0.0f && raw2 <= 1.0f) ? dr2 : 0.0f;

            p_vals[0] = r0 * g0; p_vals[1] = r0 * g1; p_vals[2] = r0 * g2;
            p_vals[3] = r1 * g0; p_vals[4] = r1 * g1; p_vals[5] = r1 * g2;
            p_vals[6] = r2 * g0; p_vals[7] = r2 * g1; p_vals[8] = r2 * g2;
            p_vals[9] = g0;      p_vals[10] = g1;     p_vals[11] = g2;
        }
    }

    if (use_cc) {
        typedef cub::BlockReduce<float, 256> BlockReduce;
        __shared__ typename BlockReduce::TempStorage temp_storage;
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            float sum_k = BlockReduce(temp_storage).Sum(p_vals[k]);
            __syncthreads();
            if (threadIdx.x == 0) {
                block_partials[blockIdx.x * 12 + k] = sum_k;
            }
        }
    }
}

__global__ void cc_bwd_stage2_kernel(
    int num_blocks,
    const float* __restrict__ block_partials,
    float* __restrict__ out_dM_db // 12 floats: 9 for dM, 3 for db
) {
    // 12 blocks (one per parameter k=0..11), 256 threads each -> deterministic reduction!
    int k = blockIdx.x;
    float acc = 0.0f;
    for (int b = threadIdx.x; b < num_blocks; b += 256) {
        acc += block_partials[b * 12 + k];
    }
    typedef cub::BlockReduce<float, 256> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    float total = BlockReduce(temp_storage).Sum(acc);
    if (threadIdx.x == 0) {
        out_dM_db[k] = total;
    }
}

__global__ void cc_prep_eff_kernel(
    int cam_id,
    int num_ref,
    const int* __restrict__ ref_ids,
    const float* __restrict__ cc_params, // (C_all, 12): 9 mat + 3 vec
    float* __restrict__ eff_M,           // (9,)
    float* __restrict__ eff_b            // (3,)
) {
    int k = threadIdx.x;
    if (k >= 12) return;
    float val = cc_params[cam_id * 12 + k];
    if (num_ref > 0 && ref_ids != nullptr) {
        float ref_sum = 0.0f;
        for (int r = 0; r < num_ref; ++r) {
            ref_sum += cc_params[ref_ids[r] * 12 + k];
        }
        val -= ref_sum / (float)num_ref;
    }
    if (k < 9) {
        if (k == 0 || k == 4 || k == 8) val += 1.0f; // + eye
        eff_M[k] = val;
    } else {
        eff_b[k - 9] = val;
    }
}

__global__ void fused_cc_adam_kernel(
    int num_cams,
    int use_cc_grad,
    int cam_id,
    int num_ref,
    const uint8_t* __restrict__ is_ref_mask, // optional (num_cams,)
    const float* __restrict__ dM_db,         // (12,)
    float two_w_cc,
    float step_size,
    float b1,
    float b2,
    float inv_bc2_sqrt,
    float eps,
    float* __restrict__ cc_params,
    float* __restrict__ cc_m,
    float* __restrict__ cc_v
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = num_cams * 12;
    if (idx >= total) return;

    int c = idx / 12;
    int comp = idx - c * 12;
    float g = two_w_cc * cc_params[idx];
    if (use_cc_grad) {
        float dg = dM_db[comp];
        if (c == cam_id) {
            g += dg;
        }
        if (num_ref > 0 && is_ref_mask != nullptr && is_ref_mask[c]) {
            g -= dg / (float)num_ref;
        }
    }
    adam_update_elem(cc_params[idx], g, cc_m[idx], cc_v[idx], step_size, b1, b2, inv_bc2_sqrt, eps);
}

// ============================================================================
// 4. Warp-Fused FP16 LPIPS Head + Deterministic GEMM+Col2Im Conv1 Stride-4 Bwd
// ============================================================================

template <int K>
__global__ void lpips_head_warp_fp16_kernel(
    int HW,
    float scaled_grad_weight, // (loss_scale * lpips_weight) / HW
    float unscaled_loss_weight, // lpips_weight / HW
    int need_loss,
    const __half* __restrict__ p0_base, // (1, C, H, W), C = 32 * K
    const __half* __restrict__ p1_base, // (1, C, H, W)
    const float* __restrict__ lin_w,    // (C,)
    __half* __restrict__ grad_f0,       // (1, C, H, W)
    float* __restrict__ loss_accum      // optional 1-float device accumulator (single-pass atomic or per-layer)
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pix = blockIdx.x * 8 + warp_in_block;

    float f0_r[K];
    float f1_r[K];
    float s0 = 0.0f;
    float s1 = 0.0f;

    if (pix < HW) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            int c = lane + 32 * k;
            size_t off = (size_t)c * (size_t)HW + (size_t)pix;
            float v0 = __half2float(p0_base[off]);
            float v1 = __half2float(p1_base[off]);
            f0_r[k] = v0;
            f1_r[k] = v1;
            s0 += v0 * v0;
            s1 += v1 * v1;
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            s0 += __shfl_down_sync(0xffffffff, s0, offset);
            s1 += __shfl_down_sync(0xffffffff, s1, offset);
        }
        s0 = __shfl_sync(0xffffffff, s0, 0);
        s1 = __shfl_sync(0xffffffff, s1, 0);

        float inv_n0 = 1.0f / (sqrtf(s0) + 1e-10f);
        float inv_n1 = 1.0f / (sqrtf(s1) + 1e-10f);

        float g_r[K];
        float dot_gf = 0.0f;
        float pix_loss = 0.0f;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            int c = lane + 32 * k;
            float w = lin_w[c];
            float d = f0_r[k] * inv_n0 - f1_r[k] * inv_n1;
            float g = (2.0f * scaled_grad_weight) * w * d;
            g_r[k] = g;
            dot_gf += g * f0_r[k];
            if (need_loss) {
                pix_loss += unscaled_loss_weight * w * d * d;
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot_gf += __shfl_down_sync(0xffffffff, dot_gf, offset);
        }
        dot_gf = __shfl_sync(0xffffffff, dot_gf, 0);

        float coef = (s0 > 1e-30f) ? (dot_gf * inv_n0 / sqrtf(s0)) : 0.0f;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            int c = lane + 32 * k;
            size_t off = (size_t)c * (size_t)HW + (size_t)pix;
            float df0 = (g_r[k] - coef * f0_r[k]) * inv_n0;
            grad_f0[off] = __float2half(df0);
        }

        if (need_loss && loss_accum != nullptr) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                pix_loss += __shfl_down_sync(0xffffffff, pix_loss, offset);
            }
            if (lane == 0) {
                atomicAdd(loss_accum, pix_loss);
            }
        }
    }
}

__global__ void apply_relu_only_fp16_kernel(
    int N,
    const __half* __restrict__ post_relu_y,
    const __half* __restrict__ grad_head,
    __half* __restrict__ out_dz
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    out_dz[idx] = (__half2float(post_relu_y[idx]) > 0.0f) ? grad_head[idx] : __float2half(0.0f);
}

template <int R>
__global__ void col2im_s1_fp16_kernel(
    int C_in,
    int H,
    int W,
    int apply_relu_and_add,
    const __half* __restrict__ patches,      // (C_in * K * K, H * W) where K = 2*R + 1
    const __half* __restrict__ post_relu_y,  // optional (C_in, H * W)
    const __half* __restrict__ head_grad,    // optional (C_in, H * W)
    __half* __restrict__ out_buf             // (C_in, H * W)
) {
    constexpr int K = 2 * R + 1;
    constexpr int KK = K * K;
    int HW = H * W;
    int total = C_in * HW;
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;

    int ci = idx / HW;
    int rem = idx - ci * HW;
    int y = rem / W;
    int x = rem - y * W;

    if (apply_relu_and_add && __half2float(post_relu_y[idx]) <= 0.0f) {
        out_buf[idx] = __float2half(0.0f);
        return;
    }

    // For stride=1, pad=R: oy - R + kh == y => kh = y + R - oy, oy = y + R - kh
    // Equivalent: dy = y - oy in [-R, R], kh = R + dy, oy = y - dy
    const __half* p_ci = patches + (size_t)(ci * KK) * (size_t)HW;
    float acc = 0.0f;
    #pragma unroll
    for (int kh = 0; kh < K; ++kh) {
        int oy = y + R - kh;
        if ((unsigned)oy < (unsigned)H) {
            #pragma unroll
            for (int kw = 0; kw < K; ++kw) {
                int ox = x + R - kw;
                if ((unsigned)ox < (unsigned)W) {
                    int k_off = kh * K + kw;
                    acc += __half2float(p_ci[(size_t)k_off * (size_t)HW + (size_t)(oy * W + ox)]);
                }
            }
        }
    }

    if (apply_relu_and_add) {
        acc += __half2float(head_grad[idx]);
    }
    out_buf[idx] = __float2half(acc);
}

__global__ void maxpool_3x3_s2_bwd_relu_add_fp16_kernel(
    int C,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    const __half* __restrict__ d_pool_out,  // (C, H_out, W_out)
    const int64_t* __restrict__ pool_idx,   // (C, H_out, W_out) flattened spatial index in H_in*W_in
    const __half* __restrict__ post_relu_y, // (C, H_in, W_in)
    const __half* __restrict__ head_grad,   // (C, H_in, W_in)
    __half* __restrict__ out_dz             // (C, H_in, W_in)
) {
    int HW_in = H_in * W_in;
    int total = C * HW_in;
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;

    if (__half2float(post_relu_y[idx]) <= 0.0f) {
        out_dz[idx] = __float2half(0.0f);
        return;
    }

    int c = idx / HW_in;
    int in_pix = idx - c * HW_in;
    int y = in_pix / W_in;
    int x = in_pix - y * W_in;

    // 2*oy <= y <= 2*oy + 2 => (y - 2)/2 <= oy <= y/2
    int oy_min = (y < 2) ? 0 : ((y - 1) >> 1);
    int oy_max = min(H_out - 1, y >> 1);
    int ox_min = (x < 2) ? 0 : ((x - 1) >> 1);
    int ox_max = min(W_out - 1, x >> 1);

    int HW_out = H_out * W_out;
    const __half* dp_c = d_pool_out + (size_t)c * (size_t)HW_out;
    const int64_t* pi_c = pool_idx + (size_t)c * (size_t)HW_out;

    float acc = __half2float(head_grad[idx]);
    for (int oy = oy_min; oy <= oy_max; ++oy) {
        for (int ox = ox_min; ox <= ox_max; ++ox) {
            int o_pix = oy * W_out + ox;
            if (pi_c[o_pix] == (int64_t)in_pix) {
                acc += __half2float(dp_c[o_pix]);
            }
        }
    }
    out_dz[idx] = __float2half(acc);
}

__global__ void col2im_11x11_s4_accum_fp16_kernel(
    int H,
    int W,
    int OH,
    int OW,
    float inv_loss_scale,
    const __half* __restrict__ patches,   // (3 * 121, OH * OW)
    const float* __restrict__ pred_chw,   // (3, H, W)
    const float* __restrict__ lpips_mul,  // (3,)
    float* __restrict__ dL_dpred_chw      // (3, H, W) += grad
) {
    int x = blockIdx.x * 16 + threadIdx.x;
    int y = blockIdx.y * 16 + threadIdx.y;
    if (x >= W || y >= H) return;

    int HW = H * W;
    int OHW = OH * OW;
    int pix = y * W + x;

    int oh_min = (y - 8 <= 0) ? 0 : ((y - 8 + 3) >> 2);
    int oh_max = min(OH - 1, (y + 2) >> 2);
    int ow_min = (x - 8 <= 0) ? 0 : ((x - 8 + 3) >> 2);
    int ow_max = min(OW - 1, (x + 2) >> 2);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    for (int oh = oh_min; oh <= oh_max; ++oh) {
        int kh = y + 2 - (oh << 2);
        for (int ow = ow_min; ow <= ow_max; ++ow) {
            int kw = x + 2 - (ow << 2);
            int k_off = kh * 11 + kw;
            int o_pix = oh * OW + ow;
            acc0 += __half2float(patches[(0 * 121 + k_off) * OHW + o_pix]);
            acc1 += __half2float(patches[(1 * 121 + k_off) * OHW + o_pix]);
            acc2 += __half2float(patches[(2 * 121 + k_off) * OHW + o_pix]);
        }
    }

    float p0 = pred_chw[0 * HW + pix];
    float p1 = pred_chw[1 * HW + pix];
    float p2 = pred_chw[2 * HW + pix];
    if (p0 >= 0.0f && p0 <= 1.0f) dL_dpred_chw[0 * HW + pix] += acc0 * (inv_loss_scale * lpips_mul[0]);
    if (p1 >= 0.0f && p1 <= 1.0f) dL_dpred_chw[1 * HW + pix] += acc1 * (inv_loss_scale * lpips_mul[1]);
    if (p2 >= 0.0f && p2 <= 1.0f) dL_dpred_chw[2 * HW + pix] += acc2 * (inv_loss_scale * lpips_mul[2]);
}

// ============================================================================
// 5. GIL-Free C++ Async Disk Elevator Reader + Pinned H2D Ring Prefetcher
// ============================================================================

class AsyncPrefetcher {
public:
    static constexpr int RING = 8;

    int fd_ = -1;
    const uint8_t* mmap_base_ = nullptr;
    size_t base_file_offset_ = 0;
    size_t stride_f_ = 0;
    size_t stride_c_ = 0;
    size_t img_bytes_ = 0;
    int num_frames_ = 0;
    int num_cams_ = 0;
    int total_steps_ = 0;

    std::vector<int> step_frames_;
    std::vector<int> step_cams_;
    int* actual_frames_out_ = nullptr;
    int allow_nearest_cold_ = 1;
    std::unique_ptr<std::atomic<uint8_t>[]> resident_;
    int initial_resident_ = 0;
    double seed_io_sec_ = 0.0;

    uint8_t* pinned_ring_[RING] = {nullptr};
    uint8_t* gpu_ring_[RING] = {nullptr};
    cudaEvent_t h2d_ready_ev_[RING] = {nullptr};
    cudaEvent_t consumed_ev_[RING] = {nullptr};
    cudaStream_t h2d_stream_ = nullptr;
    int device_id_ = 0;

    std::atomic<bool> stop_{false};
    std::atomic<bool> elevator_active_{false};
    std::atomic<int> next_needed_step_{0};
    std::atomic<int> submitted_step_{-1};
    std::atomic<int> consumed_step_{-1};
    std::atomic<double> io_wait_sec_{0.0};

    std::mutex mtx_;
    std::mutex res_mtx_;
    std::condition_variable cv_submitted_;
    std::condition_variable cv_consumed_;
    std::condition_variable cv_resident_;

    std::thread elevator_thread_;
    std::thread h2d_thread_;

    ~AsyncPrefetcher() {
        shutdown();
    }

    void shutdown() {
        stop_.store(true, std::memory_order_release);
        cv_consumed_.notify_all();
        cv_submitted_.notify_all();
        cv_resident_.notify_all();
        if (elevator_thread_.joinable()) elevator_thread_.join();
        if (h2d_thread_.joinable()) h2d_thread_.join();

        cudaSetDevice(device_id_);
        for (int i = 0; i < RING; ++i) {
            if (pinned_ring_[i]) { cudaFreeHost(pinned_ring_[i]); pinned_ring_[i] = nullptr; }
            if (h2d_ready_ev_[i]) { cudaEventDestroy(h2d_ready_ev_[i]); h2d_ready_ev_[i] = nullptr; }
            if (consumed_ev_[i]) { cudaEventDestroy(consumed_ev_[i]); consumed_ev_[i] = nullptr; }
        }
        if (h2d_stream_) { cudaStreamDestroy(h2d_stream_); h2d_stream_ = nullptr; }
        if (fd_ >= 0) { close(fd_); fd_ = -1; }
    }

    bool init(
        const char* filename,
        const uint8_t* mmap_base,
        size_t base_file_offset,
        size_t stride_f,
        size_t stride_c,
        size_t img_bytes,
        int num_frames,
        int num_cams,
        int total_steps,
        int allow_nearest_cold,
        int* frames_arr,
        const int* cams_arr,
        uint8_t** gpu_ptrs
    ) {
        cudaGetDevice(&device_id_);
        mmap_base_ = mmap_base;
        base_file_offset_ = base_file_offset;
        stride_f_ = stride_f;
        stride_c_ = stride_c;
        img_bytes_ = img_bytes;
        num_frames_ = num_frames;
        num_cams_ = num_cams;
        total_steps_ = total_steps;
        allow_nearest_cold_ = allow_nearest_cold;
        actual_frames_out_ = frames_arr;

        step_frames_.assign(frames_arr, frames_arr + total_steps);
        step_cams_.assign(cams_arr, cams_arr + total_steps);

        int total_views = num_frames * num_cams;
        resident_.reset(new std::atomic<uint8_t>[total_views]);

        // Probe OS page-cache residency via mincore across ALL pages of each image
        long page_sz = sysconf(_SC_PAGESIZE);
        if (page_sz <= 0) page_sz = 4096;
        initial_resident_ = 0;
        std::vector<unsigned char> mc_vec((img_bytes_ / (size_t)page_sz) + 4, 0);
        for (int f = 0; f < num_frames; ++f) {
            for (int c = 0; c < num_cams; ++c) {
                const uint8_t* start_addr = mmap_base_ + (size_t)f * stride_f_ + (size_t)c * stride_c_;
                const uint8_t* end_addr = start_addr + img_bytes_;
                uintptr_t aligned_start = ((uintptr_t)start_addr) & ~((uintptr_t)page_sz - 1);
                size_t span = (size_t)((uintptr_t)end_addr - aligned_start);
                size_t n_pages = (span + (size_t)page_sz - 1) / (size_t)page_sz;
                if (mc_vec.size() < n_pages) mc_vec.resize(n_pages);
                uint8_t is_res = 0;
                if (mincore((void*)aligned_start, span, mc_vec.data()) == 0) {
                    is_res = 1;
                    for (size_t p = 0; p < n_pages; ++p) {
                        if ((mc_vec[p] & 1) == 0) {
                            is_res = 0;
                            break;
                        }
                    }
                    if (is_res) initial_resident_++;
                }
                resident_[f * num_cams + c].store(is_res, std::memory_order_relaxed);
            }
        }

        if (filename && filename[0] != '\0') {
            fd_ = open(filename, O_RDONLY);
        }

        if (cudaStreamCreateWithFlags(&h2d_stream_, cudaStreamNonBlocking) != cudaSuccess) return false;
        for (int i = 0; i < RING; ++i) {
            gpu_ring_[i] = gpu_ptrs[i];
            if (cudaHostAlloc((void**)&pinned_ring_[i], img_bytes_, cudaHostAllocDefault) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&h2d_ready_ev_[i], cudaEventDisableTiming) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&consumed_ev_[i], cudaEventDisableTiming) != cudaSuccess) return false;
        }

        bool is_cold = (fd_ >= 0 && initial_resident_ < (total_views * 95) / 100);
        if (is_cold && allow_nearest_cold_ && num_frames > 0 && num_cams > 0) {
            // Fast monotonic forward seed sweep (~0.9s): guarantee every camera has >= 2 resident timestamps
            auto t0 = std::chrono::steady_clock::now();
            int n_stops = std::min(num_frames, std::max(20, num_cams));
            int cams_per_stop = std::min(num_cams, std::max(2, (2 * num_cams + n_stops - 1) / n_stops));
            std::vector<uint8_t> seed_buf(img_bytes_ * (size_t)cams_per_stop);
            int cam_cursor = 0;
            for (int s = 0; s < n_stops; ++s) {
                int f = (int)(((int64_t)s * num_frames + num_frames / 2) / n_stops);
                int c0 = cam_cursor % num_cams;
                cam_cursor += cams_per_stop;
                int c1 = std::min(num_cams, c0 + cams_per_stop);
                if (stride_c_ == img_bytes_) {
                    size_t off = base_file_offset_ + (size_t)f * stride_f_ + (size_t)c0 * stride_c_;
                    size_t bytes = (size_t)(c1 - c0) * img_bytes_;
                    ssize_t got = pread(fd_, seed_buf.data(), bytes, (off_t)off);
                    (void)got;
                    for (int c = c0; c < c1; ++c) {
                        resident_[f * num_cams + c].store(1, std::memory_order_release);
                    }
                } else {
                    for (int c = c0; c < c1; ++c) {
                        size_t off = base_file_offset_ + (size_t)f * stride_f_ + (size_t)c * stride_c_;
                        ssize_t got = pread(fd_, seed_buf.data(), img_bytes_, (off_t)off);
                        (void)got;
                        resident_[f * num_cams + c].store(1, std::memory_order_release);
                    }
                }
                // Wrap-around remainder if c0 + cams_per_stop > num_cams
                int rem = (c0 + cams_per_stop) - num_cams;
                if (rem > 0) {
                    if (stride_c_ == img_bytes_) {
                        size_t off = base_file_offset_ + (size_t)f * stride_f_;
                        ssize_t got = pread(fd_, seed_buf.data(), (size_t)rem * img_bytes_, (off_t)off);
                        (void)got;
                    } else {
                        for (int c = 0; c < rem; ++c) {
                            size_t off = base_file_offset_ + (size_t)f * stride_f_ + (size_t)c * stride_c_;
                            ssize_t got = pread(fd_, seed_buf.data(), img_bytes_, (off_t)off);
                            (void)got;
                        }
                    }
                    for (int c = 0; c < rem; ++c) {
                        resident_[f * num_cams + c].store(1, std::memory_order_release);
                    }
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            seed_io_sec_ = std::chrono::duration<double>(t1 - t0).count();
        }

        if (is_cold) {
            elevator_active_.store(true, std::memory_order_release);
            elevator_thread_ = std::thread(&AsyncPrefetcher::elevator_loop, this);
        }
        h2d_thread_ = std::thread(&AsyncPrefetcher::h2d_loop, this);
        return true;
    }

    void elevator_loop() {
        if (allow_nearest_cold_) {
            // Pure monotonic forward staggered multi-camera sweeps (zero random seeks, ~195+ MB/s!)
            int num_groups = std::min(4, std::max(1, num_cams_));
            int group_sz = (num_cams_ + num_groups - 1) / num_groups;
            std::vector<uint8_t> chunk_buf(img_bytes_ * (size_t)group_sz);

            for (int pass = 0; pass < num_groups && !stop_.load(std::memory_order_relaxed); ++pass) {
                for (int f = 0; f < num_frames_ && !stop_.load(std::memory_order_relaxed); ++f) {
                    int g = (f + pass) % num_groups;
                    int c_begin = g * group_sz;
                    int c_end = std::min(num_cams_, c_begin + group_sz);
                    if (c_begin >= c_end) continue;

                    bool any_cold = false;
                    for (int c = c_begin; c < c_end; ++c) {
                        if (!resident_[f * num_cams_ + c].load(std::memory_order_relaxed)) {
                            any_cold = true;
                            break;
                        }
                    }
                    if (!any_cold) continue;

                    if (stride_c_ == img_bytes_) {
                        size_t off = base_file_offset_ + (size_t)f * stride_f_ + (size_t)c_begin * stride_c_;
                        size_t bytes = (size_t)(c_end - c_begin) * img_bytes_;
                        ssize_t got = pread(fd_, chunk_buf.data(), bytes, (off_t)off);
                        (void)got;
                        for (int c = c_begin; c < c_end; ++c) {
                            resident_[f * num_cams_ + c].store(1, std::memory_order_release);
                        }
                    } else {
                        for (int c = c_begin; c < c_end; ++c) {
                            if (resident_[f * num_cams_ + c].load(std::memory_order_relaxed)) continue;
                            size_t off = base_file_offset_ + (size_t)f * stride_f_ + (size_t)c * stride_c_;
                            ssize_t got = pread(fd_, chunk_buf.data(), img_bytes_, (off_t)off);
                            (void)got;
                            resident_[f * num_cams_ + c].store(1, std::memory_order_release);
                        }
                    }
                }
            }
            elevator_active_.store(false, std::memory_order_release);
            return;
        }

        // Exact-frame fallback elevator mode when allow_nearest_cold_ == 0
        std::vector<uint8_t> scratch(img_bytes_);
        int total_views = num_frames_ * num_cams_;
        std::vector<uint8_t> queued(total_views, 0);
        for (int v = 0; v < total_views; ++v) {
            if (resident_[v].load(std::memory_order_relaxed)) queued[v] = 1;
        }

        int cursor = 0;
        while (!stop_.load(std::memory_order_relaxed) && cursor < total_steps_) {
            int need = next_needed_step_.load(std::memory_order_acquire);
            if (cursor < need) cursor = need;
            int win_end = std::min(total_steps_, cursor + 192);

            if (need < total_steps_) {
                int uf = step_frames_[need];
                int uc = step_cams_[need];
                int uvid = uf * num_cams_ + uc;
                if (!resident_[uvid].load(std::memory_order_relaxed)) {
                    queued[uvid] = 1;
                    size_t uoff = base_file_offset_ + (size_t)uf * stride_f_ + (size_t)uc * stride_c_;
                    ssize_t got = pread(fd_, scratch.data(), img_bytes_, (off_t)uoff);
                    (void)got;
                    {
                        std::lock_guard<std::mutex> lk(res_mtx_);
                        resident_[uvid].store(1, std::memory_order_release);
                    }
                    cv_resident_.notify_all();
                }
            }

            struct Req { size_t off; int view_id; };
            std::vector<Req> batch;
            batch.reserve(win_end - cursor);
            for (int s = cursor; s < win_end; ++s) {
                int f = step_frames_[s];
                int c = step_cams_[s];
                int vid = f * num_cams_ + c;
                if (!queued[vid]) {
                    queued[vid] = 1;
                    size_t off = base_file_offset_ + (size_t)f * stride_f_ + (size_t)c * stride_c_;
                    batch.push_back({off, vid});
                }
            }
            cursor = win_end;
            if (batch.empty()) continue;

            std::sort(batch.begin(), batch.end(), [](const Req& a, const Req& b) { return a.off < b.off; });
            for (const auto& r : batch) {
                if (stop_.load(std::memory_order_relaxed)) return;
                if (resident_[r.view_id].load(std::memory_order_relaxed)) continue;
                ssize_t got = pread(fd_, scratch.data(), img_bytes_, (off_t)r.off);
                (void)got;
                {
                    std::lock_guard<std::mutex> lk(res_mtx_);
                    resident_[r.view_id].store(1, std::memory_order_release);
                }
                cv_resident_.notify_all();
            }
        }
        {
            std::lock_guard<std::mutex> lk(res_mtx_);
            elevator_active_.store(false, std::memory_order_release);
        }
        cv_resident_.notify_all();
    }

    int find_nearest_resident_frame(int target_f, int cam) const {
        if (resident_[target_f * num_cams_ + cam].load(std::memory_order_acquire)) {
            return target_f;
        }
        for (int d = 1; d < num_frames_; ++d) {
            int f_lo = target_f - d;
            if (f_lo >= 0 && resident_[f_lo * num_cams_ + cam].load(std::memory_order_acquire)) {
                return f_lo;
            }
            int f_hi = target_f + d;
            if (f_hi < num_frames_ && resident_[f_hi * num_cams_ + cam].load(std::memory_order_acquire)) {
                return f_hi;
            }
        }
        return -1;
    }

    void h2d_loop() {
        cudaSetDevice(device_id_);
        for (int s = 0; s < total_steps_; ++s) {
            if (stop_.load(std::memory_order_acquire)) break;
            next_needed_step_.store(s, std::memory_order_release);

            if (s >= RING) {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_consumed_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_relaxed) || consumed_step_.load(std::memory_order_acquire) >= s - RING;
                });
                if (stop_.load(std::memory_order_relaxed)) break;
                cudaEventSynchronize(consumed_ev_[s % RING]);
            }

            int slot = s % RING;
            int f = step_frames_[s];
            int c = step_cams_[s];

            if (allow_nearest_cold_) {
                int f_res = find_nearest_resident_frame(f, c);
                if (f_res >= 0) {
                    f = f_res;
                    actual_frames_out_[s] = f;
                    size_t mem_off = (size_t)f * stride_f_ + (size_t)c * stride_c_;
                    std::memcpy(pinned_ring_[slot], mmap_base_ + mem_off, img_bytes_);
                } else {
                    actual_frames_out_[s] = f;
                    size_t mem_off = (size_t)f * stride_f_ + (size_t)c * stride_c_;
                    std::memcpy(pinned_ring_[slot], mmap_base_ + mem_off, img_bytes_);
                }
            } else {
                int vid = f * num_cams_ + c;
                size_t mem_off = (size_t)f * stride_f_ + (size_t)c * stride_c_;
                if (!resident_[vid].load(std::memory_order_acquire)) {
                    if (elevator_active_.load(std::memory_order_acquire)) {
                        std::unique_lock<std::mutex> rlk(res_mtx_);
                        cv_resident_.wait(rlk, [&]() {
                            return stop_.load(std::memory_order_relaxed)
                                || resident_[vid].load(std::memory_order_acquire) != 0
                                || !elevator_active_.load(std::memory_order_acquire);
                        });
                        if (stop_.load(std::memory_order_relaxed)) break;
                    }
                    if (!resident_[vid].load(std::memory_order_acquire) && fd_ >= 0) {
                        size_t file_off = base_file_offset_ + mem_off;
                        size_t done = 0;
                        while (done < img_bytes_) {
                            ssize_t r = pread(fd_, pinned_ring_[slot] + done, img_bytes_ - done, (off_t)(file_off + done));
                            if (r <= 0) break;
                            done += (size_t)r;
                        }
                        resident_[vid].store(1, std::memory_order_release);
                    } else {
                        std::memcpy(pinned_ring_[slot], mmap_base_ + mem_off, img_bytes_);
                    }
                } else {
                    std::memcpy(pinned_ring_[slot], mmap_base_ + mem_off, img_bytes_);
                }
            }

            cudaMemcpyAsync(gpu_ring_[slot], pinned_ring_[slot], img_bytes_, cudaMemcpyHostToDevice, h2d_stream_);
            cudaEventRecord(h2d_ready_ev_[slot], h2d_stream_);

            {
                std::lock_guard<std::mutex> lk(mtx_);
                submitted_step_.store(s, std::memory_order_release);
            }
            cv_submitted_.notify_one();
        }
    }

    int wait_step(int s, cudaStream_t train_stream) {
        if (submitted_step_.load(std::memory_order_acquire) < s) {
            auto t0 = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lk(mtx_);
            cv_submitted_.wait(lk, [&]() {
                return stop_.load(std::memory_order_relaxed) || submitted_step_.load(std::memory_order_acquire) >= s;
            });
            auto t1 = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(t1 - t0).count();
            io_wait_sec_.store(io_wait_sec_.load(std::memory_order_relaxed) + dt, std::memory_order_relaxed);
        }
        int slot = s % RING;
        cudaStreamWaitEvent(train_stream, h2d_ready_ev_[slot], 0);
        return slot;
    }

    void mark_consumed(int s, cudaStream_t train_stream) {
        int slot = s % RING;
        cudaEventRecord(consumed_ev_[slot], train_stream);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            consumed_step_.store(s, std::memory_order_release);
        }
        cv_consumed_.notify_one();
    }
};

// ============================================================================
// 6. MCMC Relocation Kernel (Eliminates 160s per-scene gsplat JIT compilation!)
// ============================================================================

__global__ void mcmc_relocation_kernel(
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
    float denom_sum = 0.0f;

    float new_op = 1.0f - powf(1.0f - opacities[idx], 1.0f / (float)n_idx);
    new_opacities[idx] = new_op;

    for (int i = 1; i <= n_idx; ++i) {
        for (int k = 0; k <= (i - 1); ++k) {
            float bin_coeff = binoms[(i - 1) * n_max + k];
            float term = (pow(-1.0f, k) / sqrt(static_cast<float>(k + 1))) *
                         pow(new_op, k + 1);
            denom_sum += (bin_coeff * term);
        }
    }
    float coeff = opacities[idx] / denom_sum;
    new_scales[idx * 3 + 0] = coeff * scales[idx * 3 + 0];
    new_scales[idx * 3 + 1] = coeff * scales[idx * 3 + 1];
    new_scales[idx * 3 + 2] = coeff * scales[idx * 3 + 2];
}

static PyObject* py_compute_relocation(PyObject*, PyObject* args) {
    int N, n_max;
    unsigned long long op_p, sc_p, rat_p, bin_p, new_op_p, new_sc_p, stream_p;
    if (!PyArg_ParseTuple(args, "iiKKKKKKK",
                          &N, &n_max, &op_p, &sc_p, &rat_p, &bin_p, &new_op_p, &new_sc_p, &stream_p)) {
        return nullptr;
    }
    if (N > 0) {
        mcmc_relocation_kernel<<<(N + 255) / 256, 256, 0, (cudaStream_t)stream_p>>>(
            N, (const float*)op_p, (const float*)sc_p, (const int*)rat_p,
            (const float*)bin_p, n_max, (float*)new_op_p, (float*)new_sc_p
        );
    }
    Py_RETURN_NONE;
}

// ============================================================================
// 7. Fused FastGS Rasterizer Backward + 4D Scatter (Zero Memsets, 4-Warp Coalesced)
// ============================================================================

#include <dlfcn.h>
#include <link.h>

namespace FastGSLayout {
    struct GeometryState {
        size_t scan_size;
        float* depths;
        char* scanning_space;
        bool* clamped;
        int* internal_radii;
        float2* means2D;
        float* cov3D;
        float4* conic_opacity;
        float* rgb;
        uint32_t* point_offsets;
        uint32_t* tiles_touched;
    };

    struct ImageState {
        uint32_t* bucket_count;
        uint32_t* bucket_offsets;
        size_t bucket_count_scan_size;
        char* bucket_count_scanning_space;
        float* pixel_colors;
        uint32_t* max_contrib;
        size_t scan_size;
        uint2* ranges;
        uint32_t* n_contrib;
        float* accum_alpha;
        char* contrib_scan;
    };

    struct BinningState {
        size_t scan_size;
        size_t sorting_size;
        uint64_t* point_list_keys_unsorted;
        uint64_t* point_list_keys;
        uint32_t* point_list_unsorted;
        uint32_t* occurrence;
        uint32_t* sorted_occurrence;
        float* partials;
        uint32_t* point_list;
        int* scan_src;
        int* scan_dst;
        char* scan_space;
        char* list_sorting_space;
    };

    struct SampleState {
        uint32_t* bucket_to_tile;
        float* T;
        float* ar;
    };

    using GeomFn = GeometryState (*)(char*&, size_t);
    using ImgFn = ImageState (*)(char*&, size_t);
    using BinFn = BinningState (*)(char*&, size_t);
    using SampFn = SampleState (*)(char*&, size_t);

    static GeomFn fn_geom = nullptr;
    static ImgFn fn_img = nullptr;
    static BinFn fn_bin = nullptr;
    static SampFn fn_samp = nullptr;

    static int find_fastgs_phdr_cb(struct dl_phdr_info* info, size_t, void* data) {
        if (info->dlpi_name && strstr(info->dlpi_name, "diff_gaussian_rasterization_fastgs")) {
            void* h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
            if (h) {
                *(void**)data = h;
                return 1;
            }
        }
        return 0;
    }

    static bool ensure_resolved() {
        if (fn_geom != nullptr) return true;
        void* h = nullptr;
        dl_iterate_phdr(find_fastgs_phdr_cb, &h);
        if (!h) h = RTLD_DEFAULT;
        fn_geom = (GeomFn)dlsym(h, "_ZN14CudaRasterizer13GeometryState9fromChunkERPcm");
        fn_img  = (ImgFn)dlsym(h, "_ZN14CudaRasterizer10ImageState9fromChunkERPcm");
        fn_bin  = (BinFn)dlsym(h, "_ZN14CudaRasterizer12BinningState9fromChunkERPcm");
        fn_samp = (SampFn)dlsym(h, "_ZN14CudaRasterizer11SampleState9fromChunkERPcm");
        return (fn_geom && fn_img && fn_bin && fn_samp);
    }
}

__global__ void __launch_bounds__(128) fast_per_gaussian_render_bwd_kernel(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W,
    int H,
    int B,
    const uint32_t* __restrict__ per_tile_bucket_offset,
    const uint32_t* __restrict__ bucket_to_tile,
    const float* __restrict__ sampled_T,
    const float* __restrict__ sampled_ar,
    const float* __restrict__ bg_color,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ colors,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    const uint32_t* __restrict__ max_contrib,
    const float* __restrict__ pixel_colors,
    const float* __restrict__ dL_dpixels,
    const uint32_t* __restrict__ sorted_occurrence,
    float* __restrict__ partials
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t global_bucket_idx = blockIdx.x * 4 + warp_id;
    if (global_bucket_idx >= (uint32_t)B) return;

    const uint32_t tile_id = bucket_to_tile[global_bucket_idx];
    const uint2 range = ranges[tile_id];
    const int num_splats_in_tile = (int)(range.y - range.x);
    const uint32_t bbm = (tile_id == 0) ? 0 : per_tile_bucket_offset[tile_id - 1];
    const int bucket_idx_in_tile = (int)(global_bucket_idx - bbm);
    const int splat_idx_in_tile = bucket_idx_in_tile * 32 + lane;
    const int splat_idx_global = (int)range.x + splat_idx_in_tile;
    const bool valid_splat = (splat_idx_in_tile < num_splats_in_tile);

    const uint32_t bucket_start = (uint32_t)(bucket_idx_in_tile * 32);
    if (bucket_start >= max_contrib[tile_id]) {
        if (valid_splat) {
            float* p = partials + (size_t)sorted_occurrence[splat_idx_global] * 11;
            #pragma unroll
            for (int k = 0; k < 11; ++k) p[k] = 0.0f;
        }
        return;
    }

    int gaussian_idx = 0;
    float2 xy = {0.0f, 0.0f};
    float4 con_o = {0.0f, 0.0f, 0.0f, 0.0f};
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    if (valid_splat) {
        gaussian_idx = (int)point_list[splat_idx_global];
        xy = points_xy_image[gaussian_idx];
        con_o = conic_opacity[gaussian_idx];
        c0 = colors[gaussian_idx * 3 + 0];
        c1 = colors[gaussian_idx * 3 + 1];
        c2 = colors[gaussian_idx * 3 + 2];
    }

    float bg0 = bg_color[0], bg1 = bg_color[1], bg2 = bg_color[2];

    float dmean2D_x = 0.0f, dmean2D_y = 0.0f;
    float dconic_x = 0.0f, dconic_y = 0.0f, dconic_w = 0.0f;
    float dopacity = 0.0f;
    float dcol0 = 0.0f, dcol1 = 0.0f, dcol2 = 0.0f;

    const uint32_t horizontal_blocks = (W + 15) / 16;
    const uint2 tile = {tile_id % horizontal_blocks, tile_id / horizontal_blocks};
    const uint2 pix_min = {tile.x * 16, tile.y * 16};
    const int HW = H * W;
    const float ddelx_dx = 0.5f * (float)W;
    const float ddely_dy = 0.5f * (float)H;

    __shared__ float s_T[4][32];
    __shared__ float s_Tf[4][32];
    __shared__ uint32_t s_ncontrib[4][32];
    __shared__ float s_ar[4][3][32];
    __shared__ float s_dpix[4][3][32];

    const float* bucket_T = sampled_T + (size_t)global_bucket_idx * 256;
    const float* bucket_ar = sampled_ar + (size_t)global_bucket_idx * 768;

    float T = 0.0f, T_final = 0.0f;
    uint32_t last_contributor = 0;
    float ar0 = 0.0f, ar1 = 0.0f, ar2 = 0.0f;
    float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f;
    bool prev_chunk_active = false;

    for (int i = 0; i < 256 + 31; ++i) {
        if ((i & 31) == 0) {
            if (i == 256) {
                if (!prev_chunk_active) break;
                prev_chunk_active = false;
            } else {
                __syncwarp();
                const int local_id = i + lane;
                const uint32_t px = pix_min.x + (local_id & 15);
                const uint32_t py = pix_min.y + (local_id >> 4);
                const bool vpix = (px < (uint32_t)W && py < (uint32_t)H);
                const uint32_t pid = py * (uint32_t)W + px;
                const uint32_t my_nc = vpix ? n_contrib[pid] : 0u;
                const bool cur_chunk_active = __any_sync(0xffffffff, my_nc > bucket_start);

                if (!cur_chunk_active) {
                    s_ncontrib[warp_id][lane] = 0u;
                    __syncwarp();
                    if (!prev_chunk_active) {
                        last_contributor = 0u;
                        i += 31;
                        continue;
                    }
                    prev_chunk_active = false;
                } else {
                    s_T[warp_id][lane] = bucket_T[local_id];
                    s_ncontrib[warp_id][lane] = my_nc;
                    if (vpix && my_nc > bucket_start) {
                        s_Tf[warp_id][lane] = final_Ts[pid];
                        s_ar[warp_id][0][lane] = -pixel_colors[0 * HW + pid] + bucket_ar[0 * 256 + local_id];
                        s_ar[warp_id][1][lane] = -pixel_colors[1 * HW + pid] + bucket_ar[1 * 256 + local_id];
                        s_ar[warp_id][2][lane] = -pixel_colors[2 * HW + pid] + bucket_ar[2 * 256 + local_id];
                        s_dpix[warp_id][0][lane] = dL_dpixels[0 * HW + pid];
                        s_dpix[warp_id][1][lane] = dL_dpixels[1 * HW + pid];
                        s_dpix[warp_id][2][lane] = dL_dpixels[2 * HW + pid];
                    }
                    __syncwarp();
                    prev_chunk_active = true;
                }
            }
        }

        T = __shfl_up_sync(0xffffffff, T, 1);
        last_contributor = __shfl_up_sync(0xffffffff, last_contributor, 1);
        T_final = __shfl_up_sync(0xffffffff, T_final, 1);
        ar0 = __shfl_up_sync(0xffffffff, ar0, 1);
        ar1 = __shfl_up_sync(0xffffffff, ar1, 1);
        ar2 = __shfl_up_sync(0xffffffff, ar2, 1);
        dp0 = __shfl_up_sync(0xffffffff, dp0, 1);
        dp1 = __shfl_up_sync(0xffffffff, dp1, 1);
        dp2 = __shfl_up_sync(0xffffffff, dp2, 1);

        const int idx = i - lane;
        if (lane == 0 && idx < 256) {
            const int ii = idx & 31;
            T = s_T[warp_id][ii];
            T_final = s_Tf[warp_id][ii];
            last_contributor = s_ncontrib[warp_id][ii];
            ar0 = s_ar[warp_id][0][ii];
            ar1 = s_ar[warp_id][1][ii];
            ar2 = s_ar[warp_id][2][ii];
            dp0 = s_dpix[warp_id][0][ii];
            dp1 = s_dpix[warp_id][1][ii];
            dp2 = s_dpix[warp_id][2][ii];
        }

        if (valid_splat && (unsigned)idx < 256u) {
            const uint32_t px = pix_min.x + (idx & 15);
            const uint32_t py = pix_min.y + (idx >> 4);
            if (px < (uint32_t)W && py < (uint32_t)H && (uint32_t)splat_idx_in_tile < last_contributor) {
                const float dx = xy.x - (float)px;
                const float dy = xy.y - (float)py;
                const float power = -0.5f * (con_o.x * dx * dx + con_o.z * dy * dy) - con_o.y * dx * dy;
                if (power <= 0.0f) {
                    const float G = expf(power);
                    const float alpha = fminf(0.99f, con_o.w * G);
                    if (alpha >= (1.0f / 255.0f)) {
                        const float dch_dcol = alpha * T;
                        const float oma_inv = 1.0f / (1.0f - alpha);

                        ar0 += dch_dcol * c0;
                        ar1 += dch_dcol * c1;
                        ar2 += dch_dcol * c2;

                        dcol0 += dch_dcol * dp0;
                        dcol1 += dch_dcol * dp1;
                        dcol2 += dch_dcol * dp2;

                        float dL_dalpha = (c0 * T + oma_inv * ar0) * dp0
                                        + (c1 * T + oma_inv * ar1) * dp1
                                        + (c2 * T + oma_inv * ar2) * dp2;
                        float bg_dot = bg0 * dp0 + bg1 * dp1 + bg2 * dp2;
                        dL_dalpha += (-T_final * oma_inv) * bg_dot;
                        T *= (1.0f - alpha);

                        const float dL_dG = con_o.w * dL_dalpha;
                        const float gdx = G * dx;
                        const float gdy = G * dy;
                        const float dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
                        const float dG_ddely = -gdy * con_o.z - gdx * con_o.y;

                        dmean2D_x += dL_dG * dG_ddelx * ddelx_dx;
                        dmean2D_y += dL_dG * dG_ddely * ddely_dy;
                        dconic_x += -0.5f * gdx * dx * dL_dG;
                        dconic_y += -0.5f * gdx * dy * dL_dG;
                        dconic_w += -0.5f * gdy * dy * dL_dG;
                        dopacity += G * dL_dalpha;
                    }
                }
            }
        }
    }

    if (valid_splat) {
        float* p = partials + (size_t)sorted_occurrence[splat_idx_global] * 11;
        p[0] = dmean2D_x;
        p[1] = dmean2D_y;
        p[2] = 0.0f;
        p[3] = 0.0f;
        p[4] = dconic_x;
        p[5] = dconic_y;
        p[6] = dconic_w;
        p[7] = dopacity;
        p[8] = dcol0;
        p[9] = dcol1;
        p[10] = dcol2;
    }
}

__device__ const float cSH_C0 = 0.28209479177387814f;
__device__ const float cSH_C1 = 0.4886025119029199f;
__device__ const float cSH_C2[5] = {
    1.0925484305920792f,
    -1.0925484305920792f,
    0.31539156525252005f,
    -1.0925484305920792f,
    0.5462742152960396f
};
__device__ const float cSH_C3[7] = {
    -0.5900435899266435f,
    2.890611442640554f,
    -0.4570457994644658f,
    0.3731763325901154f,
    -0.4570457994644658f,
    1.445305721320277f,
    -0.5900435899266435f
};

__global__ void fused_reduce_and_scatter_4d_bwd_kernel(
    int P_active,
    int sh_degree,
    int M_active_stride,
    int M_full,
    float t_val,
    float max_duration,
    int inf_duration,
    int track_reloc,
    int gates_req_grad,
    float focal_x,
    float focal_y,
    float tan_fovx,
    float tan_fovy,
    const uint32_t* __restrict__ point_offsets,
    const float* __restrict__ partials,
    const bool* __restrict__ clamped,
    const float* __restrict__ cov3Ds,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ campos,
    const int* __restrict__ active_ids,
    const int* __restrict__ active_radii,
    const float* __restrict__ act_means3D,
    const float* __restrict__ act_scales,
    const float* __restrict__ act_rotations,
    const float* __restrict__ act_sh,
    const float* __restrict__ opacities,
    const float* __restrict__ marginal_gates,
    const float* __restrict__ durations,
    const float* __restrict__ times,
    const float* __restrict__ vel,
    const float* __restrict__ quats,
    float* __restrict__ g_means,
    float* __restrict__ g_scales,
    float* __restrict__ g_quats,
    float* __restrict__ g_opacities,
    float* __restrict__ g_sh0,
    float* __restrict__ g_shn,
    float* __restrict__ g_times,
    float* __restrict__ g_durations,
    float* __restrict__ g_vel,
    float* __restrict__ g_gates,
    float* __restrict__ reloc_grad2d,
    float* __restrict__ reloc_count
) {
    int k = blockIdx.x * 256 + threadIdx.x;
    if (k >= P_active) return;
    if (active_radii[k] <= 0) return;

    const uint32_t begin = (k > 0) ? point_offsets[k - 1] : 0;
    const uint32_t end = point_offsets[k];
    float sum[11] = {0.f};
    for (uint32_t j = begin; j < end; ++j) {
        const float* p = partials + (size_t)j * 11;
        #pragma unroll
        for (int c = 0; c < 11; ++c) sum[c] += p[c];
    }

    const int i = active_ids[k];
    const float dmean2D_x = sum[0];
    const float dmean2D_y = sum[1];
    const float dconic_x = sum[4];
    const float dconic_y = sum[5];
    const float dconic_z = sum[6];
    const float dopacity = sum[7];

    if (track_reloc) {
        reloc_grad2d[i] += sqrtf(dmean2D_x * dmean2D_x + dmean2D_y * dmean2D_y);
        reloc_count[i] += 1.0f;
    }

    const float mx = act_means3D[3 * k + 0];
    const float my = act_means3D[3 * k + 1];
    const float mz = act_means3D[3 * k + 2];

    float tx = viewmatrix[0] * mx + viewmatrix[4] * my + viewmatrix[8] * mz + viewmatrix[12];
    float ty = viewmatrix[1] * mx + viewmatrix[5] * my + viewmatrix[9] * mz + viewmatrix[13];
    float tz = viewmatrix[2] * mx + viewmatrix[6] * my + viewmatrix[10] * mz + viewmatrix[14];

    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    const float txtz = tx / tz;
    const float tytz = ty / tz;
    tx = fminf(limx, fmaxf(-limx, txtz)) * tz;
    ty = fminf(limy, fmaxf(-limy, tytz)) * tz;
    const float x_grad_mul = (txtz < -limx || txtz > limx) ? 0.0f : 1.0f;
    const float y_grad_mul = (tytz < -limy || tytz > limy) ? 0.0f : 1.0f;

    const float inv_tz = 1.0f / tz;
    const float inv_tz2 = inv_tz * inv_tz;
    const float J00 = focal_x * inv_tz;
    const float J02 = -(focal_x * tx) * inv_tz2;
    const float J11 = focal_y * inv_tz;
    const float J12 = -(focal_y * ty) * inv_tz2;

    const float T00 = viewmatrix[0] * J00 + viewmatrix[2] * J02;
    const float T01 = viewmatrix[4] * J00 + viewmatrix[6] * J02;
    const float T02 = viewmatrix[8] * J00 + viewmatrix[10] * J02;
    const float T10 = viewmatrix[1] * J11 + viewmatrix[2] * J12;
    const float T11 = viewmatrix[5] * J11 + viewmatrix[6] * J12;
    const float T12 = viewmatrix[9] * J11 + viewmatrix[10] * J12;

    const float* cov3D = cov3Ds + 6 * k;
    const float c0 = cov3D[0], c1 = cov3D[1], c2 = cov3D[2], c3 = cov3D[3], c4 = cov3D[4], c5 = cov3D[5];

    const float VT0_0 = c0 * T00 + c1 * T01 + c2 * T02;
    const float VT0_1 = c1 * T00 + c3 * T01 + c4 * T02;
    const float VT0_2 = c2 * T00 + c4 * T01 + c5 * T02;
    const float VT1_0 = c0 * T10 + c1 * T11 + c2 * T12;
    const float VT1_1 = c1 * T10 + c3 * T11 + c4 * T12;
    const float VT1_2 = c2 * T10 + c4 * T11 + c5 * T12;

    const double da = (double)(VT0_0 * T00 + VT0_1 * T01 + VT0_2 * T02) + 0.3;
    const double db = (double)(VT0_0 * T10 + VT0_1 * T11 + VT0_2 * T12);
    const double dc = (double)(VT1_0 * T10 + VT1_1 * T11 + VT1_2 * T12) + 0.3;

    const double d_denom = da * dc - db * db;
    const double d_denom2inv = 1.0 / ((d_denom * d_denom) + 1e-7);

    float dcov[6] = {0.f};
    float dL_da = 0.0f, dL_db = 0.0f, dL_dc = 0.0f;
    if (d_denom2inv != 0.0) {
        dL_da = (float)(d_denom2inv * (-dc * dc * (double)dconic_x + 2.0 * db * dc * (double)dconic_y - db * db * (double)dconic_z));
        dL_dc = (float)(d_denom2inv * (-da * da * (double)dconic_z + 2.0 * da * db * (double)dconic_y - db * db * (double)dconic_x));
        dL_db = (float)(d_denom2inv * 2.0 * (db * dc * (double)dconic_x - (da * dc + db * db) * (double)dconic_y + da * db * (double)dconic_z));

        dcov[0] = T00 * T00 * dL_da + T00 * T10 * dL_db + T10 * T10 * dL_dc;
        dcov[3] = T01 * T01 * dL_da + T01 * T11 * dL_db + T11 * T11 * dL_dc;
        dcov[5] = T02 * T02 * dL_da + T02 * T12 * dL_db + T12 * T12 * dL_dc;
        dcov[1] = 2.0f * T00 * T01 * dL_da + (T00 * T11 + T01 * T10) * dL_db + 2.0f * T10 * T11 * dL_dc;
        dcov[2] = 2.0f * T00 * T02 * dL_da + (T00 * T12 + T02 * T10) * dL_db + 2.0f * T10 * T12 * dL_dc;
        dcov[4] = 2.0f * T02 * T01 * dL_da + (T01 * T12 + T02 * T11) * dL_db + 2.0f * T11 * T12 * dL_dc;
    }

    const float dL_dT00 = 2.0f * VT0_0 * dL_da + VT1_0 * dL_db;
    const float dL_dT01 = 2.0f * VT0_1 * dL_da + VT1_1 * dL_db;
    const float dL_dT02 = 2.0f * VT0_2 * dL_da + VT1_2 * dL_db;
    const float dL_dT10 = 2.0f * VT1_0 * dL_dc + VT0_0 * dL_db;
    const float dL_dT11 = 2.0f * VT1_1 * dL_dc + VT0_1 * dL_db;
    const float dL_dT12 = 2.0f * VT1_2 * dL_dc + VT0_2 * dL_db;

    const float dL_dJ00 = viewmatrix[0] * dL_dT00 + viewmatrix[4] * dL_dT01 + viewmatrix[8] * dL_dT02;
    const float dL_dJ02 = viewmatrix[2] * dL_dT00 + viewmatrix[6] * dL_dT01 + viewmatrix[10] * dL_dT02;
    const float dL_dJ11 = viewmatrix[1] * dL_dT10 + viewmatrix[5] * dL_dT11 + viewmatrix[9] * dL_dT12;
    const float dL_dJ12 = viewmatrix[2] * dL_dT10 + viewmatrix[6] * dL_dT11 + viewmatrix[10] * dL_dT12;

    const float inv_tz3 = inv_tz2 * inv_tz;
    const float dL_dtx = x_grad_mul * -focal_x * inv_tz2 * dL_dJ02;
    const float dL_dty = y_grad_mul * -focal_y * inv_tz2 * dL_dJ12;
    const float dL_dtz = -focal_x * inv_tz2 * dL_dJ00 - focal_y * inv_tz2 * dL_dJ11
                       + (2.0f * focal_x * tx) * inv_tz3 * dL_dJ02
                       + (2.0f * focal_y * ty) * inv_tz3 * dL_dJ12;

    float gmx = viewmatrix[0] * dL_dtx + viewmatrix[1] * dL_dty + viewmatrix[2] * dL_dtz;
    float gmy = viewmatrix[4] * dL_dtx + viewmatrix[5] * dL_dty + viewmatrix[6] * dL_dtz;
    float gmz = viewmatrix[8] * dL_dtx + viewmatrix[9] * dL_dty + viewmatrix[10] * dL_dtz;

    const float m_hom_w = projmatrix[3] * mx + projmatrix[7] * my + projmatrix[11] * mz + projmatrix[15];
    const float m_w = 1.0f / (m_hom_w + 0.0000001f);
    const float mul1 = (projmatrix[0] * mx + projmatrix[4] * my + projmatrix[8] * mz + projmatrix[12]) * m_w * m_w;
    const float mul2 = (projmatrix[1] * mx + projmatrix[5] * my + projmatrix[9] * mz + projmatrix[13]) * m_w * m_w;
    gmx += (projmatrix[0] * m_w - projmatrix[3] * mul1) * dmean2D_x + (projmatrix[1] * m_w - projmatrix[3] * mul2) * dmean2D_y;
    gmy += (projmatrix[4] * m_w - projmatrix[7] * mul1) * dmean2D_x + (projmatrix[5] * m_w - projmatrix[7] * mul2) * dmean2D_y;
    gmz += (projmatrix[8] * m_w - projmatrix[11] * mul1) * dmean2D_x + (projmatrix[9] * m_w - projmatrix[11] * mul2) * dmean2D_y;

    {
        float drgb0 = clamped[3 * k + 0] ? 0.0f : sum[8];
        float drgb1 = clamped[3 * k + 1] ? 0.0f : sum[9];
        float drgb2 = clamped[3 * k + 2] ? 0.0f : sum[10];

        g_sh0[3 * i + 0] += cSH_C0 * drgb0;
        g_sh0[3 * i + 1] += cSH_C0 * drgb1;
        g_sh0[3 * i + 2] += cSH_C0 * drgb2;

        if (sh_degree > 0) {
            float dx_o = mx - campos[0];
            float dy_o = my - campos[1];
            float dz_o = mz - campos[2];
            float len = sqrtf(dx_o * dx_o + dy_o * dy_o + dz_o * dz_o);
            float x = dx_o / len, y = dy_o / len, z = dz_o / len;

            const float* sh = act_sh + (size_t)k * (size_t)(M_active_stride * 3);
            float* dst_gsh = g_shn + (size_t)i * (size_t)(M_full * 3);

            auto accum_sh = [&](int idx_sh, float basis) {
                dst_gsh[3 * idx_sh + 0] += basis * drgb0;
                dst_gsh[3 * idx_sh + 1] += basis * drgb1;
                dst_gsh[3 * idx_sh + 2] += basis * drgb2;
            };

            accum_sh(0, -cSH_C1 * y);
            accum_sh(1,  cSH_C1 * z);
            accum_sh(2, -cSH_C1 * x);

            float dRGBdx0 = -cSH_C1 * sh[6], dRGBdx1 = -cSH_C1 * sh[7], dRGBdx2 = -cSH_C1 * sh[8];
            float dRGBdy0 = -cSH_C1 * sh[0], dRGBdy1 = -cSH_C1 * sh[1], dRGBdy2 = -cSH_C1 * sh[2];
            float dRGBdz0 =  cSH_C1 * sh[3], dRGBdz1 =  cSH_C1 * sh[4], dRGBdz2 =  cSH_C1 * sh[5];

            if (sh_degree > 1) {
                float xx = x * x, yy = y * y, zz = z * z;
                float xy = x * y, yz = y * z, xz = x * z;
                accum_sh(3, cSH_C2[0] * xy);
                accum_sh(4, cSH_C2[1] * yz);
                accum_sh(5, cSH_C2[2] * (2.f * zz - xx - yy));
                accum_sh(6, cSH_C2[3] * xz);
                accum_sh(7, cSH_C2[4] * (xx - yy));

                #pragma unroll
                for (int ch = 0; ch < 3; ++ch) {
                    float s3 = sh[3 * 3 + ch], s4 = sh[4 * 3 + ch], s5 = sh[5 * 3 + ch], s6 = sh[6 * 3 + ch], s7 = sh[7 * 3 + ch];
                    float gx = cSH_C2[0] * y * s3 + cSH_C2[2] * -2.f * x * s5 + cSH_C2[3] * z * s6 + cSH_C2[4] * 2.f * x * s7;
                    float gy = cSH_C2[0] * x * s3 + cSH_C2[1] * z * s4 + cSH_C2[2] * -2.f * y * s5 + cSH_C2[4] * -2.f * y * s7;
                    float gz = cSH_C2[1] * y * s4 + cSH_C2[2] * 4.f * z * s5 + cSH_C2[3] * x * s6;
                    if (ch == 0) { dRGBdx0 += gx; dRGBdy0 += gy; dRGBdz0 += gz; }
                    else if (ch == 1) { dRGBdx1 += gx; dRGBdy1 += gy; dRGBdz1 += gz; }
                    else { dRGBdx2 += gx; dRGBdy2 += gy; dRGBdz2 += gz; }
                }

                if (sh_degree > 2) {
                    accum_sh(8,  cSH_C3[0] * y * (3.f * xx - yy));
                    accum_sh(9,  cSH_C3[1] * xy * z);
                    accum_sh(10, cSH_C3[2] * y * (4.f * zz - xx - yy));
                    accum_sh(11, cSH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy));
                    accum_sh(12, cSH_C3[4] * x * (4.f * zz - xx - yy));
                    accum_sh(13, cSH_C3[5] * z * (xx - yy));
                    accum_sh(14, cSH_C3[6] * x * (xx - 3.f * yy));

                    #pragma unroll
                    for (int ch = 0; ch < 3; ++ch) {
                        float s8 = sh[8*3+ch], s9 = sh[9*3+ch], s10 = sh[10*3+ch], s11 = sh[11*3+ch];
                        float s12 = sh[12*3+ch], s13 = sh[13*3+ch], s14 = sh[14*3+ch];
                        float gx = cSH_C3[0]*s8*6.f*xy + cSH_C3[1]*s9*yz + cSH_C3[2]*s10*-2.f*xy
                                 + cSH_C3[3]*s11*-6.f*xz + cSH_C3[4]*s12*(-3.f*xx + 4.f*zz - yy)
                                 + cSH_C3[5]*s13*2.f*xz + cSH_C3[6]*s14*3.f*(xx - yy);
                        float gy = cSH_C3[0]*s8*3.f*(xx - yy) + cSH_C3[1]*s9*xz + cSH_C3[2]*s10*(-3.f*yy + 4.f*zz - xx)
                                 + cSH_C3[3]*s11*-6.f*yz + cSH_C3[4]*s12*-2.f*xy
                                 + cSH_C3[5]*s13*-2.f*yz + cSH_C3[6]*s14*-6.f*xy;
                        float gz = cSH_C3[1]*s9*xy + cSH_C3[2]*s10*8.f*yz + cSH_C3[3]*s11*3.f*(2.f*zz - xx - yy)
                                 + cSH_C3[4]*s12*8.f*xz + cSH_C3[5]*s13*(xx - yy);
                        if (ch == 0) { dRGBdx0 += gx; dRGBdy0 += gy; dRGBdz0 += gz; }
                        else if (ch == 1) { dRGBdx1 += gx; dRGBdy1 += gy; dRGBdz1 += gz; }
                        else { dRGBdx2 += gx; dRGBdy2 += gy; dRGBdz2 += gz; }
                    }
                }
            }

            float ddir_x = dRGBdx0 * drgb0 + dRGBdx1 * drgb1 + dRGBdx2 * drgb2;
            float ddir_y = dRGBdy0 * drgb0 + dRGBdy1 * drgb1 + dRGBdy2 * drgb2;
            float ddir_z = dRGBdz0 * drgb0 + dRGBdz1 * drgb1 + dRGBdz2 * drgb2;

            float sum2 = dx_o * dx_o + dy_o * dy_o + dz_o * dz_o;
            float invsum32 = 1.0f / sqrtf(sum2 * sum2 * sum2);
            gmx += ((sum2 - dx_o * dx_o) * ddir_x - dy_o * dx_o * ddir_y - dz_o * dx_o * ddir_z) * invsum32;
            gmy += (-dx_o * dy_o * ddir_x + (sum2 - dy_o * dy_o) * ddir_y - dz_o * dy_o * ddir_z) * invsum32;
            gmz += (-dx_o * dz_o * ddir_x - dy_o * dz_o * ddir_y + (sum2 - dz_o * dz_o) * ddir_z) * invsum32;
        }
    }

    {
        const float sx = act_scales[3 * k + 0];
        const float sy = act_scales[3 * k + 1];
        const float sz = act_scales[3 * k + 2];
        const float r = act_rotations[4 * k + 0];
        const float x = act_rotations[4 * k + 1];
        const float y = act_rotations[4 * k + 2];
        const float z = act_rotations[4 * k + 3];

        const float R00 = 1.f - 2.f * (y * y + z * z), R01 = 2.f * (x * y - r * z),     R02 = 2.f * (x * z + r * y);
        const float R10 = 2.f * (x * y + r * z),       R11 = 1.f - 2.f * (x * x + z * z), R12 = 2.f * (y * z - r * x);
        const float R20 = 2.f * (x * z - r * y),       R21 = 2.f * (y * z + r * x),     R22 = 1.f - 2.f * (x * x + y * y);

        const float sig00 = dcov[0], sig01 = 0.5f * dcov[1], sig02 = 0.5f * dcov[2];
        const float sig11 = dcov[3], sig12 = 0.5f * dcov[4], sig22 = dcov[5];

        float dMt00 = 2.0f * sx * (R00 * sig00 + R10 * sig01 + R20 * sig02);
        float dMt01 = 2.0f * sx * (R00 * sig01 + R10 * sig11 + R20 * sig12);
        float dMt02 = 2.0f * sx * (R00 * sig02 + R10 * sig12 + R20 * sig22);

        float dMt10 = 2.0f * sy * (R01 * sig00 + R11 * sig01 + R21 * sig02);
        float dMt11 = 2.0f * sy * (R01 * sig01 + R11 * sig11 + R21 * sig12);
        float dMt12 = 2.0f * sy * (R01 * sig02 + R11 * sig12 + R21 * sig22);

        float dMt20 = 2.0f * sz * (R02 * sig00 + R12 * sig01 + R22 * sig02);
        float dMt21 = 2.0f * sz * (R02 * sig01 + R12 * sig11 + R22 * sig12);
        float dMt22 = 2.0f * sz * (R02 * sig02 + R12 * sig12 + R22 * sig22);

        const float dsc_x = R00 * dMt00 + R10 * dMt01 + R20 * dMt02;
        const float dsc_y = R01 * dMt10 + R11 * dMt11 + R21 * dMt12;
        const float dsc_z = R02 * dMt20 + R12 * dMt21 + R22 * dMt22;

        g_scales[3 * i + 0] += dsc_x * sx;
        g_scales[3 * i + 1] += dsc_y * sy;
        g_scales[3 * i + 2] += dsc_z * sz;

        dMt00 *= sx; dMt01 *= sx; dMt02 *= sx;
        dMt10 *= sy; dMt11 *= sy; dMt12 *= sy;
        dMt20 *= sz; dMt21 *= sz; dMt22 *= sz;

        const float grx = 2.f * z * (dMt01 - dMt10) + 2.f * y * (dMt20 - dMt02) + 2.f * x * (dMt12 - dMt21);
        const float gry = 2.f * y * (dMt10 + dMt01) + 2.f * z * (dMt20 + dMt02) + 2.f * r * (dMt12 - dMt21) - 4.f * x * (dMt22 + dMt11);
        const float grz = 2.f * x * (dMt10 + dMt01) + 2.f * r * (dMt20 - dMt02) + 2.f * z * (dMt12 + dMt21) - 4.f * y * (dMt22 + dMt00);
        const float grw = 2.f * r * (dMt01 - dMt10) + 2.f * x * (dMt20 + dMt02) + 2.f * y * (dMt12 + dMt21) - 4.f * z * (dMt11 + dMt00);

        const float qx = quats[4 * i + 0], qy = quats[4 * i + 1], qz = quats[4 * i + 2], qw = quats[4 * i + 3];
        const float norm = sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
        if (norm > 1e-12f) {
            const float inv_n = 1.0f / norm;
            const float dot_rg = r * grx + x * gry + y * grz + z * grw;
            g_quats[4 * i + 0] += (grx - dot_rg * r) * inv_n;
            g_quats[4 * i + 1] += (gry - dot_rg * x) * inv_n;
            g_quats[4 * i + 2] += (grz - dot_rg * y) * inv_n;
            g_quats[4 * i + 3] += (grw - dot_rg * z) * inv_n;
        } else {
            const float inv_n = 1.0f / 1e-12f;
            g_quats[4 * i + 0] += grx * inv_n;
            g_quats[4 * i + 1] += gry * inv_n;
            g_quats[4 * i + 2] += grz * inv_n;
            g_quats[4 * i + 3] += grw * inv_n;
        }
    }

    const float dt = t_val - times[i];
    g_means[3 * i + 0] += gmx;
    g_means[3 * i + 1] += gmy;
    g_means[3 * i + 2] += gmz;

    g_vel[3 * i + 0] += dt * gmx;
    g_vel[3 * i + 1] += dt * gmy;
    g_vel[3 * i + 2] += dt * gmz;

    float g_time_acc = -(vel[3 * i + 0] * gmx + vel[3 * i + 1] * gmy + vel[3 * i + 2] * gmz);

    const float sig_op = fast_sigmoid(opacities[i]);
    const float gate = fast_sigmoid(20.0f * marginal_gates[i]);
    const float d_raw = durations[i];
    const float sig_dur = fast_sigmoid(d_raw);
    const float tscale = inf_duration ? expf(d_raw) : (max_duration * (1.0f / 6.0f)) * sig_dur;

    float u = 0.0f, e = 0.0f;
    if (tscale > 1e-30f) {
        u = dt / tscale;
        e = expf(-0.5f * u * u);
    }
    const float temp_op = gate + (1.0f - gate) * e;
    g_opacities[i] += dopacity * sig_op * (1.0f - sig_op) * temp_op;

    const float gt_op = dopacity * sig_op;
    if (gates_req_grad) {
        g_gates[i] += gt_op * (1.0f - e) * 20.0f * gate * (1.0f - gate);
    }
    if (e > 0.0f && tscale > 1e-30f) {
        const float ge = gt_op * (1.0f - gate);
        const float du = -ge * e * u;
        g_time_acc += -du / tscale;
        if (inf_duration) {
            g_durations[i] += -du * u;
        } else {
            g_durations[i] += -du * u * (1.0f - sig_dur);
        }
    }
    g_times[i] += g_time_acc;
}

static PyObject* py_fast_raster_bwd_and_scatter(PyObject*, PyObject* args) {
    int P_active, sh_degree, M_full, R, B, W, H, inf_duration, track_reloc, gates_req_grad;
    float t_val, max_duration, tan_fovx, tan_fovy;
    unsigned long long bg_p, viewmat_p, projmat_p, campos_p;
    unsigned long long geomB_p, binB_p, imgB_p, sampB_p, dL_draw_p;
    unsigned long long active_ids_p, active_radii_p, act_m3d_p, act_sc_p, act_rot_p, act_sh_p;
    unsigned long long opacities_p, gates_p, durations_p, times_p, vel_p, quats_p;
    unsigned long long g_means_p, g_scales_p, g_quats_p, g_op_p, g_sh0_p, g_shn_p, g_times_p, g_dur_p, g_vel_p, g_gates_p;
    unsigned long long reloc_g2d_p, reloc_cnt_p, stream_p;

    if (!PyArg_ParseTuple(
            args, "iiiiiiiiiiffffKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKK",
            &P_active, &sh_degree, &M_full, &R, &B, &W, &H, &inf_duration, &track_reloc, &gates_req_grad,
            &t_val, &max_duration, &tan_fovx, &tan_fovy,
            &bg_p, &viewmat_p, &projmat_p, &campos_p,
            &geomB_p, &binB_p, &imgB_p, &sampB_p, &dL_draw_p,
            &active_ids_p, &active_radii_p, &act_m3d_p, &act_sc_p, &act_rot_p, &act_sh_p,
            &opacities_p, &gates_p, &durations_p, &times_p, &vel_p, &quats_p,
            &g_means_p, &g_scales_p, &g_quats_p, &g_op_p, &g_sh0_p, &g_shn_p, &g_times_p, &g_dur_p, &g_vel_p, &g_gates_p,
            &reloc_g2d_p, &reloc_cnt_p, &stream_p)) {
        return nullptr;
    }

    if (P_active > 0) {
        if (!FastGSLayout::ensure_resolved()) {
            PyErr_SetString(PyExc_RuntimeError, "Failed to resolve FastGS fromChunk symbols");
            return nullptr;
        }
        cudaStream_t stream = (cudaStream_t)stream_p;
        char* g_ptr = (char*)geomB_p;
        char* b_ptr = (char*)binB_p;
        char* i_ptr = (char*)imgB_p;
        char* s_ptr = (char*)sampB_p;
        auto geom = FastGSLayout::fn_geom(g_ptr, (size_t)P_active);
        auto bin = FastGSLayout::fn_bin(b_ptr, (size_t)R);
        auto img = FastGSLayout::fn_img(i_ptr, (size_t)(W * H));
        auto samp = FastGSLayout::fn_samp(s_ptr, (size_t)B);

        if (B > 0) {
            int blocks_b = (B + 3) / 4;
            fast_per_gaussian_render_bwd_kernel<<<blocks_b, 128, 0, stream>>>(
                img.ranges, bin.point_list, W, H, B,
                img.bucket_offsets, samp.bucket_to_tile, samp.T, samp.ar,
                (const float*)bg_p, geom.means2D, geom.conic_opacity, geom.rgb,
                img.accum_alpha, img.n_contrib, img.max_contrib, img.pixel_colors,
                (const float*)dL_draw_p, bin.sorted_occurrence, bin.partials
            );
        }

        int M_act = (sh_degree <= 0) ? 0 : ((sh_degree + 1) * (sh_degree + 1) - 1);
        int M_act_stride = (M_act > 0) ? M_act : 1;
        float focal_x = (float)W / (2.0f * tan_fovx);
        float focal_y = (float)H / (2.0f * tan_fovy);

        int blocks_p = (P_active + 255) / 256;
        fused_reduce_and_scatter_4d_bwd_kernel<<<blocks_p, 256, 0, stream>>>(
            P_active, sh_degree, M_act_stride, M_full, t_val, max_duration,
            inf_duration, track_reloc, gates_req_grad,
            focal_x, focal_y, tan_fovx, tan_fovy,
            geom.point_offsets, bin.partials, geom.clamped, geom.cov3D,
            (const float*)viewmat_p, (const float*)projmat_p, (const float*)campos_p,
            (const int*)active_ids_p, (const int*)active_radii_p,
            (const float*)act_m3d_p, (const float*)act_sc_p, (const float*)act_rot_p, (const float*)act_sh_p,
            (const float*)opacities_p, (const float*)gates_p, (const float*)durations_p, (const float*)times_p,
            (const float*)vel_p, (const float*)quats_p,
            (float*)g_means_p, (float*)g_scales_p, (float*)g_quats_p, (float*)g_op_p,
            (float*)g_sh0_p, (float*)g_shn_p, (float*)g_times_p, (float*)g_dur_p, (float*)g_vel_p, (float*)g_gates_p,
            (float*)reloc_g2d_p, (float*)reloc_cnt_p
        );
    }
    Py_RETURN_NONE;
}

static int* g_pinned_active_count = nullptr;
static cudaEvent_t g_active_count_ev = nullptr;

static PyObject* py_filter_and_gather(PyObject*, PyObject* args) {
    int N, W, H, inf_duration, sh_degree, M_full;
    float jx2, jy2, t_val, max_duration;
    unsigned long long opacities_p, gates_p, durations_p, times_p, means_p, vel_p, scales_p, quats_p, sh0_p, shn_p, viewmat_p, projmat_p;
    unsigned long long temp_items_p, bcounts_p, boffsets_p, dtotal_p;
    unsigned long long out_ids_p, out_means_p, out_op_p, out_scales_p, out_rot_p, out_dc_p, out_sh_p;
    unsigned long long stream_p;

    if (!PyArg_ParseTuple(
            args, "iiiffffiiiKKKKKKKKKKKKKKKKKKKKKKKK",
            &N, &W, &H, &jx2, &jy2, &t_val, &max_duration, &inf_duration, &sh_degree, &M_full,
            &opacities_p, &gates_p, &durations_p, &times_p, &means_p, &vel_p, &scales_p, &quats_p, &sh0_p, &shn_p, &viewmat_p, &projmat_p,
            &temp_items_p, &bcounts_p, &boffsets_p, &dtotal_p,
            &out_ids_p, &out_means_p, &out_op_p, &out_scales_p, &out_rot_p, &out_dc_p, &out_sh_p,
            &stream_p)) {
        return nullptr;
    }

    if (g_pinned_active_count == nullptr) {
        CUDA_CHECK(cudaHostAlloc((void**)&g_pinned_active_count, sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_active_count_ev, cudaEventDisableTiming));
    }

    cudaStream_t stream = (cudaStream_t)stream_p;
    int num_blocks = (N + 255) / 256;
    if (num_blocks > 8192) {
        PyErr_SetString(PyExc_RuntimeError, "N exceeds 2,097,152 Gaussians for single-block scan");
        return nullptr;
    }
    int M_active = (sh_degree <= 0) ? 0 : ((sh_degree + 1) * (sh_degree + 1) - 1);

    filter_pass1_kernel<<<num_blocks, 256, 0, stream>>>(
        N, W, H, jx2, jy2, t_val, max_duration, inf_duration,
        (const float*)opacities_p, (const float*)gates_p, (const float*)durations_p, (const float*)times_p,
        (const float*)means_p, (const float*)vel_p, (const float*)scales_p,
        (const float*)viewmat_p, (const float*)projmat_p,
        (int*)temp_items_p, (int*)bcounts_p
    );

    scan_blocks_8192_kernel<<<1, 1024, 0, stream>>>(
        num_blocks, (const int*)bcounts_p, (int*)boffsets_p, (int*)dtotal_p
    );

    CUDA_CHECK(cudaMemcpyAsync(g_pinned_active_count, (const int*)dtotal_p, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(g_active_count_ev, stream));

    gather_pass2_kernel<<<num_blocks, 256, 0, stream>>>(
        t_val, max_duration, inf_duration, M_active, M_full,
        (const int*)temp_items_p, (const int*)bcounts_p, (const int*)boffsets_p,
        (const float*)opacities_p, (const float*)gates_p, (const float*)durations_p, (const float*)times_p,
        (const float*)means_p, (const float*)vel_p, (const float*)scales_p, (const float*)quats_p,
        (const float*)sh0_p, (const float*)shn_p,
        (int*)out_ids_p, (float*)out_means_p, (float*)out_op_p, (float*)out_scales_p,
        (float*)out_rot_p, (float*)out_dc_p, (float*)out_sh_p
    );

    CUDA_CHECK(cudaEventSynchronize(g_active_count_ev));
    return PyLong_FromLong(*g_pinned_active_count);
}

static PyObject* py_scatter_active_bwd(PyObject*, PyObject* args) {
    int P_active, sh_degree, M_full, inf_duration, track_reloc, gates_req_grad;
    float t_val, max_duration;
    unsigned long long active_ids_p, active_radii_p, active_scales_p;
    unsigned long long opacities_p, gates_p, durations_p, times_p, vel_p, quats_p;
    unsigned long long d_m3d_p, d_m2d_p, d_op_p, d_dc_p, d_sh_p, d_sc_p, d_rot_p;
    unsigned long long g_means_p, g_scales_p, g_quats_p, g_op_p, g_sh0_p, g_shn_p, g_times_p, g_dur_p, g_vel_p, g_gates_p;
    unsigned long long reloc_g2d_p, reloc_cnt_p, stream_p;

    if (!PyArg_ParseTuple(
            args, "iiiffiiiKKKKKKKKKKKKKKKKKKKKKKKKKKKKK",
            &P_active, &sh_degree, &M_full, &t_val, &max_duration, &inf_duration, &track_reloc, &gates_req_grad,
            &active_ids_p, &active_radii_p, &active_scales_p,
            &opacities_p, &gates_p, &durations_p, &times_p, &vel_p, &quats_p,
            &d_m3d_p, &d_m2d_p, &d_op_p, &d_dc_p, &d_sh_p, &d_sc_p, &d_rot_p,
            &g_means_p, &g_scales_p, &g_quats_p, &g_op_p, &g_sh0_p, &g_shn_p, &g_times_p, &g_dur_p, &g_vel_p, &g_gates_p,
            &reloc_g2d_p, &reloc_cnt_p, &stream_p)) {
        return nullptr;
    }

    if (P_active > 0) {
        int M_active = (sh_degree <= 0) ? 0 : ((sh_degree + 1) * (sh_degree + 1) - 1);
        int blocks = (P_active + 255) / 256;
        scatter_active_bwd_kernel<<<blocks, 256, 0, (cudaStream_t)stream_p>>>(
            P_active, M_active, M_full, t_val, max_duration, inf_duration, track_reloc, gates_req_grad,
            (const int*)active_ids_p, (const int*)active_radii_p, (const float*)active_scales_p,
            (const float*)opacities_p, (const float*)gates_p, (const float*)durations_p, (const float*)times_p,
            (const float*)vel_p, (const float*)quats_p,
            (const float*)d_m3d_p, (const float*)d_m2d_p, (const float*)d_op_p, (const float*)d_dc_p,
            (const float*)d_sh_p, (const float*)d_sc_p, (const float*)d_rot_p,
            (float*)g_means_p, (float*)g_scales_p, (float*)g_quats_p, (float*)g_op_p,
            (float*)g_sh0_p, (float*)g_shn_p, (float*)g_times_p, (float*)g_dur_p, (float*)g_vel_p, (float*)g_gates_p,
            (float*)reloc_g2d_p, (float*)reloc_cnt_p
        );
    }
    Py_RETURN_NONE;
}

static PyObject* py_fused_adam_9params(PyObject*, PyObject* args) {
    int N, inf_duration, gates_req_grad;
    float t_val, max_duration, w_reg_op, w_reg_scale, w_gate, b1, b2, inv_bc2_sqrt, eps;
    Adam9Args a;
    unsigned long long pm, gm, mm, vm, ps, gs, ms, vs, pq, gq, mq, vq, po, go, mo, vo;
    unsigned long long psh, gsh, msh, vsh, pt, gt, mt, vt, pd, gd, md, vd, pv, gv, mv, vv, pg, gg, mg, vg;
    unsigned long long stream_p;

    if (!PyArg_ParseTuple(
            args, "iffiiffffffffffffffffKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKK",
            &N, &t_val, &max_duration, &inf_duration, &gates_req_grad,
            &w_reg_op, &w_reg_scale, &w_gate, &b1, &b2, &inv_bc2_sqrt, &eps,
            &a.ss_means, &a.ss_scales, &a.ss_quats, &a.ss_op, &a.ss_sh0, &a.ss_times, &a.ss_dur, &a.ss_vel, &a.ss_gates,
            &pm, &gm, &mm, &vm,
            &ps, &gs, &ms, &vs,
            &pq, &gq, &mq, &vq,
            &po, &go, &mo, &vo,
            &psh, &gsh, &msh, &vsh,
            &pt, &gt, &mt, &vt,
            &pd, &gd, &md, &vd,
            &pv, &gv, &mv, &vv,
            &pg, &gg, &mg, &vg,
            &stream_p)) {
        return nullptr;
    }

    a.p_means = (float*)pm; a.g_means = (float*)gm; a.m_means = (float*)mm; a.v_means = (float*)vm;
    a.p_scales = (float*)ps; a.g_scales = (float*)gs; a.m_scales = (float*)ms; a.v_scales = (float*)vs;
    a.p_quats = (float*)pq; a.g_quats = (float*)gq; a.m_quats = (float*)mq; a.v_quats = (float*)vq;
    a.p_op = (float*)po; a.g_op = (float*)go; a.m_op = (float*)mo; a.v_op = (float*)vo;
    a.p_sh0 = (float*)psh; a.g_sh0 = (float*)gsh; a.m_sh0 = (float*)msh; a.v_sh0 = (float*)vsh;
    a.p_times = (float*)pt; a.g_times = (float*)gt; a.m_times = (float*)mt; a.v_times = (float*)vt;
    a.p_dur = (float*)pd; a.g_dur = (float*)gd; a.m_dur = (float*)md; a.v_dur = (float*)vd;
    a.p_vel = (float*)pv; a.g_vel = (float*)gv; a.m_vel = (float*)mv; a.v_vel = (float*)vv;
    a.p_gates = (float*)pg; a.g_gates = (float*)gg; a.m_gates = (float*)mg; a.v_gates = (float*)vg;

    int blocks = (N + 255) / 256;
    fused_adam_9params_kernel<<<blocks, 256, 0, (cudaStream_t)stream_p>>>(
        N, t_val, max_duration, inf_duration, gates_req_grad,
        w_reg_op, w_reg_scale, w_gate, b1, b2, inv_bc2_sqrt, eps, a
    );
    Py_RETURN_NONE;
}

static PyObject* py_fused_adam_shn(PyObject*, PyObject* args) {
    unsigned long long total_elems, p_p, g_p, m_p, v_p, stream_p;
    float inv_cnt, ss, b1, b2, inv_bc2, eps;
    if (!PyArg_ParseTuple(args, "KffffffKKKKK",
                          &total_elems, &inv_cnt, &ss, &b1, &b2, &inv_bc2, &eps,
                          &p_p, &g_p, &m_p, &v_p, &stream_p)) {
        return nullptr;
    }
    int blocks = (int)((total_elems + 255) / 256);
    fused_adam_shn_kernel<<<blocks, 256, 0, (cudaStream_t)stream_p>>>(
        (size_t)total_elems, inv_cnt, ss, b1, b2, inv_bc2, eps,
        (float*)p_p, (float*)g_p, (float*)m_p, (float*)v_p
    );
    Py_RETURN_NONE;
}

static PyObject* py_cc_gt_ssim_l1(PyObject*, PyObject* args) {
    int H, W, use_cc, prep_lpips, write_ssim_map;
    float w_l1, w_ssim;
    unsigned long long raw_p, gt_u8_p, cc_M_p, cc_b_p, l_mul_p, l_add_p;
    unsigned long long pred_p, gt_p, lpips_in_p;
    unsigned long long ssim_map_p, dm_mu_p, dm_s1_p, dm_s12_p, dL_dpred_p, stream_p;

    if (!PyArg_ParseTuple(
            args, "iiiiiffKKKKKKKKKKKKKKK",
            &H, &W, &use_cc, &prep_lpips, &write_ssim_map, &w_l1, &w_ssim,
            &raw_p, &gt_u8_p, &cc_M_p, &cc_b_p, &l_mul_p, &l_add_p,
            &pred_p, &gt_p, &lpips_in_p,
            &ssim_map_p, &dm_mu_p, &dm_s1_p, &dm_s12_p, &dL_dpred_p, &stream_p)) {
        return nullptr;
    }

    cudaStream_t stream = (cudaStream_t)stream_p;
    int HW = H * W;
    cc_gt_prep_kernel<<<(HW + 255) / 256, 256, 0, stream>>>(
        H, W, use_cc, prep_lpips,
        (const float*)raw_p, (const uint8_t*)gt_u8_p,
        (const float*)cc_M_p, (const float*)cc_b_p,
        (const float*)l_mul_p, (const float*)l_add_p,
        (float*)pred_p, (float*)gt_p, (__half*)lpips_in_p
    );

    dim3 grid((W + 15) / 16, (H + 15) / 16, 3);
    dim3 block(16, 16, 1);
    ssim_3ch_fwd_kernel<<<grid, block, 0, stream>>>(
        H, W, write_ssim_map,
        (const float*)pred_p, (const float*)gt_p,
        (float*)ssim_map_p, (float*)dm_mu_p, (float*)dm_s1_p, (float*)dm_s12_p
    );

    float ssim_valid_chain = -w_ssim / (3.0f * (float)(H - 10) * (float)(W - 10));
    float l1_elem_scale = w_l1 / (3.0f * (float)HW);
    ssim_l1_3ch_bwd_kernel<<<grid, block, 0, stream>>>(
        H, W, ssim_valid_chain, l1_elem_scale,
        (const float*)pred_p, (const float*)gt_p,
        (const float*)dm_mu_p, (const float*)dm_s1_p, (const float*)dm_s12_p,
        (float*)dL_dpred_p
    );
    Py_RETURN_NONE;
}

static PyObject* py_cc_bwd(PyObject*, PyObject* args) {
    int HW, use_cc;
    unsigned long long raw_p, dL_dpred_p, cc_M_p, dL_draw_p, partials_p, out_dM_db_p, stream_p;
    if (!PyArg_ParseTuple(args, "iiKKKKKKK",
                          &HW, &use_cc, &raw_p, &dL_dpred_p, &cc_M_p,
                          &dL_draw_p, &partials_p, &out_dM_db_p, &stream_p)) {
        return nullptr;
    }
    cudaStream_t stream = (cudaStream_t)stream_p;
    int num_blocks = (HW + 255) / 256;
    cc_bwd_stage1_kernel<<<num_blocks, 256, 0, stream>>>(
        HW, use_cc, (const float*)raw_p, (const float*)dL_dpred_p,
        (const float*)cc_M_p, (float*)dL_draw_p, (float*)partials_p
    );
    if (use_cc) {
        cc_bwd_stage2_kernel<<<12, 256, 0, stream>>>(
            num_blocks, (const float*)partials_p, (float*)out_dM_db_p
        );
    }
    Py_RETURN_NONE;
}

static PyObject* py_cc_prep_eff(PyObject*, PyObject* args) {
    int cam_id, num_ref;
    unsigned long long ref_ids_p, cc_params_p, eff_M_p, eff_b_p, stream_p;
    if (!PyArg_ParseTuple(args, "iiKKKKK",
                          &cam_id, &num_ref, &ref_ids_p, &cc_params_p, &eff_M_p, &eff_b_p, &stream_p)) {
        return nullptr;
    }
    cc_prep_eff_kernel<<<1, 32, 0, (cudaStream_t)stream_p>>>(
        cam_id, num_ref, (const int*)ref_ids_p, (const float*)cc_params_p,
        (float*)eff_M_p, (float*)eff_b_p
    );
    Py_RETURN_NONE;
}

static PyObject* py_fused_cc_adam(PyObject*, PyObject* args) {
    int num_cams, use_cc_grad, cam_id, num_ref;
    unsigned long long is_ref_p, dM_db_p, cc_p, cc_m_p, cc_v_p, stream_p;
    float two_w_cc, ss, b1, b2, inv_bc2, eps;
    if (!PyArg_ParseTuple(args, "iiiiKKffffffKKKK",
                          &num_cams, &use_cc_grad, &cam_id, &num_ref,
                          &is_ref_p, &dM_db_p,
                          &two_w_cc, &ss, &b1, &b2, &inv_bc2, &eps,
                          &cc_p, &cc_m_p, &cc_v_p, &stream_p)) {
        return nullptr;
    }
    int blocks = (num_cams * 12 + 255) / 256;
    fused_cc_adam_kernel<<<blocks, 256, 0, (cudaStream_t)stream_p>>>(
        num_cams, use_cc_grad, cam_id, num_ref,
        (const uint8_t*)is_ref_p, (const float*)dM_db_p,
        two_w_cc, ss, b1, b2, inv_bc2, eps,
        (float*)cc_p, (float*)cc_m_p, (float*)cc_v_p
    );
    Py_RETURN_NONE;
}

static PyObject* py_lpips_head_layer(PyObject*, PyObject* args) {
    int C, HW, need_loss;
    float lpips_weight, loss_scale;
    unsigned long long f0_p, f1_p, lin_w_p, grad_f0_p, loss_acc_p, stream_p;
    if (!PyArg_ParseTuple(args, "iiffiKKKKKK",
                          &C, &HW, &lpips_weight, &loss_scale, &need_loss,
                          &f0_p, &f1_p, &lin_w_p, &grad_f0_p, &loss_acc_p, &stream_p)) {
        return nullptr;
    }
    cudaStream_t stream = (cudaStream_t)stream_p;
    int blocks = (HW + 7) / 8;
    float scaled_w = (loss_scale * lpips_weight) / (float)HW;
    float unscaled_w = lpips_weight / (float)HW;

    switch (C) {
        case 64:
            lpips_head_warp_fp16_kernel<2><<<blocks, 256, 0, stream>>>(
                HW, scaled_w, unscaled_w, need_loss, (const __half*)f0_p, (const __half*)f1_p,
                (const float*)lin_w_p, (__half*)grad_f0_p, (float*)loss_acc_p);
            break;
        case 192:
            lpips_head_warp_fp16_kernel<6><<<blocks, 256, 0, stream>>>(
                HW, scaled_w, unscaled_w, need_loss, (const __half*)f0_p, (const __half*)f1_p,
                (const float*)lin_w_p, (__half*)grad_f0_p, (float*)loss_acc_p);
            break;
        case 256:
            lpips_head_warp_fp16_kernel<8><<<blocks, 256, 0, stream>>>(
                HW, scaled_w, unscaled_w, need_loss, (const __half*)f0_p, (const __half*)f1_p,
                (const float*)lin_w_p, (__half*)grad_f0_p, (float*)loss_acc_p);
            break;
        case 384:
            lpips_head_warp_fp16_kernel<12><<<blocks, 256, 0, stream>>>(
                HW, scaled_w, unscaled_w, need_loss, (const __half*)f0_p, (const __half*)f1_p,
                (const float*)lin_w_p, (__half*)grad_f0_p, (float*)loss_acc_p);
            break;
        default:
            PyErr_SetString(PyExc_ValueError, "Unsupported LPIPS channel count");
            return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_lpips_relu_only(PyObject*, PyObject* args) {
    int N;
    unsigned long long y_p, gh_p, dz_p, stream_p;
    if (!PyArg_ParseTuple(args, "iKKKK", &N, &y_p, &gh_p, &dz_p, &stream_p)) return nullptr;
    apply_relu_only_fp16_kernel<<<(N + 255) / 256, 256, 0, (cudaStream_t)stream_p>>>(
        N, (const __half*)y_p, (const __half*)gh_p, (__half*)dz_p);
    Py_RETURN_NONE;
}

static PyObject* py_lpips_col2im_s1(PyObject*, PyObject* args) {
    int radius, C_in, H, W, apply_relu_add;
    unsigned long long patches_p, y_p, gh_p, out_p, stream_p;
    if (!PyArg_ParseTuple(args, "iiiiiKKKKK",
                          &radius, &C_in, &H, &W, &apply_relu_add,
                          &patches_p, &y_p, &gh_p, &out_p, &stream_p)) {
        return nullptr;
    }
    int total = C_in * H * W;
    int blocks = (total + 255) / 256;
    cudaStream_t stream = (cudaStream_t)stream_p;
    if (radius == 1) {
        col2im_s1_fp16_kernel<1><<<blocks, 256, 0, stream>>>(
            C_in, H, W, apply_relu_add, (const __half*)patches_p,
            (const __half*)y_p, (const __half*)gh_p, (__half*)out_p);
    } else if (radius == 2) {
        col2im_s1_fp16_kernel<2><<<blocks, 256, 0, stream>>>(
            C_in, H, W, apply_relu_add, (const __half*)patches_p,
            (const __half*)y_p, (const __half*)gh_p, (__half*)out_p);
    } else {
        PyErr_SetString(PyExc_ValueError, "Unsupported col2im_s1 radius");
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_lpips_maxpool_bwd(PyObject*, PyObject* args) {
    int C, H_in, W_in, H_out, W_out;
    unsigned long long dp_p, idx_p, y_p, gh_p, dz_p, stream_p;
    if (!PyArg_ParseTuple(args, "iiiiiKKKKKK",
                          &C, &H_in, &W_in, &H_out, &W_out,
                          &dp_p, &idx_p, &y_p, &gh_p, &dz_p, &stream_p)) {
        return nullptr;
    }
    int total = C * H_in * W_in;
    maxpool_3x3_s2_bwd_relu_add_fp16_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream_p>>>(
        C, H_in, W_in, H_out, W_out,
        (const __half*)dp_p, (const int64_t*)idx_p,
        (const __half*)y_p, (const __half*)gh_p, (__half*)dz_p);
    Py_RETURN_NONE;
}

static PyObject* py_lpips_conv1_col2im(PyObject*, PyObject* args) {
    int H, W, OH, OW;
    float inv_loss_scale;
    unsigned long long patches_p, pred_p, l_mul_p, dL_dpred_p, stream_p;
    if (!PyArg_ParseTuple(args, "iiiifKKKKK",
                          &H, &W, &OH, &OW, &inv_loss_scale,
                          &patches_p, &pred_p, &l_mul_p, &dL_dpred_p, &stream_p)) {
        return nullptr;
    }
    dim3 grid((W + 15) / 16, (H + 15) / 16, 1);
    dim3 block(16, 16, 1);
    col2im_11x11_s4_accum_fp16_kernel<<<grid, block, 0, (cudaStream_t)stream_p>>>(
        H, W, OH, OW, inv_loss_scale, (const __half*)patches_p,
        (const float*)pred_p, (const float*)l_mul_p, (float*)dL_dpred_p
    );
    Py_RETURN_NONE;
}

// Prefetcher Capsule Wrappers
static void prefetcher_capsule_destructor(PyObject* cap) {
    auto* pf = (AsyncPrefetcher*)PyCapsule_GetPointer(cap, "AsyncPrefetcher");
    delete pf;
}

static PyObject* py_prefetcher_create(PyObject*, PyObject* args) {
    const char* filename;
    unsigned long long mmap_base_p, base_file_off, stride_f, stride_c, img_bytes;
    int num_frames, num_cams, total_steps, allow_nearest_cold;
    unsigned long long frames_arr_p, cams_arr_p;
    PyObject* gpu_ptrs_list;

    if (!PyArg_ParseTuple(args, "sKKKKKiiiiKKO",
                          &filename, &mmap_base_p, &base_file_off, &stride_f, &stride_c, &img_bytes,
                          &num_frames, &num_cams, &total_steps, &allow_nearest_cold,
                          &frames_arr_p, &cams_arr_p, &gpu_ptrs_list)) {
        return nullptr;
    }
    if (!PyList_Check(gpu_ptrs_list) || PyList_Size(gpu_ptrs_list) != AsyncPrefetcher::RING) {
        PyErr_SetString(PyExc_ValueError, "gpu_ptrs_list must be a list of 8 pointers");
        return nullptr;
    }
    uint8_t* gpu_ptrs[AsyncPrefetcher::RING];
    for (int i = 0; i < AsyncPrefetcher::RING; ++i) {
        gpu_ptrs[i] = (uint8_t*)PyLong_AsUnsignedLongLong(PyList_GetItem(gpu_ptrs_list, i));
    }

    auto* pf = new AsyncPrefetcher();
    if (!pf->init(filename, (const uint8_t*)mmap_base_p, (size_t)base_file_off,
                  (size_t)stride_f, (size_t)stride_c, (size_t)img_bytes,
                  num_frames, num_cams, total_steps, allow_nearest_cold,
                  (int*)frames_arr_p, (const int*)cams_arr_p, gpu_ptrs)) {
        delete pf;
        PyErr_SetString(PyExc_RuntimeError, "Failed to initialize AsyncPrefetcher");
        return nullptr;
    }
    return PyCapsule_New(pf, "AsyncPrefetcher", prefetcher_capsule_destructor);
}

static PyObject* py_prefetcher_wait(PyObject*, PyObject* args) {
    PyObject* cap;
    int step;
    unsigned long long stream_p;
    if (!PyArg_ParseTuple(args, "OiK", &cap, &step, &stream_p)) return nullptr;
    auto* pf = (AsyncPrefetcher*)PyCapsule_GetPointer(cap, "AsyncPrefetcher");
    if (!pf) return nullptr;
    int slot = pf->wait_step(step, (cudaStream_t)stream_p);
    return PyLong_FromLong(slot);
}

static PyObject* py_prefetcher_consumed(PyObject*, PyObject* args) {
    PyObject* cap;
    int step;
    unsigned long long stream_p;
    if (!PyArg_ParseTuple(args, "OiK", &cap, &step, &stream_p)) return nullptr;
    auto* pf = (AsyncPrefetcher*)PyCapsule_GetPointer(cap, "AsyncPrefetcher");
    if (!pf) return nullptr;
    pf->mark_consumed(step, (cudaStream_t)stream_p);
    Py_RETURN_NONE;
}

static PyObject* py_prefetcher_stats(PyObject*, PyObject* args) {
    PyObject* cap;
    if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
    auto* pf = (AsyncPrefetcher*)PyCapsule_GetPointer(cap, "AsyncPrefetcher");
    if (!pf) return nullptr;
    int now_res = 0;
    int tot = pf->num_frames_ * pf->num_cams_;
    for (int i = 0; i < tot; ++i) {
        if (pf->resident_[i].load(std::memory_order_relaxed)) now_res++;
    }
    return Py_BuildValue("(iiidd)", pf->initial_resident_, now_res, tot,
                         pf->seed_io_sec_, pf->io_wait_sec_.load(std::memory_order_relaxed));
}

static PyObject* py_prefetcher_shutdown(PyObject*, PyObject* args) {
    PyObject* cap;
    if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
    auto* pf = (AsyncPrefetcher*)PyCapsule_GetPointer(cap, "AsyncPrefetcher");
    if (!pf) return nullptr;
    pf->shutdown();
    Py_RETURN_NONE;
}

static PyMethodDef FtgsExtMethods[] = {
    {"filter_and_gather", py_filter_and_gather, METH_VARARGS, "Filter active 4D Gaussians and gather raster inputs"},
    {"scatter_active_bwd", py_scatter_active_bwd, METH_VARARGS, "Scatter active raster gradients to 4D Gaussian grads"},
    {"fused_adam_9params", py_fused_adam_9params, METH_VARARGS, "Fused 9-param Adam + analytical regularization"},
    {"fused_adam_shn", py_fused_adam_shn, METH_VARARGS, "Fused sh_n Adam with window scaling and sparse zeroing"},
    {"cc_gt_ssim_l1", py_cc_gt_ssim_l1, METH_VARARGS, "Fused CC + GT + valid SSIM + L1 forward and backward"},
    {"cc_bwd", py_cc_bwd, METH_VARARGS, "Fused ColorCorrector + clamp backward with deterministic reduction"},
    {"cc_prep_eff", py_cc_prep_eff, METH_VARARGS, "Compute effective 3x3 CC matrix and bias on GPU"},
    {"fused_cc_adam", py_fused_cc_adam, METH_VARARGS, "Fused ColorCorrectors regularization + Adam update"},
    {"lpips_head_layer", py_lpips_head_layer, METH_VARARGS, "Warp-fused FP16 LPIPS L2-norm + weighted diff fwd & bwd"},
    {"lpips_relu_only", py_lpips_relu_only, METH_VARARGS, "ReLU mask for top LPIPS layer"},
    {"lpips_col2im_s1", py_lpips_col2im_s1, METH_VARARGS, "Deterministic stride-1 col2im + optional ReLU & head grad add"},
    {"lpips_maxpool_bwd", py_lpips_maxpool_bwd, METH_VARARGS, "Deterministic 3x3 s2 maxpool backward + ReLU & head grad add"},
    {"lpips_conv1_col2im", py_lpips_conv1_col2im, METH_VARARGS, "Deterministic zero-atomic AlexNet conv1 stride-4 col2im"},
    {"prefetcher_create", py_prefetcher_create, METH_VARARGS, "Create C++ async disk elevator + H2D ring prefetcher"},
    {"prefetcher_wait", py_prefetcher_wait, METH_VARARGS, "Wait on GPU stream for prefetched frame"},
    {"prefetcher_consumed", py_prefetcher_consumed, METH_VARARGS, "Mark ring slot consumed on GPU stream"},
    {"prefetcher_stats", py_prefetcher_stats, METH_VARARGS, "Return (initial_resident, total_views, io_wait_sec)"},
    {"prefetcher_shutdown", py_prefetcher_shutdown, METH_VARARGS, "Stop background prefetcher threads cleanly"},
    {"compute_relocation", py_compute_relocation, METH_VARARGS, "MCMC relocation opacity and scale update"},
    {"fast_raster_bwd_and_scatter", py_fast_raster_bwd_and_scatter, METH_VARARGS, "Zero-memset 4-warp FastGS backward + fused 4D scatter"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef FtgsExtModule = {
    PyModuleDef_HEAD_INIT,
    "_ftgs_ext",
    "Fused CUDA kernels and async I/O prefetcher for FreeTimeGS++",
    -1,
    FtgsExtMethods
};

PyMODINIT_FUNC PyInit__ftgs_ext(void) {
    return PyModule_Create(&FtgsExtModule);
}
