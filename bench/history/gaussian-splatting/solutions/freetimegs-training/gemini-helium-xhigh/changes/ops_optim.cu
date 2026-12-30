// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

struct AdamTaskC {
    float* p;
    float* g;
    float* m;
    float* v;
    int64_t n;
    float step_size;
    float eps_bc2;
};

constexpr int MAX_ADAM_TASKS_C = 16;
struct AdamArgsC {
    AdamTaskC tasks[MAX_ADAM_TASKS_C];
    int num_tasks;
    float b1;
    float b2;
    float ob1;
    float ob2;
    bool zero_grad;
};

__global__ void fused_multi_adam_k(AdamArgsC args) {
    int bid = blockIdx.x;
    int base = 0;
    for (int t = 0; t < args.num_tasks; ++t) {
        const AdamTaskC task = args.tasks[t];
        int64_t n4 = task.n >> 2;
        int nblocks = int((n4 + blockDim.x - 1) / blockDim.x);
        if (task.n > 0 && nblocks == 0) nblocks = 1;
        if (bid < base + nblocks) {
            int local_bid = bid - base;
            int64_t i4 = int64_t(local_bid) * blockDim.x + threadIdx.x;
            if (i4 < n4) {
                float4 pv = reinterpret_cast<float4*>(task.p)[i4];
                float4 gv = reinterpret_cast<float4*>(task.g)[i4];
                float4 mv = reinterpret_cast<float4*>(task.m)[i4];
                float4 vv = reinterpret_cast<float4*>(task.v)[i4];
                float b1 = args.b1, b2 = args.b2, ob1 = args.ob1, ob2 = args.ob2;
                float ss = task.step_size, eps = task.eps_bc2;
                mv.x = b1 * mv.x + ob1 * gv.x; vv.x = b2 * vv.x + ob2 * gv.x * gv.x;
                mv.y = b1 * mv.y + ob1 * gv.y; vv.y = b2 * vv.y + ob2 * gv.y * gv.y;
                mv.z = b1 * mv.z + ob1 * gv.z; vv.z = b2 * vv.z + ob2 * gv.z * gv.z;
                mv.w = b1 * mv.w + ob1 * gv.w; vv.w = b2 * vv.w + ob2 * gv.w * gv.w;
                pv.x -= ss * mv.x / (sqrtf(vv.x) + eps);
                pv.y -= ss * mv.y / (sqrtf(vv.y) + eps);
                pv.z -= ss * mv.z / (sqrtf(vv.z) + eps);
                pv.w -= ss * mv.w / (sqrtf(vv.w) + eps);
                reinterpret_cast<float4*>(task.p)[i4] = pv;
                reinterpret_cast<float4*>(task.m)[i4] = mv;
                reinterpret_cast<float4*>(task.v)[i4] = vv;
                if (args.zero_grad) {
                    reinterpret_cast<float4*>(task.g)[i4] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            if (local_bid == nblocks - 1) {
                int64_t tail_idx = n4 * 4 + threadIdx.x;
                if (tail_idx < task.n) {
                    float p = task.p[tail_idx], g = task.g[tail_idx];
                    float m = args.b1 * task.m[tail_idx] + args.ob1 * g;
                    float v = args.b2 * task.v[tail_idx] + args.ob2 * g * g;
                    task.p[tail_idx] = p - task.step_size * m / (sqrtf(v) + task.eps_bc2);
                    task.m[tail_idx] = m;
                    task.v[tail_idx] = v;
                    if (args.zero_grad) task.g[tail_idx] = 0.f;
                }
            }
            return;
        }
        base += nblocks;
    }
}

__global__ void sparse_adam_sh_k(
    int N, int M, int active_m,
    float* __restrict__ p, float* __restrict__ g,
    float* __restrict__ m, float* __restrict__ v,
    const int* __restrict__ radii,
    float b1, float b2, float ob1, float ob2,
    float step_size, float eps_bc2, bool zero_grad
) {
    int total = N * active_m;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int row = idx / active_m;
    int col = idx - row * active_m;
    if (radii[row] <= 0) return;
    int64_t off = int64_t(row) * M + col;
    float gv = g[off];
    float mv = b1 * m[off] + ob1 * gv;
    float vv = b2 * v[off] + ob2 * gv * gv;
    p[off] -= step_size * mv / (sqrtf(vv) + eps_bc2);
    m[off] = mv;
    v[off] = vv;
    if (zero_grad) g[off] = 0.f;
}

__global__ void compute_relocation_k(
    int N,
    const float* __restrict__ opacities,
    const float* __restrict__ scales,
    const int* __restrict__ ratios,
    const float* __restrict__ binoms,
    int n_max,
    float* __restrict__ new_opacities,
    float* __restrict__ new_scales
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    int n_idx = ratios[idx];
    if (n_idx < 1) n_idx = 1;
    if (n_idx > n_max) n_idx = n_max;
    float op = opacities[idx];
    float new_op = 1.0f - powf(1.0f - op, 1.0f / float(n_idx));
    new_opacities[idx] = new_op;
    float denom_sum = 0.0f;
    for (int i = 1; i <= n_idx; ++i) {
        float term_p = new_op;
        for (int k = 0; k <= (i - 1); ++k) {
            float bin_coeff = binoms[(i - 1) * n_max + k];
            float sgn = (k & 1) ? -1.0f : 1.0f;
            denom_sum += bin_coeff * (sgn * rsqrtf(float(k + 1))) * term_p;
            term_p *= new_op;
        }
    }
    float coeff = op / denom_sum;
    int i3 = idx * 3;
    new_scales[i3 + 0] = coeff * scales[i3 + 0];
    new_scales[i3 + 1] = coeff * scales[i3 + 1];
    new_scales[i3 + 2] = coeff * scales[i3 + 2];
}

extern "C" {

void launch_compute_relocation(
    cudaStream_t stream, int N,
    const float* opacities, const float* scales, const int* ratios,
    const float* binoms, int n_max,
    float* new_opacities, float* new_scales
) {
    if (N <= 0) return;
    compute_relocation_k<<<(N + 255) / 256, 256, 0, stream>>>(
        N, opacities, scales, ratios, binoms, n_max, new_opacities, new_scales
    );
}

void launch_fused_multi_adam(
    cudaStream_t stream, int num_tasks,
    float** ps, float** gs, float** ms, float** vs,
    const int64_t* ns, const float* sss, const float* epss,
    float b1, float b2, bool zero_grad
) {
    AdamArgsC args;
    args.num_tasks = num_tasks;
    args.b1 = b1; args.b2 = b2;
    args.ob1 = 1.0f - b1; args.ob2 = 1.0f - b2;
    args.zero_grad = zero_grad;
    int total_blocks = 0;
    for (int i = 0; i < num_tasks; ++i) {
        args.tasks[i] = AdamTaskC{ps[i], gs[i], ms[i], vs[i], ns[i], sss[i], epss[i]};
        int64_t n4 = ns[i] >> 2;
        int nb = int((n4 + 255) / 256);
        if (ns[i] > 0 && nb == 0) nb = 1;
        total_blocks += nb;
    }
    if (total_blocks > 0) fused_multi_adam_k<<<total_blocks, 256, 0, stream>>>(args);
}

void launch_sparse_adam_sh(
    cudaStream_t stream, int N, int M, int active_m,
    float* p, float* g, float* m, float* v, const int* radii,
    float b1, float b2, float step_size, float eps_bc2, bool zero_grad
) {
    int total = N * active_m;
    if (total <= 0) return;
    sparse_adam_sh_k<<<(total + 255) / 256, 256, 0, stream>>>(
        N, M, active_m, p, g, m, v, radii, b1, b2, 1.0f - b1, 1.0f - b2, step_size, eps_bc2, zero_grad
    );
}

} // extern "C"
