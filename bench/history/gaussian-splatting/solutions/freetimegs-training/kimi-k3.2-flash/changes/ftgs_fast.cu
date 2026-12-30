// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include <torch/library.h>
#include <ATen/core/Tensor.h>
#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <vector>

namespace {

struct CCRegMeta {
    const float* p[64];
    float* gp[64];
    int32_t off[65];
    int n;
    int total;
};

__global__ void cc_reg_fwd_kernel(CCRegMeta m, float* out) {
    __shared__ float sdata[128];
    float v = 0.0f;
    for (int idx = threadIdx.x; idx < m.total; idx += blockDim.x) {
        int lo = 0, hi = m.n;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (m.off[mid + 1] <= idx) lo = mid + 1;
            else hi = mid;
        }
        const int local = idx - m.off[lo];
        const float x = m.p[lo][local];
        v += x * x;
    }
    sdata[threadIdx.x] = v;
    __syncthreads();
    #pragma unroll
    for (int s = 64; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = sdata[0];
}

__global__ void cc_reg_bwd_kernel(CCRegMeta m, const float* dout) {
    const float d = *dout;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m.total) return;
    int lo = 0, hi = m.n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (m.off[mid + 1] <= idx) lo = mid + 1;
        else hi = mid;
    }
    const int local = idx - m.off[lo];
    m.gp[lo][local] = 2.0f * d * m.p[lo][local];
}

} // namespace

at::Tensor cc_reg_fwd(std::vector<at::Tensor> params) {
    const at::cuda::CUDAGuard guard(params[0].device());
    CCRegMeta m;
    m.n = (int)params.size();
    TORCH_CHECK(m.n <= 64, "cc_reg supports at most 64 tensors");
    m.off[0] = 0;
    for (int i = 0; i < m.n; ++i) {
        m.p[i] = params[i].data_ptr<float>();
        m.off[i + 1] = m.off[i] + (int)params[i].numel();
    }
    m.total = m.off[m.n];
    auto out = at::empty({}, params[0].options());
    if (m.total > 0) {
        auto stream = at::cuda::getCurrentCUDAStream();
        cc_reg_fwd_kernel<<<1, 128, 0, stream>>>(m, out.data_ptr<float>());
    }
    return out;
}

std::vector<at::Tensor> cc_reg_bwd(std::vector<at::Tensor> params, at::Tensor dout) {
    const at::cuda::CUDAGuard guard(params[0].device());
    CCRegMeta m;
    m.n = (int)params.size();
    TORCH_CHECK(m.n <= 64, "cc_reg supports at most 64 tensors");
    m.off[0] = 0;
    std::vector<at::Tensor> grads(m.n);
    for (int i = 0; i < m.n; ++i) {
        m.p[i] = params[i].data_ptr<float>();
        grads[i] = at::empty_like(params[i]);
        m.gp[i] = grads[i].data_ptr<float>();
        m.off[i + 1] = m.off[i] + (int)params[i].numel();
    }
    m.total = m.off[m.n];
    if (m.total > 0) {
        auto stream = at::cuda::getCurrentCUDAStream();
        cc_reg_bwd_kernel<<<(m.total + 255) / 256, 256, 0, stream>>>(m, dout.data_ptr<float>());
    }
    return grads;
}

namespace {

struct AdamExactDesc {
    float* p[64];
    float* g[64];
    float* m[64];
    float* v[64];
    float step_size[64];
    float bc2_sqrt[64];
    int32_t active[64];
    int32_t off[65];
    int n;
    float b2_val, v2_val, eps_val, w1_val, b1_val, b2_beta;
};

struct AdamExactHost {
    std::vector<at::Tensor> params;
    std::vector<at::Tensor> dummy_grads;
    std::vector<at::Tensor> exp_avgs;
    std::vector<at::Tensor> exp_avg_sqs;
    std::vector<int64_t> steps;
    std::vector<double> cur_lrs;
    std::vector<double> gammas;
    std::vector<int32_t> off_host;
    double b1, b2, eps;
    int64_t total;
};

static std::unordered_map<int64_t, AdamExactHost>& adam_exact_map() {
    static auto* m = new std::unordered_map<int64_t, AdamExactHost>();
    return *m;
}
static std::mutex g_adam_exact_mutex;
static int64_t g_next_adam_exact_handle = 1;

__global__ void adam_exact_kernel(AdamExactDesc d, int64_t total) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int lo = 0, hi = d.n;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (d.off[mid + 1] <= idx) lo = mid + 1;
            else hi = mid;
        }
        const int k = lo;
        if (!d.active[k]) continue;
        const int local = (int)(idx - d.off[k]);
        const float g_val = d.g[k][local];
        const float m_old = d.m[k][local];
        const float v_old = d.v[k][local];

        // exp_avg.lerp_(grad, 1 - beta1) exact: fmaf(w, end - self, self)
        const float m_new = fmaf(d.w1_val, __fsub_rn(g_val, m_old), m_old);
        // exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1-beta2) exact
        const float v_mul = __fmul_rn(v_old, d.b2_beta);
        const float v_new = fmaf(d.v2_val, __fmul_rn(g_val, g_val), v_mul);
        d.m[k][local] = m_new;
        d.v[k][local] = v_new;

        // denom = (sqrt(v) / bc2_sqrt) + eps
        const float denom = __fadd_rn(__fdiv_rn(sqrtf(v_new), d.bc2_sqrt[k]), d.eps_val);
        // addcdiv_(m, denom, value=step_size) exact: fmaf(m/denom, step_size, self)
        d.p[k][local] = __fmaf_rn(__fdiv_rn(m_new, denom), d.step_size[k], d.p[k][local]);
    }
}

}

int64_t adam_exact_init(
    std::vector<at::Tensor> params,
    at::Tensor base_lrs, at::Tensor gammas,
    double eps, double beta1, double beta2)
{
    std::lock_guard<std::mutex> lock(g_adam_exact_mutex);
    const int64_t handle = g_next_adam_exact_handle++;
    AdamExactHost st;
    const int n = (int)params.size();
    TORCH_CHECK(n <= 64, "adam_exact supports at most 64 tensors");
    st.params = params;
    st.b1 = beta1; st.b2 = beta2; st.eps = eps;
    st.total = 0;
    st.off_host.push_back(0);
    auto bl = base_lrs.contiguous().to(at::kDouble).cpu();
    auto gm = gammas.contiguous().to(at::kDouble).cpu();
    const double* blp = bl.data_ptr<double>();
    const double* gmp = gm.data_ptr<double>();
    for (int i = 0; i < n; ++i) {
        auto& p = st.params[i];
        st.exp_avgs.push_back(at::zeros_like(p));
        st.exp_avg_sqs.push_back(at::zeros_like(p));
        st.dummy_grads.push_back(at::zeros_like(p));
        st.steps.push_back(0);
        st.cur_lrs.push_back(blp[i]);
        st.gammas.push_back(gmp[i]);
        st.total += p.numel();
        st.off_host.push_back((int32_t)st.total);
    }
    adam_exact_map()[handle] = std::move(st);
    return handle;
}

std::vector<at::Tensor> adam_exact_states(int64_t handle) {
    std::lock_guard<std::mutex> lock(g_adam_exact_mutex);
    auto& st = adam_exact_map().at(handle);
    std::vector<at::Tensor> out = st.exp_avgs;
    out.insert(out.end(), st.exp_avg_sqs.begin(), st.exp_avg_sqs.end());
    return out;
}

void adam_exact_step(int64_t handle) {
    std::lock_guard<std::mutex> lock(g_adam_exact_mutex);
    auto& st = adam_exact_map().at(handle);
    const int n = (int)st.params.size();
    AdamExactDesc d;
    d.n = n;
    d.b1_val = (float)st.b1;
    d.b2_beta = (float)st.b2;
    d.w1_val = (float)(1.0 - st.b1);
    d.v2_val = (float)(1.0 - st.b2);
    d.eps_val = (float)st.eps;
    for (int i = 0; i < n; ++i) {
        at::Tensor gt = st.params[i].grad();
        const bool active = gt.defined() && gt.numel() == st.params[i].numel();
        d.active[i] = active ? 1 : 0;
        d.p[i] = st.params[i].data_ptr<float>();
        d.g[i] = active ? gt.data_ptr<float>() : st.dummy_grads[i].data_ptr<float>();
        d.m[i] = st.exp_avgs[i].data_ptr<float>();
        d.v[i] = st.exp_avg_sqs[i].data_ptr<float>();
        d.off[i] = st.off_host[i];
        if (active) {
            st.steps[i] += 1;
            const double s = (double)st.steps[i];
            const double bc1 = 1.0 - std::pow(st.b1, s);
            const double bc2 = 1.0 - std::pow(st.b2, s);
            const double lr = st.cur_lrs[i];
            const double step_size = (lr / bc1) * -1.0;
            d.step_size[i] = (float)step_size;
            d.bc2_sqrt[i] = (float)std::pow(bc2, 0.5);
        } else {
            d.step_size[i] = 0.0f;
            d.bc2_sqrt[i] = 1.0f;
        }
    }
    d.off[n] = st.off_host[n];
    // Scheduler step: multiply cur_lrs by gammas at end (matches ExponentialLR group['lr'] * gamma)
    for (int i = 0; i < n; ++i) {
        st.cur_lrs[i] = st.cur_lrs[i] * st.gammas[i];
    }
    if (st.total > 0) {
        auto stream = at::cuda::getCurrentCUDAStream();
        const int threads = 256;
        int blocks = (int)((st.total + threads - 1) / threads);
        if (blocks > 65535) blocks = 65535;
        adam_exact_kernel<<<blocks, threads, 0, stream>>>(d, st.total);
    }
}

TORCH_LIBRARY(ftgs_fast, m) {
    m.def("cc_reg_fwd(Tensor[] params) -> Tensor");
    m.def("cc_reg_bwd(Tensor[] params, Tensor dout) -> Tensor[]");
    m.def("adam_exact_init(Tensor[] params, Tensor base_lrs, Tensor gammas, float eps, float beta1, float beta2) -> int");
    m.def("adam_exact_states(int handle) -> Tensor[]");
    m.def("adam_exact_step(int handle) -> ()");
}

TORCH_LIBRARY_IMPL(ftgs_fast, CompositeExplicitAutograd, m) {
    m.impl("cc_reg_fwd", &cc_reg_fwd);
    m.impl("cc_reg_bwd", &cc_reg_bwd);
    m.impl("adam_exact_init", &adam_exact_init);
    m.impl("adam_exact_states", &adam_exact_states);
    m.impl("adam_exact_step", &adam_exact_step);
}
