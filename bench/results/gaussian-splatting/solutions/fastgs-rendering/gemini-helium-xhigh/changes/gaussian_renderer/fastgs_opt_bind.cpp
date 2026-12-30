#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <tuple>
#include <vector>
#include "fastgs_opt.h"

static inline int64_t safe_version(const torch::Tensor& t) {
    return t.is_inference() ? -2 : static_cast<int64_t>(t._version());
}

static void ensure_model_cached(
    const torch::Tensor& xyz,
    const torch::Tensor& raw_scaling,
    const torch::Tensor& raw_rotation,
    const torch::Tensor& raw_opacity,
    const torch::Tensor& dc,
    const torch::Tensor& sh,
    int sh_deg,
    float scale_modifier,
    cudaStream_t stream)
{
    int P = (int)xyz.size(0);
    int M = (sh.dim() >= 2 && sh.size(0) != 0) ? (int)sh.size(1) : 0;

    uintptr_t xyz_ptr = reinterpret_cast<uintptr_t>(xyz.data_ptr());
    uintptr_t sc_ptr = reinterpret_cast<uintptr_t>(raw_scaling.data_ptr());
    uintptr_t rt_ptr = reinterpret_cast<uintptr_t>(raw_rotation.data_ptr());
    uintptr_t op_ptr = reinterpret_cast<uintptr_t>(raw_opacity.data_ptr());
    uintptr_t dc_ptr = reinterpret_cast<uintptr_t>(dc.data_ptr());
    uintptr_t sh_ptr = reinterpret_cast<uintptr_t>(sh.data_ptr());

    int64_t xyz_v = safe_version(xyz);
    int64_t sc_v = safe_version(raw_scaling);
    int64_t rt_v = safe_version(raw_rotation);
    int64_t op_v = safe_version(raw_opacity);
    int64_t dc_v = safe_version(dc);
    int64_t sh_v = safe_version(sh);

    if (fastgs_opt_model_matches(
            xyz_ptr, sc_ptr, rt_ptr, op_ptr, dc_ptr, sh_ptr,
            xyz_v, sc_v, rt_v, op_v, dc_v, sh_v,
            P, sh_deg, M, scale_modifier)) {
        return;
    }

    torch::Tensor scales = torch::exp(raw_scaling).contiguous();
    torch::Tensor rots = torch::nn::functional::normalize(
        raw_rotation,
        torch::nn::functional::NormalizeFuncOptions().p(2.0).dim(1).eps(1e-12)).contiguous();
    torch::Tensor ops = torch::sigmoid(raw_opacity).contiguous();
    torch::Tensor xyz_c = xyz.contiguous();
    torch::Tensor dc_c = dc.contiguous();
    torch::Tensor sh_c = sh.contiguous();

    fastgs_opt_prepare_model(
        xyz_c.data_ptr<float>(),
        scales.data_ptr<float>(),
        rots.data_ptr<float>(),
        ops.data_ptr<float>(),
        dc_c.data_ptr<float>(),
        sh_c.data_ptr<float>(),
        P, sh_deg, M, scale_modifier,
        xyz_ptr, sc_ptr, rt_ptr, op_ptr, dc_ptr, sh_ptr,
        xyz_v, sc_v, rt_v, op_v, dc_v, sh_v,
        stream);
}

torch::Tensor render_opt(
    const torch::Tensor& xyz,
    const torch::Tensor& raw_scaling,
    const torch::Tensor& raw_rotation,
    const torch::Tensor& raw_opacity,
    const torch::Tensor& dc,
    const torch::Tensor& sh,
    int sh_deg,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const torch::Tensor& cam_pos,
    const torch::Tensor& bg_color,
    double fovx,
    double fovy,
    int W,
    int H,
    float mult,
    float scale_modifier,
    bool /*unused*/)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(xyz.device().index()).stream();
    ensure_model_cached(xyz, raw_scaling, raw_rotation, raw_opacity, dc, sh, sh_deg, scale_modifier, stream);

    torch::Tensor out = torch::empty({3, H, W}, xyz.options());
    float tan_fovx = static_cast<float>(std::tan(fovx * 0.5));
    float tan_fovy = static_cast<float>(std::tan(fovy * 0.5));

    torch::Tensor dc_tmp, sh_tmp, vm_tmp, pm_tmp, cp_tmp, bg_tmp;
    const float* dc_ptr = dc.is_contiguous() ? dc.data_ptr<float>() : (dc_tmp = dc.contiguous()).data_ptr<float>();
    const float* sh_ptr = sh.is_contiguous() ? sh.data_ptr<float>() : (sh_tmp = sh.contiguous()).data_ptr<float>();
    const float* vm_ptr = viewmatrix.is_contiguous() ? viewmatrix.data_ptr<float>() : (vm_tmp = viewmatrix.contiguous()).data_ptr<float>();
    const float* pm_ptr = projmatrix.is_contiguous() ? projmatrix.data_ptr<float>() : (pm_tmp = projmatrix.contiguous()).data_ptr<float>();
    const float* cp_ptr = cam_pos.is_contiguous() ? cam_pos.data_ptr<float>() : (cp_tmp = cam_pos.contiguous()).data_ptr<float>();
    const float* bg_ptr = bg_color.is_contiguous() ? bg_color.data_ptr<float>() : (bg_tmp = bg_color.contiguous()).data_ptr<float>();

    fastgs_opt_render(
        dc_ptr, sh_ptr, vm_ptr, pm_ptr, cp_ptr, bg_ptr,
        mult, W, H, tan_fovx, tan_fovy,
        out.data_ptr<float>(),
        stream,
        nullptr);

    return out;
}

std::tuple<torch::Tensor, std::vector<double>> render_opt_profile(
    const torch::Tensor& xyz,
    const torch::Tensor& raw_scaling,
    const torch::Tensor& raw_rotation,
    const torch::Tensor& raw_opacity,
    const torch::Tensor& dc,
    const torch::Tensor& sh,
    int sh_deg,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const torch::Tensor& cam_pos,
    const torch::Tensor& bg_color,
    double fovx,
    double fovy,
    int W,
    int H,
    float mult,
    float scale_modifier,
    bool /*unused*/)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(xyz.device().index()).stream();
    ensure_model_cached(xyz, raw_scaling, raw_rotation, raw_opacity, dc, sh, sh_deg, scale_modifier, stream);

    torch::Tensor out = torch::empty({3, H, W}, xyz.options());
    float tan_fovx = static_cast<float>(std::tan(fovx * 0.5));
    float tan_fovy = static_cast<float>(std::tan(fovy * 0.5));

    FastGSProfile p;
    fastgs_opt_render(
        dc.contiguous().data_ptr<float>(),
        sh.contiguous().data_ptr<float>(),
        viewmatrix.contiguous().data_ptr<float>(),
        projmatrix.contiguous().data_ptr<float>(),
        cam_pos.contiguous().data_ptr<float>(),
        bg_color.contiguous().data_ptr<float>(),
        mult, W, H, tan_fovx, tan_fovy,
        out.data_ptr<float>(),
        stream,
        &p);

    std::vector<double> stats = {
        (double)p.P_orig, (double)p.P_alive, (double)p.n_clusters, (double)p.n_large,
        (double)p.num_vis, (double)p.num_pairs, (double)p.num_large_vis, (double)p.num_heavy_tiles,
        (double)p.t_prep_ms, (double)p.t_large_ms, (double)p.t_scan_scatter_ms,
        (double)p.t_sort_tiles_ms, (double)p.t_sh_ms, (double)p.t_heavy_ms, (double)p.t_render_ms, (double)p.t_total_ms
    };
    return std::make_tuple(out, stats);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("render_opt", &render_opt);
    m.def("render_opt_profile", &render_opt_profile);
}
