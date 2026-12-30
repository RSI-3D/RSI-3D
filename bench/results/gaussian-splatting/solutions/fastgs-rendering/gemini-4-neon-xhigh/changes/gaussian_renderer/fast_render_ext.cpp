#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "fast_render_kernels.h"

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> prepare_model_py(
    const torch::Tensor& xyz,
    const torch::Tensor& dc,
    const torch::Tensor& shs,
    const torch::Tensor& raw_opacity,
    const torch::Tensor& raw_scaling,
    const torch::Tensor& raw_rotation,
    float scale_modifier)
{
    const int P = (int)xyz.size(0);
    const int M = (shs.numel() > 0) ? (int)shs.size(1) : 0;
    const int P_pad = std::max(((P + 31) / 32) * 32, 32);
    const int num_clusters = (P + 63) / 64;
    auto f_opts = xyz.options().dtype(torch::kFloat32);
    auto h_opts = xyz.options().dtype(torch::kInt16);

    torch::Tensor out_xyz_op = torch::empty({P, 4}, f_opts);
    torch::Tensor out_cov3D_t = torch::empty({P, 8}, f_opts);
    torch::Tensor out_dc = torch::empty({P, 4}, f_opts);
    torch::Tensor out_sh_h16 = torch::empty({P_pad, 48}, h_opts);
    torch::Tensor out_cluster_aabb = torch::empty({std::max(num_clusters, 1), 8}, f_opts);

    if (P > 0) {
        auto xyz_c = xyz.contiguous();
        auto dc_c = dc.contiguous();
        auto shs_c = shs.contiguous();
        auto ro_c = raw_opacity.contiguous();
        auto rs_c = raw_scaling.contiguous();
        auto rr_c = raw_rotation.contiguous();

        auto bbox_min = std::get<0>(xyz_c.min(0)).contiguous();
        auto bbox_max = std::get<0>(xyz_c.max(0)).contiguous();

        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

        fast_prepare_model(
            P, M,
            xyz_c.data_ptr<float>(),
            dc_c.data_ptr<float>(),
            shs_c.data_ptr<float>(),
            ro_c.data_ptr<float>(),
            rs_c.data_ptr<float>(),
            rr_c.data_ptr<float>(),
            bbox_min.data_ptr<float>(),
            bbox_max.data_ptr<float>(),
            scale_modifier,
            out_xyz_op.data_ptr<float>(),
            out_cov3D_t.data_ptr<float>(),
            out_dc.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(out_sh_h16.data_ptr<int16_t>()),
            out_cluster_aabb.data_ptr<float>(),
            stream);
    }

    return std::make_tuple(out_xyz_op, out_cov3D_t, out_dc, out_sh_h16, out_cluster_aabb);
}

static torch::Tensor render_forward_py(
    const torch::Tensor& xyz_op,
    const torch::Tensor& cov3D_t,
    const torch::Tensor& dc,
    const torch::Tensor& sh_h16,
    const torch::Tensor& cluster_aabb,
    const torch::Tensor& bg_color,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const torch::Tensor& campos,
    int W, int H,
    float tan_fovx, float tan_fovy,
    int sh_degree,
    float mult,
    bool profile)
{
    const int P = (int)xyz_op.size(0);
    auto opts = xyz_op.options().dtype(torch::kFloat32);
    torch::Tensor out_color = torch::empty({3, H, W}, opts);

    auto bg = bg_color.is_contiguous() ? bg_color : bg_color.contiguous();
    auto vm = viewmatrix.is_contiguous() ? viewmatrix : viewmatrix.contiguous();
    auto pm = projmatrix.is_contiguous() ? projmatrix : projmatrix.contiguous();
    auto cp = campos.is_contiguous() ? campos : campos.contiguous();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    fast_render_forward(
        P, sh_degree,
        xyz_op.data_ptr<float>(),
        cov3D_t.data_ptr<float>(),
        dc.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(sh_h16.data_ptr<int16_t>()),
        cluster_aabb.data_ptr<float>(),
        bg.data_ptr<float>(),
        vm.data_ptr<float>(),
        pm.data_ptr<float>(),
        cp.data_ptr<float>(),
        W, H, tan_fovx, tan_fovy, mult,
        out_color.data_ptr<float>(),
        profile,
        stream);

    return out_color;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prepare_model", &prepare_model_py, "Morton-sort, cluster, and pack model for fast inference");
    m.def("render_forward", &render_forward_py, "Zero-sync fast inference forward rasterization V3");
}
