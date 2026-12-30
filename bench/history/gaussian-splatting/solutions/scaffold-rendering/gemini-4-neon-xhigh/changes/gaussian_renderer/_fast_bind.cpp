#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstring>
#include <vector>
#include "_fast_kernels.h"

torch::Tensor compute_anchor_cov3d(const torch::Tensor& scales, const torch::Tensor& rotations) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int N = scales.size(0);
    auto sc = scales.contiguous();
    auto rot = rotations.contiguous();
    torch::Tensor out = torch::empty({N, 6}, sc.options().dtype(torch::kFloat32));
    launch_compute_anchor_cov3d(stream, N, sc.data_ptr<float>(), rot.data_ptr<float>(), out.data_ptr<float>());
    return out;
}

void set_mlp_weights(
    const torch::Tensor& W1_op_v,
    const torch::Tensor& W1_col_v,
    const torch::Tensor& W1_cov_v,
    const torch::Tensor& W2_op,
    const torch::Tensor& b2_op,
    const torch::Tensor& W2_col,
    const torch::Tensor& b2_col,
    const torch::Tensor& W2_cov,
    const torch::Tensor& b2_cov,
    bool add_op_dist,
    bool add_col_dist,
    bool add_cov_dist
) {
    MLPWeightsHost w;
    std::memset(&w, 0, sizeof(w));

    auto copy_v = [](float dst[32][4], const torch::Tensor& t) {
        auto c = t.cpu().contiguous();
        int cols = c.size(1);
        const float* p = c.data_ptr<float>();
        for (int i = 0; i < 32; i++) {
            for (int j = 0; j < cols && j < 4; j++) {
                dst[i][j] = p[i * cols + j];
            }
        }
    };
    copy_v(w.W1_op_v, W1_op_v);
    copy_v(w.W1_col_v, W1_col_v);
    copy_v(w.W1_cov_v, W1_cov_v);

    std::memcpy(w.W2_op, W2_op.cpu().contiguous().data_ptr<float>(), sizeof(w.W2_op));
    std::memcpy(w.b2_op, b2_op.cpu().contiguous().data_ptr<float>(), sizeof(w.b2_op));
    std::memcpy(w.W2_col, W2_col.cpu().contiguous().data_ptr<float>(), sizeof(w.W2_col));
    std::memcpy(w.b2_col, b2_col.cpu().contiguous().data_ptr<float>(), sizeof(w.b2_col));
    std::memcpy(w.W2_cov, W2_cov.cpu().contiguous().data_ptr<float>(), sizeof(w.W2_cov));
    std::memcpy(w.b2_cov, b2_cov.cpu().contiguous().data_ptr<float>(), sizeof(w.b2_cov));
    w.add_op_dist = add_op_dist ? 1 : 0;
    w.add_col_dist = add_col_dist ? 1 : 0;
    w.add_cov_dist = add_cov_dist ? 1 : 0;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    upload_mlp_weights(stream, w);
}

torch::Tensor prefilter_anchors(
    const torch::Tensor& anchor,
    const torch::Tensor& anchor_cov3d,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    float scale_modifier,
    int H, int W
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int N = anchor.size(0);
    torch::Tensor out_mask = torch::empty({N}, anchor.options().dtype(torch::kBool));
    uint64_t key = reinterpret_cast<uint64_t>(out_mask.data_ptr());
    auto vm = viewmatrix.contiguous();
    auto pm = projmatrix.contiguous();
    launch_prefilter_anchors(
        stream, N,
        anchor.data_ptr<float>(),
        anchor_cov3d.data_ptr<float>(),
        vm.data_ptr<float>(),
        pm.data_ptr<float>(),
        tan_fovx, tan_fovy, scale_modifier, H, W,
        reinterpret_cast<uint8_t*>(out_mask.data_ptr<bool>()),
        key
    );
    return out_mask;
}

std::tuple<torch::Tensor, std::vector<float>> fused_scaffold_render_v2(
    const torch::Tensor& anchor,
    const torch::Tensor& static_xyz,
    const torch::Tensor& static_scale_base,
    const torch::Tensor& s_op_fp16,
    const torch::Tensor& s_col_fp16,
    const torch::Tensor& s_cov_fp16,
    const c10::optional<torch::Tensor>& visible_mask,
    const torch::Tensor& bg_color,
    const torch::Tensor& cam_pos,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    float scale_modifier,
    int H, int W,
    int tile_mode,
    int sort_bits,
    bool do_profile
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int N = anchor.size(0);
    torch::Tensor out_color = torch::empty({3, H, W}, anchor.options().dtype(torch::kFloat32));

    const uint8_t* mask_ptr = nullptr;
    uint64_t mask_key = 0;
    torch::Tensor mask_contig;
    if (visible_mask.has_value() && visible_mask.value().defined()) {
        mask_contig = visible_mask.value().contiguous();
        mask_ptr = reinterpret_cast<const uint8_t*>(mask_contig.data_ptr<bool>());
        mask_key = reinterpret_cast<uint64_t>(mask_ptr);
    }

    auto bgc = bg_color.contiguous();
    auto cp = cam_pos.contiguous();
    auto vm = viewmatrix.contiguous();
    auto pm = projmatrix.contiguous();
    std::vector<float> prof(8, 0.0f);

    launch_fused_scaffold_render_v2(
        stream, N,
        anchor.data_ptr<float>(),
        static_xyz.data_ptr<float>(),
        static_scale_base.data_ptr<float>(),
        s_op_fp16.data_ptr(),
        s_col_fp16.data_ptr(),
        s_cov_fp16.data_ptr(),
        mask_ptr, mask_key,
        bgc.data_ptr<float>(),
        cp.data_ptr<float>(),
        vm.data_ptr<float>(),
        pm.data_ptr<float>(),
        tan_fovx, tan_fovy, scale_modifier, H, W,
        tile_mode, sort_bits,
        out_color.data_ptr<float>(),
        do_profile,
        do_profile ? prof.data() : nullptr
    );
    return {out_color, prof};
}

std::tuple<torch::Tensor, torch::Tensor> fast_rasterize_only(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    int H, int W
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int P = means3D.size(0);
    torch::Tensor out_color = torch::empty({3, H, W}, means3D.options().dtype(torch::kFloat32));
    torch::Tensor radii = torch::empty({P}, means3D.options().dtype(torch::kInt32));
    auto m3 = means3D.contiguous();
    auto col = colors.contiguous();
    auto op = opacity.contiguous();
    auto sc = scales.contiguous();
    auto rot = rotations.contiguous();
    launch_fast_rasterize_only(
        stream, P, H, W,
        bg.contiguous().data_ptr<float>(),
        m3.data_ptr<float>(),
        col.data_ptr<float>(),
        op.data_ptr<float>(),
        sc.data_ptr<float>(),
        rot.data_ptr<float>(),
        scale_modifier,
        viewmatrix.contiguous().data_ptr<float>(),
        projmatrix.contiguous().data_ptr<float>(),
        tan_fovx, tan_fovy,
        out_color.data_ptr<float>(),
        radii.data_ptr<int>()
    );
    return {out_color, radii};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compute_anchor_cov3d", &compute_anchor_cov3d);
    m.def("set_mlp_weights", &set_mlp_weights);
    m.def("prefilter_anchors", &prefilter_anchors);
    m.def("fused_scaffold_render_v2", &fused_scaffold_render_v2);
    m.def("fast_rasterize_only", &fast_rasterize_only);
}
