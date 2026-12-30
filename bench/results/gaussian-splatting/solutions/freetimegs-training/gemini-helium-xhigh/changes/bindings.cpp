// Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

extern "C" {
void launch_fused_cc_l1_ssim_fwd(
    cudaStream_t stream, int H, int W,
    const float* pred_in, const uint8_t* gt_u8,
    const float* M_eff, const float* b_eff,
    bool use_cc, bool write_pred_cc, bool write_lpips, bool compute_loss,
    float* pred_cc_out, void* lpips_x0, void* lpips_x1,
    float* dm1, float* dm2, float* dm3, float* loss_out,
    float s0, float s1, float s2, float o0, float o1, float o2
);
void launch_fused_l1_ssim_bwd(
    cudaStream_t stream, int H, int W,
    const float* pred_cc, const uint8_t* gt_u8,
    const float* dm1, const float* dm2, const float* dm3,
    float* dL_dpred_cc, float w_l1, float w_ssim
);
void launch_cc_bwd(
    cudaStream_t stream, int N_pix, int blocks,
    const float* pred_in, const float* dL_dpred_cc, const float* M_eff,
    float* dL_dpred_out, float* partials, float* out_12
);
void launch_lpips_norm_diff_lin_fb(
    cudaStream_t stream, int H, int W, int C,
    const void* x0, const void* x1, const float* lin_w,
    void* grad_x0, float* loss_out,
    float scale, bool apply_relu_mask, bool compute_loss
);
void launch_maxpool3x3_s2_fwd_f16(
    cudaStream_t stream, int H, int W, int Ho, int Wo, int C,
    const void* inp, void* out, uint8_t* argmax
);
void launch_maxpool3x3_s2_bwd_add_relu_f16(
    cudaStream_t stream, int H, int W, int Ho, int Wo, int C,
    const void* x0, const void* gb, const void* gp, const uint8_t* argmax, void* gin
);
void launch_add_relu_mask_f16(cudaStream_t stream, int n, const void* a, const void* b, const void* x0, void* out);
void launch_bias_relu_f16_inplace(cudaStream_t stream, int n_vec, int c2, void* x, const void* bias);
void launch_conv1_dgrad_accum_rgb(
    cudaStream_t stream, int H, int W, int Ho, int Wo,
    const void* dy, const void* w_kkck, const float* pred_cc, float* dL_dpred_cc,
    float sc0, float sc1, float sc2
);
void launch_fold_conv1_patches_accum_rgb(
    cudaStream_t stream, int H, int W, int Ho, int Wo, int patch_stride,
    const void* patches, const float* pred_cc, float* dL_dpred_cc,
    float sc0, float sc1, float sc2
);
void launch_conv1_fwd_f32_norm_fb(
    cudaStream_t stream, int H, int W, int H1, int W1,
    const float* pred_cc, const uint8_t* gt_u8,
    const float* w_kkck, const float* bias, const float* lin_w,
    void* out0_f16, void* out1_f16, void* grad_x0, float* loss_out,
    float s0, float s1, float s2, float o0, float o1, float o2,
    float loss_scale, bool compute_loss
);
struct FusedAdamState {
    float* m_means;  float* v_means;  float ss_means;
    float* m_vel;    float* v_vel;    float ss_vel;
    float* m_times;  float* v_times;  float ss_times;
    float* m_dur;    float* v_dur;    float ss_dur;
    float* m_gates;  float* v_gates;  float ss_gates;
    float* m_opac;   float* v_opac;   float ss_opac;
    float* m_scales; float* v_scales; float ss_scales;
    float* m_quats;  float* v_quats;  float ss_quats;
    float* m_dc;     float* v_dc;     float ss_dc;
    float* m_sh;     float* v_sh;     float ss_sh;
    float b1, b2, ob1, ob2, eps_bc2;
};
void launch_fused_multi_adam(
    cudaStream_t stream, int num_tasks,
    float** ps, float** gs, float** ms, float** vs,
    const int64_t* ns, const float* sss, const float* epss,
    float b1, float b2, bool zero_grad
);
void launch_sparse_adam_sh(
    cudaStream_t stream, int N, int M, int active_m,
    float* p, float* g, float* m, float* v, const int* radii,
    float b1, float b2, float step_size, float eps_bc2, bool zero_grad
);
void launch_compute_relocation(
    cudaStream_t stream, int N,
    const float* opacities, const float* scales, const int* ratios,
    const float* binoms, int n_max,
    float* new_opacities, float* new_scales
);

size_t ftgs_scan_temp_bytes(int P);
size_t ftgs_sort_temp_bytes(int R);
void ftgs_launch_preprocess_fwd(
    cudaStream_t stream,
    int P, int D, int M,
    float t_val, float max_duration, bool compute_reg,
    const float* means, const float* vel, const float* times, const float* durations,
    const float* gates_raw, const float* opac_raw, const float* scales_raw, const float* quats_raw,
    const float* dc, const float* shs,
    const float* viewmatrix, const float* projmatrix, float cx, float cy, float cz,
    int W, int H, float tan_fovx, float tan_fovy,
    int* radii, uint32_t* tiles_touched, float2* points_xy, float* depths,
    float* cov3Ds, float* rgb, float4* conic_opacity, uint8_t* clamped_rgb,
    float* dL_dgrad,
    float* reg_sums
);
void ftgs_launch_scan(
    cudaStream_t stream,
    void* temp_buf, size_t temp_bytes,
    const uint32_t* tiles_touched, uint32_t* point_offsets, int P,
    int* pinned_num_rendered
);
void ftgs_launch_bin_and_render(
    cudaStream_t stream,
    int P, int R, int W, int H, int begin_bit,
    const float* times,
    const float2* points_xy, const float* depths, const uint32_t* offsets,
    const float4* con_o, const uint32_t* tiles_touched, const float* rgb,
    uint64_t* keys_unsorted, uint64_t* keys_sorted,
    uint32_t* vals_unsorted, uint32_t* vals_sorted,
    void* sort_temp, size_t sort_temp_bytes,
    uint2* ranges,
    float* final_T, uint32_t* n_contrib, uint32_t* max_contrib,
    float* out_color_hwc, uint8_t* out_clamped_mask
);
void ftgs_launch_backward(
    cudaStream_t stream,
    int P, int D, int M, int W, int H,
    float t_val, float max_duration,
    float w_reg_op, float w_reg_sc, float w_gate,
    bool update_reloc, bool write_inactive_sh_zero,
    const uint2* ranges, const uint32_t* point_list,
    const float2* points_xy, const float4* conic_opacity, const float* rgb,
    const float* final_Ts, const uint32_t* n_contrib, const uint32_t* max_contrib,
    const float* dL_dpixels_hwc, const uint8_t* out_clamped_mask,
    float* dL_dgrad,
    float* means, float* vel, float* times, float* durations,
    float* gates_raw, float* opac_raw, float* scales_raw, float* quats_raw,
    float* dc, float* shs,
    const int* radii, const float* cov3Ds, const uint8_t* clamped_rgb,
    const float* viewmatrix, const float* projmatrix, float cx, float cy, float cz,
    float tan_fovx, float tan_fovy,
    float* g_means, float* g_vel, float* g_times, float* g_durations,
    float* g_gates, float* g_opac, float* g_scales, float* g_quats,
    float* g_dc, float* g_sh,
    float* reloc_grad2d, float* reloc_count
);
void ftgs_launch_backward_fused_adam(
    cudaStream_t stream,
    int P, int D, int M, int W, int H,
    float t_val, float max_duration,
    float w_reg_op, float w_reg_sc, float w_gate,
    bool update_reloc,
    const uint2* ranges, const uint32_t* point_list,
    const float2* points_xy, const float4* conic_opacity, const float* rgb,
    const float* final_Ts, const uint32_t* n_contrib, const uint32_t* max_contrib,
    const float* dL_dpixels_hwc, const uint8_t* out_clamped_mask,
    float* dL_dgrad,
    float* means, float* vel, float* times, float* durations,
    float* gates_raw, float* opac_raw, float* scales_raw, float* quats_raw,
    float* dc, float* shs,
    const int* radii, const float* cov3Ds, const uint8_t* clamped_rgb,
    const float* viewmatrix, const float* projmatrix, float cx, float cy, float cz,
    float tan_fovx, float tan_fovy,
    float* reloc_grad2d, float* reloc_count,
    FusedAdamState adam
);
}

// Persistent workspace for zero-allocation rasterization across steps.
struct RasterWorkspace {
    int P_cap = 0, R_cap = 0, HW_cap = 0, T_cap = 0;
    size_t scan_cap = 0, sort_cap = 0;
    torch::Tensor radii, tiles_touched, point_offsets;
    torch::Tensor points_xy, depths, cov3Ds, rgb, conic_opacity, clamped_rgb;
    torch::Tensor dL_dgrad;
    torch::Tensor scan_temp;
    torch::Tensor keys_unsorted, keys_sorted, vals_unsorted, vals_sorted, sort_temp;
    torch::Tensor ranges, final_T, n_contrib, max_contrib, out_clamped_mask;
    torch::Tensor out_color_hwc;
    torch::Tensor reg_sums;
    int* pinned_num_rendered = nullptr;

    ~RasterWorkspace() {
        if (pinned_num_rendered) cudaFreeHost(pinned_num_rendered);
    }

    void ensure(int P, int H, int W, const torch::TensorOptions& f_opt) {
        auto i_opt = f_opt.dtype(torch::kInt32);
        auto u8_opt = f_opt.dtype(torch::kUInt8);
        if (!pinned_num_rendered) {
            cudaHostAlloc(&pinned_num_rendered, sizeof(int), cudaHostAllocDefault);
        }
        if (P > P_cap) {
            P_cap = P;
            radii = torch::empty({P}, i_opt);
            tiles_touched = torch::empty({P}, i_opt);
            point_offsets = torch::empty({P}, i_opt);
            points_xy = torch::empty({P, 2}, f_opt);
            depths = torch::empty({P}, f_opt);
            cov3Ds = torch::empty({P, 6}, f_opt);
            rgb = torch::empty({P, 3}, f_opt);
            conic_opacity = torch::empty({P, 4}, f_opt);
            clamped_rgb = torch::empty({P}, u8_opt);
            dL_dgrad = torch::empty({P, 16}, f_opt);
            size_t need_scan = ftgs_scan_temp_bytes(P);
            if (need_scan > scan_cap) {
                scan_cap = need_scan;
                scan_temp = torch::empty({(int64_t)scan_cap}, u8_opt);
            }
            reg_sums = torch::zeros({3}, f_opt);
        }
        int HW = H * W;
        int tiles = ((W + 15) / 16) * ((H + 15) / 16);
        if (HW > HW_cap) {
            HW_cap = HW;
            final_T = torch::empty({HW}, f_opt);
            n_contrib = torch::empty({HW}, i_opt);
            out_clamped_mask = torch::empty({HW}, u8_opt);
            out_color_hwc = torch::empty({H, W, 3}, f_opt);
        }
        // Always ensure out_color_hwc matches requested (H, W, 3) view for multi-resolution training!
        if (out_color_hwc.size(0) != H || out_color_hwc.size(1) != W) {
            out_color_hwc = out_color_hwc.view({-1}).slice(0, 0, int64_t(HW) * 3).view({H, W, 3});
        }
        if (tiles > T_cap) {
            T_cap = tiles;
            ranges = torch::empty({tiles, 2}, i_opt);
            max_contrib = torch::empty({tiles}, i_opt);
        }
    }

    void ensure_bin(int R, const torch::TensorOptions& f_opt) {
        if (R <= R_cap) return;
        int new_cap = R + R / 4 + 65536;
        R_cap = new_cap;
        auto u8_opt = f_opt.dtype(torch::kUInt8);
        auto i64_opt = f_opt.dtype(torch::kInt64);
        auto i32_opt = f_opt.dtype(torch::kInt32);
        keys_unsorted = torch::empty({new_cap}, i64_opt);
        keys_sorted = torch::empty({new_cap}, i64_opt);
        vals_unsorted = torch::empty({new_cap}, i32_opt);
        vals_sorted = torch::empty({new_cap}, i32_opt);
        size_t need_sort = ftgs_sort_temp_bytes(new_cap);
        if (need_sort > sort_cap) {
            sort_cap = need_sort;
            sort_temp = torch::empty({(int64_t)sort_cap}, u8_opt);
        }
    }
};

static RasterWorkspace g_ws;

// Python-exposed wrappers
void fused_cc_l1_ssim_fwd(
    const torch::Tensor& pred_in, const torch::Tensor& gt_u8,
    const c10::optional<torch::Tensor>& M_eff, const c10::optional<torch::Tensor>& b_eff,
    bool use_cc, bool write_pred_cc, bool write_lpips, bool compute_loss,
    torch::Tensor& pred_cc_out, torch::Tensor& lpips_x0, torch::Tensor& lpips_x1,
    torch::Tensor& dm1, torch::Tensor& dm2, torch::Tensor& dm3, torch::Tensor& loss_out,
    float s0, float s1, float s2, float o0, float o1, float o2
) {
    launch_fused_cc_l1_ssim_fwd(
        at::cuda::getCurrentCUDAStream(), pred_in.size(0), pred_in.size(1),
        pred_in.data_ptr<float>(), gt_u8.data_ptr<uint8_t>(),
        use_cc ? M_eff->data_ptr<float>() : nullptr,
        use_cc ? b_eff->data_ptr<float>() : nullptr,
        use_cc, write_pred_cc, write_lpips, compute_loss,
        write_pred_cc ? pred_cc_out.data_ptr<float>() : nullptr,
        write_lpips ? lpips_x0.data_ptr<at::Half>() : nullptr,
        write_lpips ? lpips_x1.data_ptr<at::Half>() : nullptr,
        dm1.data_ptr<float>(), dm2.data_ptr<float>(), dm3.data_ptr<float>(),
        compute_loss ? loss_out.data_ptr<float>() : nullptr,
        s0, s1, s2, o0, o1, o2
    );
}

void fused_l1_ssim_bwd(
    const torch::Tensor& pred_cc, const torch::Tensor& gt_u8,
    const torch::Tensor& dm1, const torch::Tensor& dm2, const torch::Tensor& dm3,
    torch::Tensor& dL_dpred_cc, float w_l1, float w_ssim
) {
    launch_fused_l1_ssim_bwd(
        at::cuda::getCurrentCUDAStream(), pred_cc.size(0), pred_cc.size(1),
        pred_cc.data_ptr<float>(), gt_u8.data_ptr<uint8_t>(),
        dm1.data_ptr<float>(), dm2.data_ptr<float>(), dm3.data_ptr<float>(),
        dL_dpred_cc.data_ptr<float>(), w_l1, w_ssim
    );
}

void cc_bwd(
    const torch::Tensor& pred_in, const torch::Tensor& dL_dpred_cc, const torch::Tensor& M_eff,
    torch::Tensor& dL_dpred_out, torch::Tensor& partials, torch::Tensor& out_12
) {
    launch_cc_bwd(
        at::cuda::getCurrentCUDAStream(), int(pred_in.size(0) * pred_in.size(1)), int(partials.size(0)),
        pred_in.data_ptr<float>(), dL_dpred_cc.data_ptr<float>(), M_eff.data_ptr<float>(),
        dL_dpred_out.data_ptr<float>(), partials.data_ptr<float>(), out_12.data_ptr<float>()
    );
}

void lpips_norm_diff_lin_fb(
    const torch::Tensor& x0, const torch::Tensor& x1, const torch::Tensor& lin_w,
    torch::Tensor& grad_x0, torch::Tensor& loss_out,
    float scale, bool apply_relu_mask, bool compute_loss
) {
    launch_lpips_norm_diff_lin_fb(
        at::cuda::getCurrentCUDAStream(), x0.size(1), x0.size(2), x0.size(3),
        x0.data_ptr<at::Half>(), x1.data_ptr<at::Half>(), lin_w.data_ptr<float>(),
        grad_x0.data_ptr<at::Half>(), compute_loss ? loss_out.data_ptr<float>() : nullptr,
        scale, apply_relu_mask, compute_loss
    );
}

void maxpool3x3_s2_fwd_f16(const torch::Tensor& inp, torch::Tensor& out, torch::Tensor& argmax) {
    launch_maxpool3x3_s2_fwd_f16(
        at::cuda::getCurrentCUDAStream(), inp.size(1), inp.size(2), out.size(1), out.size(2), inp.size(3),
        inp.data_ptr<at::Half>(), out.data_ptr<at::Half>(), argmax.data_ptr<uint8_t>()
    );
}

void maxpool3x3_s2_bwd_add_relu_f16(
    const torch::Tensor& x0, const torch::Tensor& gb, const torch::Tensor& gp,
    const torch::Tensor& argmax, torch::Tensor& gin
) {
    launch_maxpool3x3_s2_bwd_add_relu_f16(
        at::cuda::getCurrentCUDAStream(), x0.size(1), x0.size(2), gp.size(1), gp.size(2), x0.size(3),
        x0.data_ptr<at::Half>(), gb.data_ptr<at::Half>(), gp.data_ptr<at::Half>(),
        argmax.data_ptr<uint8_t>(), gin.data_ptr<at::Half>()
    );
}

void add_relu_mask_f16(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& x0, torch::Tensor& out) {
    launch_add_relu_mask_f16(
        at::cuda::getCurrentCUDAStream(), int(a.numel()),
        a.data_ptr<at::Half>(), b.data_ptr<at::Half>(), x0.data_ptr<at::Half>(), out.data_ptr<at::Half>()
    );
}

void bias_relu_f16_inplace(torch::Tensor& x, const torch::Tensor& bias) {
    launch_bias_relu_f16_inplace(
        at::cuda::getCurrentCUDAStream(), int(x.numel() >> 1), int(bias.numel() >> 1),
        x.data_ptr<at::Half>(), bias.data_ptr<at::Half>()
    );
}

void conv1_dgrad_accum_rgb(
    const torch::Tensor& dy, const torch::Tensor& w_kkck,
    const torch::Tensor& pred_cc, torch::Tensor& dL_dpred_cc,
    float sc0, float sc1, float sc2
) {
    launch_conv1_dgrad_accum_rgb(
        at::cuda::getCurrentCUDAStream(), pred_cc.size(0), pred_cc.size(1), dy.size(1), dy.size(2),
        dy.data_ptr<at::Half>(), w_kkck.data_ptr<at::Half>(),
        pred_cc.data_ptr<float>(), dL_dpred_cc.data_ptr<float>(), sc0, sc1, sc2
    );
}

void fold_conv1_patches_accum_rgb(
    const torch::Tensor& patches, const torch::Tensor& pred_cc, torch::Tensor& dL_dpred_cc,
    int Ho, int Wo, float sc0, float sc1, float sc2
) {
    launch_fold_conv1_patches_accum_rgb(
        at::cuda::getCurrentCUDAStream(), pred_cc.size(0), pred_cc.size(1), Ho, Wo, int(patches.size(-1)),
        patches.data_ptr<at::Half>(), pred_cc.data_ptr<float>(), dL_dpred_cc.data_ptr<float>(), sc0, sc1, sc2
    );
}

void conv1_fwd_f32_norm_fb(
    const torch::Tensor& pred_cc, const torch::Tensor& gt_u8,
    const torch::Tensor& w_kkck, const torch::Tensor& bias, const torch::Tensor& lin_w,
    torch::Tensor& out0_f16, torch::Tensor& out1_f16, torch::Tensor& grad_x0, torch::Tensor& loss_out,
    float s0, float s1, float s2, float o0, float o1, float o2,
    float loss_scale, bool compute_loss
) {
    launch_conv1_fwd_f32_norm_fb(
        at::cuda::getCurrentCUDAStream(),
        pred_cc.size(0), pred_cc.size(1), out0_f16.size(1), out0_f16.size(2),
        pred_cc.data_ptr<float>(), gt_u8.data_ptr<uint8_t>(),
        w_kkck.data_ptr<float>(), bias.data_ptr<float>(), lin_w.data_ptr<float>(),
        out0_f16.data_ptr<at::Half>(), out1_f16.data_ptr<at::Half>(),
        grad_x0.data_ptr<at::Half>(), compute_loss ? loss_out.data_ptr<float>() : nullptr,
        s0, s1, s2, o0, o1, o2, loss_scale, compute_loss
    );
}

void fused_multi_adam(
    std::vector<torch::Tensor> params, std::vector<torch::Tensor> grads,
    std::vector<torch::Tensor> ms, std::vector<torch::Tensor> vs,
    std::vector<double> step_sizes, std::vector<double> eps_bc2s,
    double b1, double b2, bool zero_grad
) {
    int k = int(params.size());
    float* ps[16]; float* gs[16]; float* mps[16]; float* vps[16];
    int64_t ns[16]; float sss[16]; float epss[16];
    for (int i = 0; i < k; ++i) {
        ps[i] = params[i].data_ptr<float>();
        gs[i] = grads[i].data_ptr<float>();
        mps[i] = ms[i].data_ptr<float>();
        vps[i] = vs[i].data_ptr<float>();
        ns[i] = params[i].numel();
        sss[i] = float(step_sizes[i]);
        epss[i] = float(eps_bc2s[i]);
    }
    launch_fused_multi_adam(
        at::cuda::getCurrentCUDAStream(), k, ps, gs, mps, vps, ns, sss, epss, float(b1), float(b2), zero_grad
    );
}

void sparse_adam_sh(
    torch::Tensor& p, torch::Tensor& g, torch::Tensor& m, torch::Tensor& v,
    const torch::Tensor& radii, int active_m, double b1, double b2,
    double step_size, double eps_bc2, bool zero_grad
) {
    launch_sparse_adam_sh(
        at::cuda::getCurrentCUDAStream(), int(p.size(0)), int(p.numel() / p.size(0)), active_m,
        p.data_ptr<float>(), g.data_ptr<float>(), m.data_ptr<float>(), v.data_ptr<float>(),
        radii.data_ptr<int>(), float(b1), float(b2), float(step_size), float(eps_bc2), zero_grad
    );
}

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor>
ftgs_raster_forward(
    int H, int W, int D, int begin_bit,
    float t_val, float max_duration, bool compute_reg,
    const torch::Tensor& means, const torch::Tensor& vel,
    const torch::Tensor& times, const torch::Tensor& durations,
    const torch::Tensor& gates_raw, const torch::Tensor& opac_raw,
    const torch::Tensor& scales_raw, const torch::Tensor& quats_raw,
    const torch::Tensor& dc, const torch::Tensor& shs,
    const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix,
    float cx, float cy, float cz, float tan_fovx, float tan_fovy
) {
    int P = int(means.size(0));
    int M = int(shs.size(1));
    g_ws.ensure(P, H, W, means.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    ftgs_launch_preprocess_fwd(
        stream, P, D, M, t_val, max_duration, compute_reg,
        means.data_ptr<float>(), vel.data_ptr<float>(),
        times.data_ptr<float>(), durations.data_ptr<float>(),
        gates_raw.data_ptr<float>(), opac_raw.data_ptr<float>(),
        scales_raw.data_ptr<float>(), quats_raw.data_ptr<float>(),
        dc.data_ptr<float>(), shs.data_ptr<float>(),
        viewmatrix.data_ptr<float>(), projmatrix.data_ptr<float>(), cx, cy, cz,
        W, H, tan_fovx, tan_fovy,
        g_ws.radii.data_ptr<int>(),
        reinterpret_cast<uint32_t*>(g_ws.tiles_touched.data_ptr<int>()),
        reinterpret_cast<float2*>(g_ws.points_xy.data_ptr<float>()),
        g_ws.depths.data_ptr<float>(),
        g_ws.cov3Ds.data_ptr<float>(),
        g_ws.rgb.data_ptr<float>(),
        reinterpret_cast<float4*>(g_ws.conic_opacity.data_ptr<float>()),
        g_ws.clamped_rgb.data_ptr<uint8_t>(),
        g_ws.dL_dgrad.data_ptr<float>(),
        g_ws.reg_sums.data_ptr<float>()
    );

    ftgs_launch_scan(
        stream, g_ws.scan_temp.data_ptr(), g_ws.scan_cap,
        reinterpret_cast<const uint32_t*>(g_ws.tiles_touched.data_ptr<int>()),
        reinterpret_cast<uint32_t*>(g_ws.point_offsets.data_ptr<int>()),
        P, g_ws.pinned_num_rendered
    );
    int R = *g_ws.pinned_num_rendered;
    if (R > 0) g_ws.ensure_bin(R, means.options());

    ftgs_launch_bin_and_render(
        stream, P, R, W, H, begin_bit,
        times.data_ptr<float>(),
        reinterpret_cast<const float2*>(g_ws.points_xy.data_ptr<float>()),
        g_ws.depths.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(g_ws.point_offsets.data_ptr<int>()),
        reinterpret_cast<const float4*>(g_ws.conic_opacity.data_ptr<float>()),
        reinterpret_cast<const uint32_t*>(g_ws.tiles_touched.data_ptr<int>()),
        g_ws.rgb.data_ptr<float>(),
        R > 0 ? reinterpret_cast<uint64_t*>(g_ws.keys_unsorted.data_ptr<int64_t>()) : nullptr,
        R > 0 ? reinterpret_cast<uint64_t*>(g_ws.keys_sorted.data_ptr<int64_t>()) : nullptr,
        R > 0 ? reinterpret_cast<uint32_t*>(g_ws.vals_unsorted.data_ptr<int>()) : nullptr,
        R > 0 ? reinterpret_cast<uint32_t*>(g_ws.vals_sorted.data_ptr<int>()) : nullptr,
        R > 0 ? g_ws.sort_temp.data_ptr() : nullptr,
        R > 0 ? g_ws.sort_cap : 0,
        reinterpret_cast<uint2*>(g_ws.ranges.data_ptr<int>()),
        g_ws.final_T.data_ptr<float>(),
        reinterpret_cast<uint32_t*>(g_ws.n_contrib.data_ptr<int>()),
        reinterpret_cast<uint32_t*>(g_ws.max_contrib.data_ptr<int>()),
        g_ws.out_color_hwc.data_ptr<float>(),
        g_ws.out_clamped_mask.data_ptr<uint8_t>()
    );

    return std::make_tuple(R, g_ws.out_color_hwc, g_ws.radii, g_ws.reg_sums);
}

void ftgs_raster_backward(
    int H, int W, int D,
    float t_val, float max_duration,
    float w_reg_op, float w_reg_sc, float w_gate,
    bool update_reloc, bool write_inactive_sh_zero,
    const torch::Tensor& dL_dpixels_hwc,
    const torch::Tensor& means, const torch::Tensor& vel,
    const torch::Tensor& times, const torch::Tensor& durations,
    const torch::Tensor& gates_raw, const torch::Tensor& opac_raw,
    const torch::Tensor& scales_raw, const torch::Tensor& quats_raw,
    const torch::Tensor& dc, const torch::Tensor& shs,
    const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix,
    float cx, float cy, float cz, float tan_fovx, float tan_fovy,
    torch::Tensor& g_means, torch::Tensor& g_vel,
    torch::Tensor& g_times, torch::Tensor& g_durations,
    torch::Tensor& g_gates, torch::Tensor& g_opac,
    torch::Tensor& g_scales, torch::Tensor& g_quats,
    torch::Tensor& g_dc, torch::Tensor& g_sh,
    const c10::optional<torch::Tensor>& reloc_grad2d,
    const c10::optional<torch::Tensor>& reloc_count
) {
    int P = int(means.size(0));
    int M = int(shs.size(1));
    auto stream = at::cuda::getCurrentCUDAStream();
    ftgs_launch_backward(
        stream, P, D, M, W, H, t_val, max_duration,
        w_reg_op, w_reg_sc, w_gate, update_reloc, write_inactive_sh_zero,
        reinterpret_cast<const uint2*>(g_ws.ranges.data_ptr<int>()),
        g_ws.R_cap > 0 ? reinterpret_cast<const uint32_t*>(g_ws.vals_sorted.data_ptr<int>()) : nullptr,
        reinterpret_cast<const float2*>(g_ws.points_xy.data_ptr<float>()),
        reinterpret_cast<const float4*>(g_ws.conic_opacity.data_ptr<float>()),
        g_ws.rgb.data_ptr<float>(),
        g_ws.final_T.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(g_ws.n_contrib.data_ptr<int>()),
        reinterpret_cast<const uint32_t*>(g_ws.max_contrib.data_ptr<int>()),
        dL_dpixels_hwc.data_ptr<float>(),
        g_ws.out_clamped_mask.data_ptr<uint8_t>(),
        g_ws.dL_dgrad.data_ptr<float>(),
        means.data_ptr<float>(), vel.data_ptr<float>(),
        times.data_ptr<float>(), durations.data_ptr<float>(),
        gates_raw.data_ptr<float>(), opac_raw.data_ptr<float>(),
        scales_raw.data_ptr<float>(), quats_raw.data_ptr<float>(),
        dc.data_ptr<float>(), shs.data_ptr<float>(),
        g_ws.radii.data_ptr<int>(), g_ws.cov3Ds.data_ptr<float>(),
        g_ws.clamped_rgb.data_ptr<uint8_t>(),
        viewmatrix.data_ptr<float>(), projmatrix.data_ptr<float>(), cx, cy, cz,
        tan_fovx, tan_fovy,
        g_means.data_ptr<float>(), g_vel.data_ptr<float>(),
        g_times.data_ptr<float>(), g_durations.data_ptr<float>(),
        g_gates.data_ptr<float>(), g_opac.data_ptr<float>(),
        g_scales.data_ptr<float>(), g_quats.data_ptr<float>(),
        g_dc.data_ptr<float>(), g_sh.data_ptr<float>(),
        update_reloc ? reloc_grad2d->data_ptr<float>() : nullptr,
        update_reloc ? reloc_count->data_ptr<float>() : nullptr
    );
}

void ftgs_raster_backward_fused_adam(
    int H, int W, int D,
    float t_val, float max_duration,
    float w_reg_op, float w_reg_sc, float w_gate,
    bool update_reloc,
    const torch::Tensor& dL_dpixels_hwc,
    torch::Tensor& means, torch::Tensor& vel,
    torch::Tensor& times, torch::Tensor& durations,
    torch::Tensor& gates_raw, torch::Tensor& opac_raw,
    torch::Tensor& scales_raw, torch::Tensor& quats_raw,
    torch::Tensor& dc, torch::Tensor& shs,
    const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix,
    float cx, float cy, float cz, float tan_fovx, float tan_fovy,
    const c10::optional<torch::Tensor>& reloc_grad2d,
    const c10::optional<torch::Tensor>& reloc_count,
    torch::Tensor& m_means, torch::Tensor& v_means, double ss_means,
    torch::Tensor& m_vel, torch::Tensor& v_vel, double ss_vel,
    torch::Tensor& m_times, torch::Tensor& v_times, double ss_times,
    torch::Tensor& m_dur, torch::Tensor& v_dur, double ss_dur,
    torch::Tensor& m_gates, torch::Tensor& v_gates, double ss_gates,
    torch::Tensor& m_opac, torch::Tensor& v_opac, double ss_opac,
    torch::Tensor& m_scales, torch::Tensor& v_scales, double ss_scales,
    torch::Tensor& m_quats, torch::Tensor& v_quats, double ss_quats,
    torch::Tensor& m_dc, torch::Tensor& v_dc, double ss_dc,
    torch::Tensor& m_sh, torch::Tensor& v_sh, double ss_sh,
    double b1, double b2, double eps_bc2
) {
    int P = int(means.size(0));
    int M = int(shs.size(1));
    FusedAdamState adam{
        m_means.data_ptr<float>(), v_means.data_ptr<float>(), float(ss_means),
        m_vel.data_ptr<float>(), v_vel.data_ptr<float>(), float(ss_vel),
        m_times.data_ptr<float>(), v_times.data_ptr<float>(), float(ss_times),
        m_dur.data_ptr<float>(), v_dur.data_ptr<float>(), float(ss_dur),
        m_gates.data_ptr<float>(), v_gates.data_ptr<float>(), float(ss_gates),
        m_opac.data_ptr<float>(), v_opac.data_ptr<float>(), float(ss_opac),
        m_scales.data_ptr<float>(), v_scales.data_ptr<float>(), float(ss_scales),
        m_quats.data_ptr<float>(), v_quats.data_ptr<float>(), float(ss_quats),
        m_dc.data_ptr<float>(), v_dc.data_ptr<float>(), float(ss_dc),
        m_sh.data_ptr<float>(), v_sh.data_ptr<float>(), float(ss_sh),
        float(b1), float(b2), float(1.0 - b1), float(1.0 - b2), float(eps_bc2)
    };
    ftgs_launch_backward_fused_adam(
        at::cuda::getCurrentCUDAStream(), P, D, M, W, H, t_val, max_duration,
        w_reg_op, w_reg_sc, w_gate, update_reloc,
        reinterpret_cast<const uint2*>(g_ws.ranges.data_ptr<int>()),
        g_ws.R_cap > 0 ? reinterpret_cast<const uint32_t*>(g_ws.vals_sorted.data_ptr<int>()) : nullptr,
        reinterpret_cast<const float2*>(g_ws.points_xy.data_ptr<float>()),
        reinterpret_cast<const float4*>(g_ws.conic_opacity.data_ptr<float>()),
        g_ws.rgb.data_ptr<float>(),
        g_ws.final_T.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(g_ws.n_contrib.data_ptr<int>()),
        reinterpret_cast<const uint32_t*>(g_ws.max_contrib.data_ptr<int>()),
        dL_dpixels_hwc.data_ptr<float>(),
        g_ws.out_clamped_mask.data_ptr<uint8_t>(),
        g_ws.dL_dgrad.data_ptr<float>(),
        means.data_ptr<float>(), vel.data_ptr<float>(),
        times.data_ptr<float>(), durations.data_ptr<float>(),
        gates_raw.data_ptr<float>(), opac_raw.data_ptr<float>(),
        scales_raw.data_ptr<float>(), quats_raw.data_ptr<float>(),
        dc.data_ptr<float>(), shs.data_ptr<float>(),
        g_ws.radii.data_ptr<int>(), g_ws.cov3Ds.data_ptr<float>(),
        g_ws.clamped_rgb.data_ptr<uint8_t>(),
        viewmatrix.data_ptr<float>(), projmatrix.data_ptr<float>(), cx, cy, cz,
        tan_fovx, tan_fovy,
        update_reloc ? reloc_grad2d->data_ptr<float>() : nullptr,
        update_reloc ? reloc_count->data_ptr<float>() : nullptr,
        adam
    );
}

static std::tuple<torch::Tensor, torch::Tensor> compute_relocation_fast(
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& ratios,
    const torch::Tensor& binoms
) {
    int N = int(opacities.size(0));
    int n_max = int(binoms.size(0));
    auto op_c = opacities.contiguous();
    auto sc_c = scales.contiguous();
    auto rt_c = ratios.clamp(1, n_max).to(torch::kInt32).contiguous();
    auto bn_c = binoms.contiguous();
    auto new_op = torch::empty_like(op_c);
    auto new_sc = torch::empty_like(sc_c);
    launch_compute_relocation(
        at::cuda::getCurrentCUDAStream(), N,
        op_c.data_ptr<float>(), sc_c.data_ptr<float>(), rt_c.data_ptr<int>(),
        bn_c.data_ptr<float>(), n_max,
        new_op.data_ptr<float>(), new_sc.data_ptr<float>()
    );
    return std::make_tuple(new_op, new_sc);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compute_relocation", &compute_relocation_fast);
    m.def("fused_cc_l1_ssim_fwd", &fused_cc_l1_ssim_fwd);
    m.def("fused_l1_ssim_bwd", &fused_l1_ssim_bwd);
    m.def("cc_bwd", &cc_bwd);
    m.def("lpips_norm_diff_lin_fb", &lpips_norm_diff_lin_fb);
    m.def("maxpool3x3_s2_fwd_f16", &maxpool3x3_s2_fwd_f16);
    m.def("maxpool3x3_s2_bwd_add_relu_f16", &maxpool3x3_s2_bwd_add_relu_f16);
    m.def("add_relu_mask_f16", &add_relu_mask_f16);
    m.def("bias_relu_f16_inplace", &bias_relu_f16_inplace);
    m.def("conv1_dgrad_accum_rgb", &conv1_dgrad_accum_rgb);
    m.def("fold_conv1_patches_accum_rgb", &fold_conv1_patches_accum_rgb);
    m.def("conv1_fwd_f32_norm_fb", &conv1_fwd_f32_norm_fb);
    m.def("fused_multi_adam", &fused_multi_adam);
    m.def("sparse_adam_sh", &sparse_adam_sh);
    m.def("ftgs_raster_forward", &ftgs_raster_forward);
    m.def("ftgs_raster_backward", &ftgs_raster_backward);
    m.def("ftgs_raster_backward_fused_adam", &ftgs_raster_backward_fused_adam);
}
