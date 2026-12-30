// Zero-PyTorch-header pure C ABI wrapper! Compiles in 0.05s instead of 15s!
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace fastgs {

struct ForwardResult {
    int num_rendered;
    int num_tiles;
};

ForwardResult runForward(
    int P, int D, int M,
    const float* bg,
    int W, int H, int W_full, int H_full, int crop_x0, int crop_y0,
    const float* means3D, const float* dc, const float* shs,
    const float* opacities_raw, const float* scales_raw, float scale_modifier, const float* rotations_raw,
    const float* viewmatrix, const float* projmatrix, const float* campos,
    float mult, float tan_fovx, float tan_fovy,
    float* out_color, int* radii, bool save_for_backward, bool bg_nonzero, cudaStream_t stream);

void runBackward(
    int P, int D, int M,
    const float* bg,
    int W, int H, int W_full, int H_full,
    const float* means3D, const float* dc, const float* shs,
    const float* scales_raw, float scale_modifier, const float* rotations_raw,
    const float* viewmatrix, const float* projmatrix, const float* campos,
    float tan_fovx, float tan_fovy, const int* radii, const float* out_color, const float* dL_dpix,
    float* grad_xyz, float* grad_dc, float* grad_sh,
    float* grad_scales_raw, float* grad_rotations_raw, float* grad_opacity_raw,
    bool record_stats, bool bg_nonzero, float sh_grad_scale, bool skip_sh_pos_grad,
    float* max_radii2D, float* xyz_grad_accum, float* xyz_grad_accum_abs, float* denom,
    cudaStream_t stream);

void runFusedL1SSIMBackward(
    int H, int W, int H_full, int W_full, int crop_x0, int crop_y0,
    float lambda_dssim, const float* img1, const float* img2, float* dL_dimg1, cudaStream_t stream);

float runSinglePassMetricScore(
    int P, int D, int M,
    const float* bg, int W, int H,
    const float* means3D, const float* dc, const float* shs,
    const float* opacities_raw, const float* scales_raw, float scale_modifier, const float* rotations_raw,
    const float* viewmatrix, const float* projmatrix, const float* campos,
    float mult, float tan_fovx, float tan_fovy,
    const float* gt_image, float loss_thresh, int* metric_count, bool bg_nonzero, cudaStream_t stream);

void launchFusedAdamStep(
    int P,
    float* xyz, float* g_xyz, float* m_xyz, float* v_xyz, float lr_xyz,
    float* fdc, float* g_fdc, float* m_fdc, float* v_fdc, float lr_fdc,
    float* opa, float* g_opa, float* m_opa, float* v_opa, float lr_opa,
    float* scl, float* g_scl, float* m_scl, float* v_scl, float lr_scl,
    float* rot, float* g_rot, float* m_rot, float* v_rot, float lr_rot,
    float b1, float b2, float eps,
    float inv_bc1, float inv_sqrt_bc2,
    const int* radii_opt, cudaStream_t stream);

void launchAdamSingleTensor(
    int P, int M_dim,
    float* param, float* grad, float* m, float* v,
    float lr, float b1, float b2, float eps,
    float inv_bc1, float inv_sqrt_bc2,
    const int* radii_opt, cudaStream_t stream);

} // namespace fastgs

extern "C" {

void c_fused_train_step(
    int P, int D, int M,
    int W, int H, int W_full, int H_full, int crop_x0, int crop_y0, int bg_nonzero,
    const float* bg,
    const float* means3D, const float* dc, const float* shs,
    const float* opacities_raw, const float* scales_raw, float scale_modifier, const float* rotations_raw,
    const float* viewmatrix, const float* projmatrix, const float* campos,
    float mult, float tan_fovx, float tan_fovy,
    const float* gt_image, float lambda_dssim,
    float* out_color, float* dL_dpix, int* radii,
    float* grad_xyz, float* grad_dc, float* grad_sh,
    float* grad_scales_raw, float* grad_rotations_raw, float* grad_opacity_raw,
    int record_stats, float sh_grad_scale, int skip_sh_pos_grad,
    float* max_radii2D, float* xyz_grad_accum, float* xyz_grad_accum_abs, float* denom,
    uintptr_t stream_ptr)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    bool bgnz = (bg_nonzero != 0);
    fastgs::runForward(
        P, D, M, bg, W, H, W_full, H_full, crop_x0, crop_y0,
        means3D, dc, shs, opacities_raw, scales_raw, scale_modifier, rotations_raw,
        viewmatrix, projmatrix, campos, mult, tan_fovx, tan_fovy,
        out_color, radii, true, bgnz, stream);
    fastgs::runFusedL1SSIMBackward(
        H, W, H_full, W_full, crop_x0, crop_y0,
        lambda_dssim, out_color, gt_image, dL_dpix, stream);
    fastgs::runBackward(
        P, D, M, bg, W, H, W_full, H_full,
        means3D, dc, shs, scales_raw, scale_modifier, rotations_raw,
        viewmatrix, projmatrix, campos, tan_fovx, tan_fovy, radii, out_color, dL_dpix,
        grad_xyz, grad_dc, grad_sh, grad_scales_raw, grad_rotations_raw, grad_opacity_raw,
        record_stats != 0, bgnz, sh_grad_scale, skip_sh_pos_grad != 0,
        max_radii2D, xyz_grad_accum, xyz_grad_accum_abs, denom, stream);
}

void c_render_forward_only(
    int P, int D, int M, int W, int H, int bg_nonzero,
    const float* bg,
    const float* means3D, const float* dc, const float* shs,
    const float* opacities_raw, const float* scales_raw, float scale_modifier, const float* rotations_raw,
    const float* viewmatrix, const float* projmatrix, const float* campos,
    float mult, float tan_fovx, float tan_fovy,
    float* out_color, int* radii, uintptr_t stream_ptr)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    fastgs::runForward(
        P, D, M, bg, W, H, W, H, 0, 0,
        means3D, dc, shs, opacities_raw, scales_raw, scale_modifier, rotations_raw,
        viewmatrix, projmatrix, campos, mult, tan_fovx, tan_fovy,
        out_color, radii, false, bg_nonzero != 0, stream);
}

float c_single_pass_metric_score(
    int P, int D, int M, int W, int H, int bg_nonzero,
    const float* bg,
    const float* means3D, const float* dc, const float* shs,
    const float* opacities_raw, const float* scales_raw, float scale_modifier, const float* rotations_raw,
    const float* viewmatrix, const float* projmatrix, const float* campos,
    float mult, float tan_fovx, float tan_fovy,
    const float* gt_image, float loss_thresh, int* metric_count, uintptr_t stream_ptr)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return fastgs::runSinglePassMetricScore(
        P, D, M, bg, W, H,
        means3D, dc, shs, opacities_raw, scales_raw, scale_modifier, rotations_raw,
        viewmatrix, projmatrix, campos, mult, tan_fovx, tan_fovy,
        gt_image, loss_thresh, metric_count, bg_nonzero != 0, stream);
}

void c_fused_adam5_step(
    int P,
    float* xyz, float* g_xyz, float* m_xyz, float* v_xyz, float lr_xyz,
    float* fdc, float* g_fdc, float* m_fdc, float* v_fdc, float lr_fdc,
    float* opa, float* g_opa, float* m_opa, float* v_opa, float lr_opa,
    float* scl, float* g_scl, float* m_scl, float* v_scl, float lr_scl,
    float* rot, float* g_rot, float* m_rot, float* v_rot, float lr_rot,
    int step, float b1, float b2, float eps,
    const int* radii_opt, uintptr_t stream_ptr)
{
    float bc1 = 1.0f - std::pow(b1, (float)step);
    float bc2 = 1.0f - std::pow(b2, (float)step);
    float inv_bc1 = 1.0f / bc1;
    float inv_sqrt_bc2 = 1.0f / std::sqrt(bc2);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    fastgs::launchFusedAdamStep(
        P,
        xyz, g_xyz, m_xyz, v_xyz, lr_xyz,
        fdc, g_fdc, m_fdc, v_fdc, lr_fdc,
        opa, g_opa, m_opa, v_opa, lr_opa,
        scl, g_scl, m_scl, v_scl, lr_scl,
        rot, g_rot, m_rot, v_rot, lr_rot,
        b1, b2, eps, inv_bc1, inv_sqrt_bc2, radii_opt, stream);
}

void c_adam_single_step(
    int P, int M_dim,
    float* param, float* grad, float* m, float* v,
    float lr, int step, float b1, float b2, float eps,
    const int* radii_opt, uintptr_t stream_ptr)
{
    float bc1 = 1.0f - std::pow(b1, (float)step);
    float bc2 = 1.0f - std::pow(b2, (float)step);
    float inv_bc1 = 1.0f / bc1;
    float inv_sqrt_bc2 = 1.0f / std::sqrt(bc2);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    fastgs::launchAdamSingleTensor(
        P, M_dim, param, grad, m, v,
        lr, b1, b2, eps, inv_bc1, inv_sqrt_bc2, radii_opt, stream);
}

} // extern "C"
