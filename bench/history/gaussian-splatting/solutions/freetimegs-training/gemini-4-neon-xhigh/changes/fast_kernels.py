# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Pure-ctypes CUDA kernels, CHW-native image ops, CUDA-graphed LPIPS, async prefetcher, and fused Adam."""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


_LIB_CACHE = None
_RASTER_LIB_CACHE = None


def _detect_sm_arch() -> str:
    env_arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if env_arch:
        first = env_arch.split()[0].split(";")[0].replace("+PTX", "").strip()
        if "." in first:
            major, minor = first.split(".")[:2]
            return f"sm_{major}{minor}"
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        return f"sm_{major}{minor}"
    return "sm_89"


def _compile_so(cu_file: Path, out_so: Path) -> Path:
    arch = _detect_sm_arch()
    tmp_so = out_so.with_suffix(".tmp.so")
    subprocess.run(
        [
            "nvcc",
            "-O3",
            f"-arch={arch}",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(cu_file),
            "-o",
            str(tmp_so),
        ],
        check=True,
    )
    os.replace(tmp_so, out_so)
    return out_so


def _bind_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float
    ci64 = ctypes.c_int64

    lib.launch_u8_hwc_to_f32_chw.argtypes = [vp, vp, ci, vp]
    lib.launch_u8_hwc_to_f32_chw_down2.argtypes = [vp, vp, ci, ci, ci, ci, vp]
    lib.launch_u8_hwc_crop_to_f32_chw.argtypes = [vp, vp, ci, ci, ci, ci, ci, vp]
    lib.launch_clamp_cc_chw_fwd.argtypes = [vp, vp, vp, ci, ci, vp, vp]
    lib.launch_clamp_cc_chw_bwd.argtypes = [vp, vp, vp, ci, ci, vp, vp, vp, vp, vp]
    lib.launch_compute_l1_grad_chw.argtypes = [vp, vp, vp, cf, cf, ci, vp]
    lib.launch_compute_relocation.argtypes = [ci, vp, vp, vp, vp, ci, vp, vp, vp]
    lib.launch_gaussian_prep_fwd.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, cf, ci, vp, ci, ci, vp, vp, vp, vp, vp
    ]
    lib.launch_gaussian_prep_bwd.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, cf, ci, vp, ci, vp, ci,
        cf, cf, cf, ci, vp, vp, vp, vp, ci,
        vp, vp, vp, vp, vp, vp, vp, vp, vp
    ]
    lib.launch_dense_adam.argtypes = [vp, vp, vp, vp, ci, cf, cf, cf, cf, ci64, cf, cf, vp]
    lib.launch_sparse_adam.argtypes = [vp, vp, vp, vp, vp, ci, ci, cf, cf, cf, cf, ci64, cf, vp]
    lib.launch_sparse_adam_per_row.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, cf, cf, cf, cf, cf, vp]
    lib.launch_inc_visible_steps.argtypes = [vp, vp, ci, vp]
    lib.launch_update_train_state.argtypes = [vp, vp, vp, vp, ci, vp]
    lib.launch_lpips_prep_b2_nhwc_fp16.argtypes = [
        vp, vp, vp, cf, cf, cf, cf, cf, cf, ci, vp
    ]
    lib.launch_conv1_col2im_s4_11x11_chw_f32.argtypes = [
        vp, vp, cf, cf, cf, ci, ci, ci, ci, vp, vp
    ]
    lib.launch_lpips_norm_diff_grad_nhwc_fp16.argtypes = [
        vp, vp, vp, ci, ci, vp, vp, ci, ci, cf, vp
    ]
    lib.launch_conv1_bwd_direct_s4_11x11_chw_f32.argtypes = [
        vp, vp, vp, cf, cf, cf, ci, ci, ci, ci, vp, vp
    ]
    lib.launch_relu_maxpool3x3_s2_b2_nhwc_fp16.argtypes = [
        vp, vp, vp, ci, ci, ci, ci, ci, vp
    ]
    lib.launch_maxpool3x3_s2_bwd_u8_nhwc_fp16.argtypes = [
        vp, vp, vp, ci, ci, ci, ci, ci, vp
    ]
    lib.launch_fused_non_sh_lazy_adam.argtypes = (
        [ci, ci, vp, vp, vp, vp, vp, ci, cf, cf, cf]
        + [vp, vp, vp, vp, cf]  # op
        + [vp, vp, vp, vp, cf]  # sc
        + [vp, vp, vp, vp, cf, ci]  # gt
        + [vp, vp, vp, vp, cf, cf]  # mn
        + [vp, vp, vp, vp, cf, cf]  # vl
        + [vp, vp, vp, vp, cf]  # qt
        + [vp, vp, vp, vp, cf]  # s0
        + [vp, vp, vp, vp, cf]  # tm
        + [vp, vp, vp, vp, cf]  # dr
        + [vp]  # stream
    )
    lib.launch_flush_non_sh_lazy_adam.argtypes = (
        [ci, vp, vp, vp, vp, ci, cf, cf]
        + [vp, vp, vp, cf, ci]  # gt
        + [vp, vp, vp, cf] * 6  # mn, vl, qt, s0, tm, dr
        + [vp]  # stream
    )
    return lib


def get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    src_dir = Path(__file__).resolve().parent
    prebuilt = src_dir / "_ftgs_kernels_ext.so"
    if prebuilt.is_file():
        _LIB_CACHE = _bind_lib(prebuilt)
        return _LIB_CACHE

    cu_file = src_dir / "_ftgs_kernels.cu"
    digest = hashlib.sha256(cu_file.read_bytes()).hexdigest()[:12]
    ext_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/cache/extensions"))
    ext_root.mkdir(parents=True, exist_ok=True)
    cached_so = ext_root / f"ftgs_kernels_{digest}.so"
    if not cached_so.is_file():
        _compile_so(cu_file, cached_so)
    _LIB_CACHE = _bind_lib(cached_so)
    return _LIB_CACHE


def _bind_raster_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float
    cu32 = ctypes.c_uint32
    cs = ctypes.c_size_t

    lib.query_cub_scan_temp_bytes.argtypes = [ci]
    lib.query_cub_scan_temp_bytes.restype = cs
    lib.query_cub_sort_temp_bytes.argtypes = [ci, ci]
    lib.query_cub_sort_temp_bytes.restype = cs
    lib.query_cub_sort_temp_bytes_u32.argtypes = [ci]
    lib.query_cub_sort_temp_bytes_u32.restype = cs
    lib.launch_raster_preprocess_and_scan.argtypes = (
        [ci] * 6
        + [vp] * 11
        + [cf, ci, vp, ci, vp, vp, vp, cf]
        + [vp] * 10
        + [cs, vp]
    )
    lib.launch_raster_sort_and_render_fwd.argtypes = (
        [ci] * 5 + [cf, cu32, ci] + [vp] * 12 + [cs] + [vp] * 5
    )
    lib.launch_raster_sort_and_render_fwd_u32.argtypes = (
        [ci] * 5 + [cf, cu32, ci] + [vp] * 12 + [cs] + [vp] * 5
    )
    lib.launch_raster_bwd.argtypes = (
        [ci] * 6
        + [cu32]
        + [vp] * 9
        + [ci]
        + [vp] * 10
        + [cf, ci, vp, ci]
        + [vp] * 5
        + [cf] * 3
        + [ci] * 2
        + [vp] * 12
        + [ci, vp]
    )
    lib.launch_raster_bwd_fused_lazy.argtypes = (
        [ci] * 6
        + [cu32]
        + [vp] * 9
        + [ci]
        + [vp] * 10
        + [cf, ci, vp, ci]
        + [vp] * 5
        + [cf] * 3
        + [ci]
        + [vp] * 5
        + [ci]
        + [cf] * 4
        + [ci, ci]
        + [vp] * 11
        + [ci, vp]
    )
    lib.launch_flush_lazy_adam_sh_n.argtypes = [
        ci, ci, vp, vp, vp, vp, vp, ci, cf, cf, cf, vp
    ]
    return lib


def get_raster_lib() -> ctypes.CDLL:
    global _RASTER_LIB_CACHE
    if _RASTER_LIB_CACHE is not None:
        return _RASTER_LIB_CACHE

    src_dir = Path(__file__).resolve().parent
    prebuilt = src_dir / "_ftgs_rasterizer_ext.so"
    if prebuilt.is_file():
        _RASTER_LIB_CACHE = _bind_raster_lib(prebuilt)
        return _RASTER_LIB_CACHE

    cu_file = src_dir / "_ftgs_rasterizer.cu"
    digest = hashlib.sha256(cu_file.read_bytes()).hexdigest()[:12]
    ext_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/cache/extensions"))
    ext_root.mkdir(parents=True, exist_ok=True)
    cached_so = ext_root / f"ftgs_rasterizer_{digest}.so"
    if not cached_so.is_file():
        _compile_so(cu_file, cached_so)
    _RASTER_LIB_CACHE = _bind_raster_lib(cached_so)
    return _RASTER_LIB_CACHE


def compute_relocation_fast(
    opacities: Tensor, scales: Tensor, ratios: Tensor, binoms: Tensor
) -> tuple[Tensor, Tensor]:
    N = int(opacities.shape[0])
    n_max = int(binoms.shape[0])
    op_c = opacities.contiguous()
    sc_c = scales.contiguous()
    rat_c = ratios.clamp(min=1, max=n_max).int().contiguous()
    bin_c = binoms.contiguous()
    new_op = torch.empty_like(op_c)
    new_sc = torch.empty_like(sc_c)
    if N > 0:
        stream = torch.cuda.current_stream().cuda_stream
        get_lib().launch_compute_relocation(
            N,
            op_c.data_ptr(),
            sc_c.data_ptr(),
            rat_c.data_ptr(),
            bin_c.data_ptr(),
            n_max,
            new_op.data_ptr(),
            new_sc.data_ptr(),
            stream,
        )
    return new_op, new_sc


def update_train_state_fast(
    means2d_grad: Tensor, radii: Tensor, grad2d_acc: Tensor, count_acc: Tensor
):
    N = int(radii.size(0))
    if N == 0:
        return
    stream = torch.cuda.current_stream().cuda_stream
    get_lib().launch_update_train_state(
        means2d_grad.data_ptr(),
        radii.data_ptr(),
        grad2d_acc.data_ptr(),
        count_acc.data_ptr(),
        N,
        stream,
    )


def inc_visible_steps_fast(radii: Tensor, row_steps: Tensor):
    N = int(radii.size(0))
    if N == 0:
        return
    stream = torch.cuda.current_stream().cuda_stream
    get_lib().launch_inc_visible_steps(radii.data_ptr(), row_steps.data_ptr(), N, stream)


def u8_hwc_to_f32_chw(rgb_u8: Tensor, out: Tensor | None = None) -> Tensor:
    H, W = int(rgb_u8.shape[1]), int(rgb_u8.shape[2])
    if out is None:
        out = torch.empty((1, 3, H, W), device=rgb_u8.device, dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream
    get_lib().launch_u8_hwc_to_f32_chw(rgb_u8.data_ptr(), out.data_ptr(), H * W, stream)
    return out


def u8_hwc_to_f32_chw_down2(rgb_u8: Tensor, out: Tensor | None = None) -> Tensor:
    H_in, W_in = int(rgb_u8.shape[1]), int(rgb_u8.shape[2])
    H_out, W_out = H_in // 2, W_in // 2
    if out is None:
        out = torch.empty((1, 3, H_out, W_out), device=rgb_u8.device, dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream
    get_lib().launch_u8_hwc_to_f32_chw_down2(
        rgb_u8.data_ptr(), out.data_ptr(), H_in, W_in, H_out, W_out, stream
    )
    return out


def u8_hwc_crop_to_f32_chw(
    rgb_u8: Tensor, y0: int, x0: int, H_out: int, W_out: int, out: Tensor | None = None
) -> Tensor:
    W_in = int(rgb_u8.shape[2])
    if out is None:
        out = torch.empty((1, 3, H_out, W_out), device=rgb_u8.device, dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream
    get_lib().launch_u8_hwc_crop_to_f32_chw(
        rgb_u8.data_ptr(), out.data_ptr(), W_in, y0, x0, H_out, W_out, stream
    )
    return out


class _ClampCCChwFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        raw_chw: Tensor,
        mat3x3: Tensor | None,
        vec3: Tensor | None,
        partial_buf: Tensor,
        out_buf: Tensor | None,
    ):
        H, W = int(raw_chw.shape[1]), int(raw_chw.shape[2])
        P = H * W
        if out_buf is not None and out_buf.shape == (1, 3, H, W):
            out = out_buf
        else:
            out = torch.empty((1, 3, H, W), device=raw_chw.device, dtype=torch.float32)
        use_cc = 1 if (mat3x3 is not None and vec3 is not None) else 0
        m_ptr = mat3x3.data_ptr() if use_cc else 0
        v_ptr = vec3.data_ptr() if use_cc else 0
        stream = torch.cuda.current_stream().cuda_stream
        get_lib().launch_clamp_cc_chw_fwd(
            raw_chw.data_ptr(), m_ptr, v_ptr, use_cc, P, out.data_ptr(), stream
        )
        ctx.save_for_backward(
            raw_chw,
            mat3x3 if use_cc else torch.empty(0, device=raw_chw.device),
        )
        ctx.use_cc = use_cc
        ctx.partial_buf = partial_buf
        return out

    @staticmethod
    def backward(ctx, d_out_chw: Tensor):
        raw_chw, mat3x3 = ctx.saved_tensors
        d_out_c = d_out_chw.contiguous()
        H, W = int(raw_chw.shape[1]), int(raw_chw.shape[2])
        P = H * W
        d_raw = torch.empty_like(raw_chw)
        stream = torch.cuda.current_stream().cuda_stream
        if ctx.use_cc:
            d_mat = torch.empty((3, 3), device=raw_chw.device, dtype=torch.float32)
            d_vec = torch.empty((3,), device=raw_chw.device, dtype=torch.float32)
            get_lib().launch_clamp_cc_chw_bwd(
                raw_chw.data_ptr(),
                d_out_c.data_ptr(),
                mat3x3.data_ptr(),
                1,
                P,
                d_raw.data_ptr(),
                ctx.partial_buf.data_ptr(),
                d_mat.data_ptr(),
                d_vec.data_ptr(),
                stream,
            )
            return d_raw, d_mat, d_vec, None, None
        get_lib().launch_clamp_cc_chw_bwd(
            raw_chw.data_ptr(),
            d_out_c.data_ptr(),
            0,
            0,
            P,
            d_raw.data_ptr(),
            0,
            0,
            0,
            stream,
        )
        return d_raw, None, None, None, None


def clamp_cc_chw(
    raw_chw: Tensor,
    mat3x3: Tensor | None,
    vec3: Tensor | None,
    partial_buf: Tensor,
    out_buf: Tensor | None = None,
) -> Tensor:
    return _ClampCCChwFn.apply(raw_chw, mat3x3, vec3, partial_buf, out_buf)


class _FusedL1ChwFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred_chw: Tensor, gt_chw: Tensor, zero_scalar: Tensor):
        ctx.save_for_backward(pred_chw, gt_chw)
        return zero_scalar

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        pred_chw, gt_chw = ctx.saved_tensors
        total = int(pred_chw.numel())
        grad_pred = torch.empty_like(pred_chw)
        scale = float(grad_output.item()) / float(total) if grad_output.ndim == 0 else 1.0 / float(total)
        stream = torch.cuda.current_stream().cuda_stream
        get_lib().launch_compute_l1_grad_chw(
            pred_chw.data_ptr(), gt_chw.data_ptr(), grad_pred.data_ptr(), scale, 0.0, total, stream
        )
        return grad_pred, None, None


class _FusedL1WeightedChwFn(torch.autograd.Function):
    """Zero-sync fused L1 (+ optional MSE) loss (weights passed as floats, no .item() sync!)."""

    @staticmethod
    def forward(
        ctx,
        pred_chw: Tensor,
        gt_chw: Tensor,
        weight_l1: float,
        weight_mse: float,
        zero_scalar: Tensor,
    ):
        ctx.save_for_backward(pred_chw, gt_chw)
        ctx.weight_l1 = float(weight_l1)
        ctx.weight_mse = float(weight_mse)
        return zero_scalar

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        pred_chw, gt_chw = ctx.saved_tensors
        total = int(pred_chw.numel())
        grad_pred = torch.empty_like(pred_chw)
        scale_l1 = ctx.weight_l1 / float(total)
        scale_mse = ctx.weight_mse if ctx.weight_mse < 0.0 else ((2.0 * ctx.weight_mse) / float(total))
        stream = torch.cuda.current_stream().cuda_stream
        get_lib().launch_compute_l1_grad_chw(
            pred_chw.data_ptr(),
            gt_chw.data_ptr(),
            grad_pred.data_ptr(),
            scale_l1,
            scale_mse,
            total,
            stream,
        )
        return grad_pred, None, None, None, None


def fused_l1_loss_chw(
    pred_chw: Tensor,
    gt_chw: Tensor,
    weight_l1: float,
    zero_scalar: Tensor,
    weight_mse: float = 0.0,
) -> Tensor:
    return _FusedL1WeightedChwFn.apply(pred_chw, gt_chw, weight_l1, weight_mse, zero_scalar)


class _FusedGaussianPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means: Tensor,
        vel: Tensor,
        times: Tensor,
        durations: Tensor,
        opacities: Tensor,
        marginal_gates: Tensor,
        scales: Tensor,
        quats: Tensor,
        t_tensor: Tensor,
        max_duration: float,
        static_mask: Tensor | None,
        radii_box: list,
        w_reg_op: float,
        w_reg_scale: float,
        w_gate: float,
    ):
        N = int(means.size(0))
        dev = means.device
        means_t = torch.empty((N, 3), device=dev, dtype=torch.float32)
        opacities_t = torch.empty((N, 1), device=dev, dtype=torch.float32)
        scales_exp = torch.empty((N, 3), device=dev, dtype=torch.float32)
        quats_norm = torch.empty((N, 4), device=dev, dtype=torch.float32)
        has_sm = 1 if (static_mask is not None and static_mask.numel() > 0) else 0
        sm_ptr = static_mask.data_ptr() if has_sm else 0
        inf_dur = 1 if float(max_duration) == float("inf") else 0
        stream = torch.cuda.current_stream().cuda_stream
        get_lib().launch_gaussian_prep_fwd(
            means.data_ptr(),
            vel.data_ptr(),
            times.data_ptr(),
            durations.data_ptr(),
            opacities.data_ptr(),
            marginal_gates.data_ptr(),
            scales.data_ptr(),
            quats.data_ptr(),
            t_tensor.data_ptr(),
            0.0 if inf_dur else float(max_duration),
            inf_dur,
            sm_ptr,
            has_sm,
            N,
            means_t.data_ptr(),
            opacities_t.data_ptr(),
            scales_exp.data_ptr(),
            quats_norm.data_ptr(),
            stream,
        )
        ctx.save_for_backward(
            vel,
            times,
            durations,
            opacities,
            marginal_gates,
            scales_exp,
            quats,
            t_tensor,
            static_mask if has_sm else torch.empty(0, device=dev, dtype=torch.bool),
        )
        ctx.max_duration = float(max_duration)
        ctx.inf_dur = inf_dur
        ctx.radii_box = radii_box
        ctx.w_reg_op = float(w_reg_op)
        ctx.w_reg_scale = float(w_reg_scale)
        ctx.w_gate = float(w_gate)
        ctx.gate_requires_grad = bool(marginal_gates.requires_grad)
        ctx.has_sm = has_sm
        return means_t, opacities_t, scales_exp, quats_norm

    @staticmethod
    def backward(ctx, d_means_t, d_op_t, d_scales_exp, d_quats_norm):
        (
            vel,
            times,
            durations,
            opacities,
            marginal_gates,
            scales_exp,
            quats,
            t_tensor,
            static_mask_saved,
        ) = ctx.saved_tensors
        N = int(vel.size(0))
        dev = vel.device
        g_means = torch.empty((N, 3), device=dev, dtype=torch.float32)
        g_vel = torch.empty((N, 3), device=dev, dtype=torch.float32)
        g_times = torch.empty((N, 1), device=dev, dtype=torch.float32)
        g_durations = torch.empty((N, 1), device=dev, dtype=torch.float32)
        g_opacities = torch.empty((N, 1), device=dev, dtype=torch.float32)
        g_gates = (
            torch.empty((N, 1), device=dev, dtype=torch.float32)
            if ctx.gate_requires_grad
            else None
        )
        g_scales = torch.empty((N, 3), device=dev, dtype=torch.float32)
        g_quats = torch.empty((N, 4), device=dev, dtype=torch.float32)

        radii = ctx.radii_box[0] if ctx.radii_box else None
        has_r = 1 if (radii is not None and radii.numel() > 0) else 0
        r_ptr = radii.data_ptr() if has_r else 0
        sm_ptr = static_mask_saved.data_ptr() if ctx.has_sm else 0
        d_m = d_means_t.contiguous()
        d_o = d_op_t.contiguous()
        d_s = d_scales_exp.contiguous()
        d_q = d_quats_norm.contiguous()
        stream = torch.cuda.current_stream().cuda_stream
        get_lib().launch_gaussian_prep_bwd(
            vel.data_ptr(),
            times.data_ptr(),
            durations.data_ptr(),
            opacities.data_ptr(),
            marginal_gates.data_ptr(),
            scales_exp.data_ptr(),
            quats.data_ptr(),
            t_tensor.data_ptr(),
            0.0 if ctx.inf_dur else ctx.max_duration,
            ctx.inf_dur,
            sm_ptr,
            ctx.has_sm,
            r_ptr,
            has_r,
            ctx.w_reg_op,
            ctx.w_reg_scale,
            ctx.w_gate,
            1 if ctx.gate_requires_grad else 0,
            d_m.data_ptr(),
            d_o.data_ptr(),
            d_s.data_ptr(),
            d_q.data_ptr(),
            N,
            g_means.data_ptr(),
            g_vel.data_ptr(),
            g_times.data_ptr(),
            g_durations.data_ptr(),
            g_opacities.data_ptr(),
            g_gates.data_ptr() if g_gates is not None else 0,
            g_scales.data_ptr(),
            g_quats.data_ptr(),
            stream,
        )
        return (
            g_means, g_vel, g_times, g_durations, g_opacities, g_gates, g_scales, g_quats,
            None, None, None, None, None, None, None,
        )


def fused_gaussian_prep(
    gs,
    t_tensor: Tensor,
    radii_box: list,
    w_reg_op: float,
    w_reg_scale: float,
    w_gate: float,
):
    static_mask = getattr(gs, "static_mask", None)
    return _FusedGaussianPrepFn.apply(
        gs.means,
        gs.velocity_model,
        gs.times,
        gs.durations,
        gs.opacities,
        gs.marginal_gates,
        gs.scales,
        gs.quats,
        t_tensor,
        float(gs.max_duration),
        static_mask,
        radii_box,
        w_reg_op,
        w_reg_scale,
        w_gate,
    )


class FastColorCorrectors(nn.Module):
    """Vectorized drop-in training wrapper for ColorCorrectors with exact sync-back."""

    def __init__(self, cc):
        super().__init__()
        self._orig = cc
        device = cc._correctors[0].mat.device
        self.mats = nn.Parameter(
            torch.stack([c.mat.detach().clone() for c in cc._correctors]).to(device)
        )
        self.vecs = nn.Parameter(
            torch.stack([c.vec.detach().clone() for c in cc._correctors]).to(device)
        )
        self.register_buffer("eye", torch.eye(3, device=device, dtype=self.mats.dtype))
        ref = getattr(cc, "reference_views", None)
        if ref is not None:
            self.register_buffer("ref_idx", torch.tensor(ref, device=device, dtype=torch.long))
        else:
            self.ref_idx = None

    def get_effective_affine(self, cam_id: int) -> tuple[Tensor, Tensor]:
        if self.ref_idx is None:
            return (self.eye + self.mats[cam_id]).contiguous(), self.vecs[cam_id].contiguous()
        ref_mat = self.mats.index_select(0, self.ref_idx).mean(0)
        ref_vec = self.vecs.index_select(0, self.ref_idx).mean(0)
        return (
            (self.eye + (self.mats[cam_id] - ref_mat)).contiguous(),
            (self.vecs[cam_id] - ref_vec).contiguous(),
        )

    def forward_batch(self, cam_ids: Sequence[int], rgb: Tensor) -> Tensor:
        if len(cam_ids) == 1:
            mat, vec = self.get_effective_affine(cam_ids[0])
            return rgb @ mat + vec
        idx = torch.tensor(cam_ids, device=rgb.device, dtype=torch.long)
        if self.ref_idx is None:
            mats = self.eye.unsqueeze(0) + self.mats.index_select(0, idx)
            vecs = self.vecs.index_select(0, idx)
        else:
            ref_mat = self.mats.index_select(0, self.ref_idx).mean(0)
            ref_vec = self.vecs.index_select(0, self.ref_idx).mean(0)
            mats = self.eye.unsqueeze(0) + (self.mats.index_select(0, idx) - ref_mat)
            vecs = self.vecs.index_select(0, idx) - ref_vec
        return torch.einsum("bhwc,bcd->bhwd", rgb, mats) + vecs[:, None, None, :]

    def regularize(self) -> Tensor:
        return self.mats.square().sum() + self.vecs.square().sum()

    @torch.no_grad()
    def sync_to_orig(self):
        for i, c in enumerate(self._orig._correctors):
            c.mat.copy_(self.mats[i])
            c.vec.copy_(self.vecs[i])


class _FastLPIPSChwFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred_chw: Tensor, gt_chw: Tensor, runner: "FastAlexLPIPS"):
        grad_pred = runner.run_graph_chw(pred_chw, gt_chw)
        ctx.save_for_backward(grad_pred)
        return runner.zero_scalar

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (grad_pred,) = ctx.saved_tensors
        return grad_pred * grad_output, None, None


class FastAlexLPIPS:
    """CUDA-graphed Batch-2 FP16 Tensor-Core AlexNet LPIPS with explicit deterministic forward-conv backward."""

    def __init__(self, lpips_metric):
        net = lpips_metric.net.cuda().eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net.half().to(memory_format=torch.channels_last)
        shift_f = self.net.scaling_layer.shift.detach().float().reshape(3).cpu().tolist()
        scale_f = self.net.scaling_layer.scale.detach().float().reshape(3).cpu().tolist()
        self.sh0, self.sh1, self.sh2 = float(shift_f[0]), float(shift_f[1]), float(shift_f[2])
        self.is0, self.is1, self.is2 = 1.0 / float(scale_f[0]), 1.0 / float(scale_f[1]), 1.0 / float(scale_f[2])

        c1 = list(self.net.net.slice1.children())[0]
        c2 = list(self.net.net.slice2.children())[1]
        c3 = list(self.net.net.slice3.children())[1]
        c4 = list(self.net.net.slice4.children())[0]
        c5 = list(self.net.net.slice5.children())[0]

        def _prep_w(conv):
            return conv.weight.detach().half().contiguous(memory_format=torch.channels_last)

        def _prep_b(conv):
            return conv.bias.detach().half().contiguous()

        def _prep_w_flip(conv):
            return (
                conv.weight.detach()
                .flip(-1, -2)
                .transpose(0, 1)
                .half()
                .contiguous(memory_format=torch.channels_last)
            )

        self.w1, self.b1 = _prep_w(c1), _prep_b(c1)
        self.w2, self.b2 = _prep_w(c2), _prep_b(c2)
        self.w3, self.b3 = _prep_w(c3), _prep_b(c3)
        self.w4, self.b4 = _prep_w(c4), _prep_b(c4)
        self.w5, self.b5 = _prep_w(c5), _prep_b(c5)
        self.w2_flip = _prep_w_flip(c2)
        self.w3_flip = _prep_w_flip(c3)
        self.w4_flip = _prep_w_flip(c4)
        self.w5_flip = _prep_w_flip(c5)
        # (64, 3, 11, 11) -> (11, 11, 3, 64) fp16 for direct smem-tiled conv1 backward (zero 62MB cols!)
        self.w1_k3c = c1.weight.detach().permute(2, 3, 1, 0).half().contiguous()
        self.w1_mat = c1.weight.detach().permute(0, 2, 3, 1).reshape(64, 363).half().contiguous()

        self.lin_weights = [
            self.net.lins[k].model[1].weight.detach().reshape(-1).float().contiguous()
            for k in range(self.net.L)
        ]
        self.zero_scalar = torch.zeros((), device="cuda", dtype=torch.float32)
        self._graphs: dict[tuple[int, int], tuple] = {}

    def _build_graph_chw(self, H: int, W: int, pred_ext: Tensor | None = None, gt_ext: Tensor | None = None):
        lib = get_lib()
        use_ext_p = pred_ext is not None and pred_ext.is_contiguous() and pred_ext.shape == (1, 3, H, W)
        use_ext_g = gt_ext is not None and gt_ext.is_contiguous() and gt_ext.shape == (1, 3, H, W)
        orig_p = pred_ext.detach().clone() if use_ext_p else None
        orig_g = gt_ext.detach().clone() if use_ext_g else None
        pred_buf = pred_ext.detach() if use_ext_p else torch.empty((1, 3, H, W), device="cuda", dtype=torch.float32)
        gt_buf = gt_ext.detach() if use_ext_g else torch.empty((1, 3, H, W), device="cuda", dtype=torch.float32)
        inp_b2 = torch.empty((2, 3, H, W), device="cuda", dtype=torch.float16).to(
            memory_format=torch.channels_last
        )
        grad_out = torch.empty((1, 3, H, W), device="cuda", dtype=torch.float32)
        pred_buf.fill_(0.5)
        gt_buf.fill_(0.5)
        P_in = H * W

        def _norm_diff_relu_add(h_b2: Tensor, d_in: Tensor | None, lin_w: Tensor, stream: int) -> Tensor:
            h0 = h_b2[0:1]
            h1_s = h_b2[1:2]
            d_out = torch.empty_like(h0)
            C = int(h0.size(1))
            P_k = int(h0.size(2) * h0.size(3))
            lib.launch_lpips_norm_diff_grad_nhwc_fp16(
                h0.data_ptr(),
                h1_s.data_ptr(),
                d_in.data_ptr() if d_in is not None else 0,
                1 if d_in is not None else 0,
                1,
                lin_w.data_ptr(),
                d_out.data_ptr(),
                P_k,
                C,
                1.0,
                stream,
            )
            return d_out

        def _relu_maxpool3x3_s2(h_b2: Tensor, stream: int) -> tuple[Tensor, Tensor]:
            C = int(h_b2.size(1))
            H_in, W_in = int(h_b2.size(2)), int(h_b2.size(3))
            H_out = (H_in - 3) // 2 + 1
            W_out = (W_in - 3) // 2 + 1
            out_b2 = torch.empty((2, C, H_out, W_out), device="cuda", dtype=torch.float16).to(
                memory_format=torch.channels_last
            )
            argmax_b0 = torch.empty((H_out, W_out, C), device="cuda", dtype=torch.uint8)
            lib.launch_relu_maxpool3x3_s2_b2_nhwc_fp16(
                h_b2.data_ptr(), out_b2.data_ptr(), argmax_b0.data_ptr(),
                H_in, W_in, H_out, W_out, C, stream,
            )
            return out_b2, argmax_b0

        def _maxpool3x3_s2_bwd(d_pool: Tensor, argmax_b0: Tensor, H_in: int, W_in: int, stream: int) -> Tensor:
            C = int(d_pool.size(1))
            H_out, W_out = int(d_pool.size(2)), int(d_pool.size(3))
            d_in = torch.empty((1, C, H_in, W_in), device="cuda", dtype=torch.float16).to(
                memory_format=torch.channels_last
            )
            lib.launch_maxpool3x3_s2_bwd_u8_nhwc_fp16(
                d_pool.data_ptr(), argmax_b0.data_ptr(), d_in.data_ptr(),
                H_in, W_in, H_out, W_out, C, stream,
            )
            return d_in

        def forward_and_grad():
            with torch.no_grad():
                stream = torch.cuda.current_stream().cuda_stream
                lib.launch_lpips_prep_b2_nhwc_fp16(
                    pred_buf.data_ptr(),
                    gt_buf.data_ptr(),
                    inp_b2.data_ptr(),
                    self.sh0, self.sh1, self.sh2,
                    self.is0, self.is1, self.is2,
                    P_in,
                    stream,
                )
                # h1, h2, h5 kept pre-ReLU: fused ReLU inside relu_maxpool and norm_diff_grad!
                h1 = F.conv2d(inp_b2, self.w1, self.b1, stride=4, padding=2)
                p1, idx1 = _relu_maxpool3x3_s2(h1, stream)
                h2 = F.conv2d(p1, self.w2, self.b2, padding=2)
                p2, idx2 = _relu_maxpool3x3_s2(h2, stream)
                h3 = F.relu_(F.conv2d(p2, self.w3, self.b3, padding=1))
                h4 = F.relu_(F.conv2d(h3, self.w4, self.b4, padding=1))
                h5 = F.conv2d(h4, self.w5, self.b5, padding=1)

                d = _norm_diff_relu_add(h5, None, self.lin_weights[4], stream)
                d = F.conv2d(d, self.w5_flip, padding=1)
                d = _norm_diff_relu_add(h4, d, self.lin_weights[3], stream)
                d = F.conv2d(d, self.w4_flip, padding=1)
                d = _norm_diff_relu_add(h3, d, self.lin_weights[2], stream)
                d = F.conv2d(d, self.w3_flip, padding=1)
                d = _maxpool3x3_s2_bwd(d, idx2, int(h2.size(2)), int(h2.size(3)), stream)
                d = _norm_diff_relu_add(h2, d, self.lin_weights[1], stream)
                d = F.conv2d(d, self.w2_flip, padding=2)
                d = _maxpool3x3_s2_bwd(d, idx1, int(h1.size(2)), int(h1.size(3)), stream)
                d = _norm_diff_relu_add(h1, d, self.lin_weights[0], stream)

                H1, W1 = int(h1.size(2)), int(h1.size(3))
                cols = torch.mm(d.permute(0, 2, 3, 1).reshape(H1 * W1, 64), self.w1_mat)
                lib.launch_conv1_col2im_s4_11x11_chw_f32(
                    cols.data_ptr(),
                    pred_buf.data_ptr(),
                    2.0 * self.is0, 2.0 * self.is1, 2.0 * self.is2,
                    H, W, H1, W1,
                    grad_out.data_ptr(),
                    stream,
                )
                return grad_out

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                forward_and_grad()
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            grad_buf = forward_and_grad()

        if orig_p is not None:
            pred_buf.copy_(orig_p)
        if orig_g is not None:
            gt_buf.copy_(orig_g)
        self._graphs[(H, W)] = (graph, pred_buf, gt_buf, grad_buf, inp_b2)
        return self._graphs[(H, W)]

    def bind_buffers(self, pred_buf: Tensor, gt_buf: Tensor):
        """Pre-build CUDA graph bound directly to persistent (1, 3, H, W) buffers for zero-copy replay."""
        H, W = int(pred_buf.shape[2]), int(pred_buf.shape[3])
        if (H, W) not in self._graphs:
            self._build_graph_chw(H, W, pred_ext=pred_buf, gt_ext=gt_buf)

    def run_graph_chw(self, pred_chw: Tensor, gt_chw: Tensor) -> Tensor:
        H, W = int(pred_chw.shape[2]), int(pred_chw.shape[3])
        entry = self._graphs.get((H, W))
        if entry is None:
            entry = self._build_graph_chw(H, W)
        graph, pred_buf, gt_buf, grad_buf, _inp_b2 = entry
        if pred_chw.data_ptr() != pred_buf.data_ptr():
            pred_buf.copy_(pred_chw.detach())
        if gt_chw.data_ptr() != gt_buf.data_ptr():
            gt_buf.copy_(gt_chw.detach())
        graph.replay()
        return grad_buf

    def __call__(self, pred_chw: Tensor, gt_chw: Tensor) -> Tensor:
        return _FastLPIPSChwFn.apply(pred_chw, gt_chw, self)


class AsyncMemmapPrefetcher:
    """Multi-threaded pinned-memory prefetcher with async CUDA H2D copy stream."""

    def __init__(
        self,
        rgb_memmap: Tensor,
        schedule: Sequence[tuple[int, Sequence[int]]],
        shape: tuple[int, int],
        batch_size: int = 1,
        num_workers: int = 12,
        queue_size: int = 32,
    ):
        self.rgb_memmap = rgb_memmap
        self.schedule = schedule
        self.total = len(schedule)
        self.H, self.W = shape
        self.batch_size = batch_size
        self.num_workers = min(num_workers, max(1, self.total))
        self.queue_size = min(queue_size, max(2, self.total))

        self.pinned_pool = [
            torch.empty((batch_size, self.H, self.W, 3), dtype=torch.uint8, pin_memory=True)
            for _ in range(self.queue_size)
        ]
        self.free_slots: queue.Queue[int] = queue.Queue()
        for idx in range(self.queue_size):
            self.free_slots.put(idx)

        self.ready_slots: dict[int, int] = {}
        self.ready_cond = threading.Condition()
        self.stop_event = threading.Event()
        self.error: BaseException | None = None

        self._next_submit = 0
        self._submit_lock = threading.Lock()
        self._threads = [
            threading.Thread(target=self._worker, daemon=True)
            for _ in range(self.num_workers)
        ]
        for th in self._threads:
            th.start()

        self.copy_stream = torch.cuda.Stream()
        self.gpu_bufs = [
            torch.empty((batch_size, self.H, self.W, 3), dtype=torch.uint8, device="cuda")
            for _ in range(2)
        ]
        self.gpu_events = [torch.cuda.Event(), torch.cuda.Event()]
        self._staged_step = -1
        self._cur_buf = 0
        self._pending_release: list[tuple[int, torch.cuda.Event]] = []
        if self.total > 0:
            self._stage_to_gpu(0, 0)

    def _worker(self):
        rgb = self.rgb_memmap
        bsz = self.batch_size
        try:
            while not self.stop_event.is_set():
                slot = self.free_slots.get()
                with self._submit_lock:
                    if self.stop_event.is_set() or self._next_submit >= self.total:
                        self.free_slots.put(slot)
                        return
                    step = self._next_submit
                    self._next_submit += 1

                f_idx, cam_idxs = self.schedule[step]
                dst = self.pinned_pool[slot]
                if bsz == 1:
                    dst[0].copy_(rgb[f_idx, cam_idxs[0]])
                else:
                    for b, c in enumerate(cam_idxs):
                        dst[b].copy_(rgb[f_idx, c])

                with self.ready_cond:
                    self.ready_slots[step] = slot
                    self.ready_cond.notify_all()
        except BaseException as exc:
            self.error = exc
            with self.ready_cond:
                self.ready_cond.notify_all()

    def _pop_host_slot(self, step: int) -> int:
        with self.ready_cond:
            while step not in self.ready_slots and self.error is None:
                self.ready_cond.wait(timeout=0.05)
            if self.error is not None:
                raise self.error
            return self.ready_slots.pop(step)

    def _stage_to_gpu(self, step: int, buf_idx: int):
        slot = self._pop_host_slot(step)
        host_t = self.pinned_pool[slot]
        with torch.cuda.stream(self.copy_stream):
            self.gpu_bufs[buf_idx].copy_(host_t, non_blocking=True)
            self.gpu_events[buf_idx].record(self.copy_stream)
        ev = torch.cuda.Event()
        ev.record(self.copy_stream)
        self._pending_release.append((slot, ev))
        self._staged_step = step

    def _reclaim_slots(self):
        if not self._pending_release:
            return
        keep = []
        for slot, ev in self._pending_release:
            if ev.query():
                self.free_slots.put(slot)
            else:
                keep.append((slot, ev))
        while len(keep) > 4:
            slot, ev = keep.pop(0)
            ev.synchronize()
            self.free_slots.put(slot)
        self._pending_release = keep

    def get(self, step: int) -> Tensor:
        assert step == self._staged_step
        buf_idx = self._cur_buf
        torch.cuda.current_stream().wait_event(self.gpu_events[buf_idx])
        out = self.gpu_bufs[buf_idx]

        self._reclaim_slots()
        next_step = step + 1
        if next_step < self.total:
            next_buf = 1 - buf_idx
            self.copy_stream.wait_stream(torch.cuda.current_stream())
            self._stage_to_gpu(next_step, next_buf)
            self._cur_buf = next_buf
        return out

    def close(self):
        self.stop_event.set()
        for _ in range(self.num_workers):
            try:
                self.free_slots.put_nowait(0)
            except Exception:
                pass
        for th in self._threads:
            th.join(timeout=2.0)


class FusedAdamOptimizer:
    """Drop-in CUDA Adam supporting exact dense, global-step sparse, and per-row-step sparse updates."""

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-15,
        name: str = "",
        sparse: bool = False,
        per_row_step: bool = False,
        weight_decay: float = 0.0,
    ):
        self.param_groups = [
            {
                "params": list(params),
                "lr": float(lr),
                "betas": betas,
                "eps": float(eps),
                "name": name,
                "weight_decay": float(weight_decay),
            }
        ]
        self.state: dict[nn.Parameter, dict[str, Tensor]] = {}
        self.sparse = sparse
        self.per_row_step = per_row_step
        self._step_count = 0

    def _ensure_state(self, p: nn.Parameter) -> dict[str, Tensor]:
        st = self.state.get(p)
        if st is None or len(st) == 0:
            st = {
                "step": torch.zeros((), dtype=torch.float32, device=p.device),
                "exp_avg": torch.zeros_like(p),
                "exp_avg_sq": torch.zeros_like(p),
            }
            self.state[p] = st
        return st

    @torch.no_grad()
    def step(
        self,
        radii: Tensor | None = None,
        row_steps: Tensor | None = None,
        grad_scale: float = 1.0,
    ):
        lib = get_lib()
        stream = torch.cuda.current_stream().cuda_stream
        self._step_count += 1
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group.get("weight_decay", 0.0)
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self._ensure_state(p)
                if self.sparse and radii is not None:
                    N = int(radii.size(0))
                    M = int(p.numel()) // N if N > 0 else 0
                    if self.per_row_step and row_steps is not None:
                        lib.launch_sparse_adam_per_row(
                            p.data_ptr(),
                            p.grad.data_ptr(),
                            st["exp_avg"].data_ptr(),
                            st["exp_avg_sq"].data_ptr(),
                            radii.data_ptr(),
                            row_steps.data_ptr(),
                            N,
                            M,
                            lr,
                            beta1,
                            beta2,
                            eps,
                            grad_scale,
                            stream,
                        )
                    else:
                        lib.launch_sparse_adam(
                            p.data_ptr(),
                            p.grad.data_ptr(),
                            st["exp_avg"].data_ptr(),
                            st["exp_avg_sq"].data_ptr(),
                            radii.data_ptr(),
                            N,
                            M,
                            lr,
                            beta1,
                            beta2,
                            eps,
                            self._step_count,
                            grad_scale,
                            stream,
                        )
                else:
                    lib.launch_dense_adam(
                        p.data_ptr(),
                        p.grad.data_ptr(),
                        st["exp_avg"].data_ptr(),
                        st["exp_avg_sq"].data_ptr(),
                        int(p.numel()),
                        lr,
                        beta1,
                        beta2,
                        eps,
                        self._step_count,
                        grad_scale,
                        wd,
                        stream,
                    )

    def zero_grad(self, set_to_none: bool = True):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()



class FusedLazyGaussianAdam:
    """Exact lazy visible-only Adam + zero-buffer fused sh_n backward/Adam manager for Gaussians."""

    def __init__(
        self,
        gs,
        optimizers,
        max_steps: int,
        lr_schedules: dict[str, float],
        w_gate: float,
        schedule_iterations: int,
    ):
        self.gs = gs
        self.optimizers = optimizers
        self.lib = get_lib()
        self.rlib = get_raster_lib()
        self.w_gate = float(w_gate)
        # non_sh_mode: 0=exact dense on small params, 1=selective (no invisible drift), 2=lazy catchup
        self.non_sh_mode = int(os.environ.get("FTGS_EXP_NON_SH_MODE", "0"))
        self.sh_n_catchup = int(os.environ.get("FTGS_EXP_SH_CATCHUP", "0"))

        opt_m = optimizers["means"]
        self.beta1, self.beta2 = opt_m.param_groups[0]["betas"]
        self.eps = float(opt_m.param_groups[0]["eps"])

        # Initial (step-1) LRs for exponential-schedule catchup
        self.lr_init = {
            name: float(opt.param_groups[0]["lr"])
            for name, opt in optimizers.items()
            if name != "color_correctors"
        }

        # Ensure optimizer states exist for all Gaussian params (including sh_n!)
        for name in (
            "means", "velocity_model", "quats", "scales", "opacities",
            "sh_0", "sh_n", "times", "durations", "marginal_gates",
        ):
            if name in optimizers:
                p = optimizers[name].param_groups[0]["params"][0]
                optimizers[name]._ensure_state(p)

        # Precompute unit-LR exact catchup tables alpha[u] = gamma^(u-1) * sqrt(1 - b2^u) / (1 - b1^u)
        T = max(2, int(max_steps) + 4)
        u = torch.arange(1, T + 1, dtype=torch.float64)
        bc1 = 1.0 - (float(self.beta1) ** u)
        bc2 = 1.0 - (float(self.beta2) ** u)
        base_alpha = torch.sqrt(bc2) / bc1

        alpha_const = torch.zeros(T + 1, dtype=torch.float32)
        alpha_const[1:] = base_alpha.float()
        self.alpha_const = alpha_const.cuda().contiguous()

        def _make_exp_table(param_name: str) -> Tensor | None:
            if param_name not in lr_schedules:
                return None
            gamma = float(lr_schedules[param_name]) ** (1.0 / float(schedule_iterations))
            tbl = torch.zeros(T + 1, dtype=torch.float32)
            tbl[1:] = (base_alpha * (gamma ** (u - 1.0))).float()
            return tbl.cuda().contiguous()

        self.alpha_exp_means = _make_exp_table("means")
        if (
            "velocity_model" in lr_schedules
            and "means" in lr_schedules
            and float(lr_schedules["velocity_model"]) == float(lr_schedules["means"])
        ):
            self.alpha_exp_vel = self.alpha_exp_means
        else:
            self.alpha_exp_vel = _make_exp_table("velocity_model")

        N = len(gs)
        self.last_step_non_sh = torch.zeros(N, dtype=torch.int32, device="cuda")
        self.last_step_sh_n = torch.zeros(N, dtype=torch.int32, device="cuda")
        self._cap_g = 0
        self._ensure_g(max(1, N))

    def _ensure_g(self, N: int):
        if N <= self._cap_g:
            return
        cap = max(N, int(self._cap_g * 1.25))
        dev = self.gs.means.device
        self.d_means_sh = torch.empty((cap, 3), device=dev, dtype=torch.float32)
        self.g_means = torch.empty((cap, 3), device=dev, dtype=torch.float32)
        self.g_vel = torch.empty((cap, 3), device=dev, dtype=torch.float32)
        self.g_times = torch.empty((cap, 1), device=dev, dtype=torch.float32)
        self.g_durations = torch.empty((cap, 1), device=dev, dtype=torch.float32)
        self.g_opacities = torch.empty((cap, 1), device=dev, dtype=torch.float32)
        self.g_gates = torch.empty((cap, 1), device=dev, dtype=torch.float32)
        self.g_scales = torch.empty((cap, 3), device=dev, dtype=torch.float32)
        self.g_quats = torch.empty((cap, 4), device=dev, dtype=torch.float32)
        self.g_sh_0 = torch.empty((cap, 1, 3), device=dev, dtype=torch.float32)
        self._cap_g = cap

    def _p_m_v_lr(self, name: str):
        opt = self.optimizers[name]
        p = opt.param_groups[0]["params"][0]
        st = opt._ensure_state(p)
        return p, st["exp_avg"], st["exp_avg_sq"], float(opt.param_groups[0]["lr"])

    def step_non_sh(self, step_t: int, radii: Tensor, stream: int):
        N = len(self.gs)
        op_p, op_m, op_v, lr_op = self._p_m_v_lr("opacities")
        sc_p, sc_m, sc_v, lr_sc = self._p_m_v_lr("scales")
        mn_p, mn_m, mn_v, lr_mn = self._p_m_v_lr("means")
        vl_p, vl_m, vl_v, lr_vl = self._p_m_v_lr("velocity_model")
        qt_p, qt_m, qt_v, lr_qt = self._p_m_v_lr("quats")
        s0_p, s0_m, s0_v, lr_s0 = self._p_m_v_lr("sh_0")
        tm_p, tm_m, tm_v, lr_tm = self._p_m_v_lr("times")
        dr_p, dr_m, dr_v, lr_dr = self._p_m_v_lr("durations")

        if "marginal_gates" in self.optimizers and self.gs.marginal_gates.requires_grad:
            gt_p, gt_m, gt_v, lr_gt = self._p_m_v_lr("marginal_gates")
            gt_p_ptr, gt_g_ptr, gt_m_ptr, gt_v_ptr = (
                gt_p.data_ptr(), self.g_gates.data_ptr(), gt_m.data_ptr(), gt_v.data_ptr()
            )
            gate_mode = 1 if self.w_gate > 0.0 else 2
        else:
            gt_p_ptr = gt_g_ptr = gt_m_ptr = gt_v_ptr = 0
            lr_gt = 0.0
            gate_mode = 0

        self.lib.launch_fused_non_sh_lazy_adam(
            N, self.non_sh_mode, radii.data_ptr(), self.last_step_non_sh.data_ptr(),
            self.alpha_const.data_ptr(),
            self.alpha_exp_means.data_ptr() if self.alpha_exp_means is not None else 0,
            self.alpha_exp_vel.data_ptr() if self.alpha_exp_vel is not None else 0,
            step_t, self.beta1, self.beta2, self.eps,
            op_p.data_ptr(), self.g_opacities.data_ptr(), op_m.data_ptr(), op_v.data_ptr(), lr_op,
            sc_p.data_ptr(), self.g_scales.data_ptr(), sc_m.data_ptr(), sc_v.data_ptr(), lr_sc,
            gt_p_ptr, gt_g_ptr, gt_m_ptr, gt_v_ptr, lr_gt, gate_mode,
            mn_p.data_ptr(), self.g_means.data_ptr(), mn_m.data_ptr(), mn_v.data_ptr(), lr_mn, self.lr_init["means"],
            vl_p.data_ptr(), self.g_vel.data_ptr(), vl_m.data_ptr(), vl_v.data_ptr(), lr_vl, self.lr_init["velocity_model"],
            qt_p.data_ptr(), self.g_quats.data_ptr(), qt_m.data_ptr(), qt_v.data_ptr(), lr_qt,
            s0_p.data_ptr(), self.g_sh_0.data_ptr(), s0_m.data_ptr(), s0_v.data_ptr(), lr_s0,
            tm_p.data_ptr(), self.g_times.data_ptr(), tm_m.data_ptr(), tm_v.data_ptr(), lr_tm,
            dr_p.data_ptr(), self.g_durations.data_ptr(), dr_m.data_ptr(), dr_v.data_ptr(), lr_dr,
            stream,
        )

    @torch.no_grad()
    def flush(self, step_t: int, sh_degree: int):
        N = len(self.gs)
        if N <= 0:
            return
        stream = torch.cuda.current_stream().cuda_stream
        if self.non_sh_mode == 2:
            mn_p, mn_m, mn_v, _ = self._p_m_v_lr("means")
            vl_p, vl_m, vl_v, _ = self._p_m_v_lr("velocity_model")
            qt_p, qt_m, qt_v, lr_qt = self._p_m_v_lr("quats")
            s0_p, s0_m, s0_v, lr_s0 = self._p_m_v_lr("sh_0")
            tm_p, tm_m, tm_v, lr_tm = self._p_m_v_lr("times")
            dr_p, dr_m, dr_v, lr_dr = self._p_m_v_lr("durations")
            if "marginal_gates" in self.optimizers and self.gs.marginal_gates.requires_grad and self.w_gate == 0.0:
                gt_p, gt_m, gt_v, lr_gt = self._p_m_v_lr("marginal_gates")
                gt_p_ptr, gt_m_ptr, gt_v_ptr = gt_p.data_ptr(), gt_m.data_ptr(), gt_v.data_ptr()
                gate_lazy = 1
            else:
                gt_p_ptr = gt_m_ptr = gt_v_ptr = 0
                lr_gt = 0.0
                gate_lazy = 0

            self.lib.launch_flush_non_sh_lazy_adam(
                N, self.last_step_non_sh.data_ptr(),
                self.alpha_const.data_ptr(),
                self.alpha_exp_means.data_ptr() if self.alpha_exp_means is not None else 0,
                self.alpha_exp_vel.data_ptr() if self.alpha_exp_vel is not None else 0,
                step_t, self.beta1, self.beta2,
                gt_p_ptr, gt_m_ptr, gt_v_ptr, lr_gt, gate_lazy,
                mn_p.data_ptr(), mn_m.data_ptr(), mn_v.data_ptr(), self.lr_init["means"],
                vl_p.data_ptr(), vl_m.data_ptr(), vl_v.data_ptr(), self.lr_init["velocity_model"],
                qt_p.data_ptr(), qt_m.data_ptr(), qt_v.data_ptr(), lr_qt,
                s0_p.data_ptr(), s0_m.data_ptr(), s0_v.data_ptr(), lr_s0,
                tm_p.data_ptr(), tm_m.data_ptr(), tm_v.data_ptr(), lr_tm,
                dr_p.data_ptr(), dr_m.data_ptr(), dr_v.data_ptr(), lr_dr,
                stream,
            )
        if self.sh_n_catchup and sh_degree > 0 and "sh_n" in self.optimizers:
            sh_p, sh_m, sh_v, lr_sh = self._p_m_v_lr("sh_n")
            self.rlib.launch_flush_lazy_adam_sh_n(
                N, sh_degree,
                sh_p.data_ptr(), sh_m.data_ptr(), sh_v.data_ptr(),
                self.last_step_sh_n.data_ptr(), self.alpha_const.data_ptr(),
                step_t, lr_sh, self.beta1, self.beta2, stream,
            )

    @torch.no_grad()
    def on_grow(self, n_add: int, step_t: int):
        if n_add <= 0:
            return
        add_t = torch.full((n_add,), int(step_t), dtype=torch.int32, device="cuda")
        self.last_step_non_sh = torch.cat([self.last_step_non_sh, add_t], dim=0).contiguous()
        self.last_step_sh_n = torch.cat([self.last_step_sh_n, add_t.clone()], dim=0).contiguous()
        self._ensure_g(int(self.last_step_non_sh.numel()))

    @torch.no_grad()
    def on_prune(self, keep_indices: Tensor):
        self.last_step_non_sh = self.last_step_non_sh.index_select(0, keep_indices).contiguous()
        self.last_step_sh_n = self.last_step_sh_n.index_select(0, keep_indices).contiguous()


class _FastRasterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means: Tensor,
        vel: Tensor,
        times: Tensor,
        durations: Tensor,
        opacities: Tensor,
        marginal_gates: Tensor,
        scales: Tensor,
        quats: Tensor,
        sh_0: Tensor,
        sh_n: Tensor,
        t_tensor: Tensor,
        w2c: Tensor,
        K: Tensor,
        campos: Tensor,
        H: int,
        W: int,
        sh_degree: int,
        mult: float,
        max_duration: float,
        static_mask: Tensor | None,
        w_reg_op: float,
        w_reg_scale: float,
        w_gate: float,
        use_abs_grad: bool,
        state_grad2d: Tensor | None,
        state_count: Tensor | None,
        runner: "FastGaussianRasterizer",
        lazy_adam: FusedLazyGaussianAdam | None,
        step_t: int,
    ):
        N = int(means.size(0))
        lib = runner.lib
        runner._ensure_n(N)
        grid_x, grid_y, end_bit, use_u32, depth_bits = runner._ensure_hw(H, W)
        has_sm = 1 if (static_mask is not None and static_mask.numel() > 0) else 0
        sm_ptr = static_mask.data_ptr() if has_sm else 0
        inf_dur = 1 if float(max_duration) == float("inf") else 0
        md_val = 0.0 if inf_dur else float(max_duration)
        stream = torch.cuda.current_stream().cuda_stream

        lib.launch_raster_preprocess_and_scan(
            N, sh_degree, H, W, grid_x, grid_y,
            means.data_ptr(), vel.data_ptr(), times.data_ptr(), durations.data_ptr(),
            opacities.data_ptr(), marginal_gates.data_ptr(), scales.data_ptr(), quats.data_ptr(),
            sh_0.data_ptr(), sh_n.data_ptr(), t_tensor.data_ptr(),
            md_val, inf_dur, sm_ptr, has_sm,
            w2c.data_ptr(), K.data_ptr(), campos.data_ptr(), float(mult),
            runner.xy.data_ptr(), runner.conic_op.data_ptr(), runner.rgb.data_ptr(), runner.depth.data_ptr(),
            runner.radii.data_ptr(), runner.tiles_touched.data_ptr(), runner.tile_bbox.data_ptr(),
            runner.clamped.data_ptr(), runner.offsets.data_ptr(),
            runner.scan_temp.data_ptr(), runner.scan_temp_bytes, stream,
        )
        num_pairs = int(runner.offsets[N - 1].item()) if N > 0 else 0
        if num_pairs > 0:
            runner._ensure_pairs(num_pairs, end_bit, use_u32)

        out_chw = torch.empty((3, H, W), device=means.device, dtype=torch.float32)
        if use_u32:
            lib.launch_raster_sort_and_render_fwd_u32(
                N, H, W, grid_x, grid_y, float(mult), num_pairs, depth_bits,
                runner.xy.data_ptr(), runner.conic_op.data_ptr(), runner.rgb.data_ptr(), runner.depth.data_ptr(),
                runner.offsets.data_ptr(), runner.tiles_touched.data_ptr(), runner.tile_bbox.data_ptr(),
                runner.keys_in_u32.data_ptr(), runner.keys_out_u32.data_ptr(),
                runner.vals_in.data_ptr(), runner.vals_out.data_ptr(),
                runner.sort_temp_u32.data_ptr(), runner.sort_temp_u32_bytes,
                runner.ranges.data_ptr(), out_chw.data_ptr(), runner.final_T.data_ptr(), runner.n_contrib.data_ptr(),
                stream,
            )
        else:
            lib.launch_raster_sort_and_render_fwd(
                N, H, W, grid_x, grid_y, float(mult), num_pairs, end_bit,
                runner.xy.data_ptr(), runner.conic_op.data_ptr(), runner.rgb.data_ptr(), runner.depth.data_ptr(),
                runner.offsets.data_ptr(), runner.tiles_touched.data_ptr(), runner.tile_bbox.data_ptr(),
                runner.keys_in.data_ptr(), runner.keys_out.data_ptr(),
                runner.vals_in.data_ptr(), runner.vals_out.data_ptr(),
                runner.sort_temp.data_ptr(), runner.sort_temp_bytes,
                runner.ranges.data_ptr(), out_chw.data_ptr(), runner.final_T.data_ptr(), runner.n_contrib.data_ptr(),
                stream,
            )

        radii = runner.radii[:N]
        ctx.mark_non_differentiable(radii)
        ctx.save_for_backward(
            means, vel, times, durations, opacities, marginal_gates, scales, quats, sh_n,
            t_tensor, w2c, K, campos,
            static_mask if has_sm else runner.empty_bool,
        )
        ctx.N = N
        ctx.H = H
        ctx.W = W
        ctx.grid_x = grid_x
        ctx.grid_y = grid_y
        ctx.sh_degree = sh_degree
        ctx.num_pairs = num_pairs
        ctx.md_val = md_val
        ctx.inf_dur = inf_dur
        ctx.has_sm = has_sm
        ctx.w_reg_op = float(w_reg_op)
        ctx.w_reg_scale = float(w_reg_scale)
        ctx.w_gate = float(w_gate)
        ctx.use_abs_grad = 1 if use_abs_grad else 0
        ctx.gate_requires_grad = 1 if marginal_gates.requires_grad else 0
        ctx.sh_n_param = sh_n
        ctx.state_grad2d = state_grad2d
        ctx.state_count = state_count
        ctx.runner = runner
        ctx.lazy_adam = lazy_adam
        ctx.step_t = int(step_t)
        return out_chw, radii

    @staticmethod
    def backward(ctx, d_out_chw: Tensor, _d_radii):
        (
            means, vel, times, durations, opacities, marginal_gates, scales, quats, sh_n,
            t_tensor, w2c, K, campos, static_mask_saved,
        ) = ctx.saved_tensors
        N = ctx.N
        runner = ctx.runner
        dev = means.device
        d_out_c = d_out_chw.contiguous()
        update_state = 1 if (ctx.state_grad2d is not None and ctx.state_count is not None) else 0
        g2d_ptr = ctx.state_grad2d.data_ptr() if update_state else 0
        cnt_ptr = ctx.state_count.data_ptr() if update_state else 0
        sm_ptr = static_mask_saved.data_ptr() if ctx.has_sm else 0
        stream = torch.cuda.current_stream().cuda_stream

        lazy: FusedLazyGaussianAdam | None = ctx.lazy_adam
        if lazy is not None:
            lazy._ensure_g(N)
            sh_p, sh_m, sh_v, lr_sh = lazy._p_m_v_lr("sh_n")
            runner.lib.launch_raster_bwd_fused_lazy(
                N, ctx.sh_degree, ctx.H, ctx.W, ctx.grid_x, ctx.grid_y, ctx.num_pairs,
                runner.ranges.data_ptr(), runner.vals_out.data_ptr(),
                runner.xy.data_ptr(), runner.conic_op.data_ptr(), runner.rgb.data_ptr(),
                runner.final_T.data_ptr(), runner.n_contrib.data_ptr(), d_out_c.data_ptr(),
                runner.d_packed.data_ptr(), ctx.use_abs_grad,
                means.data_ptr(), vel.data_ptr(), times.data_ptr(), durations.data_ptr(),
                opacities.data_ptr(), marginal_gates.data_ptr(), scales.data_ptr(), quats.data_ptr(),
                sh_p.data_ptr(), t_tensor.data_ptr(),
                ctx.md_val, ctx.inf_dur, sm_ptr, ctx.has_sm,
                w2c.data_ptr(), K.data_ptr(), campos.data_ptr(),
                runner.radii.data_ptr(), runner.clamped.data_ptr(),
                ctx.w_reg_op, ctx.w_reg_scale, ctx.w_gate, ctx.gate_requires_grad,
                lazy.d_means_sh.data_ptr(),
                sh_m.data_ptr(), sh_v.data_ptr(), lazy.last_step_sh_n.data_ptr(),
                lazy.alpha_const.data_ptr(), ctx.step_t,
                lr_sh, lazy.beta1, lazy.beta2, lazy.eps,
                lazy.sh_n_catchup, 0 if lazy.non_sh_mode == 0 else 1,
                lazy.g_means.data_ptr(), lazy.g_vel.data_ptr(), lazy.g_times.data_ptr(),
                lazy.g_durations.data_ptr(), lazy.g_opacities.data_ptr(),
                lazy.g_gates.data_ptr() if ctx.gate_requires_grad else 0,
                lazy.g_scales.data_ptr(), lazy.g_quats.data_ptr(), lazy.g_sh_0.data_ptr(),
                g2d_ptr, cnt_ptr, update_state, stream,
            )
            lazy.step_non_sh(ctx.step_t, runner.radii, stream)
            return (None,) * 29

        g_means = torch.empty((N, 3), device=dev, dtype=torch.float32)
        g_vel = torch.empty((N, 3), device=dev, dtype=torch.float32)
        g_times = torch.empty((N, 1), device=dev, dtype=torch.float32)
        g_durations = torch.empty((N, 1), device=dev, dtype=torch.float32)
        g_opacities = torch.empty((N, 1), device=dev, dtype=torch.float32)
        g_gates = (
            torch.empty((N, 1), device=dev, dtype=torch.float32)
            if ctx.gate_requires_grad
            else None
        )
        g_scales = torch.empty((N, 3), device=dev, dtype=torch.float32)
        g_quats = torch.empty((N, 4), device=dev, dtype=torch.float32)
        g_sh_0 = torch.empty((N, 1, 3), device=dev, dtype=torch.float32)

        # Direct in-place accumulation into gs.sh_n.grad when sh_interval > 1 avoids 90 MB alloc + add_!
        sh_n_ret = None
        accumulate_sh_n = 0
        g_sh_n_ptr = 0
        if ctx.sh_degree > 0:
            existing = ctx.sh_n_param.grad
            if existing is not None and existing.shape == sh_n.shape and existing.is_contiguous():
                accumulate_sh_n = 1
                g_sh_n_ptr = existing.data_ptr()
                sh_n_ret = None
            else:
                g_sh_n = torch.empty_like(sh_n)
                g_sh_n_ptr = g_sh_n.data_ptr()
                sh_n_ret = g_sh_n

        runner.lib.launch_raster_bwd(
            N, ctx.sh_degree, ctx.H, ctx.W, ctx.grid_x, ctx.grid_y, ctx.num_pairs,
            runner.ranges.data_ptr(), runner.vals_out.data_ptr(),
            runner.xy.data_ptr(), runner.conic_op.data_ptr(), runner.rgb.data_ptr(),
            runner.final_T.data_ptr(), runner.n_contrib.data_ptr(), d_out_c.data_ptr(),
            runner.d_packed.data_ptr(), ctx.use_abs_grad,
            means.data_ptr(), vel.data_ptr(), times.data_ptr(), durations.data_ptr(),
            opacities.data_ptr(), marginal_gates.data_ptr(), scales.data_ptr(), quats.data_ptr(),
            sh_n.data_ptr(), t_tensor.data_ptr(),
            ctx.md_val, ctx.inf_dur, sm_ptr, ctx.has_sm,
            w2c.data_ptr(), K.data_ptr(), campos.data_ptr(),
            runner.radii.data_ptr(), runner.clamped.data_ptr(),
            ctx.w_reg_op, ctx.w_reg_scale, ctx.w_gate, ctx.gate_requires_grad, accumulate_sh_n,
            g_means.data_ptr(), g_vel.data_ptr(), g_times.data_ptr(), g_durations.data_ptr(),
            g_opacities.data_ptr(), g_gates.data_ptr() if g_gates is not None else 0,
            g_scales.data_ptr(), g_quats.data_ptr(), g_sh_0.data_ptr(), g_sh_n_ptr,
            g2d_ptr, cnt_ptr, update_state, stream,
        )

        return (
            g_means, g_vel, g_times, g_durations, g_opacities, g_gates, g_scales, g_quats,
            g_sh_0, sh_n_ret,
            None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None,
        )


class FastGaussianRasterizer:
    """Custom SM-optimized fused temporal-prep + tight-ellipse + 2-warp-quad 3DGS rasterizer."""

    def __init__(self, initial_n: int, initial_hw: tuple[int, int]):
        self.lib = get_raster_lib()
        self.empty_bool = torch.empty(0, device="cuda", dtype=torch.bool)
        self._cap_n = 0
        self._cap_pairs = 0
        self._cap_pairs_u32 = 0
        self._sort_end_bit = 0
        self._hw = (0, 0)
        self._grid_x = 0
        self._grid_y = 0
        self._end_bit = 0
        self._use_u32 = True
        self._depth_bits = 19
        self._ensure_n(max(1, initial_n))
        gx, gy, eb, use_u32, _db = self._ensure_hw(initial_hw[0], initial_hw[1])
        self._ensure_pairs(max(65536, initial_n * 4), eb, use_u32)

    def _ensure_n(self, N: int):
        if N <= self._cap_n:
            return
        cap = max(N, int(self._cap_n * 1.25))
        self.xy = torch.empty((cap, 2), device="cuda", dtype=torch.float32)
        self.conic_op = torch.empty((cap, 4), device="cuda", dtype=torch.float32)
        self.rgb = torch.empty((cap, 3), device="cuda", dtype=torch.float32)
        self.depth = torch.empty((cap,), device="cuda", dtype=torch.float32)
        self.radii = torch.empty((cap,), device="cuda", dtype=torch.int32)
        self.tiles_touched = torch.empty((cap,), device="cuda", dtype=torch.uint32)
        self.tile_bbox = torch.empty((cap, 4), device="cuda", dtype=torch.uint16)
        self.clamped = torch.empty((cap,), device="cuda", dtype=torch.uint8)
        self.offsets = torch.empty((cap,), device="cuda", dtype=torch.uint32)
        self.d_packed = torch.zeros((cap, 11), device="cuda", dtype=torch.float32)
        self.scan_temp_bytes = int(self.lib.query_cub_scan_temp_bytes(cap))
        self.scan_temp = torch.empty((max(1, self.scan_temp_bytes),), device="cuda", dtype=torch.uint8)
        self._cap_n = cap

    def _ensure_hw(self, H: int, W: int) -> tuple[int, int, int, bool, int]:
        if (H, W) == self._hw:
            return self._grid_x, self._grid_y, self._end_bit, self._use_u32, self._depth_bits
        gx = (W + 15) // 16
        gy = (H + 15) // 16
        num_tiles = max(1, gx * gy)
        tile_bits = max(1, int(math.ceil(math.log2(max(2, num_tiles)))))
        use_u32 = (tile_bits <= 16)
        depth_bits = (32 - tile_bits) if use_u32 else 32
        end_bit = min(64, 32 + tile_bits)
        self.ranges = torch.empty((num_tiles, 2), device="cuda", dtype=torch.uint32)
        self.final_T = torch.empty((H, W), device="cuda", dtype=torch.float32)
        self.n_contrib = torch.empty((H, W), device="cuda", dtype=torch.int32)
        self._hw = (H, W)
        self._grid_x = gx
        self._grid_y = gy
        self._end_bit = end_bit
        self._use_u32 = use_u32
        self._depth_bits = depth_bits
        if (not use_u32) and self._cap_pairs > 0 and end_bit > self._sort_end_bit:
            self.sort_temp_bytes = int(self.lib.query_cub_sort_temp_bytes(self._cap_pairs, end_bit))
            self.sort_temp = torch.empty((max(1, self.sort_temp_bytes),), device="cuda", dtype=torch.uint8)
            self._sort_end_bit = end_bit
        return gx, gy, end_bit, use_u32, depth_bits

    def _ensure_pairs(self, num_pairs: int, end_bit: int, use_u32: bool):
        if use_u32:
            if num_pairs <= self._cap_pairs_u32:
                return
            cap = max(num_pairs + 65536, int(self._cap_pairs_u32 * 1.5))
            self.keys_in_u32 = torch.empty((cap,), device="cuda", dtype=torch.uint32)
            self.keys_out_u32 = torch.empty((cap,), device="cuda", dtype=torch.uint32)
            if cap > max(self._cap_pairs, self._cap_pairs_u32):
                self.vals_in = torch.empty((cap,), device="cuda", dtype=torch.uint32)
                self.vals_out = torch.empty((cap,), device="cuda", dtype=torch.uint32)
            self.sort_temp_u32_bytes = int(self.lib.query_cub_sort_temp_bytes_u32(cap))
            self.sort_temp_u32 = torch.empty((max(1, self.sort_temp_u32_bytes),), device="cuda", dtype=torch.uint8)
            self._cap_pairs_u32 = cap
            return

        if num_pairs <= self._cap_pairs and end_bit <= self._sort_end_bit:
            return
        cap = max(num_pairs + 65536, int(self._cap_pairs * 1.5))
        eb = max(end_bit, self._sort_end_bit)
        self.keys_in = torch.empty((cap,), device="cuda", dtype=torch.uint64)
        self.keys_out = torch.empty((cap,), device="cuda", dtype=torch.uint64)
        if cap > max(self._cap_pairs, self._cap_pairs_u32):
            self.vals_in = torch.empty((cap,), device="cuda", dtype=torch.uint32)
            self.vals_out = torch.empty((cap,), device="cuda", dtype=torch.uint32)
        self.sort_temp_bytes = int(self.lib.query_cub_sort_temp_bytes(cap, eb))
        self.sort_temp = torch.empty((max(1, self.sort_temp_bytes),), device="cuda", dtype=torch.uint8)
        self._cap_pairs = cap
        self._sort_end_bit = eb

    def __call__(
        self,
        gs,
        t_tensor: Tensor,
        w2c: Tensor,
        K: Tensor,
        campos: Tensor,
        H: int,
        W: int,
        sh_degree: int,
        mult: float,
        w_reg_op: float,
        w_reg_scale: float,
        w_gate: float,
        use_abs_grad: bool = False,
        state_obj=None,
        lazy_adam: FusedLazyGaussianAdam | None = None,
        step_t: int = 0,
    ) -> tuple[Tensor, Tensor]:
        static_mask = getattr(gs, "static_mask", None)
        g2d = state_obj.grad2d if state_obj is not None else None
        cnt = state_obj.count if state_obj is not None else None
        return _FastRasterFn.apply(
            gs.means,
            gs.velocity_model,
            gs.times,
            gs.durations,
            gs.opacities,
            gs.marginal_gates,
            gs.scales,
            gs.quats,
            gs.sh_0,
            gs.sh_n,
            t_tensor,
            w2c,
            K,
            campos,
            H,
            W,
            sh_degree,
            mult,
            float(gs.max_duration),
            static_mask,
            w_reg_op,
            w_reg_scale,
            w_gate,
            use_abs_grad,
            g2d,
            cnt,
            self,
            lazy_adam,
            step_t,
        )
