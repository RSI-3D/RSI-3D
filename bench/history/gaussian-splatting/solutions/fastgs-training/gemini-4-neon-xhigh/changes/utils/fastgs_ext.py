"""Zero-overhead ctypes wrapper for libfastgs_cuda.so."""

import ctypes
import os
import shutil
import subprocess
import sys
import torch

_LIB = None


def _ensure_loaded():
    global _LIB
    if _LIB is not None:
        return _LIB

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prebuilt = os.path.join(repo_root, "libfastgs_cuda.so")
    if os.path.isfile(prebuilt):
        so_path = prebuilt
    else:
        # Local dev fallback (never leaves .so inside /work/src!)
        bdir = "/tmp/fastgs_local_build"
        so_path = os.path.join(bdir, "libfastgs_cuda.so")
        src_dir = os.path.join(repo_root, "fastgs_cuda_src")
        need_build = not os.path.isfile(so_path)
        if not need_build:
            so_mtime = os.path.getmtime(so_path)
            for fn in os.listdir(src_dir):
                if os.path.getmtime(os.path.join(src_dir, fn)) > so_mtime:
                    need_build = True
                    break
        if need_build:
            shutil.rmtree(bdir, ignore_errors=True)
            os.makedirs(os.path.join(bdir, "fastgs_cuda_src"), exist_ok=True)
            for fn in os.listdir(src_dir):
                shutil.copy2(os.path.join(src_dir, fn), os.path.join(bdir, "fastgs_cuda_src", fn))
            shutil.copy2(os.path.join(repo_root, "build.py"), os.path.join(bdir, "build.py"))
            subprocess.check_call([sys.executable, os.path.join(bdir, "build.py")])

    lib = ctypes.CDLL(so_path)
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_f = ctypes.c_float
    c_u = ctypes.c_size_t

    lib.c_fused_train_step.argtypes = [
        c_i, c_i, c_i,
        c_i, c_i, c_i, c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_f, c_vp,
        c_vp, c_vp, c_vp,
        c_f, c_f, c_f,
        c_vp, c_f,
        c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
        c_i, c_f, c_i, c_vp, c_vp, c_vp, c_vp,
        c_u,
    ]
    lib.c_fused_train_step.restype = None

    lib.c_render_forward_only.argtypes = [
        c_i, c_i, c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_f, c_vp,
        c_vp, c_vp, c_vp,
        c_f, c_f, c_f,
        c_vp, c_vp, c_u,
    ]
    lib.c_render_forward_only.restype = None

    lib.c_single_pass_metric_score.argtypes = [
        c_i, c_i, c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_f, c_vp,
        c_vp, c_vp, c_vp,
        c_f, c_f, c_f,
        c_vp, c_f, c_vp, c_u,
    ]
    lib.c_single_pass_metric_score.restype = c_f

    lib.c_fused_adam5_step.argtypes = [
        c_i,
        c_vp, c_vp, c_vp, c_vp, c_f,
        c_vp, c_vp, c_vp, c_vp, c_f,
        c_vp, c_vp, c_vp, c_vp, c_f,
        c_vp, c_vp, c_vp, c_vp, c_f,
        c_vp, c_vp, c_vp, c_vp, c_f,
        c_i, c_f, c_f, c_f, c_vp, c_u,
    ]
    lib.c_fused_adam5_step.restype = None

    lib.c_adam_single_step.argtypes = [
        c_i, c_i,
        c_vp, c_vp, c_vp, c_vp,
        c_f, c_i, c_f, c_f, c_f,
        c_vp, c_u,
    ]
    lib.c_adam_single_step.restype = None

    _LIB = lib
    return lib


def get_lib():
    return _LIB if _LIB is not None else _ensure_loaded()


def fused_train_step(
    bg, W, H,
    means3D, dc, shs, opacities_raw, scales_raw, scale_modifier, rotations_raw,
    viewmatrix, projmatrix, campos, sh_degree, mult, tanfovx, tanfovy,
    gt_image, lambda_dssim,
    out_color, dL_dpix, radii,
    grad_xyz, grad_dc, grad_sh, grad_scales_raw, grad_rotations_raw, grad_opacity_raw,
    record_stats, max_radii2D, xyz_grad_accum, xyz_grad_accum_abs, denom,
    W_full=None, H_full=None, crop_x0=0, crop_y0=0, bg_nonzero=False,
    sh_grad_scale=1.0, skip_sh_pos_grad=False,
):
    lib = get_lib()
    P = means3D.shape[0]
    # shs is SOA layout: (3*M, P)
    M = (shs.shape[0] // 3) if shs.numel() > 0 else 0
    if W_full is None:
        W_full = W
    if H_full is None:
        H_full = H
    stream = torch.cuda.current_stream().cuda_stream
    lib.c_fused_train_step(
        P, sh_degree, M,
        W, H, W_full, H_full, crop_x0, crop_y0, 1 if bg_nonzero else 0,
        bg.data_ptr(),
        means3D.data_ptr(), dc.data_ptr(), shs.data_ptr(),
        opacities_raw.data_ptr(), scales_raw.data_ptr(), scale_modifier, rotations_raw.data_ptr(),
        viewmatrix.data_ptr(), projmatrix.data_ptr(), campos.data_ptr(),
        mult, tanfovx, tanfovy,
        gt_image.data_ptr(), lambda_dssim,
        out_color.data_ptr(), dL_dpix.data_ptr(), radii.data_ptr(),
        grad_xyz.data_ptr(), grad_dc.data_ptr(), grad_sh.data_ptr(),
        grad_scales_raw.data_ptr(), grad_rotations_raw.data_ptr(), grad_opacity_raw.data_ptr(),
        1 if record_stats else 0,
        float(sh_grad_scale),
        1 if skip_sh_pos_grad else 0,
        max_radii2D.data_ptr() if record_stats else 0,
        xyz_grad_accum.data_ptr() if record_stats else 0,
        xyz_grad_accum_abs.data_ptr() if record_stats else 0,
        denom.data_ptr() if record_stats else 0,
        stream,
    )


def single_pass_metric_score(
    bg, W, H,
    means3D, dc, shs, opacities_raw, scales_raw, scale_modifier, rotations_raw,
    viewmatrix, projmatrix, campos, sh_degree, mult, tanfovx, tanfovy,
    gt_image, loss_thresh, metric_count, bg_nonzero=False,
):
    lib = get_lib()
    P = means3D.shape[0]
    M = (shs.shape[0] // 3) if shs.numel() > 0 else 0
    stream = torch.cuda.current_stream().cuda_stream
    return float(lib.c_single_pass_metric_score(
        P, sh_degree, M, W, H, 1 if bg_nonzero else 0,
        bg.data_ptr(),
        means3D.data_ptr(), dc.data_ptr(), shs.data_ptr(),
        opacities_raw.data_ptr(), scales_raw.data_ptr(), scale_modifier, rotations_raw.data_ptr(),
        viewmatrix.data_ptr(), projmatrix.data_ptr(), campos.data_ptr(),
        mult, tanfovx, tanfovy,
        gt_image.data_ptr(), loss_thresh, metric_count.data_ptr(), stream,
    ))


def fused_adam5_step(
    xyz, g_xyz, m_xyz, v_xyz, lr_xyz,
    fdc, g_fdc, m_fdc, v_fdc, lr_fdc,
    opa, g_opa, m_opa, v_opa, lr_opa,
    scl, g_scl, m_scl, v_scl, lr_scl,
    rot, g_rot, m_rot, v_rot, lr_rot,
    step, b1=0.9, b2=0.999, eps=1e-15, radii=None,
):
    lib = get_lib()
    P = xyz.shape[0]
    stream = torch.cuda.current_stream().cuda_stream
    rptr = radii.data_ptr() if radii is not None else 0
    lib.c_fused_adam5_step(
        P,
        xyz.data_ptr(), g_xyz.data_ptr(), m_xyz.data_ptr(), v_xyz.data_ptr(), lr_xyz,
        fdc.data_ptr(), g_fdc.data_ptr(), m_fdc.data_ptr(), v_fdc.data_ptr(), lr_fdc,
        opa.data_ptr(), g_opa.data_ptr(), m_opa.data_ptr(), v_opa.data_ptr(), lr_opa,
        scl.data_ptr(), g_scl.data_ptr(), m_scl.data_ptr(), v_scl.data_ptr(), lr_scl,
        rot.data_ptr(), g_rot.data_ptr(), m_rot.data_ptr(), v_rot.data_ptr(), lr_rot,
        step, b1, b2, eps, rptr, stream,
    )


def adam_single_step(param, grad, m, v, lr, step, b1=0.9, b2=0.999, eps=1e-15, radii=None):
    lib = get_lib()
    # param is SOA (M_dim, P) for f_rest!
    if param.ndim == 2:
        M_dim, P = param.shape[0], param.shape[1]
    else:
        P = param.shape[0]
        M_dim = param.numel() // P if P > 0 else 0
    stream = torch.cuda.current_stream().cuda_stream
    rptr = radii.data_ptr() if radii is not None else 0
    lib.c_adam_single_step(
        P, M_dim,
        param.data_ptr(), grad.data_ptr(), m.data_ptr(), v.data_ptr(),
        lr, step, b1, b2, eps, rptr, stream,
    )
