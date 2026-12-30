import ctypes
import os
from pathlib import Path
import torch

_LIB = None

def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    env_path = os.environ.get("FASTGS_OPT_SO")
    if env_path and os.path.isfile(env_path):
        so_path = Path(env_path)
    else:
        so_path = Path(__file__).resolve().parent / "libfastgs_opt.so"
    if not so_path.is_file():
        raise FileNotFoundError(f"Missing compiled extension: {so_path}")
    lib = ctypes.CDLL(str(so_path))

    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_f = ctypes.c_float
    c_b = ctypes.c_bool

    lib.launch_raster_forward_raw_crop.argtypes = [
        c_i, c_i, c_i, c_i,
        c_i, c_i, c_f, c_f, c_f,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_f, c_vp,
        c_vp, c_vp, c_vp, c_f, c_f, c_f, c_b,
        c_vp, c_vp, c_vp
    ]
    lib.launch_raster_forward_raw_crop.restype = None

    lib.fastgs_fused_l1_ssim_grad_crop.argtypes = [c_i, c_i, c_i, c_i, c_i, c_i, c_f, c_vp, c_vp, c_vp, c_vp]
    lib.fastgs_fused_l1_ssim_grad_crop.restype = None

    lib.launch_raster_forward_raw.argtypes = [
        c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_f, c_vp,
        c_vp, c_vp, c_vp, c_f, c_f, c_f, c_b,
        c_vp, c_vp, c_vp
    ]
    lib.launch_raster_forward_raw.restype = None

    lib.launch_accum_metric_cached.argtypes = [c_vp, c_vp, c_vp]
    lib.launch_accum_metric_cached.restype = None

    lib.launch_raster_backward_raw.argtypes = [
        c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_vp, c_vp, c_f, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_f, c_f,
        c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_b, c_b, c_b, c_vp, c_vp, c_vp, c_vp, c_vp
    ]
    lib.launch_raster_backward_raw.restype = None

    lib.launch_adam_step_zero.argtypes = [c_i, c_vp, c_vp, c_vp, c_vp, c_f, c_i, c_f, c_vp]
    lib.launch_adam_step_zero.restype = None

    main5_args = [
        c_i,
        c_vp, c_vp, c_vp, c_vp, c_f,
        c_vp, c_vp, c_vp, c_vp, c_f,
        c_vp, c_vp, c_vp, c_vp, c_f,
        c_vp, c_vp, c_vp, c_vp, c_f,
        c_vp, c_vp, c_vp, c_vp, c_f,
        c_i, c_f, c_vp
    ]
    lib.launch_adam_step_main5.argtypes = main5_args
    lib.launch_adam_step_main5.restype = None

    lib.launch_update_densify_stats.argtypes = [c_i, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp]
    lib.launch_update_densify_stats.restype = None

    lib.fastgs_fused_l1_ssim_grad.argtypes = [c_i, c_i, c_f, c_vp, c_vp, c_vp, c_vp]
    lib.fastgs_fused_l1_ssim_grad.restype = None

    lib.fastgs_fused_score_loss.argtypes = [c_i, c_i, c_vp, c_vp, c_vp, c_vp, c_vp]
    lib.fastgs_fused_score_loss.restype = None

    _LIB = lib
    return lib

def is_available():
    env_path = os.environ.get("FASTGS_OPT_SO")
    if env_path and os.path.isfile(env_path):
        return True
    return (Path(__file__).resolve().parent / "libfastgs_opt.so").is_file()

def get_lib():
    return _load_lib()

def raster_forward_raw_crop_into(bg, means3D, dc, shs_soa, raw_opacity, raw_scales, raw_rotations,
                                 scale_modifier, viewmatrix, projmatrix, campos, degree, mult,
                                 tan_fovx, tan_fovy, H, W, H_full, W_full, oy, ox, t_thresh,
                                 save_sample_state, out_color, radii, stream):
    lib = _LIB or _load_lib()
    lib.launch_raster_forward_raw_crop(
        means3D.shape[0], degree, W, H, W_full, H_full, float(ox), float(oy), float(t_thresh),
        bg.data_ptr(), means3D.data_ptr(), dc.data_ptr(), shs_soa.data_ptr(),
        raw_opacity.data_ptr(), raw_scales.data_ptr(), float(scale_modifier), raw_rotations.data_ptr(),
        viewmatrix.data_ptr(), projmatrix.data_ptr(), campos.data_ptr(),
        float(mult), float(tan_fovx), float(tan_fovy), bool(save_sample_state),
        out_color.data_ptr(), radii.data_ptr(), stream
    )

def fused_l1_ssim_grad_crop_into(img1, gt_full, y0, x0, lambda_dssim, grad_out, stream):
    lib = _LIB or _load_lib()
    lib.fastgs_fused_l1_ssim_grad_crop(
        img1.shape[1], img1.shape[2], gt_full.shape[1], gt_full.shape[2], int(y0), int(x0),
        float(lambda_dssim), img1.data_ptr(), gt_full.data_ptr(), grad_out.data_ptr(), stream
    )

def raster_forward_raw_into(bg, means3D, dc, shs_soa, raw_opacity, raw_scales, raw_rotations,
                            scale_modifier, viewmatrix, projmatrix, campos, degree, mult,
                            tan_fovx, tan_fovy, H, W, save_sample_state, out_color, radii, stream):
    lib = _LIB or _load_lib()
    lib.launch_raster_forward_raw(
        means3D.shape[0], degree, W, H,
        bg.data_ptr(), means3D.data_ptr(), dc.data_ptr(), shs_soa.data_ptr(),
        raw_opacity.data_ptr(), raw_scales.data_ptr(), float(scale_modifier), raw_rotations.data_ptr(),
        viewmatrix.data_ptr(), projmatrix.data_ptr(), campos.data_ptr(),
        float(mult), float(tan_fovx), float(tan_fovy), bool(save_sample_state),
        out_color.data_ptr(), radii.data_ptr(), stream
    )

def raster_backward_raw_into(means3D, radii, raw_scales, raw_rotations, raw_opacity,
                             dc, shs_soa, bg, scale_modifier, viewmatrix, projmatrix, campos,
                             tan_fovx, tan_fovy, degree, dL_dpix,
                             g_mean3D, g_dc, g_sh_soa, g_raw_opacity, g_raw_scale, g_raw_rot,
                             accum, update_stats, max_radii2D, grad_accum, grad_accum_abs, denom, stream, zero_bg=False):
    lib = _LIB or _load_lib()
    H, W = dL_dpix.shape[1], dL_dpix.shape[2]
    lib.launch_raster_backward_raw(
        means3D.shape[0], degree, W, H,
        bg.data_ptr(), means3D.data_ptr(), radii.data_ptr(),
        raw_scales.data_ptr(), float(scale_modifier), raw_rotations.data_ptr(), raw_opacity.data_ptr(),
        viewmatrix.data_ptr(), projmatrix.data_ptr(), campos.data_ptr(),
        float(tan_fovx), float(tan_fovy),
        dc.data_ptr(), shs_soa.data_ptr(), dL_dpix.data_ptr(),
        g_mean3D.data_ptr(), g_dc.data_ptr(), (g_sh_soa.data_ptr() if g_sh_soa is not None else None),
        g_raw_opacity.data_ptr(), g_raw_scale.data_ptr(), g_raw_rot.data_ptr(),
        bool(accum), bool(update_stats), bool(zero_bg),
        max_radii2D.data_ptr() if max_radii2D is not None else None,
        grad_accum.data_ptr() if grad_accum is not None else None,
        grad_accum_abs.data_ptr() if grad_accum_abs is not None else None,
        denom.data_ptr() if denom is not None else None,
        stream
    )

_SCORE_CACHE = {}

def accum_metric_cached(metric_map, P):
    lib = _LIB or _load_lib()
    if not metric_map.is_contiguous(): metric_map = metric_map.contiguous()
    key = ("mc", metric_map.device)
    buf = _SCORE_CACHE.get(key)
    if buf is None or buf.shape[0] < P:
        cap = max(P, int(buf.shape[0] * 1.5)) if buf is not None else P
        buf = torch.empty((cap,), dtype=torch.int32, device=metric_map.device)
        _SCORE_CACHE[key] = buf
    metric_count = buf[:P]
    lib.launch_accum_metric_cached(metric_map.data_ptr(), metric_count.data_ptr(),
                                   torch.cuda.current_stream().cuda_stream)
    return metric_count

def fused_l1_ssim_grad_into(img1, img2, lambda_dssim, grad_out, stream):
    lib = _LIB or _load_lib()
    lib.fastgs_fused_l1_ssim_grad(
        img1.shape[1], img1.shape[2], float(lambda_dssim),
        img1.data_ptr(), img2.data_ptr(), grad_out.data_ptr(), stream
    )

def fused_score_loss(img1, img2):
    lib = _LIB or _load_lib()
    H, W = img1.shape[1], img1.shape[2]
    if not img1.is_contiguous(): img1 = img1.contiguous()
    if not img2.is_contiguous(): img2 = img2.contiguous()
    sk = ("sums", img1.device)
    lk = ("l1", H, W, img1.device)
    sums = _SCORE_CACHE.get(sk)
    if sums is None:
        sums = torch.empty((2,), dtype=torch.float32, device=img1.device)
        _SCORE_CACHE[sk] = sums
    l1_pix = _SCORE_CACHE.get(lk)
    if l1_pix is None:
        l1_pix = torch.empty((H, W), dtype=torch.float32, device=img1.device)
        _SCORE_CACHE[lk] = l1_pix
    lib.fastgs_fused_score_loss(
        H, W, img1.data_ptr(), img2.data_ptr(), sums.data_ptr(), l1_pix.data_ptr(),
        torch.cuda.current_stream().cuda_stream
    )
    return sums, l1_pix

def adam_step_zero(param, grad, exp_avg, exp_avg_sq, lr, step, eps, stream):
    lib = _LIB or _load_lib()
    lib.launch_adam_step_zero(
        param.numel(), param.data_ptr(), grad.data_ptr(), exp_avg.data_ptr(), exp_avg_sq.data_ptr(),
        float(lr), int(step), float(eps), stream
    )

def adam_step_main5(P,
                    p_xyz, g_xyz, m_xyz, v_xyz, lr_xyz,
                    p_dc, g_dc, m_dc, v_dc, lr_dc,
                    p_op, g_op, m_op, v_op, lr_op,
                    p_sc, g_sc, m_sc, v_sc, lr_sc,
                    p_ro, g_ro, m_ro, v_ro, lr_ro,
                    step, eps, stream):
    lib = _LIB or _load_lib()
    lib.launch_adam_step_main5(
        P,
        p_xyz.data_ptr(), g_xyz.data_ptr(), m_xyz.data_ptr(), v_xyz.data_ptr(), float(lr_xyz),
        p_dc.data_ptr(),  g_dc.data_ptr(),  m_dc.data_ptr(),  v_dc.data_ptr(),  float(lr_dc),
        p_op.data_ptr(),  g_op.data_ptr(),  m_op.data_ptr(),  v_op.data_ptr(),  float(lr_op),
        p_sc.data_ptr(),  g_sc.data_ptr(),  m_sc.data_ptr(),  v_sc.data_ptr(),  float(lr_sc),
        p_ro.data_ptr(),  g_ro.data_ptr(),  m_ro.data_ptr(),  v_ro.data_ptr(),  float(lr_ro),
        int(step), float(eps), stream
    )
