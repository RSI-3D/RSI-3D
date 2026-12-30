"""Loader and lightweight wrappers for prebuilt _fastgs_cuda extension."""

import os
import sys
import tempfile
import torch

try:
    import _fastgs_cuda as _raw
except ImportError:
    import build as _builder

    _jit_dir = os.path.join(tempfile.gettempdir(), f"fastgs_ext_{os.getuid()}")
    os.makedirs(_jit_dir, exist_ok=True)
    _builder.build(_jit_dir)
    if _jit_dir not in sys.path:
        sys.path.insert(0, _jit_dir)
    import _fastgs_cuda as _raw


class _FastGSExt:
    __slots__ = ("train_step_raw", "adam_step_raw", "render_infer_raw", "count_metric_cached_raw", "fused_ssim_infer_raw")

    def __init__(self, raw):
        self.train_step_raw = raw.train_step_raw
        self.adam_step_raw = raw.adam_step_raw
        self.render_infer_raw = raw.render_infer_raw
        self.count_metric_cached_raw = raw.count_metric_cached_raw
        self.fused_ssim_infer_raw = raw.fused_ssim_infer_raw

    def render_infer(
        self,
        W, H, tan_fovx, tan_fovy, scale_modifier, mult,
        active_sh_deg, max_sh_rest_coeffs,
        bg, viewmatrix, projmatrix, cam_pos,
        xyz, dc, sh, opacity, scaling, rotation,
        out_color=None, stream_ptr=0,
    ):
        if out_color is None:
            out_color = torch.empty((3, H, W), dtype=torch.float32, device=xyz.device)
        self.render_infer_raw(
            W, H, tan_fovx, tan_fovy, scale_modifier, mult,
            active_sh_deg, max_sh_rest_coeffs, xyz.shape[0],
            bg.data_ptr(), viewmatrix.data_ptr(), projmatrix.data_ptr(), cam_pos.data_ptr(),
            xyz.data_ptr(), dc.data_ptr(), sh.data_ptr(),
            opacity.data_ptr(), scaling.data_ptr(), rotation.data_ptr(),
            out_color.data_ptr(), stream_ptr,
        )
        return out_color

    def count_metric_cached(self, metric_map, P, stream_ptr=0):
        counts = torch.empty((P,), dtype=torch.int32, device=metric_map.device)
        self.count_metric_cached_raw(metric_map.data_ptr(), counts.data_ptr(), stream_ptr)
        return counts

    def fused_ssim_infer(self, img1, img2, ssim_map=None, stream_ptr=0):
        H, W = img1.shape[-2], img1.shape[-1]
        if ssim_map is None:
            ssim_map = torch.empty((3, H, W), dtype=torch.float32, device=img1.device)
        self.fused_ssim_infer_raw(H, W, img1.data_ptr(), img2.data_ptr(), ssim_map.data_ptr(), stream_ptr)
        return ssim_map.mean()


fastgs_ext = _FastGSExt(_raw)
