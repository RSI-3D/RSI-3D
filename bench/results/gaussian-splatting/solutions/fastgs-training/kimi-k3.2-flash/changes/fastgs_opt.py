import ctypes
import math
import os
import sys
import torch
from diff_gaussian_rasterization_fastgs import _C, GaussianRasterizationSettings
from fused_ssim_cuda import fusedssim as _raw_fusedssim, fusedssim_backward as _raw_fusedssim_backward

_EXT = None
_DUMMY_METRIC = None
_EMPTY_CUDA = None


class _CapiExt:
    def __init__(self, so_path):
        self.lib = ctypes.CDLL(so_path)
        u64 = ctypes.c_uint64
        i64 = ctypes.c_int64
        cflt = ctypes.c_float
        cdbl = ctypes.c_double
        cint = ctypes.c_int
        P64 = ctypes.POINTER(u64)
        Pi64 = ctypes.POINTER(i64)
        Pf = ctypes.POINTER(cflt)

        self.lib.fastgs_adam_batch_n.argtypes = [P64, P64, P64, P64, Pi64, Pf, Pi64, cint, cflt, cflt, cflt, u64]
        self.lib.fastgs_adam_batch_n.restype = None
        self.lib.fastgs_densify_stats.argtypes = [u64, u64, u64, u64, u64, u64, cint, u64]
        self.lib.fastgs_densify_stats.restype = None
        self.lib.fastgs_metric_prep.argtypes = [u64, u64, u64, u64, u64, u64, cflt, cint, u64]
        self.lib.fastgs_metric_prep.restype = None
        self.lib.fastgs_l1_mean.argtypes = [u64, u64, u64, i64, u64]
        self.lib.fastgs_l1_mean.restype = None
        self.lib.fastgs_fill_from_scalar.argtypes = [u64, u64, cdbl, i64, u64]
        self.lib.fastgs_fill_from_scalar.restype = None
        self.lib.fastgs_combine_l1_grad.argtypes = [u64, u64, u64, u64, u64, cflt, i64, u64]
        self.lib.fastgs_combine_l1_grad.restype = None

        self.lib.fastgs_ssim_fwd.argtypes = [cflt, cflt, u64, u64, u64, u64, u64, u64, cint, cint, u64]
        self.lib.fastgs_ssim_fwd.restype = None
        self.lib.fastgs_ssim_bwd.argtypes = [cflt, cflt, u64, u64, u64, u64, u64, u64, u64, cint, cint, u64]
        self.lib.fastgs_ssim_bwd.restype = None
        self._stream = None

    def _st(self):
        if self._stream is None:
            self._stream = int(torch.cuda.current_stream().cuda_stream)
        return self._stream

    def fast_adam_step(self, params, ms, vs, lrs, ts, b1, b2, eps):
        ps, gs, ms_p, vs_p, ns, ls, ts_p = [], [], [], [], [], [], []
        for p, m, v, lr, t in zip(params, ms, vs, lrs, ts):
            g = p.grad
            if g is not None and lr != 0.0:
                ps.append(p.data_ptr())
                gs.append(g.data_ptr())
                ms_p.append(m.data_ptr())
                vs_p.append(v.data_ptr())
                ns.append(p.numel())
                ls.append(float(lr))
                ts_p.append(int(t))
        n = len(ps)
        if n == 0:
            return
        a_ps = (ctypes.c_uint64 * n)(*ps)
        a_gs = (ctypes.c_uint64 * n)(*gs)
        a_ms = (ctypes.c_uint64 * n)(*ms_p)
        a_vs = (ctypes.c_uint64 * n)(*vs_p)
        a_ns = (ctypes.c_int64 * n)(*ns)
        a_ls = (ctypes.c_float * n)(*ls)
        a_ts = (ctypes.c_int64 * n)(*ts_p)
        self.lib.fastgs_adam_batch_n(a_ps, a_gs, a_ms, a_vs, a_ns, a_ls, a_ts, n, float(b1), float(b2), float(eps), self._st())

    def densify_stats(self, max_radii2D, radii, g2d, accum, accum_abs, denom):
        n = radii.numel()
        if n == 0:
            return
        self.lib.fastgs_densify_stats(max_radii2D.data_ptr(), radii.data_ptr(), g2d.data_ptr(), accum.data_ptr(), accum_abs.data_ptr(), denom.data_ptr(), n, self._st())

    def metric_prep(self, image, gt, loss_thresh):
        H, W = int(image.size(1)), int(image.size(2))
        P = H * W
        l1_map = torch.empty(P, dtype=torch.float32, device=image.device)
        stats = torch.empty(3, dtype=torch.int32, device=image.device)
        metric_map = torch.empty(P, dtype=torch.int32, device=image.device)
        mean_out = torch.empty(1, dtype=torch.float32, device=image.device)
        self.lib.fastgs_metric_prep(image.data_ptr(), gt.data_ptr(), l1_map.data_ptr(), stats.data_ptr(), metric_map.data_ptr(), mean_out.data_ptr(), float(loss_thresh), P, self._st())
        return metric_map, mean_out

    def ssim_fwd(self, img1, img2):
        out = torch.empty_like(img1)
        dm1 = torch.empty_like(img1)
        dm2 = torch.empty_like(img1)
        dm3 = torch.empty_like(img1)
        H, W = int(img1.size(2)), int(img1.size(3))
        self.lib.fastgs_ssim_fwd(0.01 ** 2, 0.03 ** 2, img1.data_ptr(), img2.data_ptr(), out.data_ptr(), dm1.data_ptr(), dm2.data_ptr(), dm3.data_ptr(), H, W, self._st())
        return out, dm1, dm2, dm3

    def ssim_bwd(self, img1, img2, dmap, dm1, dm2, dm3):
        out = torch.empty_like(img1)
        H, W = int(img1.size(2)), int(img1.size(3))
        self.lib.fastgs_ssim_bwd(0.01 ** 2, 0.03 ** 2, img1.data_ptr(), img2.data_ptr(), dmap.data_ptr(), out.data_ptr(), dm1.data_ptr(), dm2.data_ptr(), dm3.data_ptr(), H, W, self._st())
        return out

    def l1_mean_fwd(self, x, y):
        out = torch.empty((), dtype=torch.float32, device=x.device)
        self.lib.fastgs_l1_mean(x.data_ptr(), y.data_ptr(), out.data_ptr(), x.numel(), self._st())
        return out

    def fill_from_scalar(self, dst, s, mult):
        self.lib.fastgs_fill_from_scalar(dst.data_ptr(), s.data_ptr(), float(mult), dst.numel(), self._st())

    def combine_l1_grad(self, x, y, g_ssim, gout, w1):
        out = torch.empty_like(x)
        self.lib.fastgs_combine_l1_grad(x.data_ptr(), y.data_ptr(), g_ssim.data_ptr(), out.data_ptr(), gout.data_ptr(), float(w1), x.numel(), self._st())
        return out


def _build_capi_nvcc(so_dir):
    import shutil, subprocess
    os.makedirs(so_dir, exist_ok=True)
    root = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(root, "submodules", "fastgs-capi", "fastgs_capi.cu")
    out_so = os.path.join(so_dir, "libfastgs_capi.so")
    nvcc = shutil.which("nvcc") or "/usr/local/cuda-12.6/bin/nvcc"
    subprocess.run([nvcc, "-O3", "-std=c++17", "-arch=sm_89", "-shared", "-Xcompiler", "-fPIC", src, "-o", out_so], check=True, timeout=120)
    return out_so


def get_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    root = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(root, "_build", "libfastgs_capi.so")
    env_so = os.environ.get("FASTGS_CAPI_SO")
    if env_so and os.path.isfile(env_so):
        so_path = env_so
    elif not os.path.isfile(so_path):
        so_path = _build_capi_nvcc(os.path.join("/tmp", f"fastgs_capi_{os.getuid()}"))
    _EXT = _CapiExt(so_path)
    return _EXT


class FastTorchAdam(torch.optim.Optimizer):
    def __init__(self, param_groups, b1=0.9, b2=0.999, eps=1e-15):
        defaults = dict(lr=0.0, betas=(b1, b2), eps=eps)
        super().__init__(param_groups, defaults)
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self._ext = get_ext()

    @torch.no_grad()
    def step(self, group_mask=None):
        params, ms, vs, lrs, ts = [], [], [], [], []
        for gi, group in enumerate(self.param_groups):
            if group_mask is not None and not group_mask[gi]:
                continue
            for p in group['params']:
                st = self.state.get(p)
                if st is None or 'exp_avg' not in st:
                    st = {'exp_avg': torch.zeros_like(p), 'exp_avg_sq': torch.zeros_like(p)}
                    self.state[p] = st
                t = group.get('step_t', 0) + 1
                group['step_t'] = t
                params.append(p)
                ms.append(st['exp_avg'])
                vs.append(st['exp_avg_sq'])
                lrs.append(float(group['lr']))
                ts.append(t)
        if params:
            self._ext.fast_adam_step(params, ms, vs, lrs, ts, self.b1, self.b2, self.eps)


class _LeanRasterize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means3D, means2D, dc, sh, colors_precomp, opacities, scales, rotations, cov3D_precomp, raster_settings):
        rs = raster_settings
        get_flag = bool(rs.get_flag) if rs.get_flag is not None else False
        args = (
            rs.bg, means3D, colors_precomp, opacities, scales, rotations,
            rs.scale_modifier, cov3D_precomp, rs.metric_map, rs.viewmatrix, rs.projmatrix,
            rs.tanfovx, rs.tanfovy, rs.image_height, rs.image_width, dc, sh,
            rs.sh_degree, rs.campos, rs.mult, rs.prefiltered, rs.debug, get_flag,
        )
        num_rendered, num_buckets, color, radii, geomBuffer, binningBuffer, imgBuffer, sampleBuffer, accum_metric_counts = _C.rasterize_gaussians(*args)
        ctx.raster_settings = rs
        ctx.num_rendered = num_rendered
        ctx.num_buckets = num_buckets
        ctx.save_for_backward(colors_precomp, means3D, scales, rotations, cov3D_precomp, radii, dc, sh, geomBuffer, binningBuffer, imgBuffer, sampleBuffer)
        return color, radii, accum_metric_counts

    @staticmethod
    def backward(ctx, grad_out_color, grad_radii, grad_metric):
        rs = ctx.raster_settings
        colors_precomp, means3D, scales, rotations, cov3D_precomp, radii, dc, sh, geomBuffer, binningBuffer, imgBuffer, sampleBuffer = ctx.saved_tensors
        args = (
            rs.bg, means3D, radii, colors_precomp, scales, rotations,
            rs.scale_modifier, cov3D_precomp, rs.viewmatrix, rs.projmatrix,
            rs.tanfovx, rs.tanfovy, grad_out_color, dc, sh,
            rs.sh_degree, rs.campos, geomBuffer, ctx.num_rendered,
            binningBuffer, imgBuffer, ctx.num_buckets, sampleBuffer, rs.debug,
        )
        grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_dc, grad_sh, grad_scales, grad_rotations = _C.rasterize_gaussians_backward(*args)
        return (grad_means3D, grad_means2D, grad_dc, grad_sh, grad_colors_precomp, grad_opacities, grad_scales, grad_rotations, grad_cov3Ds_precomp, None)


def render_lean(viewpoint_camera, pc, pipe, bg_color, mult, scaling_modifier=1.0, get_flag=False, metric_map=None, training=False):
    global _DUMMY_METRIC, _EMPTY_CUDA
    if _DUMMY_METRIC is None:
        _DUMMY_METRIC = torch.zeros(1, dtype=torch.int32, device='cuda')
        _EMPTY_CUDA = torch.empty(0, dtype=torch.float32, device='cuda')
    if training:
        screenspace_points = torch.zeros((pc.get_xyz.shape[0], 4), dtype=torch.float32, device='cuda', requires_grad=True)
    else:
        screenspace_points = _EMPTY_CUDA
    if metric_map is None:
        metric_map = _DUMMY_METRIC
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    rs = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        mult=mult,
        prefiltered=False,
        debug=False,
        get_flag=get_flag,
        metric_map=metric_map,
    )
    dc = pc.get_features_dc
    shs = pc.get_features_rest
    opacities = pc.get_opacity
    scales = pc.get_scaling
    rotations = pc.get_rotation
    if training:
        color, radii, accum = _LeanRasterize.apply(pc.get_xyz, screenspace_points, dc, shs, _EMPTY_CUDA, opacities, scales, rotations, _EMPTY_CUDA, rs)
        return color, screenspace_points, radii, accum
    else:
        args = (
            rs.bg, pc.get_xyz, _EMPTY_CUDA, opacities, scales, rotations,
            rs.scale_modifier, _EMPTY_CUDA, metric_map, rs.viewmatrix, rs.projmatrix,
            rs.tanfovx, rs.tanfovy, rs.image_height, rs.image_width, dc, shs,
            rs.sh_degree, rs.campos, rs.mult, rs.prefiltered, rs.debug, bool(get_flag),
        )
        num_rendered, num_buckets, color, radii, geomBuffer, binningBuffer, imgBuffer, sampleBuffer, accum = _C.rasterize_gaussians(*args)
        return color, None, radii, accum


def fast_compute_gaussian_score(camlist, gaussians, pipe, bg, args, DENSIFY=False):
    from utils.loss_utils import l1_loss
    from fused_ssim import fused_ssim as fast_ssim
    ext = get_ext()
    full_metric_counts = None
    full_metric_score = None
    loss_thresh = args.loss_thresh
    mult = args.mult
    for view in range(len(camlist)):
        cam = camlist[view]
        gt_image = cam.original_image
        image, _, _, _ = render_lean(cam, gaussians, pipe, bg, mult, training=False)
        mm, mean_l1 = ext.metric_prep(image.contiguous(), gt_image.contiguous(), loss_thresh)
        l1_val = l1_loss(image, gt_image)
        ssim_val = fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        photometric_loss = (1.0 - 0.2) * l1_val + 0.2 * (1.0 - ssim_val)

        _, _, _, accum_loss_counts = render_lean(cam, gaussians, pipe, bg, mult, get_flag=True, metric_map=mm, training=False)

        if DENSIFY:
            if full_metric_counts is None:
                full_metric_counts = accum_loss_counts.clone()
            else:
                full_metric_counts += accum_loss_counts
        if full_metric_score is None:
            full_metric_score = photometric_loss * accum_loss_counts.clone()
        else:
            full_metric_score += photometric_loss * accum_loss_counts

    pruning_score = (full_metric_score - torch.min(full_metric_score)) / (torch.max(full_metric_score) - torch.min(full_metric_score) + 1e-12)
    if DENSIFY:
        importance_score = torch.div(full_metric_counts, len(camlist), rounding_mode='floor')
    else:
        importance_score = None
    return importance_score, pruning_score


class CombinedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, gt, lam):
        ext = get_ext()
        image_c = image.contiguous()
        gt_c = gt.contiguous()
        img1 = image_c.unsqueeze(0)
        img2 = gt_c.unsqueeze(0)
        ssim_map, dm1, dm2, dm3 = ext.ssim_fwd(img1, img2)
        l1m = ext.l1_mean_fwd(image_c, gt_c)
        ssim_m = ssim_map.mean()
        loss = (1.0 - lam) * l1m + lam * (1.0 - ssim_m)
        ctx.save_for_backward(image_c, gt_c, ssim_map, dm1, dm2, dm3)
        ctx.lam = float(lam)
        ctx.nmap = ssim_map.numel()
        ctx.img_shape = image.shape
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        ext = get_ext()
        image_c, gt_c, ssim_map, dm1, dm2, dm3 = ctx.saved_tensors
        lam = ctx.lam
        gout_c = grad_out.contiguous().view(-1)
        dL_dmap = torch.empty_like(ssim_map)
        ext.fill_from_scalar(dL_dmap, gout_c, -lam / float(ctx.nmap))
        grad_ssim = ext.ssim_bwd(image_c.unsqueeze(0), gt_c.unsqueeze(0), dL_dmap, dm1, dm2, dm3)
        grad_img = ext.combine_l1_grad(image_c, gt_c, grad_ssim.contiguous().view(-1), gout_c, (1.0 - lam) / float(image_c.numel()))
        return grad_img.view(ctx.img_shape), None, None
