import math
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import GaussianRasterizer, camera_settings
from ftgspp.train.lpips_backward import enable_fast_lpips_backward
from ftgspp.utils import Config
from fused_ssim import fused_ssim


@triton.jit
def _selective_adam_row_kernel(
    p_ptr, g_ptr, m_ptr, v_ptr, vis_ptr, step_ptr,
    lr, beta1, beta2, eps,
    N, D: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    vis = tl.load(vis_ptr + rows, mask=rmask, other=0)
    active = rmask & (vis > 0)
    if tl.sum(active.to(tl.int32), axis=0) == 0:
        return
    st = tl.load(step_ptr + rows, mask=active, other=1.0)
    bc1 = 1.0 - tl.exp(st * tl.log(beta1))
    bc2 = 1.0 - tl.exp(st * tl.log(beta2))
    sqrt_bc2 = tl.sqrt(bc2)
    step_size = lr * sqrt_bc2 / bc1
    eps_hat = eps * sqrt_bc2
    for d in tl.static_range(D):
        idx = rows * D + d
        p = tl.load(p_ptr + idx, mask=active, other=0.0)
        g = tl.load(g_ptr + idx, mask=active, other=0.0)
        m = tl.load(m_ptr + idx, mask=active, other=0.0)
        v = tl.load(v_ptr + idx, mask=active, other=0.0)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        p = p - step_size * m / (tl.sqrt(v) + eps_hat)
        tl.store(p_ptr + idx, p, mask=active)
        tl.store(m_ptr + idx, m, mask=active)
        tl.store(v_ptr + idx, v, mask=active)


@triton.jit
def _selective_adam_2d_kernel(
    p_ptr, g_ptr, m_ptr, v_ptr, vis_ptr, step_ptr,
    lr, beta1, beta2, eps,
    N, D, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N:
        return
    vis = tl.load(vis_ptr + row)
    if vis <= 0:
        return
    st = tl.load(step_ptr + row)
    bc1 = 1.0 - tl.exp(st * tl.log(beta1))
    bc2 = 1.0 - tl.exp(st * tl.log(beta2))
    sqrt_bc2 = tl.sqrt(bc2)
    step_size = lr * sqrt_bc2 / bc1
    eps_hat = eps * sqrt_bc2
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = row * D + offs
    p = tl.load(p_ptr + base, mask=mask)
    g = tl.load(g_ptr + base, mask=mask)
    m = tl.load(m_ptr + base, mask=mask)
    v = tl.load(v_ptr + base, mask=mask)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    p = p - step_size * m / (tl.sqrt(v) + eps_hat)
    tl.store(p_ptr + base, p, mask=mask)
    tl.store(m_ptr + base, m, mask=mask)
    tl.store(v_ptr + base, v, mask=mask)


class TritonSelectiveAdam(torch.optim.Optimizer):
    def __init__(self, params, n_gaussians, betas=(0.9, 0.999), eps=1e-8):
        defaults = dict(lr=1e-3, betas=betas, eps=eps)
        super().__init__(params, defaults)
        self.n_gaussians = n_gaussians
        self.g_steps = torch.zeros(n_gaussians, device="cuda", dtype=torch.float32)

    @torch.no_grad()
    def step(self, visibility=None):
        N = self.n_gaussians
        if visibility is None:
            vis = torch.ones(N, device="cuda", dtype=torch.int32)
        else:
            vis = visibility.to(torch.int32).contiguous()
        self.g_steps.add_(vis.float())

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["dense_step"] = 0
                m = state["exp_avg"]
                v = state["exp_avg_sq"]
                if p.ndim >= 1 and p.shape[0] == N and p.is_contiguous() and g.is_contiguous():
                    D = p.numel() // N
                    if D <= 4:
                        grid = ((N + 255) // 256,)
                        _selective_adam_row_kernel[grid](
                            p, g, m, v, vis, self.g_steps,
                            lr, beta1, beta2, eps, N, D=D, BLOCK_N=256,
                        )
                    else:
                        _selective_adam_2d_kernel[(N,)](
                            p, g, m, v, vis, self.g_steps,
                            lr, beta1, beta2, eps, N, D, BLOCK_D=triton.next_power_of_2(D),
                        )
                else:
                    state["dense_step"] += 1
                    st = state["dense_step"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** st
                    bc2 = 1.0 - beta2 ** st
                    p.addcdiv_(m, v.sqrt().add_(eps * math.sqrt(bc2)), value=-lr * math.sqrt(bc2) / bc1)


def precompute_correctors_chw(corr, views):
    mats_t, biases_col = {}, {}
    reference = getattr(corr, "reference_views", None)
    if reference is not None:
        ref_mat, ref_bias = corr._mean_offsets(reference)
    for c in views:
        cor = corr._correctors[c]
        if reference is None:
            mat, bias = cor.eye + cor.mat, cor.vec
        else:
            mat, bias = cor.eye + (cor.mat - ref_mat), cor.vec - ref_bias
        mats_t[c] = mat.T.detach().contiguous()
        biases_col[c] = bias.detach().view(3, 1, 1).contiguous()
    return mats_t, biases_col


def render_chw(gs, t_val, settings):
    n = len(gs)
    screen = gs.means.new_zeros((n, 4), requires_grad=torch.is_grad_enabled())
    opacity = gs.opacities_t(t_val)
    means = gs.means_t(t_val)
    dc = gs.dc_for_view(means, settings.campos) if hasattr(gs, "dc_for_view") else gs.sh_0
    log_scales = gs.scales
    if hasattr(gs, "appearance"):
        dc, log_scales = gs.appearance.values(dc, log_scales, t_val)
    image, radii, _, _ = GaussianRasterizer(settings)(
        means3D=means,
        means2D=screen,
        opacities=opacity,
        dc=dc,
        shs=gs.sh_n,
        scales=log_scales.exp(),
        rotations=F.normalize(gs.quats, dim=-1),
    )
    return image.clamp(0.0, 1.0), radii


def project_so3(R_blend):
    U, _, Vt = torch.linalg.svd(R_blend)
    R = U @ Vt
    if torch.det(R) < 0:
        U[:, -1] = -U[:, -1]
        R = U @ Vt
    return R


def build_virtual_cameras(data, views, sh_degree, rng, num_virtual=96):
    if len(views) < 2:
        return []
    w2cs, ks, centers, shapes = [], [], [], []
    for c in views:
        s = data[0, c]
        w = s.w2c.float()
        w2cs.append(w)
        ks.append(s.intrinsic.float())
        centers.append(-(w[:3, :3].T @ w[:3, 3]))
        shapes.append((s.height, s.width))
    centers_t = torch.stack(centers)
    dists = torch.cdist(centers_t, centers_t)
    dists.fill_diagonal_(1e9)
    k_nn = min(4, len(views) - 1)
    nn_idx = dists.topk(k_nn, largest=False).indices

    pairs = []
    for i in range(len(views)):
        for j_pos in range(k_nn):
            j = int(nn_idx[i, j_pos].item())
            if i < j:
                pairs.append((i, j))
    if not pairs:
        pairs = [(0, 1)]

    virt_settings = []
    for idx in range(num_virtual):
        if len(views) >= 3 and idx % 2 == 1:
            i = idx % len(views)
            j = int(nn_idx[i, rng.randrange(k_nn)].item())
            k_c = int(nn_idx[i, rng.randrange(k_nn)].item())
            while k_c == j and k_nn > 1:
                k_c = int(nn_idx[i, rng.randrange(k_nn)].item())
            w1, w2, w3 = rng.uniform(0.15, 0.7), rng.uniform(0.15, 0.7), rng.uniform(0.15, 0.7)
            ws = w1 + w2 + w3
            w1, w2, w3 = w1 / ws, w2 / ws, w3 / ws
            R = project_so3(w1 * w2cs[i][:3, :3] + w2 * w2cs[j][:3, :3] + w3 * w2cs[k_c][:3, :3])
            C = w1 * centers[i] + w2 * centers[j] + w3 * centers[k_c]
            K = w1 * ks[i] + w2 * ks[j] + w3 * ks[k_c]
            sh = shapes[i]
        else:
            i, j = pairs[idx % len(pairs)]
            a = rng.uniform(0.2, 0.8)
            R = project_so3((1.0 - a) * w2cs[i][:3, :3] + a * w2cs[j][:3, :3])
            C = (1.0 - a) * centers[i] + a * centers[j]
            K = (1.0 - a) * ks[i] + a * ks[j]
            sh = shapes[i]
        t = -(R @ C)
        w2c = torch.eye(4, dtype=torch.float32)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        virt_settings.append(camera_settings(w2c.cuda(), K.cuda(), sh, sh_degree))
    return virt_settings


def compute_err2_fast(model, data, views, times_gpu, settings_cache, virt_settings, static_cams, cams_per_frame=6, seed=1):
    n = len(model)
    device = model.means.device
    err2 = torch.zeros(n, device=device, dtype=torch.float32)
    err2_ssim = torch.zeros(n, device=device, dtype=torch.float32)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    with torch.no_grad():
        scales = model.scales.exp()
        rotations = F.normalize(model.quats, dim=-1)
        shs = model.sh_n
        has_dc_fn = hasattr(model, "dc_for_view")
        has_app = hasattr(model, "appearance")
        base_dc = model.sh_0

    n_views = len(views)
    nv = len(virt_settings)
    cam_stride = max(1, n_views // max(1, cams_per_frame - 1))
    for frame in range(300):
        t_val = times_gpu[frame].view(1, 1)
        with torch.no_grad():
            means = model.means_t(t_val)
            opacity = model.opacities_t(t_val)
            if has_app:
                app_dc, app_log_scales = model.appearance.values(base_dc, model.scales, t_val)
                frame_scales = app_log_scales.exp()
            else:
                app_dc = base_dc
                frame_scales = scales

        base_cam = frame % n_views
        for k in range(cams_per_frame):
            if k == cams_per_frame - 1 and nv > 0:
                settings = virt_settings[frame % nv]
            else:
                c = views[(base_cam + k * cam_stride) % n_views]
                settings = settings_cache[c] if static_cams else camera_settings(
                    data[frame, c].w2c.cuda(), data[frame, c].intrinsic.cuda(),
                    (data[frame, c].height, data[frame, c].width), model.sh_degree
                )
            with torch.no_grad():
                dc_val = model.dc_for_view(means, settings.campos) if has_dc_fn else app_dc

            opacity_leaf = opacity.detach().requires_grad_(True)
            screen = means.new_zeros((n, 4), requires_grad=True)
            image, _, _, _ = GaussianRasterizer(settings)(
                means3D=means, means2D=screen, opacities=opacity_leaf,
                dc=dc_val, shs=shs, scales=frame_scales, rotations=rotations,
            )
            z = torch.randint(0, 2, image.shape, generator=gen, device=device, dtype=torch.float32)
            z.mul_(2.0).sub_(1.0)
            img_det = image.detach()
            clamp_mask = (img_det <= 0.0) | (img_det >= 1.0)
            if k % 3 == 2:
                with torch.no_grad():
                    img_c = img_det.clamp(0.0, 1.0)[None]
                    mu = F.avg_pool2d(img_c, 11, stride=1, padding=5)
                    mu2 = F.avg_pool2d(img_c * img_c, 11, stride=1, padding=5)
                    var = (mu2 - mu * mu).clamp_min(0.0)
                    w_pix = torch.sqrt(1.0 + 0.002 / (2.0 * var + 0.0009))[0]
                    w_pix = w_pix * (1.0 / w_pix.mean().clamp_min(1e-6))
                    z.mul_(w_pix)
                z.masked_fill_(clamp_mask, 0.0)
                image.backward(z)
                with torch.no_grad():
                    d = (opacity_leaf * opacity_leaf.grad).squeeze(-1)
                    err2_ssim.addcmul_(d, d)
            else:
                z.masked_fill_(clamp_mask, 0.0)
                image.backward(z)
                with torch.no_grad():
                    d = (opacity_leaf * opacity_leaf.grad).squeeze(-1)
                    err2.addcmul_(d, d)

    return 0.5 * (err2 / err2.mean().clamp_min(1e-12)) + 0.5 * (err2_ssim / err2_ssim.mean().clamp_min(1e-12))


class MultiThreadPrefetcher:
    def __init__(self, data, height, width, pairs, num_bufs=14, num_workers=3):
        self.data = data
        self.bufs = [torch.empty((height, width, 3), dtype=torch.uint8, pin_memory=True) for _ in range(num_bufs)]
        self.events = [torch.cuda.Event() for _ in range(num_bufs)]
        self.free_q = queue.Queue()
        self.ready_q = queue.Queue()
        self.task_q = queue.Queue()
        self.index_lock = threading.Lock()
        self.stop_flag = False
        for i in range(num_bufs):
            self.free_q.put(i)
        for p in pairs:
            self.task_q.put(p)
        for _ in range(num_workers):
            self.task_q.put(None)
        self.threads = []
        for _ in range(num_workers):
            th = threading.Thread(target=self._worker, daemon=True)
            th.start()
            self.threads.append(th)

    def _worker(self):
        while not self.stop_flag:
            item = self.task_q.get()
            if item is None:
                break
            f, c = item
            idx = self.free_q.get()
            if self.stop_flag:
                break
            self.events[idx].synchronize()
            with self.index_lock:
                rgb_slice = self.data[f, c].rgb
            self.bufs[idx].copy_(rgb_slice)
            self.ready_q.put((f, c, idx))

    def get(self):
        return self.ready_q.get()

    def release(self, idx):
        self.events[idx].record()
        self.free_q.put(idx)

    def stop_and_join(self):
        self.stop_flag = True
        for _ in range(len(self.threads) * 2):
            try:
                self.free_q.put_nowait(0)
            except Exception:
                pass
        for th in self.threads:
            th.join(timeout=1.5)


def measure_source_ssim(ref, data, views, times_gpu, settings_cache, corr_mats_t, corr_biases_col, static_cams, H, W):
    """Measure source model's structural dissimilarity (1 - SSIM) on 30 evenly spaced training views."""
    eval_pairs = [(f, views[i % len(views)]) for i, f in enumerate(range(0, 300, 10))]
    psnr_sum, ssim_sum = 0.0, 0.0
    with torch.no_grad():
        for f, c in eval_pairs:
            x = data[f, c]
            gt = x.rgb.cuda().permute(2, 0, 1).contiguous().float().mul_(1.0 / 255.0)
            if static_cams:
                img, _ = render_chw(ref, times_gpu[f].view(1, 1), settings_cache[c])
            else:
                st_c = camera_settings(x.w2c.cuda(), x.intrinsic.cuda(), (x.height, x.width), ref.sh_degree)
                img, _ = render_chw(ref, x.time.cuda().view(1, 1), st_c)
            pred = ((corr_mats_t[c] @ img.view(3, -1)).view(3, H, W) + corr_biases_col[c]).clamp(0.0, 1.0)
            psnr_sum += float(-10.0 * torch.log10((pred - gt).square().mean().clamp_min(1e-10)))
            ssim_sum += float(fused_ssim(pred[None], gt[None], padding="valid"))
    n = len(eval_pairs)
    return psnr_sum / n, ssim_sum / n


if __name__ == "__main__":
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[2]
    scene = sys.argv[1]
    out = Path(os.environ["FTGS_RUN_DIR"]) / scene
    base = root / "omg4/weights" / scene
    cfg = Config.load(base / "config.toml")
    data = MultiViewData.load_memmap(cfg.data.memmap_path)
    views = list(cfg.data.train_cameras.into_range())
    corr = torch.load(base / "color_correctors.pt", weights_only=False).cuda().requires_grad_(False)
    ref = Gaussians.load(base / "gaussians.pt").cuda().requires_grad_(False)
    stats = torch.load(out / "scores.pt")
    err2 = stats["view"].cuda()
    err2_ssim = stats["temporal"].cuda()
    w2 = stats["w2"].cuda()

    lpips_net = None
    try:
        from torchmetrics.functional.image.lpips import _NoTrainLpips
        lpips_net = _NoTrainLpips(net="alex").cuda()
        enable_fast_lpips_backward(lpips_net)
    except Exception as e:
        print(f"LPIPS_LOAD_ERR: {e}", flush=True)

    torch.cuda.synchronize()
    start = time.perf_counter()

    source_seed = os.environ.get("FTGS_SOURCE_SEED")
    seed = int(source_seed.removeprefix("seed_")) if source_seed else 6666
    seed = int(os.environ.get("FTGS_PRUNING_SEED", seed))
    torch.manual_seed(seed)
    rng = random.Random(seed)

    corr_mats_t, corr_biases_col = precompute_correctors_chw(corr, views)
    s0 = data[0, views[0]]
    s1 = data[1, views[0]]
    H, W = s0.height, s0.width
    static_cams = (
        torch.equal(s0.w2c, s1.w2c)
        and torch.equal(s0.intrinsic, s1.intrinsic)
        and H == s1.height
        and W == s1.width
    )
    settings_cache = {}
    if static_cams:
        for c in views:
            sc = data[0, c]
            settings_cache[c] = camera_settings(
                sc.w2c.cuda(), sc.intrinsic.cuda(), (sc.height, sc.width), ref.sh_degree
            )
    times_gpu = torch.stack([data[f, views[0]].time for f in range(300)]).squeeze(-1).cuda()
    virt_settings = build_virtual_cameras(data, views, ref.sh_degree, rng, num_virtual=96) if static_cams else []

    # First-principles RMS SSIM structural-dissimilarity adaptive Gaussian budget:
    # (1 - SSIM) is quadratic in local error amplitude, so keeping absolute SSIM drop bounded
    # scales with sqrt(1 - SSIM_src) (2nd-order approximation law).
    src_psnr, src_ssim = measure_source_ssim(
        ref, data, views, times_gpu, settings_cache, corr_mats_t, corr_biases_col, static_cams, H, W
    )
    dissim = max(0.015, 1.0 - src_ssim)
    n0 = len(ref)
    k_raw = int(round(0.196 * n0 * math.sqrt(dissim / 0.068)))
    k_final = max(int(0.10 * n0), min(int(0.24 * n0), k_raw))
    print(f"ADAPTIVE_SSIM: src_psnr={src_psnr:.2f} src_ssim={src_ssim:.4f} dissim={dissim:.4f} -> k_final={k_final}", flush=True)

    e_norm = err2 / err2.mean().clamp_min(1e-12)
    s_norm = err2_ssim / err2_ssim.mean().clamp_min(1e-12)
    w_norm = w2 / w2.mean().clamp_min(1e-12)
    init_score = 0.5 * e_norm + 0.5 * s_norm + 1e-4 * w_norm

    # Smooth 4-stage geometric pruning schedule from 0.36*n0 -> k1 -> k2 -> k_final
    k_stage0 = max(k_final, min(int(0.36 * n0), int(k_final * 2.4)))
    ratio = (k_final / max(1, k_stage0)) ** (1.0 / 3.0)
    k_stage1 = max(k_final, int(round(k_stage0 * ratio)))
    k_stage2 = max(k_final, int(round(k_stage0 * ratio * ratio)))

    idx0 = init_score.argsort(descending=True, stable=True)[:k_stage0].sort().values
    m = ref.mask(idx0)
    m.requires_grad_(True)

    rates = {
        "means": 0.000045,
        "times": 0.00012,
        "scales": 0.0018,
        "opacities": 0.014,
        "quats": 0.0007,
        "sh_0": 0.0025,
        "sh_n": 0.0001,
        "velocity_model": 0.00012,
        "durations": 0.0015,
        "marginal_gates": 0.0012,
    }

    def refine(model, max_steps, time_budget_s, lr_mult=1.0, decay_to=0.05,
               l1_w=0.38, mse_w=3.0, ssim_w=0.62, lpips_w=0.0024, lpips_every=6,
               virt_prob=0.25, use_ema=False):
        st = time.perf_counter()
        groups, base_lrs = [], []
        for k, v in model.named_parameters():
            lr = rates.get(k, 0.001) * lr_mult
            groups.append({"params": [v], "lr": lr})
            base_lrs.append(lr)
        opt = TritonSelectiveAdam(groups, n_gaussians=len(model))

        use_virt = (virt_prob > 0.0) and (len(virt_settings) > 0)
        is_virt_flags = [use_virt and (rng.random() < virt_prob) for _ in range(max_steps)]
        real_steps = sum(1 for fl in is_virt_flags if not fl)
        real_pairs = [(rng.randrange(300), rng.choice(views)) for _ in range(real_steps)]
        use_prefetch = static_cams and (real_steps > 0)
        prefetcher = MultiThreadPrefetcher(data, H, W, real_pairs, num_bufs=14, num_workers=3) if use_prefetch else None
        real_idx = 0
        nv = len(virt_settings)

        ema_params = None
        ema_count = 0

        done = 0
        for i in range(max_steps):
            elapsed = time.perf_counter() - st
            if i > 100 and elapsed >= time_budget_s:
                break
            prog_all = max(i / max(1, max_steps - 1), elapsed / max(1e-3, time_budget_s))
            if decay_to < 1.0 and prog_all >= 0.25:
                prog = min(1.0, (prog_all - 0.25) / 0.75)
                scale = decay_to + 0.5 * (1.0 - decay_to) * (1.0 + math.cos(math.pi * prog))
                for g, blr in zip(opt.param_groups, base_lrs):
                    g["lr"] = blr * scale

            if is_virt_flags[i]:
                f = rng.randrange(300)
                vi = rng.randrange(nv)
                t_val = times_gpu[f].view(1, 1)
                with torch.no_grad():
                    gt_chw, _ = render_chw(ref, t_val, virt_settings[vi])
                pred_chw, radii = render_chw(model, t_val, virt_settings[vi])
            else:
                if use_prefetch:
                    f, c, bidx = prefetcher.get()
                    gt_hwc = prefetcher.bufs[bidx].cuda(non_blocking=True)
                    prefetcher.release(bidx)
                    gt_chw = gt_hwc.permute(2, 0, 1).contiguous().float().mul_(1.0 / 255.0)
                    t_val = times_gpu[f].view(1, 1)
                    img_chw, radii = render_chw(model, t_val, settings_cache[c])
                else:
                    f, c = real_pairs[real_idx]
                    x = data[f, c]
                    gt_chw = x.rgb.cuda().permute(2, 0, 1).contiguous().float().mul_(1.0 / 255.0)
                    st_c = camera_settings(x.w2c.cuda(), x.intrinsic.cuda(), (x.height, x.width), model.sh_degree)
                    img_chw, radii = render_chw(model, x.time.cuda().view(1, 1), st_c)
                real_idx += 1
                pred_chw = (corr_mats_t[c] @ img_chw.view(3, -1)).view(3, H, W) + corr_biases_col[c]

            diff = pred_chw - gt_chw
            l1 = diff.abs().mean()
            mse = diff.square().mean()
            p4 = pred_chw[None]
            g4 = gt_chw[None]
            ssim_loss = 1.0 - fused_ssim(p4, g4, padding="valid")
            loss = l1_w * l1 + mse_w * mse + ssim_w * ssim_loss
            if lpips_net is not None and lpips_w > 0.0 and (i % lpips_every == 0):
                loss = loss + (lpips_w * lpips_every) * lpips_net(p4.clamp(0.0, 1.0), g4, normalize=True).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                vis = (radii > 0) & (
                    (model.means.grad.abs().sum(dim=-1) > 0)
                    | (model.opacities.grad.abs().squeeze(-1) > 0)
                )
            opt.step(vis)
            done = i + 1

            if use_ema and prog_all >= 0.80 and (i % 5 == 0):
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = {k: v.detach().clone() for k, v in model.named_parameters()}
                        ema_count = 1
                    else:
                        ema_count += 1
                        alpha = 1.0 / ema_count
                        for k, v in model.named_parameters():
                            if k == "quats":
                                sign = torch.where((v * ema_params[k]).sum(dim=-1, keepdim=True) < 0, -1.0, 1.0)
                                ema_params[k].lerp_(v * sign, alpha)
                            else:
                                ema_params[k].lerp_(v, alpha)

        if prefetcher is not None:
            prefetcher.stop_and_join()
        if ema_params is not None and ema_count >= 10:
            with torch.no_grad():
                for k, v in model.named_parameters():
                    v.copy_(ema_params[k])
        torch.cuda.synchronize()
        sec = time.perf_counter() - st
        print(f"stage N={len(model)} st={done}/{max_steps} ema={ema_count} sec={sec:.1f}s ({sec*1000/max(1,done):.2f}ms/st)", flush=True)

    TOTAL_REC_BUDGET = 205.0

    # Smooth 4-stage progressive pruning with fresh 6-cam MSE+SSIM rescoring at each step!
    refine(m, max_steps=1400, time_budget_s=20.0, lr_mult=1.2, decay_to=0.6, virt_prob=0.25)

    for st_idx, (tk, nst, tbud) in enumerate([(k_stage1, 1800, 22.0), (k_stage2, 2200, 24.0)]):
        if tk < len(m):
            sc = compute_err2_fast(m, data, views, times_gpu, settings_cache, virt_settings, static_cams, cams_per_frame=6, seed=seed + st_idx + 1)
            m = m.mask(sc.argsort(descending=True, stable=True)[:tk].sort().values)
            m.requires_grad_(True)
            refine(m, max_steps=nst, time_budget_s=tbud, lr_mult=1.2, decay_to=0.5, virt_prob=0.25)

    if k_final < len(m):
        sc = compute_err2_fast(m, data, views, times_gpu, settings_cache, virt_settings, static_cams, cams_per_frame=9, seed=seed + 3)
        m = m.mask(sc.argsort(descending=True, stable=True)[:k_final].sort().values)
        m.requires_grad_(True)

    rem_budget = max(60.0, TOTAL_REC_BUDGET - (time.perf_counter() - start))
    refine(m, max_steps=26000, time_budget_s=rem_budget, lr_mult=1.0, decay_to=0.02,
           l1_w=0.38, mse_w=3.0, ssim_w=0.62, lpips_w=0.0024, lpips_every=6,
           virt_prob=0.25, use_ema=True)

    # Free final cleanup: drop completely transparent dead Gaussians (< 0.003 opacity)
    with torch.no_grad():
        alive = m.opacities.sigmoid().squeeze(-1) >= 0.003
        n_dead = int((~alive).sum().item())
        if n_dead > 0 and int(alive.sum().item()) > 1000:
            m = m.mask(alive)
            print(f"DEAD_CLEANUP dropped={n_dead} final_N={len(m)}", flush=True)

    del ref
    torch.cuda.synchronize()
    rec_sec = time.perf_counter() - start
    print(f"TOTAL_REC sec={rec_sec:.2f}s wall={time.perf_counter()-t0:.2f}s final_N={len(m)}", flush=True)
    (out / "native_recovery.seconds").write_text(str(rec_sec))
    m.save(out / "native_recovered.pt")
