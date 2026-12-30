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
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import GaussianRasterizer, camera_settings
from ftgspp.utils import Config
from fused_ssim import fused_ssim


def build_cam_cache(data, frames, views, sh_degree, device):
    f0, f1 = frames[0], frames[-1]
    static = True
    cache = {}
    cam_poses = []
    shapes = set()
    for c in views:
        s0 = data[f0, c]
        s1 = data[f1, c]
        if (s0.w2c - s1.w2c).abs().max().item() > 0 or (s0.intrinsic - s1.intrinsic).abs().max().item() > 0:
            static = False
            break
        w2c = s0.w2c.to(device, torch.float32)
        K = s0.intrinsic.to(device, torch.float32)
        h, w = s0.height, s0.width
        shapes.add((h, w))
        cache[c] = (camera_settings(w2c, K, (h, w), sh_degree), w2c, K, (h, w))
        R = w2c[:3, :3].cpu()
        t = w2c[:3, 3].cpu()
        center = -(R.T @ t)
        cam_poses.append((c, R, center, K.cpu(), (h, w)))
    same_shape = static and len(shapes) == 1
    common_shape = next(iter(shapes)) if same_shape else None
    return static, same_shape, common_shape, cache, cam_poses


def rot_to_quat(R):
    m = R.to(torch.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr.item() + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]).item() / s, (m[0, 2] - m[2, 0]).item() / s, (m[1, 0] - m[0, 1]).item() / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + (m[0, 0] - m[1, 1] - m[2, 2]).item()) * 2.0
        q = [(m[2, 1] - m[1, 2]).item() / s, 0.25 * s, (m[0, 1] + m[1, 0]).item() / s, (m[0, 2] + m[2, 0]).item() / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + (m[1, 1] - m[0, 0] - m[2, 2]).item()) * 2.0
        q = [(m[0, 2] - m[2, 0]).item() / s, (m[0, 1] + m[1, 0]).item() / s, 0.25 * s, (m[1, 2] + m[2, 1]).item() / s]
    else:
        s = math.sqrt(1.0 + (m[2, 2] - m[0, 0] - m[1, 1]).item()) * 2.0
        q = [(m[1, 0] - m[0, 1]).item() / s, (m[0, 2] + m[2, 0]).item() / s, (m[1, 2] + m[2, 1]).item() / s, 0.25 * s]
    qt = torch.tensor(q, dtype=torch.float64)
    return qt / qt.norm().clamp_min(1e-12)


def quat_to_rot(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return torch.tensor([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=torch.float32)


def slerp(q0, q1, u):
    dot = float((q0 * q1).sum().item())
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / q.norm().clamp_min(1e-12)
    theta = math.acos(min(1.0, max(-1.0, dot)))
    sin_t = math.sin(theta)
    q = (math.sin((1.0 - u) * theta) / sin_t) * q0 + (math.sin(u * theta) / sin_t) * q1
    return q / q.norm().clamp_min(1e-12)


def build_neighbor_pairs(cam_poses, k_nn=3):
    quats = [rot_to_quat(p[1]) for p in cam_poses]
    pairs = []
    for i, (_, _, Ci, _, shi) in enumerate(cam_poses):
        dists = []
        for j, (_, _, Cj, _, shj) in enumerate(cam_poses):
            if i == j or shi != shj:
                continue
            dists.append((float((Ci - Cj).norm().item()), j))
        dists.sort()
        for _, j in dists[:k_nn]:
            pairs.append((i, j))
    return pairs, quats


def sample_virtual_settings(rng, cam_poses, pairs, quats, sh_degree, extrap=0.10):
    if not pairs:
        _, R, C, K, (h, w) = rng.choice(cam_poses)
    else:
        i, j = rng.choice(pairs)
        _, _, Ci, Ki, (h, w) = cam_poses[i]
        _, _, Cj, Kj, _ = cam_poses[j]
        u = rng.uniform(-extrap, 1.0 + extrap)
        uc = min(1.0, max(0.0, u))
        R = quat_to_rot(slerp(quats[i], quats[j], u))
        C = (1.0 - u) * Ci + u * Cj
        K = (1.0 - uc) * Ki + uc * Kj
    w2c = torch.eye(4, dtype=torch.float32)
    w2c[:3, :3] = R
    w2c[:3, 3] = -(R @ C)
    return camera_settings(w2c.cuda(), K.cuda(), (h, w), sh_degree)


def build_corr_cache(correctors, views, device):
    use_fast = getattr(correctors, "reference_views", None) is None and hasattr(correctors, "_correctors")
    if not use_fast:
        return False, None, None
    mats, vecs = {}, {}
    for c in views:
        mod = correctors._correctors[c]
        if not (hasattr(mod, "mat") and hasattr(mod, "eye") and hasattr(mod, "vec")):
            return False, None, None
        mats[c] = (mod.mat + mod.eye).detach().to(device, torch.float32).T.contiguous()
        vecs[c] = mod.vec.detach().to(device, torch.float32).view(1, 3, 1, 1).contiguous()
    return True, mats, vecs


def apply_corr_chw(img_chw, c, fast_corr, mats, vecs, correctors):
    img = img_chw.clamp(0.0, 1.0)
    if fast_corr:
        return torch.mm(mats[c], img.reshape(3, -1)).view(1, 3, img.shape[1], img.shape[2]) + vecs[c]
    return correctors([c], img.permute(1, 2, 0)[None])[0].permute(2, 0, 1)[None].contiguous()


def render_raw_chw(gs, t, settings):
    means = gs.means_t(t)
    opacity = gs.opacities_t(t)
    dc = gs.dc_for_view(means, settings.campos) if hasattr(gs, "dc_for_view") else gs.sh_0
    log_scales = gs.scales
    if hasattr(gs, "appearance"):
        dc, log_scales = gs.appearance.values(dc, log_scales, t)
    screen = means.new_zeros((len(gs), 4), requires_grad=False)
    image, radii, _, _ = GaussianRasterizer(settings)(
        means3D=means,
        means2D=screen,
        opacities=opacity,
        dc=dc,
        shs=gs.sh_n,
        scales=log_scales.exp(),
        rotations=F.normalize(gs.quats, dim=-1),
    )
    return image, radii


def build_lpips_loss():
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        lp = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda().eval()
        for p in lp.parameters():
            p.requires_grad_(False)
        x = torch.rand(1, 3, 512, 512, device="cuda", requires_grad=True)
        y = torch.rand(1, 3, 512, 512, device="cuda")
        v_ref = lp(x, y).item()
        lp.reset()
        use_net = hasattr(lp, "net")
        use_bf16 = True
        if use_net:
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_net = lp.net(x * 2.0 - 1.0, y * 2.0 - 1.0).mean()
                    v_net.backward()
                x.grad = None
                if abs(float(v_net.item()) - v_ref) > 0.02:
                    use_bf16 = False
            except Exception:
                use_bf16 = False
        else:
            use_bf16 = False
        print(f"LPIPS ready: use_net={use_net} bf16={use_bf16} v_ref={v_ref:.4f}", flush=True)
        return lp, use_net, use_bf16
    except Exception as e:
        print(f"LPIPS unavailable: {e}", flush=True)
        return None, False, False


def lpips_crop(lp, use_net, use_bf16, pred, tgt, rng, crop_size=512):
    _, _, h, w = pred.shape
    ch = min(h, crop_size)
    cw = min(w, crop_size)
    y0 = rng.randint(0, h - ch) if h > ch else 0
    x0 = rng.randint(0, w - cw) if w > cw else 0
    pc = pred[:, :, y0:y0 + ch, x0:x0 + cw].clamp(0.0, 1.0)
    tc = tgt[:, :, y0:y0 + ch, x0:x0 + cw].clamp(0.0, 1.0)
    if use_net:
        pn = pc * 2.0 - 1.0
        tn = tc * 2.0 - 1.0
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return lp.net(pn, tn).mean().float()
        return lp.net(pn, tn).mean()
    val = lp(pc, tc)
    lp.reset()
    return val


@torch.no_grad()
def score_del_l2(gs, data, frames, views, static_cams, cam_cache, num_frames, seed):
    n_pts = len(gs)
    stride_frames = sorted({
        frames[int(round(i * (len(frames) - 1) / max(1, min(len(frames), num_frames) - 1)))]
        for i in range(min(len(frames), num_frames))
    })

    del_l2 = torch.zeros(n_pts, device="cuda", dtype=torch.float32)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    sh_n_det = gs.sh_n.detach()
    rot_det = F.normalize(gs.quats.detach(), dim=-1)
    scales_det = gs.scales.detach()
    has_dc_for_view = hasattr(gs, "dc_for_view")
    has_app = hasattr(gs, "appearance")

    s0 = data[stride_frames[0], views[0]]
    h0, w0 = s0.height, s0.width
    bank_size = 12
    z_bank = torch.empty((bank_size, 3, h0, w0), device="cuda", dtype=torch.float32)
    z_bank.bernoulli_(0.5, generator=gen).mul_(2.0).sub_(1.0)
    z_idx = 0

    with torch.enable_grad():
        for frame in stride_frames:
            with torch.no_grad():
                t = data[frame, views[0]].time.cuda()
                means_t = gs.means_t(t).detach()
                op_t = gs.opacities_t(t).detach()
                if has_app:
                    dc_base, log_scales_t = gs.appearance.values(gs.sh_0.detach(), scales_det, t)
                    scales_exp = log_scales_t.exp()
                else:
                    dc_base = gs.sh_0.detach()
                    scales_exp = scales_det.exp()

            for c in views:
                if static_cams:
                    settings, _, _, (h, w) = cam_cache[c]
                else:
                    s = data[frame, c]
                    h, w = s.height, s.width
                    settings = camera_settings(s.w2c.cuda(), s.intrinsic.cuda(), (h, w), gs.sh_degree)
                if h == h0 and w == w0:
                    z = z_bank[z_idx % bank_size]
                    z_idx += 1
                else:
                    z = torch.empty((3, h, w), device="cuda", dtype=torch.float32)
                    z.bernoulli_(0.5, generator=gen).mul_(2.0).sub_(1.0)

                o_leaf = op_t.detach().requires_grad_(True)
                with torch.no_grad():
                    dc_v = gs.dc_for_view(means_t, settings.campos) if has_dc_for_view else dc_base
                screen = means_t.new_zeros((n_pts, 4), requires_grad=False)

                img, _, _, _ = GaussianRasterizer(settings)(
                    means3D=means_t,
                    means2D=screen,
                    opacities=o_leaf,
                    dc=dc_v,
                    shs=sh_n_det,
                    scales=scales_exp,
                    rotations=rot_det,
                )
                (img * z).sum().backward()

                with torch.no_grad():
                    if o_leaf.grad is not None:
                        d_o = (op_t * o_leaf.grad).flatten()
                        del_l2.addcmul_(d_o, d_o)

    return del_l2


@torch.no_grad()
def eval_val_cache(gs, val_cache, fast_corr, mats, vecs, corr, lp, use_net, use_bf16):
    ps_gt, ss_gt, lp_gt = [], [], []
    for t_gpu, c, settings, gt_u8 in val_cache:
        gt = gt_u8.float().mul_(1.0 / 255.0)
        img_raw, _ = render_raw_chw(gs, t_gpu, settings)
        pred = apply_corr_chw(img_raw, c, fast_corr, mats, vecs, corr).clamp(0.0, 1.0)
        ps_gt.append(-10.0 * math.log10((pred - gt).square().mean().clamp_min(1e-10).item()))
        ss_gt.append(fused_ssim(pred, gt, padding="valid").item())
        if lp is not None:
            if use_net:
                pn = pred * 2.0 - 1.0
                gn = gt * 2.0 - 1.0
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lp_gt.append(float(lp.net(pn, gn).mean().item()))
                else:
                    lp_gt.append(float(lp.net(pn, gn).mean().item()))
            else:
                lp_gt.append(float(lp(pred, gt).item()))
                lp.reset()
    n = len(val_cache)
    return sum(ps_gt) / n, sum(ss_gt) / n, (sum(lp_gt) / n if lp_gt else 0.0)


def make_optimizer(model, base_rates):
    groups = [{"params": [v], "lr": base_rates.get(k, 1e-4), "base_lr": base_rates.get(k, 1e-4), "name": k}
              for k, v in model.named_parameters()]
    return torch.optim.Adam(groups, eps=1e-15, fused=True)


def set_lr_scale(opt, scale):
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * scale


class AsyncGPUReservoir:
    """Single-reader pinned-staging thread feeding a bounded GPU uint8 view reservoir."""

    def __init__(self, data, frames, views, h, w, seed, max_vram_frac=0.18, max_cap=512, n_stage=8):
        self.data = data
        self.frames = frames
        self.views = views
        self.img_bytes = h * w * 3
        free_b, _ = torch.cuda.mem_get_info()
        total_views = len(frames) * len(views)
        cap = min(total_views, max_cap, max(64, int(free_b * max_vram_frac) // self.img_bytes))
        self.cap = cap
        self.res_rgb = torch.empty((cap, h, w, 3), dtype=torch.uint8, device="cuda")
        self.res_c = [views[0]] * cap
        self.res_t = [0.0] * cap
        self.filled = 0
        self.write_slot = 0
        self.slot_ev = [None] * cap
        self.rng = random.Random(seed + 777)

        self.order = [(f, c) for f in frames for c in views]
        self.rng.shuffle(self.order)
        self.order_pos = 0

        init_n = min(cap, 128)
        for _ in range(init_n):
            f, c = self._next_fc()
            s = data[f, c]
            self.res_rgb[self.write_slot].copy_(s.rgb, non_blocking=False)
            self.res_c[self.write_slot] = c
            self.res_t[self.write_slot] = float(s.time.item())
            self.write_slot = (self.write_slot + 1) % cap
            self.filled += 1

        self.stage = [torch.empty((h, w, 3), dtype=torch.uint8, pin_memory=True) for _ in range(n_stage)]
        self.free_q = queue.Queue()
        for i in range(n_stage):
            self.free_q.put(i)
        self.ready_q = queue.Queue()
        self.inflight = []
        self.copy_stream = torch.cuda.Stream()
        self.stop_ev = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _next_fc(self):
        if self.order_pos >= len(self.order):
            self.rng.shuffle(self.order)
            self.order_pos = 0
        fc = self.order[self.order_pos]
        self.order_pos += 1
        return fc

    def _worker(self):
        while not self.stop_ev.is_set():
            try:
                bi = self.free_q.get(timeout=0.05)
            except queue.Empty:
                continue
            f, c = self._next_fc()
            s = self.data[f, c]
            self.stage[bi].copy_(s.rgb)
            self.ready_q.put((bi, c, float(s.time.item())))

    def pump(self, max_items=2):
        still = []
        for bi, ev in self.inflight:
            if ev.query():
                self.free_q.put(bi)
            else:
                still.append((bi, ev))
        self.inflight = still

        for _ in range(max_items):
            try:
                bi, c, t_val = self.ready_q.get_nowait()
            except queue.Empty:
                break
            slot = self.write_slot
            with torch.cuda.stream(self.copy_stream):
                self.res_rgb[slot].copy_(self.stage[bi], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self.copy_stream)
            self.slot_ev[slot] = ev
            self.res_c[slot] = c
            self.res_t[slot] = t_val
            self.inflight.append((bi, ev))
            self.write_slot = (slot + 1) % self.cap
            if self.filled < self.cap:
                self.filled += 1

    def sample(self, rng, t_buf):
        self.pump(2)
        idx = rng.randrange(self.filled)
        ev = self.slot_ev[idx]
        if ev is not None and not ev.query():
            torch.cuda.current_stream().wait_event(ev)
        gt = self.res_rgb[idx].permute(2, 0, 1)[None].float().mul_(1.0 / 255.0).contiguous()
        t_buf.fill_(self.res_t[idx])
        return self.res_c[idx], t_buf, gt

    def close(self):
        self.stop_ev.set()
        self.thread.join(timeout=2.0)
        self.copy_stream.synchronize()


def main():
    root = Path(__file__).resolve().parents[2]
    scene = sys.argv[1]
    out = Path(os.environ["FTGS_RUN_DIR"]) / scene
    base = root / "omg4/weights" / scene
    cfg = Config.load(base / "config.toml")
    data = MultiViewData.load_memmap(cfg.data.memmap_path)
    views = list(cfg.data.train_cameras.into_range())
    frames = list(cfg.data.frames.into_range())
    corr = torch.load(base / "color_correctors.pt", weights_only=False).cuda().requires_grad_(False)
    ref = Gaussians.load(base / "gaussians.pt").cuda()
    ref.requires_grad_(False)
    stats = torch.load(out / "scores.pt")

    torch.cuda.synchronize()
    start = time.perf_counter()

    source_seed = os.environ.get("FTGS_SOURCE_SEED")
    seed = int(source_seed.removeprefix("seed_")) if source_seed else 6666
    seed = int(os.environ.get("FTGS_PRUNING_SEED", seed))
    torch.manual_seed(seed)
    rng = random.Random(seed)

    lp, use_net, use_bf16 = build_lpips_loss()
    static_cams, same_shape, common_shape, cam_cache, cam_poses = build_cam_cache(data, frames, views, ref.sh_degree, "cuda")
    fast_corr, mats, vecs = build_corr_cache(corr, views, "cuda")
    pairs, quats = build_neighbor_pairs(cam_poses, k_nn=3) if static_cams else ([], [])

    t_min = float(data[frames[0], views[0]].time.item())
    t_max = float(data[frames[-1], views[0]].time.item())
    frame_times = [float(data[f, views[0]].time.item()) for f in frames]

    del_l2 = stats["del_l2"].cuda()
    n0 = len(ref)

    # Compact lossless teacher (~200k = 54.8 dB / +0.0007 LPIPS vs 500k source).
    teacher_k = min(n0, max(int(round(n0 * 0.40)), 1))
    teacher_idx = del_l2.argsort(descending=True, stable=True)[:teacher_k].sort().values
    teacher = ref.mask(teacher_idx)
    teacher.requires_grad_(False)
    del ref

    reservoir = None
    if same_shape:
        tr = time.perf_counter()
        reservoir = AsyncGPUReservoir(data, frames, views, common_shape[0], common_shape[1], seed)
        print(f"reservoir cap={reservoir.cap} filled={reservoir.filled} init_sec={time.perf_counter()-tr:.2f}", flush=True)

    val_frames = [frames[int(round(i * (len(frames) - 1) / 3.0))] for i in range(min(len(frames), 4))]
    val_cams = [views[int(round(i * (len(views) - 1) / 3.0))] for i in range(min(len(views), 4))]
    val_cache = []
    with torch.no_grad():
        for f in val_frames:
            for c in val_cams:
                s = data[f, c]
                st = cam_cache[c][0] if static_cams else camera_settings(s.w2c.cuda(), s.intrinsic.cuda(), (s.height, s.width), teacher.sh_degree)
                val_cache.append((s.time.cuda(), c, st, s.rgb.cuda().permute(2, 0, 1)[None].contiguous()))

    rp, rs, rl = eval_val_cache(teacher, val_cache, fast_corr, mats, vecs, corr, lp, use_net, use_bf16)
    print(f"teacher N={len(teacher)} val_gt=({rp:.3f},{rs:.5f},{rl:.4f}) static={static_cams} fast_corr={fast_corr}", flush=True)

    base_rates = {
        "means": 6e-5,
        "times": 1.5e-4,
        "scales": 2.5e-3,
        "opacities": 2.5e-2,
        "quats": 8e-4,
        "sh_0": 2e-3,
        "sh_n": 1.5e-4,
        "velocity_model": 4e-4,
        "durations": 2.5e-3,
        "marginal_gates": 1e-3,
    }

    # 215s budget (+ ~6s gradients + ~5s save = ~226s total; safe margin under 261s/278s limits).
    budget_sec = 215.0
    # (target_k, frac_budget, max_steps, rescore_frames, lr_hi, lr_lo, lpips_w, lpips_every, gt_prob, ssim_w)
    # 96k target (~1.68x coffee / 1.71x beef), combining v4's winning virtual-camera teacher distillation
    # (stronger 35% virt_teacher ratio) + LPIPS on both GT and virtual views + AsyncGPUReservoir.
    stages = [
        (int(round(n0 * 0.32)), 0.10, 6000,  0,  1.0,  0.65, 0.04, 4, 0.65, 0.45),  # 160k
        (int(round(n0 * 0.25)), 0.14, 9000,  40, 0.85, 0.50, 0.04, 4, 0.65, 0.45),  # 125k
        (int(round(n0 * 0.192)), 0.76, 60000, 48, 0.65, 0.02, 0.05, 4, 0.65, 0.45), #  96k
    ]

    m = teacher
    total_updates = 0
    t_tensor = torch.zeros((1,), device="cuda", dtype=torch.float32)
    t_gt_buf = torch.zeros((1,), device="cuda", dtype=torch.float32)

    try:
        for s_idx, (target_k, frac_b, max_steps, rescore_frames, lr_hi, lr_lo, lp_w, lp_every, gt_prob, ssim_w) in enumerate(stages):
            ts = time.perf_counter()
            if s_idx == 0:
                score = del_l2[teacher_idx]
            else:
                score = score_del_l2(
                    m, data, frames, views, static_cams, cam_cache,
                    num_frames=rescore_frames, seed=seed + 10000 * (s_idx + 1)
                )
            k = min(target_k, len(m))
            idx = score.argsort(descending=True, stable=True)[:k].sort().values
            m = m.mask(idx)
            m.requires_grad_(True)

            vp0, vs0, vl0 = eval_val_cache(m, val_cache, fast_corr, mats, vecs, corr, lp, use_net, use_bf16)
            opt = make_optimizer(m, base_rates)
            stage_end = min(start + budget_sec, ts + budget_sec * frac_b)
            if s_idx == len(stages) - 1:
                stage_end = start + budget_sec
            warmup = 150
            l1_w = 1.0 - ssim_w

            steps_done = 0
            while steps_done < max_steps:
                now = time.perf_counter()
                if now >= stage_end and steps_done >= 50:
                    break
                frac_t = (now - ts) / max(1e-3, stage_end - ts)
                frac_s = steps_done / max(1, max_steps)
                prog = min(1.0, max(frac_t, frac_s))
                if steps_done < warmup:
                    lr_scale = lr_hi * ((steps_done + 1) / warmup)
                else:
                    lr_scale = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * prog))
                set_lr_scale(opt, lr_scale)

                use_gt = rng.random() < gt_prob
                use_lp = (lp is not None) and (steps_done % lp_every == 0)

                if use_gt:
                    if reservoir is not None:
                        c, t_gpu, tgt = reservoir.sample(rng, t_gt_buf)
                        st = cam_cache[c][0]
                    else:
                        f = rng.choice(frames)
                        c = rng.choice(views)
                        s = data[f, c]
                        tgt = s.rgb.cuda().permute(2, 0, 1)[None].float().mul_(1.0 / 255.0).contiguous()
                        t_gpu = s.time.cuda()
                        st = cam_cache[c][0] if static_cams else camera_settings(s.w2c.cuda(), s.intrinsic.cuda(), (s.height, s.width), m.sh_degree)
                    opt.zero_grad(set_to_none=True)
                    img_raw, _ = render_raw_chw(m, t_gpu, st)
                    pred = apply_corr_chw(img_raw, c, fast_corr, mats, vecs, corr)
                else:
                    t_val = rng.uniform(t_min, t_max) if static_cams else rng.choice(frame_times)
                    t_tensor.fill_(t_val)
                    if static_cams:
                        st = sample_virtual_settings(rng, cam_poses, pairs, quats, m.sh_degree, extrap=0.10)
                    else:
                        f = rng.choice(frames)
                        c = rng.choice(views)
                        s = data[f, c]
                        t_tensor.fill_(float(s.time.item()))
                        st = camera_settings(s.w2c.cuda(), s.intrinsic.cuda(), (s.height, s.width), m.sh_degree)
                    with torch.no_grad():
                        ref_raw, _ = render_raw_chw(teacher, t_tensor, st)
                        tgt = ref_raw.clamp(0.0, 1.0)[None]
                    opt.zero_grad(set_to_none=True)
                    img_raw, _ = render_raw_chw(m, t_tensor, st)
                    pred = img_raw.clamp(0.0, 1.0)[None]

                loss = l1_w * (pred - tgt).abs().mean() + ssim_w * (1.0 - fused_ssim(pred, tgt, padding="valid"))
                if use_lp:
                    loss = loss + lp_w * lpips_crop(lp, use_net, use_bf16, pred, tgt, rng, crop_size=512)
                loss.backward()
                opt.step()
                steps_done += 1
                total_updates += 1

            vp1, vs1, vl1 = eval_val_cache(m, val_cache, fast_corr, mats, vecs, corr, lp, use_net, use_bf16)
            print(
                f"stage {s_idx}: N={len(m)} steps={steps_done} sec={time.perf_counter()-ts:.2f} "
                f"({(time.perf_counter()-ts)/max(1,steps_done)*1000:.2f}ms/st) "
                f"pre=({vp0:.3f},{vs0:.5f},{vl0:.4f}) post=({vp1:.3f},{vs1:.5f},{vl1:.4f}) "
                f"d_t=({vp1-rp:+.3f},{vs1-rs:+.5f},{vl1-rl:+.4f})",
                flush=True,
            )
    finally:
        if reservoir is not None:
            reservoir.close()

    torch.cuda.synchronize()
    total_sec = time.perf_counter() - start
    (out / "native_recovery.seconds").write_text(str(total_sec))
    m.save(out / "native_recovered.pt")
    print(f"DONE scene={scene} final_N={len(m)} updates={total_updates} sec={total_sec:.2f}", flush=True)


if __name__ == "__main__":
    main()
