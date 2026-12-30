from concurrent.futures import ThreadPoolExecutor
import importlib.util
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

# Preload offline-built minimal 3-channel gsplat CUDA extension
_PREBUILT_SO = Path(__file__).resolve().parent / '_prebuilt_gsplat_cuda.so'
if _PREBUILT_SO.is_file():
    import gsplat

    _spec = importlib.util.spec_from_file_location('gsplat_cuda', str(_PREBUILT_SO))
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        gsplat.csrc = _mod
        sys.modules['gsplat.csrc'] = _mod

from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import fast_rgb
from ftgspp.train.lpips_backward import enable_fast_lpips_backward
from ftgspp.utils import Config
from fused_ssim import fused_ssim
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity


def get_seed() -> int:
    source_seed = os.environ.get('FTGS_SOURCE_SEED')
    seed = int(source_seed.removeprefix('seed_')) if source_seed else 6666
    return int(os.environ.get('FTGS_PRUNING_SEED', seed))


def score_l2_fast(
    model: Gaussians,
    w2c_gpu: torch.Tensor,
    intr_gpu: torch.Tensor,
    time_gpu: torch.Tensor,
    cams: list[int],
    hw: tuple[int, int],
    frames: list[int],
    cams_per_frame: int,
    gen: torch.Generator,
) -> torch.Tensor:
    m = len(model)
    for p in model.parameters():
        p.requires_grad_(False)

    orig_op = model.opacities.data.clone()
    model.opacities.data.clamp_(max=8.0)
    inv_one_minus_p = 1.0 / (1.0 - model.opacities.data.sigmoid().squeeze(-1)).clamp_min(1e-5)

    model.opacities.requires_grad_(True)
    model.sh_0.requires_grad_(True)

    loo_sum = torch.zeros(m, device='cuda', dtype=torch.float32)
    loo_max = torch.zeros(m, device='cuda', dtype=torch.float32)
    vis_sum = torch.zeros(m, device='cuda', dtype=torch.float32)
    vis_max = torch.zeros(m, device='cuda', dtype=torch.float32)

    num_cams = len(cams)
    k_use = min(cams_per_frame, num_cams)
    H, W = hw
    z = torch.empty((1, H, W, 3), device='cuda', dtype=torch.float32)

    for idx_f, f in enumerate(frames):
        f_loo = torch.zeros(m, device='cuda', dtype=torch.float32)
        f_vis = torch.zeros(m, device='cuda', dtype=torch.float32)
        offset = (idx_f * 5) % num_cams

        for k in range(k_use):
            c = cams[(offset + (k * num_cams) // k_use) % num_cams]
            model.opacities.grad = None
            model.sh_0.grad = None
            image, _, _ = fast_rgb(model, time_gpu[f, c], w2c_gpu[f, c][None], intr_gpu[f, c][None], hw)
            z.bernoulli_(0.5, generator=gen).mul_(2.0).sub_(1.0)
            (image * z).sum().backward()

            g_loo = (model.opacities.grad.squeeze(-1) * inv_one_minus_p).square()
            g_vis = model.sh_0.grad.squeeze(1).square().sum(dim=-1)
            f_loo.add_(g_loo)
            f_vis.add_(g_vis)

        inv_k = 1.0 / k_use
        f_loo.mul_(inv_k)
        f_vis.mul_(inv_k)
        loo_sum.add_(f_loo)
        vis_sum.add_(f_vis)
        torch.maximum(loo_max, f_loo, out=loo_max)
        torch.maximum(vis_max, f_vis, out=vis_max)

    model.opacities.data.copy_(orig_op)
    for p in model.parameters():
        p.requires_grad_(True)

    inv_nf = 1.0 / max(len(frames), 1)
    mean_loo = loo_sum * inv_nf
    mean_vis = vis_sum * inv_nf
    return torch.sqrt(mean_loo + 0.04 * loo_max + 1e-20) + 0.12 * torch.sqrt(mean_vis + 0.04 * vis_max + 1e-20)


def build_schedule_and_crops(
    total_steps: int,
    num_frames: int,
    views: list[int],
    hw: tuple[int, int],
    crop_hw: tuple[int, int],
    rng: random.Random,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    pairs = [(f, c) for f in range(num_frames) for c in views]
    schedule: list[tuple[int, int]] = []
    while len(schedule) < total_steps:
        epoch = list(pairs)
        rng.shuffle(epoch)
        schedule.extend(epoch)
    schedule = schedule[:total_steps]

    H, W = hw
    ch, cw = crop_hw
    max_y = max(0, H - ch)
    max_x = max(0, W - cw)
    crops = [(rng.randint(0, max_y), rng.randint(0, max_x)) for _ in range(total_steps)]
    return schedule, crops


def main():
    root = Path(__file__).resolve().parents[2]
    scene = sys.argv[1]
    out = Path(os.environ['FTGS_RUN_DIR']) / scene
    base = root / 'omg4/weights' / scene

    cfg = Config.load(base / 'config.toml')
    data = MultiViewData.load_memmap(cfg.data.memmap_path)
    td = data._tensordict if hasattr(data, '_tensordict') else data
    rgb_cpu = td['rgb']
    num_frames, _, H, W, _ = rgb_cpu.shape
    w2c_gpu = td['w2c'].cuda()
    intr_gpu = td['intrinsic'].cuda()
    time_gpu = td['time'].cuda()
    views = list(cfg.data.train_cameras.into_range())

    corr = torch.load(base / 'color_correctors.pt', weights_only=False).cuda().requires_grad_(False)
    ref = Gaussians.load(base / 'gaussians.pt').cuda()
    n_init = len(ref)
    stats = torch.load(out / 'scores.pt')
    init_score = stats['score'].cuda()

    lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).cuda()
    lpips_fn.eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)
    enable_fast_lpips_backward(lpips_fn)

    torch.cuda.synchronize()
    start = time.perf_counter()

    seed = get_seed()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    gen = torch.Generator(device='cuda').manual_seed(seed + 1337)

    # Measure intrinsic scene reconstruction complexity (1 - SSIM & RMSE of source on 24 training observations)
    inv_255 = 1.0 / 255.0
    n_mon = 24
    mon_pairs = [(int((i * num_frames) // n_mon), views[(i * 3) % len(views)]) for i in range(n_mon)]
    with torch.no_grad():
        d_ssim_sum = 0.0
        rmse_sum = 0.0
        for f, c in mon_pairs:
            gt_nchw = rgb_cpu[f, c].cuda().permute(2, 0, 1)[None].float().mul_(inv_255).contiguous()
            raw = fast_rgb(ref, time_gpu[f, c], w2c_gpu[f, c][None], intr_gpu[f, c][None], (H, W))[0]
            pred = corr([c], raw).clamp(0.0, 1.0).permute(0, 3, 1, 2).contiguous()
            mse = float((pred - gt_nchw).square().mean().clamp_min(1e-10).item())
            rmse_sum += math.sqrt(mse)
            d_ssim_sum += 1.0 - float(fused_ssim(pred, gt_nchw, padding='valid').item())
        d_src = d_ssim_sum / n_mon
        rmse_src = rmse_sum / n_mon

    complexity = 0.5 * (d_src / 0.055) + 0.5 * (rmse_src / 0.028)
    target_frac = max(0.16, min(0.25, 0.095 + 0.145 * complexity))

    alive_count = int(stats.get('alive_count', int((init_score > 0).sum().item())))
    k_final = min(alive_count, max(1, int(round(target_frac * n_init))))
    k_stage1 = min(alive_count, max(k_final, int(round(min(0.36 * n_init, 1.24 * k_final)))))
    k_stage0 = min(alive_count, max(k_stage1, int(round(min(0.42 * n_init, 1.58 * k_final)))))

    idx0 = torch.topk(init_score, k=k_stage0, largest=True, sorted=False).indices.sort().values
    m = ref.mask(idx0)
    del ref, init_score

    # Utilize spare time budget (+123s/+151s in v8) for 21,000 progressive refinement updates
    base_steps = int(os.environ.get('FTGS_RECOVERY_STEPS', '10000'))
    steps_s0 = min(1500, max(200, int(0.15 * base_steps)))
    steps_s1 = min(1500, max(200, int(0.15 * base_steps)))
    steps_s2 = max(1000, int(1.80 * base_steps))  # 18,000 final steps (21,000 total)
    total_steps = steps_s0 + steps_s1 + steps_s2

    crop_h, crop_w = min(320, H), min(320, W)
    schedule, crops = build_schedule_and_crops(total_steps, num_frames, views, (H, W), (crop_h, crop_w), rng)

    base_rates = {
        'means': 3.0e-5,
        'times': 1.0e-4,
        'scales': 1.05e-3,
        'opacities': 1.05e-2,
        'quats': 5.0e-4,
        'sh_0': 2.5e-3,
        'sh_n': 1.25e-4,
        'velocity_model': 5.0e-5,
        'durations': 1.0e-3,
        'marginal_gates': 1.0e-3,
    }

    ring_size = 24
    pin_ring = [torch.empty((H, W, 3), dtype=torch.uint8, pin_memory=True) for _ in range(ring_size)]
    gpu_buf = [torch.empty((H, W, 3), dtype=torch.uint8, device='cuda') for _ in range(2)]
    copy_stream = torch.cuda.Stream()

    def load_to_pin(step_idx: int):
        f, c = schedule[step_idx]
        buf = pin_ring[step_idx % ring_size]
        buf.copy_(rgb_cpu[f, c])
        return f, c, buf

    stages = [
        (steps_s0, k_stage1, False),
        (steps_s1, k_final, False),
        (steps_s2, None, True),
    ]

    global_step = 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {}
        for p_idx in range(min(ring_size - 1, total_steps)):
            futures[p_idx] = pool.submit(load_to_pin, p_idx)

        for n_steps, next_k, is_final in stages:
            opt = torch.optim.Adam(
                [dict(params=[v], lr=base_rates[k], name=k) for k, v in m.named_parameters()],
                foreach=True,
            )
            decay_start = int(0.72 * n_steps)

            f_cur, c_cur, pin_cur = futures.pop(global_step).result()
            with torch.cuda.stream(copy_stream):
                gpu_buf[0].copy_(pin_cur, non_blocking=True)
            next_pf = global_step + ring_size - 1
            if next_pf < total_steps:
                futures[next_pf] = pool.submit(load_to_pin, next_pf)

            for local_i in range(n_steps):
                cur_slot = local_i & 1
                nxt_slot = 1 - cur_slot

                # Full 1.0x LR for first ~13,000 steps of Stage 2, then cosine settle to 0.08x over final ~5,000 steps
                if is_final and local_i >= decay_start and (local_i & 31) == 0:
                    prog = (local_i - decay_start) / max(n_steps - 1 - decay_start, 1)
                    mult = 0.08 + 0.5 * (1.0 - 0.08) * (1.0 + math.cos(math.pi * prog))
                    for pg in opt.param_groups:
                        pg['lr'] = base_rates[pg['name']] * mult

                torch.cuda.current_stream().wait_stream(copy_stream)
                gt_nchw = gpu_buf[cur_slot].permute(2, 0, 1)[None].float().mul_(inv_255).contiguous()

                if local_i + 1 < n_steps:
                    f_nxt, c_nxt, pin_nxt = futures.pop(global_step + 1).result()
                    with torch.cuda.stream(copy_stream):
                        gpu_buf[nxt_slot].copy_(pin_nxt, non_blocking=True)
                    pf = global_step + 1 + ring_size - 1
                    if pf < total_steps:
                        futures[pf] = pool.submit(load_to_pin, pf)

                raw_img = m(
                    time_gpu[f_cur, c_cur],
                    w2c_gpu[f_cur, c_cur][None],
                    intr_gpu[f_cur, c_cur][None],
                    (H, W),
                )[0]
                pred = corr([c_cur], raw_img)
                pred_nchw = pred.permute(0, 3, 1, 2).contiguous()

                l1_loss = (pred_nchw - gt_nchw).abs().mean()
                ssim_loss = 1.0 - fused_ssim(pred_nchw, gt_nchw, padding='valid')
                loss = 0.76 * l1_loss + 0.24 * ssim_loss

                used_lpips = (local_i & 15) == 0
                if used_lpips:
                    y0, x0 = crops[global_step]
                    p_crop = pred_nchw[:, :, y0:y0 + crop_h, x0:x0 + crop_w].clamp(0.0, 1.0)
                    g_crop = gt_nchw[:, :, y0:y0 + crop_h, x0:x0 + crop_w].clamp(0.0, 1.0)
                    loss = loss + 0.012 * lpips_fn(p_crop, g_crop)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if used_lpips:
                    lpips_fn.reset()

                copy_stream.wait_stream(torch.cuda.current_stream())

                if local_i + 1 < n_steps:
                    f_cur, c_cur = f_nxt, c_nxt
                global_step += 1

            del opt
            if next_k is not None and next_k < len(m):
                sub_frames = list(range(0, num_frames, max(1, num_frames // 100)))
                sc = score_l2_fast(
                    m, w2c_gpu, intr_gpu, time_gpu, views, (H, W), sub_frames, cams_per_frame=4, gen=gen
                )
                keep_idx = torch.topk(sc, k=next_k, largest=True, sorted=False).indices.sort().values
                m = m.mask(keep_idx)
                del sc, keep_idx

    torch.cuda.synchronize()
    (out / 'native_recovery.seconds').write_text(str(time.perf_counter() - start))
    m.save(out / 'native_recovered.pt')


if __name__ == '__main__':
    main()
