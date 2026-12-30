import os
import sys
import time
from pathlib import Path

import torch
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import fast_rgb
from ftgspp.utils import Config


def get_seed() -> int:
    source_seed = os.environ.get('FTGS_SOURCE_SEED')
    seed = int(source_seed.removeprefix('seed_')) if source_seed else 6666
    return int(os.environ.get('FTGS_PRUNING_SEED', seed))


def compute_alive_mask(model: Gaussians, frame_times: torch.Tensor, thr: float = 1.0 / 255.0) -> torch.Tensor:
    n = len(model)
    max_op = torch.zeros(n, device='cuda', dtype=torch.float32)
    unique_t = frame_times.reshape(-1)
    with torch.no_grad():
        base_op = model.opacities.detach().sigmoid()
        spatially_alive = base_op.squeeze(-1) >= thr
        if not spatially_alive.any():
            return spatially_alive
        sub = model.mask(spatially_alive)
        sub_max = torch.zeros(len(sub), device='cuda', dtype=torch.float32)
        for i in range(0, len(unique_t), 30):
            t_chunk = unique_t[i:i + 30].view(1, -1)
            op_t = sub.opacities_t(t_chunk)
            sub_max = torch.maximum(sub_max, op_t.max(dim=1).values)
        alive_idx = torch.nonzero(spatially_alive, as_tuple=False).squeeze(-1)
        max_op[alive_idx] = sub_max
    return max_op >= thr


def score_l2_leave_one_out(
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
        offset = (idx_f * 3) % num_cams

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


def main():
    scene = sys.argv[1]
    root = Path(__file__).resolve().parents[2]
    source = root / 'omg4/weights' / scene
    output = Path(os.environ['FTGS_RUN_DIR']) / scene
    output.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    seed = get_seed()
    gen = torch.Generator(device='cuda').manual_seed(seed)

    config = Config.load(source / 'config.toml')
    data = MultiViewData.load_memmap(config.data.memmap_path)
    td = data._tensordict if hasattr(data, '_tensordict') else data
    rgb_shape = td['rgb'].shape
    num_frames, H, W = int(rgb_shape[0]), int(rgb_shape[2]), int(rgb_shape[3])
    w2c_gpu = td['w2c'].cuda()
    intr_gpu = td['intrinsic'].cuda()
    time_gpu = td['time'].cuda()
    cams = list(config.data.train_cameras.into_range())

    model = Gaussians.load(source / 'gaussians.pt').cuda()
    n_total = len(model)

    alive_mask = compute_alive_mask(model, time_gpu[:, cams[0], 0], thr=1.0 / 255.0)
    alive_idx = torch.nonzero(alive_mask, as_tuple=False).squeeze(-1)

    full_score = torch.zeros(n_total, device='cuda', dtype=torch.float32)
    ent_neff = float(n_total) * 0.25
    if len(alive_idx) > 0:
        sub = model.mask(alive_idx)
        sub_score = score_l2_leave_one_out(
            sub,
            w2c_gpu,
            intr_gpu,
            time_gpu,
            cams,
            (H, W),
            list(range(num_frames)),
            cams_per_frame=6,
            gen=gen,
        )
        full_score[alive_idx] = sub_score
        with torch.no_grad():
            s_sum = sub_score.sum().clamp_min(1e-12)
            p = sub_score / s_sum
            ent_neff = float(torch.exp(-(p * (p + 1e-20).log()).sum()).item())

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    cpu_score = full_score.cpu()
    torch.save(
        dict(
            view=cpu_score,
            temporal=cpu_score,
            score=cpu_score,
            alive_count=int(len(alive_idx)),
            ent_neff=ent_neff,
            seconds=elapsed,
        ),
        output / 'scores.pt',
    )


if __name__ == '__main__':
    main()
