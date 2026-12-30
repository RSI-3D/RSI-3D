import time

LAUNCH = time.perf_counter()

import math
import os
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import fast_rgb
from ftgspp.utils import Config
from fused_ssim import fused_ssim


def relative(values):
    return values / values.mean().clamp_min(1e-20)


def local_order(key, order):
    # Within each spatial cluster, number primitives by descending sensitivity.
    sorted_ids = order[key[order].argsort(stable=True)]
    sorted_keys = key[sorted_ids]
    sequence = torch.arange(len(order), device=key.device)
    starts = torch.ones_like(sequence, dtype=torch.bool)
    starts[1:] = sorted_keys[1:] != sorted_keys[:-1]
    offsets = torch.where(starts, sequence, 0).cummax(dim=0).values
    ranks = torch.empty_like(sequence)
    ranks[sorted_ids] = sequence - offsets
    return ranks.float()


@torch.no_grad()
def encourage_coverage(model, score):
    radius = model.scales.median(dim=-1).values.exp()
    base = radius.median().clamp_min(1e-8)
    level = (radius.clamp_min(1e-8) / base).log2().round().clamp(-4, 6)
    width = 7 * base * level.exp2()
    center = model.means.median(dim=0).values
    cell = ((model.means - center) / width[:, None]).floor().long()
    key = cell[:, 0] * 73856093 ^ cell[:, 1] * 19349663 ^ cell[:, 2] * 83492791 ^ level.long() * 2654435761
    order = score.argsort(descending=True, stable=True)
    spatial_rank = local_order(key, order)
    # Color and time distinguish nearby primitives that describe a moving
    # object or an appearance discontinuity.
    rgb = (model.sh_0.reshape(len(model), 3) * .282095 + .5).clamp(0, .9999)
    bins = (rgb * 7).long()
    t = model.times.flatten()
    time_bin = ((t - t.amin()) * (6 / (t.amax() - t.amin()).clamp_min(1e-6))).long().clamp(0, 5)
    appearance = bins[:, 0] + 7 * bins[:, 1] + 49 * bins[:, 2] + 343 * time_bin
    local_rank = local_order(key ^ appearance * 116129781, order)
    return score / ((1 + spatial_rank).pow(.10) * (1 + local_rank).pow(.16))


def main():
    scene = sys.argv[1]
    root = Path(__file__).resolve().parents[2]
    source = root / 'omg4/weights' / scene
    output = Path(os.environ['FTGS_RUN_DIR']) / scene
    output.mkdir(parents=True, exist_ok=True)
    config = Config.load(source / 'config.toml')
    data = MultiViewData.load_memmap(config.data.memmap_path)
    cameras = list(config.data.train_cameras.into_range())
    frames = list(config.data.frames.into_range())
    rgb = data.rgb
    height, width = rgb.shape[-3:-1]
    times = data.time[:, cameras].cuda()
    poses = data.w2c[:, cameras].contiguous().cuda()
    intrinsics = data.intrinsic[:, cameras].contiguous().cuda()
    local_ids = {c: v for v, c in enumerate(cameras)}
    model = Gaussians.load(source / 'gaussians.pt').cuda()
    correctors = torch.load(source / 'color_correctors.pt', weights_only=False).cuda().requires_grad_(False)

    source_seed = os.environ.get('FTGS_SOURCE_SEED', 'seed_6666')
    seed = int(os.environ.get('FTGS_PRUNING_SEED', source_seed.removeprefix('seed_')))
    rng = random.Random(seed)
    generator = torch.Generator(device='cuda').manual_seed(seed)
    # Stagger time samples across contiguous training-camera groups so every
    # part of the video can contribute real observations within the GPU cache.
    plan_rng = random.Random(seed + 137)
    n_slots = min(len(frames), 128)
    groups = min(3, len(cameras))
    band = [g for g in range(groups) for _ in range(g * len(cameras) // groups, (g + 1) * len(cameras) // groups)]
    plan = []
    for slot in range(n_slots):
        lo, hi = slot * len(frames) // n_slots, (slot + 1) * len(frames) // n_slots
        offset = plan_rng.randrange(hi - lo)
        plan.append([frames[lo + (offset + g) % (hi - lo)] for g in band])
    coverage = torch.zeros(len(model), device='cuda')
    contrast = torch.zeros_like(coverage)
    contrast_peak = torch.zeros_like(coverage)
    position = torch.zeros_like(coverage)
    variation = torch.zeros((), device=coverage.device)
    samples = 0
    previous = {c: [] for c in cameras}
    motion = torch.zeros_like(variation)
    motion_samples = 0
    reference_lag = max(1., .80 * float(config.data.fps))
    view_grad = torch.zeros_like(coverage)
    time_grad = torch.zeros_like(coverage)
    temporal_effect = torch.zeros_like(coverage)
    opacity_factor = 1.0 / (1 - model.opacities.detach().sigmoid()).flatten().clamp_min(0.03)

    strata = min(44, len(frames))
    for j in range(strata):
        slot = rng.randrange(j * n_slots // strata, (j + 1) * n_slots // strata)
        rng.shuffle(cameras)
        for v, c in enumerate(cameras):
            camera = local_ids[c]
            f = plan[slot][camera]
            model.zero_grad(set_to_none=True)
            image, _, aux = fast_rgb(model, times[f, camera], poses[f, camera:camera + 1], intrinsics[f, camera:camera + 1], (height, width))
            pred = correctors([c], image)
            if (j + v) % 2 == 0:
                target = rgb[f, c].cuda(non_blocking=True).float()[None].mul_(1 / 255)
                thumb = F.adaptive_avg_pool2d(target.mean(dim=-1).unsqueeze(1), (192, 256))
                variation += .5 * ((thumb[:, :, 1:] - thumb[:, :, :-1]).abs().mean()
                                   + (thumb[:, :, :, 1:] - thumb[:, :, :, :-1]).abs().mean())
                samples += 1
                history = previous[c]
                if history:
                    earlier, previous_thumb = min(history, key=lambda pair: abs(f - pair[0] - reference_lag))
                    lag = f - earlier
                    if .6 * reference_lag <= lag <= 1.4 * reference_lag:
                        motion += (thumb - previous_thumb).abs().mean() * (reference_lag / lag) ** .3
                        motion_samples += 1
                history.append((f, thumb))
                if len(history) > 6:
                    history.pop(0)
                similarity = fused_ssim(pred.permute(0, 3, 1, 2).contiguous(),
                                        target.permute(0, 3, 1, 2).contiguous(), padding='valid')
                (.8 * (pred - target).abs().mean() + .2 * (1 - similarity)).backward()
                with torch.no_grad():
                    view_grad += aux['means2d'].grad[:, :2].norm(dim=1)
                    time_grad += model.times.grad.flatten()
                continue
            # A random projection of the rendered colors probes both footprint
            # and occlusion. Vary its spatial support to retain small details.
            block = (8, 24, 64, max(height, width))[((j + v) // 2) % 4]
            signs = torch.randint(2, (1, math.ceil(height / block), math.ceil(width / block), 3),
                                  device='cuda', generator=generator).float().mul_(2).sub_(1)
            probe = signs.repeat_interleave(block, dim=1).repeat_interleave(block, dim=2)
            with torch.no_grad():
                gray = pred.mean(dim=-1, keepdim=True)
                edge = torch.zeros_like(gray)
                edge[:, 1:] += (gray[:, 1:] - gray[:, :-1]).abs()
                edge[:, :, 1:] += (gray[:, :, 1:] - gray[:, :, :-1]).abs()
                edge = F.avg_pool2d(edge.permute(0, 3, 1, 2), 5, stride=1, padding=2).permute(0, 2, 3, 1)
                weight = .40 + .60 * (edge / edge.mean().clamp_min(1e-8)).clamp(0, 9).sqrt()
            pred.backward((probe[:, :height, :width, :] * weight).contiguous())
            with torch.no_grad():
                coverage += model.sh_0.grad.reshape(len(model), -1).norm(dim=1).sqrt()
                effect = (model.opacities.grad.flatten().abs() * opacity_factor).sqrt()
                temporal_effect += model.times.grad.flatten().abs().sqrt()
                contrast += effect
                contrast_peak = torch.maximum(contrast_peak, effect)
                position += aux['means2d'].grad[:, :2].norm(dim=1).sqrt()

    score = relative(coverage).clamp_min(1e-10).pow(.32)
    score *= (.78 * relative(contrast) + .22 * relative(contrast_peak)).clamp_min(1e-10).pow(.50)
    score *= relative(position).clamp_min(1e-10).pow(.18)
    score = relative(score).clamp_min(1e-10).pow(.65) * relative(view_grad.sqrt()).clamp_min(.002).pow(.35)
    # Estimate the marginal benefit of restoring a primitive around a sparse
    # rendering. This exposes contributors that overlap in the full model.
    core = torch.topk(score, max(1, round(len(model) * .12)), sorted=False).indices
    attenuation = torch.full_like(model.opacities.detach(), .14)
    attenuation[core] = 1
    with torch.no_grad():
        partial = model.opacities.sigmoid() * attenuation
        model.opacities.copy_(torch.logit(partial.clamp(1e-8, 1 - 1e-6)))
        scale = ((1 - partial).clamp_min(.03) * attenuation).flatten().reciprocal()
    gains = torch.zeros_like(score)
    peak = torch.zeros_like(score)
    strata = min(14, len(frames))
    for j in range(strata):
        slot = rng.randrange(j * n_slots // strata, (j + 1) * n_slots // strata)
        for c in cameras:
            camera = local_ids[c]
            f = plan[slot][camera]
            model.zero_grad(set_to_none=True)
            image, _, _ = fast_rgb(model, times[f, camera], poses[f, camera:camera + 1], intrinsics[f, camera:camera + 1], (height, width))
            pred = correctors([c], image)
            target = rgb[f, c].cuda(non_blocking=True).float()[None].mul_(1 / 255)
            error = pred - target
            similarity = fused_ssim(pred.permute(0, 3, 1, 2).contiguous(),
                                    target.permute(0, 3, 1, 2).contiguous(), padding='valid')
            (.6 * error.abs().mean() + .22 * (1 - similarity) + .18 * error.square().mean().clamp_min(1e-10).sqrt()).backward()
            with torch.no_grad():
                gain = (-model.opacities.grad.flatten() * scale).clamp_min_(0).sqrt_()
                gains += gain
                peak = torch.maximum(peak, gain)
    marginal = .8 * relative(gains) + .2 * relative(peak)
    score = relative(score).clamp_min(1e-10).pow(.63) * marginal.clamp_min(.008).pow(.37)
    temporal = relative(temporal_effect).clamp(max=5)
    score *= (.90 + .10 * temporal)
    score = encourage_coverage(model, score)
    mass = score.sort(descending=True).values.square().cumsum(0)
    print('saliency mass', [float(mass[int(p * len(score))] / mass[-1]) for p in (.06, .1, .15, .22)], flush=True)
    torch.save(dict(score=score.cpu(), training_frames=plan, variation=float(variation / max(1, samples)), motion=float(motion / max(1, motion_samples)), view=view_grad.cpu(), temporal=time_grad.cpu(), seconds=time.perf_counter() - LAUNCH), output / 'scores.pt')


if __name__ == '__main__':
    main()
