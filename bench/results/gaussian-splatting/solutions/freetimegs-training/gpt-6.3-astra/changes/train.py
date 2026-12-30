# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Fit an explicit FreeTimeGS model with interleaved views and times."""

import hashlib
import json
import math
import os
import random
import time

import torch
from tqdm import tqdm

from ftgspp.train import settings as cfg
from ftgspp.train.engine import Engine, camera
from ftgspp.train.phases import PhaseSamples
from ftgspp.train.sampling import batches
from ftgspp.utils.math import scene_extent


def relocation_binoms():
    return torch.tensor([[math.comb(n, k) if k <= n else 0 for k in range(51)]
                         for n in range(51)], dtype=torch.float64, device='cuda')


@torch.no_grad()
def prepare_model(gs, train_set):
    gs.marginal_gates.fill_(cfg.INITIAL_GATE)
    gs.scales.add_(cfg.LOG_SCALE_OFFSET)
    return torch.zeros(len(gs), device='cuda', dtype=torch.bool)


@torch.no_grad()
def compute_relocation(alpha, scales, copies, binoms):
    # The integrated opacity of n identical splats has binomial coefficients
    # C(n,k), by summing C(i-1,k-1) for i in [k,n].
    n = copies.clamp_max(50)
    a = -torch.expm1(torch.log1p(-alpha.double().clamp_max(1. - 1.e-7)) / n[:, None])
    k = torch.arange(1, 51, dtype=torch.float64, device=alpha.device)
    terms = binoms[n, 1:] * (-a).pow(k) * k.rsqrt()
    integral = -terms.sum(dim=1, keepdim=True)
    return a.float(), scales * (alpha / integral.clamp_min(1.e-8)).float()


@torch.no_grad()
def relocate(e, threshold, binoms):
    opacity = e.p[13].sigmoid()
    dead = (opacity <= threshold).nonzero().flatten()
    count = dead.numel()
    if 0 < count < e.n:
        grad = e.grad_sum / e.observations.clamp_min(1)
        probs = opacity / opacity.sum() + cfg.GRAD_WEIGHT * grad / grad.sum().clamp_min(1.e-16)
        probs[dead] = 0.
        src = torch.multinomial(probs, count, replacement=True)
        # Resolve repeated sources once before writing any changes to the model.
        src, inverse, mult = torch.unique(src, return_inverse=True, return_counts=True)
        a, s = compute_relocation(opacity[src, None], e.p[6:9, src].T.exp(), mult + 1, binoms)
        e.p[13, src] = a.flatten().clamp_(threshold, 1. - 1.e-7).logit()
        e.p[6:9, src] = s.T.clamp_min(1.e-9).log()
        parent = src[inverse]
        e.fixed[dead] = e.fixed[parent]
        e.p[:, dead] = e.p[:, parent]
        e.appearance[:, :, dead] = e.appearance[:, :, parent]
        e.m[:, src] = 0
        e.v[:, src] = 0
    e.grad_sum.zero_()
    e.observations.zero_()
    return count


@torch.no_grad()
def reorder(e):
    # Make neighboring lanes agree on temporal visibility and size.
    # Sort within the current fit, only after a complete optimizer step
    # and before parameter averaging has started.
    global_alpha = (20*e.p[16]).sigmoid() * e.p[13].sigmoid()
    times = torch.floor(e.p[14] * 25.).clamp(-10000, 10000)
    group = torch.where(global_alpha > 1./255., 10001., times)
    scale = e.p[6:9].amax(0).clamp(-20., 4.)
    key = 32.*group+scale
    perm = key.argsort(stable=True)
    for tensor in (e.p, e.m, e.v):
        tensor.copy_(tensor[:, perm])
    e.fixed.copy_(e.fixed[perm])
    e.appearance.copy_(e.appearance[:, :, perm])


def update_rates(rates, lrs, extent, i):
    progress = i / cfg.STEPS
    spatial = extent * cfg.SPATIAL_DECAY**progress
    rates['means'] = lrs['means'] * cfg.MEAN_RATE * spatial
    rates['velocity_model'] = lrs['velocity_model'] * cfg.VELOCITY_RATE * spatial
    anneal = min(1., cfg.LR_FLOOR + cfg.LR_SLOPE * (1.-progress))
    for k in ('scales', 'quats'):
        rates[k] = lrs[k] * anneal * cfg.SHAPE_RATE
    for k in ('times', 'durations'):
        rates[k] = lrs[k] * anneal * cfg.TIME_RATE
    rates['opacities'] = lrs['opacities'] * anneal * cfg.ALPHA_RATE
    rates['sh_0'] = lrs['sh_0'] * anneal * cfg.DC_RATE
    rates['marginal_gates'] = lrs['marginal_gates'] * cfg.GATE_RATE
    if i >= cfg.COLOR_START:
        rates['color_correctors'] = lrs['color_correctors'] * cfg.COLOR_RATE * anneal


def train(*, gs, color_correctors, dataset, frames, train_cameras, iterations,
          lrs, loss_weights, run_path, logger, relocation_opacity_threshold, **kwargs):
    start = time.perf_counter()
    steps = min(cfg.STEPS, iterations)
    train_set = dataset.at(frames, train_cameras)
    h, w = train_set.height, train_set.width
    cameras = list(map(int, train_set.camera))
    views = train_set.w2c
    intrinsics = train_set.intrinsic
    times = train_set.time.squeeze(-1).tolist()
    static = prepare_model(gs, train_set)
    extent = scene_extent(views[0])
    e = Engine(gs, static, h, w, len(cameras), degree=cfg.DEGREE)
    fixed_rig = (torch.equal(views, views[0:1].expand_as(views)) and
                 torch.equal(intrinsics, intrinsics[0:1].expand_as(intrinsics)))

    def get_camera(f, c):
        return camera(views[f, c], intrinsics[f, c], extent, gs.max_duration)

    cache = [get_camera(0, c) for c in range(len(cameras))] if fixed_rig else None
    rates = dict(lrs)
    rates['sh_n'] *= math.sqrt(cfg.SH_INTERVAL) * cfg.SH_RATE
    rates['color_correctors'] = 0.
    binoms = relocation_binoms()
    tail_sum = None
    tail_count = 0
    tail_average = os.environ.get('FTGS_TAIL_AVERAGE') == '1'
    logs = []
    sample_hash = hashlib.sha256()
    phases = PhaseSamples()
    lpips = None
    torch.cuda.synchronize()
    print(f'Using {len(gs)} Gaussians. Setup took {time.perf_counter()-start:.3f} seconds', flush=True)
    started = time.perf_counter()
    grid_rng = random.Random(int(os.environ['FTGSPP_SEED']) + 123)
    samples = batches(train_set.rgb, steps)
    for i in tqdm(range(steps), mininterval=3):
        step = i + 1
        phases.begin(step)
        f, c, rgb = next(samples)
        sample_hash.update(bytes((f//256, f%256, c)))
        phases.mark("sample")
        update_rates(rates, lrs, extent, i)
        degree = min(i // cfg.BAND_STEPS, e.degree)
        do_relocate = 500 < step <= int(cfg.STEPS * cfg.RELOCATION_STOP) and step % 100 == 0
        flush = (step % cfg.SH_INTERVAL == 0 or do_relocate or step == steps
                 or (step % cfg.BAND_STEPS == 0 and degree < e.degree))
        cam = cache[c] if cache is not None else get_camera(f, c)
        # Draw a subgrid on the original pixel lattice, with the correct
        # camera shift and low-pass filter. Finish with dense views.
        stride = 2 if step <= cfg.STRIDE_FRACTION * cfg.STEPS else 1
        offset = (grid_rng.randrange(2), grid_rng.randrange(2)) if stride == 2 else (0, 0)
        e.configure(cam, c, times[f][c], step, degree, rates, flush, stride, offset)
        e.render(rgb)
        phases.mark("raster")
        score, derivative = e.gradient()
        phases.mark("photometric")
        extra = None
        if (i >= cfg.PERCEPTUAL_START and (i-1) % cfg.PERCEPTUAL_INTERVAL == 0
                and cfg.PERCEPTUAL_WEIGHT):
            if lpips is None:
                from ftgspp.train.perceptual import Perceptual
                lpips = Perceptual(e.lib)
            extra = lpips.gradient(e.image, e.target, cfg.PERCEPTUAL_WEIGHT)
        phases.mark("perceptual")
        e.backward(derivative, extra)
        phases.mark("backward")
        if do_relocate:
            n = relocate(e, relocation_opacity_threshold, binoms)
            logger.info('step=%d relocated=%d', step, n)
            if step % 2000 == 0 and step <= steps - cfg.TAIL:
                reorder(e)
        if tail_average and step > steps - cfg.TAIL and step % 50 == 0:
            if tail_sum is None:
                tail_sum = [e.p.clone(), e.cc.clone()]
            else:
                tail_sum[0].add_(e.p)
                tail_sum[1].add_(e.cc)
            tail_count += 1
        phases.mark("relocation")
        if step % 100 == 0 or i == 0:
            # Keep the logged diagnostic comparable across loss schedules.
            loss = .8*(e.image-e.target).abs().mean() + .2*(1-score[:, :, 5:-5, 5:-5].mean())
            logs.append([step, float(loss)])
            logger.info('step=%d training_loss=%.7f instances=%d', step, logs[-1][1], e.options[6])
            if step % 1000 == 0:
                logger.info('mean gate %.3f, opacity %.3f', float((20*e.p[16]).sigmoid().mean()),
                            float(e.p[13].sigmoid().mean()))
    samples.close()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    phases.save(run_path / 'phases.json')
    (run_path / 'timing.json').write_text(json.dumps({
        "seconds": elapsed, "steps": steps, "ms_per_step": 1000*elapsed/steps,
        "variant": "tiled", "sample_sha256": sample_hash.hexdigest(), "loss": logs
    }, indent=2))
    if tail_count:
        e.p.copy_(tail_sum[0].div_(tail_count))
        e.cc.copy_(tail_sum[1].div_(tail_count))
    e.export(gs, color_correctors, cameras)
    return gs
