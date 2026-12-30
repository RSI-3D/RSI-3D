"""Refit a reduced native model, with intermediate pruning and view interpolation."""
import os
import random
import sys
import time
from pathlib import Path

import torch
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import fast_rgb
from ftgspp.utils import Config
from fused_ssim import fused_ssim


def normalized(x):
    # Use a robust scale to make gradients of different parameters comparable.
    return x / x.quantile(.85).clamp_min(1.e-15)


def saliency(stats):
    # Combine sustained effects with the energy of intermittent effects.
    view, alpha, scale, sh, rms = stats[:5]
    score = (.18 * normalized(view) + .69 * normalized(alpha) +
             .09 * normalized(scale) + .04 * normalized(sh))
    return normalized(score.pow(.22) * normalized(rms).pow(.78))


def highest(score, n):
    return torch.topk(score, n, sorted=False).indices.sort().values


def make_bank(data, cameras, size, weights):
    # Give the most frequently sampled cameras a denser temporal grid.
    bank = []
    tasks = []
    for j, camera in enumerate(cameras):
        if weights[j] > .20:
            stride = 1
        elif weights[j] > .09:
            stride = 3
        elif weights[j] > .025:
            stride = 5
        else:
            stride = 15
        frames = list(range((7*j)%stride, 300, stride))
        images = torch.empty((len(frames), *size, 3), dtype=torch.uint8, device='cuda')
        tasks.extend((t, camera, images[i]) for i, t in enumerate(frames))
        bank.append((frames, images))
    for t, camera, dest in sorted(tasks, key=lambda x:x[:2]):
        dest.copy_(data[t, camera].rgb, non_blocking=True)
    return bank


def moving_fraction(bank, weights):
    # Estimate how much of the field of view needs time-varying appearance.
    fractions = []
    for frames, images in bank:
        samples = images[::max(1, len(frames)//20), ::8, ::8].float().mean(-1)
        fractions.append((samples.std(0) > 6.375).float().mean())
    return (torch.stack(fractions) @ weights.cuda()).item()


torch.set_num_threads(2)
scene = sys.argv[1]
root = Path(__file__).resolve().parents[2]
base = root/'omg4/weights'/scene
out = Path(os.environ['FTGS_RUN_DIR'])/scene
config = Config.load(base/'config.toml')
data = MultiViewData.load_memmap(config.data.memmap_path)
views = list(config.data.train_cameras.into_range())
corr = torch.load(base/'color_correctors.pt', weights_only=False).cuda().requires_grad_(False)
ref = Gaussians.load(base/'gaussians.pt').cuda()
stats = torch.load(out/'scores.pt', weights_only=False)
seed = int(os.environ.get('FTGS_PRUNING_SEED', os.environ.get('FTGS_SOURCE_SEED','6666').removeprefix('seed_')))
torch.manual_seed(seed)
rng = random.Random(seed)
torch.cuda.synchronize()
start = time.perf_counter()

samples = [data[0, c] for c in views]
tw = torch.stack([x.w2c for x in samples])[:, None].cuda()
tk = torch.stack([x.intrinsic for x in samples])[:, None].cuda()
vw, vk = stats['vw'].cuda(), stats['vk'].cuda()
times = torch.stack([data[i, views[0]].time for i in range(300)]).cuda()
size = (samples[0].height, samples[0].width)
weights = stats['weights']
p = (.12 / len(views) + .88 * weights).tolist()
bank = make_bank(data, views, size, weights.tolist())

train = saliency(stats['train'].cuda())
probe = saliency(stats['probe'].cuda())
score = .13*train + .87*probe
motion = moving_fraction(bank, weights)
target = int(len(ref)*min(.30,.102 + .22 * motion))
print('motion', motion, 'target', target, flush=True)
idx = highest(score, int(target*1.65))
m = ref.mask(idx)
score = score[idx]
fresh = torch.zeros(5, len(m), device='cuda')
rates = dict(means=.000045, times=.00015, scales=.0024, opacities=.024, quats=.001,
             sh_0=.0045, sh_n=.00016, velocity_model=.00005, durations=.002, marginal_gates=.002)
torch.cuda.synchronize()
print('setup', time.perf_counter()-start, flush=True)
for stage, steps in enumerate([1600, 18700]):
    if stage:
        # Re-score using gradients after the first round of recovery.
        fresh[4].sqrt_()
        idx = highest(.82*normalized(score) + .18*saliency(fresh), target)
        m = m.mask(idx)
    opt = torch.optim.Adam([dict(params=[v], lr=rates[k], init_lr=rates[k])
                            for k, v in m.named_parameters()], fused=True)
    for i in range(steps):
        if stage and i%100 == 0:
            for g in opt.param_groups:
                g['lr'] = g['init_lr'] * .1 ** max(0,(i/steps-.4)/.6)
        if rng.random() < .21:
            j = rng.randrange(len(vw))
            args = times[rng.randrange(300)], vw[j], vk[j], size
            # Distill on an interpolated training pose. Render the teacher
            # online at the same time as the student, without color correction.
            gt = fast_rgb(ref, *args)[0].detach()
            image, _, aux = fast_rgb(m,*args)
        else:
            j = rng.choices(range(len(views)), p)[0]
            frames, images = bank[j]
            b = rng.randrange(len(frames))
            image, _, aux = fast_rgb(m, times[frames[b]], tw[j], tk[j], size)
            image = corr([views[j]], image)
            gt = images[b].float()[None]/255
        x, y = (z.permute(0, 3, 1, 2).contiguous() for z in (image, gt))
        error = image - gt
        loss = (.55 * error.abs().mean() + 1.5 * error.square().mean()
                + .395 * (1 - fused_ssim(x, y, padding='valid')))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if stage == 0 and i >= 300:
            with torch.no_grad():
                v = aux['means2d'].grad[:, :2].norm(dim=1)
                a = m.opacities.grad.flatten().abs() / (-m.opacities.flatten()).sigmoid().clamp_min(1.e-5)
                s = m.scales.grad.abs().sum(1)
                fresh[0].add_(v)
                fresh[1].add_(a)
                fresh[2].add_(s)
                fresh[3].add_(m.sh_0.grad.reshape(len(m), 3).abs().sum(1))
                fresh[4].add_((v + 2000*a + 120*s).square())
        opt.step()
    torch.cuda.synchronize()
    print(stage, len(m), time.perf_counter()-start, flush=True)
(out/'native_recovery.seconds').write_text(str(time.perf_counter()-start))
m.save(out/'native_recovered.pt')
