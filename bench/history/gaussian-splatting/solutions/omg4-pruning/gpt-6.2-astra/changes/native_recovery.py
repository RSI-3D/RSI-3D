import time

LAUNCH = time.perf_counter()

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
import torch.nn.functional as F
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import fast_rgb
from ftgspp.utils import Config
from fused_ssim import fused_ssim


def best_indices(score, count):
    return torch.topk(score, count, sorted=False).indices.sort().values


def relative(x):
    return x / x.mean().clamp_min(1e-20)


def nearby_cameras(poses, intrinsics):
    # Interpolate only between observed training cameras. The teacher renders
    # this view during the update, using the same continuous time as the student.
    rot = poses[..., :3, :3]
    centers = -(rot.mT @ poses[..., :3, 3:4]).squeeze(-1)
    distances = torch.cdist(centers[0], centers[0])
    distances.fill_diagonal_(float('inf'))
    distances = distances.argsort(dim=-1)[:, :min(2, max(1, len(distances) - 1))]
    synth = []
    for neighbor in distances.T:
        for factor in (.25, .5, .75):
            axes = torch.lerp(rot, rot[:, neighbor], factor)
            x = F.normalize(axes[..., 0, :], dim=-1)
            z = F.normalize(torch.linalg.cross(x, axes[..., 1, :]), dim=-1)
            y = torch.linalg.cross(z, x)
            new_rot = torch.stack((x, y, z), dim=-2)
            new_center = torch.lerp(centers, centers[:, neighbor], factor)
            new_pose = poses.clone()
            new_pose[..., :3, :3] = new_rot
            new_pose[..., :3, 3:4] = -(new_rot @ new_center.unsqueeze(-1))
            new_k = torch.lerp(intrinsics, intrinsics[:, neighbor], factor)
            synth.append((new_pose.cuda(), new_k.cuda()))
    return synth


class GatedRenderer(torch.nn.Module):
    def __init__(self, gaussians):
        super().__init__()
        self.gaussians = gaussians

    def forward(self, t, pose, intrinsics, size):
        return fast_rgb(self.gaussians, t, pose, intrinsics, size)[0]


def load_training_images(images, rgb, schedule, views):
    groups = min(3, len(views))
    bands = []
    for g in range(groups):
        lo, hi = g * len(views) // groups, (g + 1) * len(views) // groups
        cameras = views[lo:hi]
        selector = slice(cameras[0], cameras[-1] + 1) if cameras == list(range(cameras[0], cameras[-1] + 1)) else cameras
        bands.append((lo, hi, selector))
    depth = min(5, len(schedule))
    try:
        buffers = [torch.empty(images.shape[1:], dtype=images.dtype, pin_memory=True) for _ in range(depth)]
    except RuntimeError:
        buffers = [torch.empty(images.shape[1:], dtype=images.dtype) for _ in range(depth)]

    def read(slot, index):
        dest = buffers[slot].numpy()
        for lo, hi, selector in bands:
            np.copyto(dest[lo:hi], rgb[schedule[index][lo], selector].numpy())

    with ThreadPoolExecutor(max_workers=depth) as readers:
        work = [readers.submit(read, j, j) for j in range(depth)]
        for j in range(len(schedule)):
            slot = j % depth
            work[slot].result()
            images[j].copy_(buffers[slot])
            if j + depth < len(schedule):
                work[slot] = readers.submit(read, slot, j + depth)


def edge_error(error):
    h, w = error.shape[1:3]
    e = error[:, :h // 2 * 2, :w // 2 * 2]
    a, b = e[:, 0::2, 0::2], e[:, 0::2, 1::2]
    c, d = e[:, 1::2, 0::2], e[:, 1::2, 1::2]
    horizontal = a - b + c - d
    vertical = a + b - c - d
    diagonal = a - b - c + d
    return (horizontal.abs().mean() + vertical.abs().mean() + .60 * diagonal.abs().mean()) / 5.2


def ablation_scores(model, prior, poses, intrinsics, times, novel, corr, images,
                    used, frames, views, rng, generator):
    n = len(model)
    device = model.opacities.device
    probe = model.mask(torch.arange(n, device=device))
    alpha = model.opacities.detach().sigmoid()
    gain_sum = torch.zeros(n, device=device)
    gain_peak = torch.zeros_like(gain_sum)
    observations = torch.zeros_like(gain_sum)
    height, width = images.shape[-3:-1]
    for i in range(288):
        v = i % len(views)
        c = views[v]
        j = rng.randrange(len(used))
        virtual = i % 3 == 1
        if virtual:
            f = rng.choice(frames)
            pose, intrinsic = rng.choice(novel)
        else:
            f = used[j][v]
            pose, intrinsic = poses, intrinsics
        t, wp, k = times[f, v], pose[f, v:v + 1], intrinsic[f, v:v + 1]
        target = fast_rgb(model, t, wp, k, (height, width))[0].detach()
        if not virtual:
            truth = images[j, v].float().unsqueeze(0).mul_(1 / 255)
            target = torch.lerp(corr([c], target), truth, .25)
        with torch.no_grad():
            dropped = torch.rand(alpha.shape, device=device, generator=generator) < (.20 + .17 * (i % 5) / 4)
            weight = torch.where(dropped, .065, 1.)
            partial = alpha * weight
            probe.opacities.copy_(torch.logit(partial.clamp(1e-8, 1 - 1e-6)))
        pred = fast_rgb(probe, t, wp, k, (height, width))[0]
        if not virtual:
            pred = corr([c], pred)
        delta = pred - target
        similarity = fused_ssim(pred.permute(0, 3, 1, 2).contiguous(),
                                target.permute(0, 3, 1, 2).contiguous(), padding='valid')
        loss = (.33 * delta.abs().mean() + .22 * (delta.square().mean() + 1e-8).sqrt()
                + .28 * (1 - similarity) + .27 * edge_error(delta))
        grad, = torch.autograd.grad(loss, probe.opacities)
        with torch.no_grad():
            gain = (-grad / ((1 - partial).clamp_min(.03) * weight)).clamp_min_(0).sqrt_()
            gain = (gain * dropped).flatten()
            gain_sum += gain
            gain_peak = torch.maximum(gain_peak, gain)
            observations += dropped.flatten()
    benefit = .81 * relative(gain_sum / observations.clamp_min(1)) + .19 * relative(gain_peak)
    return benefit.clamp_min(.0001).pow(.83) * relative(prior).clamp_min(.0001).pow(.17)


def texture_loss(pred, target, rng):
    # Compare Haar detail bands and their local energy. The latter remains
    # informative when a compressed surface shifts a texture by a pixel.
    h, w = pred.shape[1:3]
    side = min(384, h // 8 * 8, w // 8 * 8)
    y, x = rng.randrange(h - side + 1), rng.randrange(w - side + 1)
    p = pred[:, y:y + side, x:x + side].permute(0, 3, 1, 2)
    q = target[:, y:y + side, x:x + side].permute(0, 3, 1, 2)
    value = p.new_zeros(())
    for weight in (1.0, .64, .40):
        def bands(a):
            a0, a1 = a[:, :, 0::2, 0::2], a[:, :, 0::2, 1::2]
            a2, a3 = a[:, :, 1::2, 0::2], a[:, :, 1::2, 1::2]
            low = (a0 + a1 + a2 + a3) * .25
            dx = (a0 - a1 + a2 - a3) * .5
            dy = (a0 + a1 - a2 - a3) * .5
            diagonal = (a0 - a1 - a2 + a3) * .5
            high = torch.cat((dx, dy, diagonal), dim=1)
            energy = (F.avg_pool2d(high.square(), 4, 4, ceil_mode=True) + 1e-6).sqrt()
            return low, high, energy

        p, ph, pe = bands(p)
        q, qh, qe = bands(q)
        value += weight * (.42 * (ph - qh).abs().mean() + .58 * (pe - qe).abs().mean())
    return value / 2.04


def crop_intrinsics(k, top, left):
    shifted = k.clone()
    shifted[:, 0, 2] -= left
    shifted[:, 1, 2] -= top
    return shifted


def supports_crops(source, t, pose, k, height, width):
    h, w = height // 2, width // 2
    top, left = height // 8, width // 6
    full = fast_rgb(source, t, pose, k, (height, width))[0].detach()
    patch = fast_rgb(source, t, pose, crop_intrinsics(k, top, left), (h, w))[0].detach()
    delta = full[:, top:top + h, left:left + w] - patch
    error = float(delta[:, 6:-6, 6:-6].abs().mean())
    print('crop consistency error', error, flush=True)
    return error < .0032


def tile_weights(images):
    result = []
    for row in images:
        gray = row[:, ::6, ::6].float().mean(dim=-1)
        dx = (gray[:, 1:, 1:] - gray[:, 1:, :-1]).abs()
        dy = (gray[:, 1:, 1:] - gray[:, :-1, 1:]).abs()
        edge = F.adaptive_avg_pool2d((dx + dy).unsqueeze(1), (2, 2)).flatten(1)
        result.append(.50 + .50 * edge / edge.mean(dim=1, keepdim=True).clamp_min(.01))
    return torch.stack(result).cpu().tolist()


class TrainingResiduals:
    def __init__(self, source, poses, intrinsics, times, corr, images, used, views):
        self.height, self.width = images.shape[-3:-1]
        self.small = (max(16, self.height // 8), max(16, self.width // 8))
        self.model = source.mask(torch.arange(len(source), device=source.means.device)).requires_grad_(False)
        self.model.sh_n.zero_()
        centers = -(poses[0, :, :3, :3].mT @ poses[0, :, :3, 3:4]).squeeze(-1)
        self.depth_scale = (centers - source.means.median(dim=0).values).norm(dim=-1).median().clamp_min(.1)
        h, w = self.small
        y, x = torch.meshgrid(torch.arange(h, device=centers.device) + .5,
                              torch.arange(w, device=centers.device) + .5, indexing='ij')
        self.grid = torch.stack((x, y, torch.ones_like(x)), dim=-1)
        n = min(24, len(used))
        self.slots = [i * len(used) // n for i in range(n)]
        bank = []
        for j in self.slots:
            fields = []
            for v, c in enumerate(views):
                f = used[j][v]
                wp, k, t = poses[f, v:v + 1], intrinsics[f, v:v + 1], times[f, v]
                base = corr([c], fast_rgb(source, t, wp, k, (self.height, self.width))[0]).detach()
                truth = images[j, v].float().unsqueeze(0).mul_(1 / 255)
                residual = F.adaptive_avg_pool2d((truth - base).permute(0, 3, 1, 2), self.small)
                residual = (residual - .65 * residual.mean(dim=(-2, -1), keepdim=True)).clamp(-.14, .14)
                depth, confidence = self.depth(t, wp, k)
                fields.append(torch.cat((residual[0], depth[None], confidence[None]), dim=0))
            bank.append(torch.stack(fields))
        self.bank = torch.stack(bank)
        distances = torch.cdist(centers, centers).fill_diagonal_(torch.inf).argsort(dim=1).cpu().tolist()
        numerator, denominator = centers.new_zeros(()), centers.new_zeros(())
        for b in range(0, n, 3):
            j = self.slots[b]
            for v in range(0, len(views), 3):
                f = used[j][v]
                neighbor = next((u for u in distances[v] if u != v and used[j][u] == f), None)
                if neighbor is None:
                    continue
                target_depth, confidence = self.bank[b, v, 3], self.bank[b, v, 4]
                warped = self.warp(self.bank[b, neighbor], target_depth, confidence, poses[f, v], intrinsics[f, v],
                                   poses[f, neighbor], intrinsics[f, neighbor])
                numerator += (warped * self.bank[b, v, :3]).mean()
                denominator += warped.square().mean()
        self.mix = float((numerator / denominator.clamp_min(1e-10)).clamp(0, .8))
        print('reprojected training residual weight', self.mix, flush=True)

    def scaled_k(self, k):
        small = k.clone()
        small[..., 0, :] *= self.small[1] / self.width
        small[..., 1, :] *= self.small[0] / self.height
        return small

    def depth(self, t, pose, k):
        m = self.model
        position = m.means
        if m.velocity_model.numel() == position.numel():
            position = position + m.velocity_model.reshape_as(position) * (t.reshape(-1)[0] - m.times.reshape(-1, 1))
        z = (position * pose[0, 2, :3]).sum(dim=-1) + pose[0, 2, 3]
        inverse = self.depth_scale / (self.depth_scale + z.clamp_min(.01))
        moments = torch.stack((torch.full_like(z, .95), inverse, inverse.square()), dim=-1)
        m.sh_0.copy_(((moments - .5) / .2820947918).reshape_as(m.sh_0))
        rendered = fast_rgb(m, t, pose, self.scaled_k(k), self.small)[0][0].detach()
        alpha = (rendered[..., 0] / .95).clamp(.01, 1)
        mean = (rendered[..., 1] / alpha).clamp(.012, .995)
        variance = (rendered[..., 2] / alpha - mean.square()).clamp_min(0)
        depth = self.depth_scale * (mean.reciprocal() - 1)
        confidence = ((alpha - .35) / .55).clamp(0, 1) * (-variance / .004).exp()
        return depth, confidence

    def warp(self, field, depth, confidence, dst_pose, dst_k, src_pose, src_k):
        dst_k, src_k = self.scaled_k(dst_k), self.scaled_k(src_k)
        rays = self.grid @ torch.linalg.inv(dst_k).T
        world = (rays * depth[..., None] - dst_pose[:3, 3]) @ dst_pose[:3, :3]
        camera = world @ src_pose[:3, :3].T + src_pose[:3, 3]
        homogeneous = camera @ src_k.T
        xy = homogeneous[..., :2] / homogeneous[..., 2:3].clamp_min(.01)
        xy[..., 0] = xy[..., 0] * (2 / self.small[1]) - 1
        xy[..., 1] = xy[..., 1] * (2 / self.small[0]) - 1
        sample = F.grid_sample(field[None], xy[None], align_corners=False, padding_mode='zeros')[0]
        relative_depth = (sample[3] - camera[..., 2]).abs() / (sample[3].abs() + .12 * self.depth_scale)
        agreement = (-(relative_depth / .085).square()).exp() * sample[4] * confidence
        return sample[:3] * agreement[None]

    def correction(self, b, v, t, pose, k, anchor, anchor_k):
        depth, confidence = self.depth(t, pose, k)
        warped = self.warp(self.bank[b, v], depth, confidence, pose[0], k[0], anchor, anchor_k)
        delta = F.interpolate(warped[None], (self.height, self.width), mode='bilinear', align_corners=False)
        return delta.permute(0, 2, 3, 1) * self.mix


def activity_maps(images):
    # Emphasize detail that changes over time when deciding which Gaussian
    # to keep. Use a spatially smoothed field to suppress sensor noise.
    maps = []
    for j in range(len(images)):
        other = j + 3 if j + 3 < len(images) else max(0, j - 3)
        current = images[j, :, ::4, ::4].float().mean(dim=-1).unsqueeze(1).mul_(1 / 255)
        nearby = images[other, :, ::4, ::4].float().mean(dim=-1).unsqueeze(1).mul_(1 / 255)
        m = F.adaptive_avg_pool2d((current - nearby).abs(), (32, 48))
        vertical = (current[..., 1:, 1:] - current[..., :-1, 1:]).abs()
        horizontal = (current[..., 1:, 1:] - current[..., 1:, :-1]).abs()
        edge = F.adaptive_avg_pool2d(vertical + horizontal, (32, 48))
        density = (m + .24 * edge + .003).sqrt()
        weight = (density / density.mean(dim=(-2, -1), keepdim=True).clamp_min(.001)).clamp(.45, 3.0)
        maps.append(weight - weight.mean(dim=(-2, -1), keepdim=True))
    return torch.stack(maps)


def main():
    scene = sys.argv[1]
    root = Path(__file__).resolve().parents[2]
    out = Path(os.environ['FTGS_RUN_DIR']) / scene
    base = root / 'omg4/weights' / scene
    cfg = Config.load(base / 'config.toml')
    data = MultiViewData.load_memmap(cfg.data.memmap_path)
    views = list(cfg.data.train_cameras.into_range())
    frames = list(cfg.data.frames.into_range())
    corr = torch.load(base / 'color_correctors.pt', weights_only=False).cuda().requires_grad_(False)
    source = Gaussians.load(base / 'gaussians.pt').cuda()
    stats = torch.load(out / 'scores.pt')
    score = stats['score'].cuda()
    count = len(source)
    source_seed = os.environ.get('FTGS_SOURCE_SEED', 'seed_6666')
    seed = int(os.environ.get('FTGS_PRUNING_SEED', source_seed.removeprefix('seed_')))
    torch.manual_seed(seed)
    rng = random.Random(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    target_fraction = .156
    search_fraction = .229
    # A scene with more spatial variation requires more primitives to retain
    # texture. Measure variation at a common image scale in training views.
    spatial = (stats['variation'] / .0255) ** .45
    temporal = (max(stats['motion'], .002) / .0082) ** .05
    complexity = min(1.15, max(.86, spatial * temporal))
    target_fraction *= complexity
    search_fraction *= complexity
    initial = min(.62, search_fraction * 2.60)
    idx = best_indices(score, int(count * initial))
    source.requires_grad_(False)
    prior = score[idx]
    del score
    rates = {'means': .00013, 'times': .00024, 'scales': .0035, 'opacities': .030,
             'quats': .0014, 'sh_0': .004, 'sh_n': .00025, 'velocity_model': .00032,
             'durations': .0028, 'marginal_gates': .002}
    total = int(os.environ.get('FTGS_RECOVERY_STEPS', '10000'))
    total = round(2.75 * total)
    first_search = min(2700, total // 6)
    settle_steps = min(3100, total // 5)
    second_search = min(1950, total // 8)
    schedule = [(first_search, 'first'), (settle_steps, 'settle'), (second_search, 'second'),
                (total - first_search - settle_steps - second_search, 'final')]
    generator = torch.Generator(device='cuda').manual_seed(seed + 589)
    rgb = data.rgb
    height, width = rgb.shape[-3:-1]
    poses = data.w2c[:, views].contiguous()
    intrinsics = data.intrinsic[:, views].contiguous()
    novel = nearby_cameras(poses, intrinsics)
    poses = poses.cuda()
    intrinsics = intrinsics.cuda()
    times = data.time[:, views].cuda()
    free, _ = torch.cuda.mem_get_info()
    image_bytes = len(views) * height * width * 3
    capacity = max(image_bytes, min(10 * 1024**3, free // 2, free - 6 * 1024**3))
    n_times = max(1, min(len(frames), 128, capacity // image_bytes))
    plan = stats['training_frames']
    used = [plan[i * len(plan) // n_times] for i in range(n_times)]
    images = torch.empty((n_times, len(views), height, width, 3), dtype=rgb.dtype, device='cuda')
    load_training_images(images, rgb, used, views)
    observations = [(j, v) for j in range(n_times) for v in range(len(views))]
    order = []
    torch.cuda.synchronize()
    print('gradient/setup/cache seconds', stats['seconds'], time.perf_counter() - LAUNCH, n_times, flush=True)
    raw_source = source
    model = source.mask(idx).requires_grad_(True)
    check_f = frames[len(frames) // 2]
    crop_ok = supports_crops(source, times[check_f, 0], poses[check_f, 0:1], intrinsics[check_f, 0:1], height, width)
    tile_prob = tile_weights(images) if crop_ok else None
    residuals = TrainingResiduals(source, poses, intrinsics, times, corr, images, used, views)
    activity = activity_maps(images)
    for steps, stage in schedule:
        search_mask = stage in ('first', 'second')
        retained_fraction = search_fraction if stage == 'first' else target_fraction
        stage_start = time.perf_counter()
        groups = [dict(params=[p], lr=rates[k]) for k, p in model.named_parameters()]
        if search_mask:
            renderer = GatedRenderer(model)
            rank = prior.argsort().argsort().float() / max(len(prior) - 1, 1)
            mask_prior = (2.2 * rank - 1.1).reshape_as(model.opacities)
            logits = torch.nn.Parameter(mask_prior.clone())
            groups.append(dict(params=[logits], lr=.021, eps=1e-9))
            alpha0 = model.opacities.detach().sigmoid()
            keep_ratio = count * retained_fraction / len(model)
        opt = torch.optim.Adam(groups, fused=True)
        planned = steps
        average = None
        if stage == 'final':
            with torch.no_grad():
                log_radius = model.scales.median(dim=-1).values
                spatial_factor = (.32 * (log_radius - log_radius.median())).exp().clamp(.60, 1.9)[:, None]
        for i in range(steps):
            if search_mask:
                # Search under a shrinking cardinality constraint. Weakly
                # rendered candidates keep a measurable insertion derivative.
                progress = min(1., i / max(1, steps * .74))
                active_fraction = .95 + (keep_ratio - .95) * progress
                if i % 12 == 0:
                    kth = max(1, min(len(model), round(len(model) * (1 - active_fraction))))
                    threshold = logits.detach().flatten().kthvalue(kth).values
                soft = torch.sigmoid((logits - threshold) * 2.2)
                hard = (logits >= threshold).to(soft.dtype)
                weak = .07 if stage == 'first' else .025 + .045 * (1 - progress)
                gate = weak + (1 - weak) * (soft + (hard - soft).detach())
                gated_opacity = torch.logit((alpha0 * gate).clamp(1e-8, 1 - 1e-6))
            elif stage == 'final' and i and i % 250 == 0:
                torch.cuda.synchronize()
                now = time.perf_counter()
                remaining = 237 - stats['seconds'] - (now - LAUNCH)
                planned = min(steps, i + max(0, int(remaining * i / (now - stage_start))))
                if i >= planned:
                    break
            synthetic = i % (4 if stage == 'final' and i >= planned * .30 else 3) == 1
            use_residual = synthetic and i % 2 == 1 and residuals.mix > .025
            if synthetic:
                v = rng.randrange(len(views))
                if use_residual:
                    bank_id = rng.randrange(len(residuals.slots))
                    f = used[residuals.slots[bank_id]][v]
                else:
                    f = rng.choice(frames)
            else:
                if not order:
                    order = observations.copy()
                    rng.shuffle(order)
                j, v = order.pop()
                f = used[j][v]
            c = views[v]
            t = times[f, v]
            crop = crop_ok and not use_residual and stage == 'final' and i % 3 == 0
            top, left = 0, 0
            render_size = (height, width)
            if crop:
                h, w = max(12, 5 * height // 8), max(12, 5 * width // 8)
                tile = rng.randrange(4) if synthetic else rng.choices(range(4), weights=tile_prob[j][v], k=1)[0]
                top = rng.randrange(max(1, (height - h) // 4 + 1))
                left = rng.randrange(max(1, (width - w) // 4 + 1))
                if tile // 2:
                    top = height - h - top
                if tile % 2:
                    left = width - w - left
                render_size = (h, w)
            if synthetic:
                synth_pose, synth_intrinsic = rng.choice(novel)
                wp = synth_pose[f, v:v + 1]
                k = synth_intrinsic[f, v:v + 1]
                if crop:
                    k = crop_intrinsics(k, top, left)
                rendered = fast_rgb(source, t, wp, k, render_size)
                target = rendered[0].detach()
                if use_residual:
                    target = (target + residuals.correction(bank_id, v, t, wp, k, poses[f, v], intrinsics[f, v])).clamp(0, 1)
                del rendered
            else:
                wp = poses[f, v:v + 1]
                k = intrinsics[f, v:v + 1]
                if crop:
                    k = crop_intrinsics(k, top, left)
                target = images[j, v, top:top + render_size[0], left:left + render_size[1]].float().mul_(1 / 255).unsqueeze(0)
            if search_mask:
                pred = torch.func.functional_call(renderer, {'gaussians.opacities': gated_opacity},
                                                  (t, wp, k, render_size))
            else:
                pred = fast_rgb(model, t, wp, k, render_size)[0]
            if not synthetic:
                pred = corr([c], pred)
            error = pred - target
            similarity = fused_ssim(pred.permute(0, 3, 1, 2).contiguous(),
                                    target.permute(0, 3, 1, 2).contiguous(), padding='valid')
            loss = .48 * error.abs().mean() + .19 * (error.square().mean() + 1e-8).sqrt() + .33 * (1 - similarity)
            if not synthetic and not crop:
                local_error = F.adaptive_avg_pool2d(error.abs().mean(dim=-1).unsqueeze(1), (32, 48))
                loss = loss + (.34 if search_mask else .13) * (local_error * activity[j, v]).mean()
            if not search_mask and (i % 12 == 1 or i % 8 == 0):
                if synthetic:
                    detail_target = target
                else:
                    detail_target = corr([c], fast_rgb(raw_source, t, wp, k, render_size)[0]).detach()
                loss = loss + .16 * texture_loss(pred, detail_target, rng)
            if search_mask:
                loss = loss + .00012 * (logits - mask_prior).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if search_mask:
                with torch.no_grad():
                    slope = soft * (1 - soft)
                    logits.grad.sub_(slope * (logits.grad.sum() / slope.sum().clamp_min(1e-10)))
            elif i % 100 == 0:
                decay = (.13 if stage == 'final' else .48) ** (i / max(1, planned - 1))
                for (name, _), group in zip(model.named_parameters(), opt.param_groups):
                    group['lr'] = rates[name] * decay
            if stage == 'final':
                means_before = model.means.detach().clone()
            opt.step()
            if stage == 'final':
                with torch.no_grad():
                    model.means.copy_(torch.lerp(means_before, model.means, spatial_factor))
                    if i >= .76 * planned and i % 72 == 0:
                        if average is None:
                            average = [p.detach().clone() for p in model.parameters()]
                        else:
                            for avg, p in zip(average, model.parameters()):
                                avg.lerp_(p, .16)
        if average is not None:
            with torch.no_grad():
                for p, avg in zip(model.parameters(), average):
                    p.lerp_(avg, .82)
        torch.cuda.synchronize()
        print('stage', len(model), i + 1, 'elapsed', time.perf_counter() - start, flush=True)
        if search_mask:
            idx = best_indices(logits.detach().flatten(), int(count * retained_fraction))
            print('gate selection prior quantiles', torch.quantile(rank[idx], torch.tensor(
                [.05, .25, .5, .75, .95], device=rank.device)).tolist(), flush=True)
            model = model.mask(idx)
            prior = prior[idx]
            del renderer, opt
        elif stage == 'settle':
            prior = ablation_scores(model, prior, poses, intrinsics, times, novel, corr,
                                    images, used, frames, views, rng, generator)
            del opt

    torch.cuda.synchronize()
    (out / 'native_recovery.seconds').write_text(str(time.perf_counter() - start))
    model.save(out / 'native_recovered.pt')


if __name__ == '__main__':
    main()
