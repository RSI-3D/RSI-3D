import math
import random
import sys
import time

import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import fast_rgb
from fused_ssim import fused_ssim

from gradients import importance_score, photo_loss, profile_importance, pruning_seed, setup


@triton.jit
def _adam_steps(
    COLOR_GRAD, OPACITY_GRAD, STEP, CORRECTION_ONE, CORRECTION_TWO, ACTIVE,
    count: tl.constexpr, log_beta_one: tl.constexpr, log_beta_two: tl.constexpr,
    block_size: tl.constexpr,
):
    point = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = point < count
    opacity = tl.load(OPACITY_GRAD + point, valid, 0)
    red = tl.load(COLOR_GRAD + 3 * point, valid, 0)
    green = tl.load(COLOR_GRAD + 3 * point + 1, valid, 0)
    blue = tl.load(COLOR_GRAD + 3 * point + 2, valid, 0)
    active = (opacity != 0) | (red != 0) | (green != 0) | (blue != 0)
    step = tl.load(STEP + point, valid, 0) + active.to(tl.int32)
    safe_step = tl.maximum(step, 1).to(tl.float32)
    correction_one = 1.0 / (1.0 - tl.exp(safe_step * log_beta_one))
    correction_two = tl.rsqrt(1.0 - tl.exp(safe_step * log_beta_two))
    tl.store(STEP + point, step, valid & active)
    tl.store(ACTIVE + point, active, valid)
    tl.store(CORRECTION_ONE + point, correction_one, valid & active)
    tl.store(CORRECTION_TWO + point, correction_two, valid & active)


@triton.jit
def _adam_update(
    PARAM, GRAD, MOMENT_ONE, MOMENT_TWO, CORRECTION_ONE, CORRECTION_TWO, ACTIVE, STEP,
    elements: tl.constexpr, row_size: tl.constexpr, rate, iteration,
    compensate_visibility: tl.constexpr,
    beta_one: tl.constexpr, beta_two: tl.constexpr, epsilon: tl.constexpr,
    block_size: tl.constexpr,
):
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    point = offset // row_size
    valid = offset < elements
    active = tl.load(ACTIVE + point, valid, False)
    mask = valid & active
    gradient = tl.load(GRAD + offset, mask, 0)
    first = tl.load(MOMENT_ONE + offset, mask, 0)
    second = tl.load(MOMENT_TWO + offset, mask, 0)
    param = tl.load(PARAM + offset, mask, 0)
    correction_one = tl.load(CORRECTION_ONE + point, mask, 0)
    correction_two = tl.load(CORRECTION_TWO + point, mask, 0)
    first = beta_one * first + (1.0 - beta_one) * gradient
    second = beta_two * second + (1.0 - beta_two) * gradient * gradient
    update = first * correction_one / (tl.sqrt(second) * correction_two + epsilon)
    if compensate_visibility:
        observations = tl.load(STEP + point, mask, 1).to(tl.float32)
        compensation = tl.sqrt(0.4 * iteration / observations)
        update *= tl.minimum(1.75, tl.maximum(1.0, compensation))
    tl.store(PARAM + offset, param - rate * update, mask)
    tl.store(MOMENT_ONE + offset, first, mask)
    tl.store(MOMENT_TWO + offset, second, mask)


class VisibleAdam:
    def __init__(self, model, rates, anchor_centers):
        self.states = []
        for name, native_param in model.named_parameters():
            param = anchor_centers if name == "means" else native_param
            compensate = name in {"means", "times", "velocity_model"}
            self.states.append((param, torch.zeros_like(param), torch.zeros_like(param), rates[name], compensate))
        self.parameters = [state[0] for state in self.states]
        self.model = model
        self.count = len(model)
        self.counter = torch.zeros(self.count, dtype=torch.int32, device="cuda")
        self.active = torch.empty(self.count, dtype=torch.bool, device="cuda")
        self.correction_one = torch.empty(self.count, device="cuda")
        self.correction_two = torch.empty_like(self.correction_one)
        self.beta_one = 0.9
        self.beta_two = 0.995
        self.iteration = 0

    def zero_grad(self):
        self.model.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, scale):
        self.iteration += 1
        _adam_steps[(triton.cdiv(self.count, 256),)](
            self.model.sh_0.grad.contiguous(),
            self.model.opacities.grad.contiguous(),
            self.counter, self.correction_one, self.correction_two, self.active,
            self.count, math.log(self.beta_one), math.log(self.beta_two), 256,
        )
        for param, first, second, rate, compensate in self.states:
            if param.grad is not None:
                _adam_update[(triton.cdiv(param.numel(), 512),)](
                    param, param.grad.contiguous(), first, second,
                    self.correction_one, self.correction_two, self.active, self.counter,
                    param.numel(), param.numel() // self.count, rate * scale, self.iteration, compensate,
                    self.beta_one, self.beta_two, 1e-8, 512,
                )
        torch.autograd.graph.increment_version(self.parameters)


RATES = {
    "means": 0.00003,
    "times": 0.0001,
    "scales": 0.001,
    "opacities": 0.01,
    "quats": 0.0005,
    "sh_0": 0.0025,
    "sh_n": 0.000125,
    "velocity_model": 0.00005,
    "durations": 0.001,
    "marginal_gates": 0.001,
}


def top_indices(score, count):
    return score.topk(count, sorted=False).indices.sort().values


def shuffled_samples(training, rng):
    samples = [(frame, view) for frame in training.frames for view in training.views]
    while True:
        rng.shuffle(samples)
        yield from samples


@torch.no_grad()
def training_quality(model, training, correctors, observations):
    totals = torch.zeros(3, device="cuda")
    for frame, view in observations:
        timestamp, pose, intrinsic, target, camera = training.sample(frame, view)
        image = fast_rgb(model, timestamp, pose, intrinsic, training.shape)[0]
        prediction = correctors([camera], image)
        difference = prediction[0] - target
        totals[0] += -10 * difference.square().mean().clamp_min(1e-12).log10()
        totals[1] += fused_ssim(
            prediction.permute(0, 3, 1, 2).contiguous(),
            target.permute(2, 0, 1)[None].contiguous(),
            padding="valid",
        )
        totals[2] += difference.abs().mean()
    return tuple((totals / len(observations)).tolist())


def revisit_pruning(expanded, compact, keep, ranking, training, correctors, rng):
    with torch.no_grad():
        removed = torch.ones(len(expanded), device=keep.device, dtype=torch.bool)
        removed[keep] = False
        for original, fitted in zip(expanded.parameters(), compact.parameters()):
            original[keep] = fitted
        original_logits = expanded.opacities.detach().clone()
        expanded.opacities[removed] = torch.logit(0.10 * original_logits[removed].sigmoid(), eps=1e-7)

    gain = torch.zeros_like(ranking)
    magnitude = torch.zeros_like(ranking)
    for start in range(0, len(training.frames), 2):
        frame = rng.randrange(start, min(start + 2, len(training.frames)))
        view = rng.choice(training.views)
        timestamp, pose, intrinsic, target, camera = training.sample(frame, view)
        expanded.zero_grad(set_to_none=True)
        image = fast_rgb(expanded, timestamp, pose, intrinsic, training.shape)[0]
        photo_loss(correctors([camera], image), target).backward()
        gradient = expanded.opacities.grad.flatten()
        gain.sub_(gradient)
        magnitude.add_(gradient.abs())

    current = importance_score(profile_importance(compact, training, correctors, rng, 3, 4))
    with torch.no_grad():
        expanded.opacities.copy_(original_logits)
        expanded.zero_grad(set_to_none=True)
        belief = (gain + 0.12 * magnitude).clamp_min(0) * ranking.pow(0.3)
        belief[~removed] = 0
        count = min(int((belief > 0).sum()), round(0.10 * len(keep)))
        new_indices = belief.topk(count, sorted=False).indices
        retained_score = current.pow(0.75) * ranking[keep].pow(0.25)
        retained = keep[retained_score.topk(len(keep) - count, sorted=False).indices]
        print(f"Replaced {count} Gaussians after probing the pruned model", flush=True)
        return expanded.mask(torch.cat((retained, new_indices)).sort().values)


class TrajectoryAnchors:
    def __init__(self, model, midpoint):
        self.model = model
        with torch.no_grad():
            self.times = torch.lerp(model.times, midpoint, model.gate())
            centers = model.means - (model.times - self.times) * model.velocity_model
        self.centers = torch.nn.Parameter(centers)

    @torch.no_grad()
    def transform_gradient(self):
        model = self.model
        center_gradient = model.means.grad
        self.centers.grad = center_gradient
        model.times.grad.add_((center_gradient * model.velocity_model).sum(dim=1, keepdim=True))
        model.velocity_model.grad.addcmul_(center_gradient, model.times - self.times)

    @torch.no_grad()
    def update_model(self):
        model = self.model
        model.means.copy_(torch.addcmul(self.centers, model.times - self.times, model.velocity_model))


def refine(model, training, correctors, samples, steps, average_tail=False, teacher=None):
    anchors = TrajectoryAnchors(model, training.times.mean())
    optimizer = VisibleAdam(model, RATES, anchors.centers)
    params = optimizer.parameters
    scale = 1.0
    averages = []
    average_count = 0
    def requests():
        for index in range(steps):
            patch = None
            if index < 0.58 * steps and index % 5 != 4:
                patch = index % len(training.patches)
            yield (*next(samples), patch)

    for index, view in enumerate(training.prefetch(requests())):
        if average_tail and index % 100 == 0:
            phase = max(0, (index / steps - 0.33) / 0.67)
            scale = 0.18 + 0.82 * (0.5 + 0.5 * math.cos(phase * math.pi))

        timestamp, pose, intrinsic, target, camera = view
        shape = tuple(target.shape[:2])
        teacher_prediction = None
        if teacher is not None and index % 4 == 0:
            with torch.no_grad():
                teacher_prediction = correctors([camera], fast_rgb(teacher, timestamp, pose, intrinsic, shape)[0])
        optimizer.zero_grad()
        image = fast_rgb(model, timestamp, pose, intrinsic, shape)[0]
        prediction = correctors([camera], image)
        loss = photo_loss(prediction, target, mse_weight=0.42, ssim_weight=0.27, edge_weight=0.085)
        if teacher_prediction is not None:
            residual = (prediction - teacher_prediction).permute(0, 3, 1, 2).contiguous()
            low_frequency = F.avg_pool2d(residual, 5, stride=1, padding=2, count_include_pad=False)
            coarse = F.avg_pool2d(residual, 4, stride=4)
            mid_frequency = coarse - F.avg_pool2d(coarse, 3, stride=1, padding=1, count_include_pad=False)
            loss = loss + 0.24 * (residual - low_frequency).abs().mean() + 0.11 * mid_frequency.abs().mean()
        loss.backward()
        anchors.transform_gradient()
        optimizer.step(scale)
        anchors.update_model()

        if average_tail and index >= 0.80 * steps and index % 80 == 0:
            with torch.no_grad():
                average_count += 1
                if not averages:
                    averages = [param.detach().clone() for param in params]
                else:
                    torch._foreach_lerp_(averages, params, 1.0 / average_count)

    if averages:
        with torch.no_grad():
            for param, average in zip(params, averages):
                param.copy_(average)
        anchors.update_model()


def main():
    source, output, training, correctors = setup(sys.argv[1])
    original = Gaussians.load(source / "gaussians.pt").cuda()
    score = torch.load(output / "scores.pt")["importance"].cuda()
    seed = pruning_seed()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    samples = shuffled_samples(training, rng)
    probe_rng = random.Random(seed + 139)
    observations = [(frame, probe_rng.choice(training.views)) for frame in training.frames[::5]]

    torch.cuda.synchronize()
    started = time.perf_counter()
    original_quality = training_quality(original, training, correctors, observations)
    initial = top_indices(score, round(0.40 * len(original)))
    middle_count = round(0.275 * len(original))
    final_count = round(0.186 * len(original))
    model = original.mask(initial)
    original.requires_grad_(False)
    refine(model, training, correctors, samples, 1500)
    expanded_quality = training_quality(model, training, correctors, observations)

    updated = profile_importance(model, training, correctors, rng, 2, 3)
    current_score = importance_score(updated)
    combined_score = current_score.pow(0.65) * score[initial].pow(0.35)
    middle = top_indices(combined_score, middle_count)
    model = model.mask(middle)
    refine(model, training, correctors, samples, 1800)

    updated = profile_importance(model, training, correctors, rng, 2, 3)
    current_score = importance_score(updated)
    combined_score = current_score.pow(0.60) * combined_score[middle].pow(0.40)
    keep = top_indices(combined_score, final_count)
    compact = model.mask(keep)
    refine(compact, training, correctors, samples, 2300)
    model = revisit_pruning(model, compact, keep, combined_score, training, correctors, rng)
    del compact
    torch.cuda.synchronize()
    print(f"Pruned to {len(model)} Gaussians after {time.perf_counter() - started:.2f}s", flush=True)

    refine(model, training, correctors, samples, 32500, average_tail=True, teacher=original)
    recovered_quality = training_quality(model, training, correctors, observations)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    (output / "native_recovery.seconds").write_text(str(elapsed))
    model.save(output / "native_recovered.pt")
    print(f"Training probes (PSNR, SSIM, L1): {original_quality} {expanded_quality} {recovered_quality}", flush=True)
    print(f"Refined for {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
