import os
import random
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import triton
import triton.language as tl
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import fast_rgb
from ftgspp.utils import Config
from fused_ssim import fused_ssim


@triton.jit
def _edge_forward(ERROR, PARTIALS, width: tl.constexpr, height: tl.constexpr, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < width * height * 3
    right_exists = valid & ((offset // 3) % width < width - 1)
    bottom_exists = valid & (offset < (height - 1) * width * 3)
    center = tl.load(ERROR + offset, valid, 0)
    right = tl.load(ERROR + offset + 3, right_exists, 0)
    bottom = tl.load(ERROR + offset + width * 3, bottom_exists, 0)
    right_loss = tl.where(right_exists, tl.abs(center - right), 0.0) * (0.5 / (height * (width - 1) * 3))
    bottom_loss = tl.where(bottom_exists, tl.abs(center - bottom), 0.0) * (0.5 / ((height - 1) * width * 3))
    tl.store(PARTIALS + tl.program_id(0), tl.sum(right_loss + bottom_loss, 0))


@triton.jit
def _sign(value):
    return (value > 0).to(tl.float32) - (value < 0).to(tl.float32)


@triton.jit
def _edge_backward(ERROR, SCALE, GRADIENT, width: tl.constexpr, height: tl.constexpr, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < width * height * 3
    x = (offset // 3) % width
    left_exists = valid & (x > 0)
    right_exists = valid & (x < width - 1)
    top_exists = valid & (offset >= width * 3)
    bottom_exists = valid & (offset < (height - 1) * width * 3)
    center = tl.load(ERROR + offset, valid, 0)
    left = tl.load(ERROR + offset - 3, left_exists, 0)
    right = tl.load(ERROR + offset + 3, right_exists, 0)
    top = tl.load(ERROR + offset - width * 3, top_exists, 0)
    bottom = tl.load(ERROR + offset + width * 3, bottom_exists, 0)
    horizontal = tl.where(left_exists, _sign(center - left), 0.0)
    horizontal += tl.where(right_exists, _sign(center - right), 0.0)
    vertical = tl.where(top_exists, _sign(center - top), 0.0)
    vertical += tl.where(bottom_exists, _sign(center - bottom), 0.0)
    result = horizontal * (0.5 / (height * (width - 1) * 3)) + vertical * (0.5 / ((height - 1) * width * 3))
    tl.store(GRADIENT + offset, result * tl.load(SCALE), valid)


class EdgeDifference(torch.autograd.Function):
    @staticmethod
    def forward(ctx, error):
        error = error.contiguous()
        height, width, _ = error.shape
        blocks = triton.cdiv(error.numel(), 512)
        partials = error.new_empty((blocks,))
        _edge_forward[(blocks,)](error, partials, width, height, 512)
        ctx.save_for_backward(error)
        return partials.sum()

    @staticmethod
    def backward(ctx, scale):
        error, = ctx.saved_tensors
        height, width, _ = error.shape
        result = torch.empty_like(error)
        _edge_backward[(triton.cdiv(error.numel(), 512),)](error, scale, result, width, height, 512)
        return result


class TrainingViews:
    def __init__(self, config):
        data = MultiViewData.load_memmap(config.data.memmap_path)
        self.cameras = list(config.data.train_cameras.into_range())
        self.rgb = data.rgb
        self.times = data.time[:, self.cameras].cuda()
        self.poses = data.w2c[:, self.cameras].cuda()
        self.intrinsics = data.intrinsic[:, self.cameras].cuda()
        self.shape = tuple(self.rgb.shape[-3:-1])
        self.frames = range(self.rgb.shape[0])
        self.views = range(len(self.cameras))
        height, width = self.shape
        patch_height, patch_width = round(0.65 * height), round(0.65 * width)
        self.patches = []
        for top in (0, height - patch_height):
            for left in (0, width - patch_width):
                intrinsics = self.intrinsics.clone()
                intrinsics[..., 0, 2] -= left
                intrinsics[..., 1, 2] -= top
                vertical = slice(top, top + patch_height)
                horizontal = slice(left, left + patch_width)
                self.patches.append((vertical, horizontal, intrinsics))

    def sample(self, frame, view, patch=None, load_target=True):
        camera = self.cameras[view]
        if patch is None:
            intrinsics = self.intrinsics
            target = self.normalized_rgb(self.rgb[frame, camera]) if load_target else None
        else:
            vertical, horizontal, intrinsics = self.patches[patch]
            rgb = self.rgb[frame, camera, vertical, horizontal].contiguous()
            target = self.normalized_rgb(rgb)
        return (
            self.times[frame, view],
            self.poses[frame, view:view + 1],
            intrinsics[frame, view:view + 1],
            target,
            camera,
        )

    @staticmethod
    def normalized_rgb(rgb):
        return rgb.to(device="cuda", non_blocking=True).float().mul_(1.0 / 255.0)

    def nearby_frame(self, frame):
        return frame + 4 if frame + 4 < len(self.frames) else max(0, frame - 4)

    def pinned_target(self, request):
        frame, view, patch = request
        camera = self.cameras[view]
        rgb = self.rgb[frame, camera]
        if patch is not None:
            vertical, horizontal, _ = self.patches[patch]
            rgb = rgb[vertical, horizontal]
        pinned = torch.empty(rgb.shape, dtype=rgb.dtype, pin_memory=True)
        pinned.copy_(rgb)
        return request, pinned

    def prefetch(self, requests):
        compute_stream = torch.cuda.current_stream()
        transfer_stream = torch.cuda.Stream()
        recent = deque()
        requests = iter(requests)
        with ThreadPoolExecutor(max_workers=1) as producer:
            for request in requests:
                recent.append(producer.submit(self.pinned_target, request))
                if len(recent) >= 8:
                    break
            while recent:
                (frame, view, patch), pinned = recent.popleft().result()
                request = next(requests, None)
                if request is not None:
                    recent.append(producer.submit(self.pinned_target, request))
                with torch.cuda.stream(transfer_stream):
                    target = pinned.to("cuda", non_blocking=True)
                compute_stream.wait_stream(transfer_stream)
                target.record_stream(compute_stream)
                intrinsics = self.intrinsics if patch is None else self.patches[patch][2]
                yield (
                    self.times[frame, view],
                    self.poses[frame, view:view + 1],
                    intrinsics[frame, view:view + 1],
                    target.float().mul_(1.0 / 255.0),
                    self.cameras[view],
                )


def setup(scene):
    root = Path(__file__).resolve().parents[2]
    source = root / "omg4" / "weights" / scene
    output = Path(os.environ["FTGS_RUN_DIR"]) / scene
    output.mkdir(parents=True, exist_ok=True)
    config = Config.load(source / "config.toml")
    training = TrainingViews(config)
    correctors = torch.load(source / "color_correctors.pt", weights_only=False)
    correctors = correctors.cuda().requires_grad_(False)
    return source, output, training, correctors


def pruning_seed():
    source_seed = os.environ.get("FTGS_SOURCE_SEED")
    default = int(source_seed.removeprefix("seed_")) if source_seed else 6666
    return int(os.environ.get("FTGS_PRUNING_SEED", default))


def photo_loss(prediction, target, mse_weight=0.0, ssim_weight=0.2, edge_weight=0.0):
    error = prediction[0] - target
    l1 = error.abs().mean()
    similarity = fused_ssim(
        prediction.permute(0, 3, 1, 2).contiguous(),
        target.permute(2, 0, 1)[None].contiguous(),
        padding="valid",
    )
    loss = (1 - ssim_weight) * l1 + ssim_weight * (1 - similarity)
    if mse_weight:
        loss = loss + mse_weight * error.square().mean()
    if edge_weight:
        loss = loss + edge_weight * EdgeDifference.apply(error)
    return loss


def profile_importance(model, training, correctors, rng, samples_per_frame, stride):
    scores = torch.zeros((7, len(model)), device="cuda")
    spatial, temporal, opacity, coverage, fisher, support, peak = scores.unbind()
    opacity_scale = model.opacities.detach().flatten().sigmoid().neg().add_(1).clamp_min_(0.02).reciprocal_()
    cameras = list(training.views)
    views_per_frame = min(samples_per_frame, len(cameras))
    camera_stride = max(1, len(cameras) // views_per_frame)
    generator = torch.Generator(device="cuda").manual_seed(rng.randrange(2**32))
    for index, offset in enumerate(range(0, len(training.frames), stride)):
        if index % len(cameras) == 0:
            rng.shuffle(cameras)
        frame = offset + rng.randrange(min(stride, len(training.frames) - offset))
        for position in range(views_per_frame):
            view = cameras[(index + position * camera_stride) % len(cameras)]
            kind = position if views_per_frame == 4 else (position + offset) % 4
            model.zero_grad(set_to_none=True)
            timestamp, pose, intrinsic, target, camera = training.sample(frame, view, load_target=kind <= 1)
            if kind == 2:
                neighbor = training.nearby_frame(frame)
                nearby_time, nearby_pose, nearby_intrinsic, _, _ = training.sample(neighbor, view, load_target=False)
                with torch.no_grad():
                    nearby = fast_rgb(model, nearby_time, nearby_pose, nearby_intrinsic, training.shape)[0][0]
            image, _, auxiliary = fast_rgb(model, timestamp, pose, intrinsic, training.shape)
            if kind <= 1:
                prediction = correctors([camera], image)
                photo_loss(prediction, target).backward()
                spatial.add_(auxiliary["means2d"].grad[:, :2].norm(dim=1))
                temporal.add_(model.times.grad.flatten().abs())
                opacity.add_(model.opacities.grad.flatten().abs() * opacity_scale)
            elif kind == 2:
                # The derivative with respect to DC color measures the pixel
                # mass to which a Gaussian contributes after alpha compositing.
                rendering = image[0].detach()
                luminance = rendering.mean(dim=-1)
                dx = (luminance[1:, 1:] - luminance[1:, :-1]).abs()
                dy = (luminance[1:, 1:] - luminance[:-1, 1:]).abs()
                motion = (rendering[1:, 1:] - nearby[1:, 1:]).abs().mean(dim=-1)
                weight = 0.18 + (6 * (dx + dy) + 5 * motion).clamp_max_(1.6)
                (image[0, 1:, 1:] * weight.unsqueeze(-1)).mean().backward()
                mass = model.sh_0.grad.flatten(1).abs().sum(dim=-1)
                coverage.add_(mass)
                support.add_(mass > 0)
                torch.maximum(peak, mass, out=peak)
            else:
                # Independent random pixel signs estimate the squared color
                # change from deleting each Gaussian's opacity contribution.
                prediction = correctors([camera], image)
                signs = torch.empty_like(prediction).bernoulli_(0.5, generator=generator)
                signs.mul_(2).sub_(1)
                prediction.backward(signs / (prediction.numel() ** 0.5))
                fisher.add_((model.opacities.grad.flatten() * opacity_scale).square())
    model.zero_grad(set_to_none=True)
    return scores


def importance_score(scores):
    scores = scores.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).clamp_min_(0)
    spatial, temporal, opacity, coverage, fisher, support, peak = scores.unbind()
    coverage = coverage / (1 + support).pow(0.30)
    channels = torch.stack((spatial, temporal, opacity, coverage, fisher.sqrt(), peak))
    scales = torch.quantile(channels, 0.9, dim=1).clamp_min_(1e-12)
    spatial, temporal, opacity, coverage, fisher, peak = (channels / scales[:, None]).unbind()
    sensitivity = 0.45 * spatial + 0.20 * temporal + 0.35 * opacity
    appearance = 0.55 * coverage + 0.25 * fisher + 0.20 * peak
    return (0.20 + sensitivity).pow(0.43) * (0.20 + appearance).pow(0.57)


def main():
    source, output, training, correctors = setup(sys.argv[1])
    model = Gaussians.load(source / "gaussians.pt").cuda()
    torch.cuda.synchronize()
    started = time.perf_counter()
    rng = random.Random(pruning_seed())
    measurements = profile_importance(model, training, correctors, rng, 4, 1)
    score = importance_score(measurements).cpu()
    view, temporal = measurements[:2].cpu()
    elapsed = time.perf_counter() - started
    torch.save(
        dict(view=view, temporal=temporal, importance=score, seconds=elapsed),
        output / "scores.pt",
    )
    print(f"Scored {len(model)} Gaussians in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
