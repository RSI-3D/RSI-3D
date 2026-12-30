"""Estimate removal costs from training losses and projected image Jacobians."""
import os
import sys
import time
from pathlib import Path

import torch
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import fast_rgb
from ftgspp.utils import Config
from fused_ssim import fused_ssim


def camera_distribution(w2c):
    # Favor interpolation near the center of the rig, with broad support.
    poses = torch.linalg.inv(w2c)
    xyz = poses[:, :3, 3]
    r2 = (xyz - xyz.mean(0)).square().sum(1)
    weights = torch.exp(-5 * r2 / r2.mean().clamp_min(1.e-9))
    return weights / weights.sum()


def interior_views(w2c, count):
    # Give more weight to horizontal interpolation across central gaps.
    poses = torch.linalg.inv(w2c)
    xyz = poses[:, :3, 3]
    axis = torch.linalg.svd(xyz - xyz.mean(0), full_matrices=False).Vh[0]
    loc = xyz - xyz.mean(0)
    loc = loc / loc.square().sum(1).mean().sqrt().clamp_min(1.e-6)
    along = loc @ axis
    side = loc - along[:, None] * axis
    dist = torch.cdist(loc, loc)
    mid = (loc[:, None] + loc[None])*.5
    clearance = torch.cdist(mid.flatten(0, 1), loc).amin(1).view_as(dist)
    centered = (mid@axis).square()
    # Interpolate roughly along the main baseline and prefer larger gaps
    # that have no intervening training camera.
    cost = 85*centered + 23*torch.cdist(side, side).square() + 3*dist.square()
    prob = (clearance**5) * (-cost).exp()
    prob.fill_diagonal_(0.)
    prob = prob + 1.e-12
    index = torch.multinomial(prob.flatten(), count, replacement=True)
    a, b = index//len(xyz), index%len(xyz)
    q = torch.rand((count, 1))*.33 + .335
    blend = torch.zeros(count, len(xyz))
    blend.scatter_add_(1, a[:, None], q)
    blend.scatter_add_(1, b[:, None], 1-q)
    mean = (blend @ poses.flatten(1)).view(-1, 4, 4)
    # Project the blended rotation back to an orthogonal matrix.
    u, _, v = torch.linalg.svd(mean[:,:3,:3])
    mean[:,:3,:3] = u@v
    return torch.linalg.inv(mean), blend


def scores(model, views, times, shape, data=None, correctors=None):
    # Pool the sensitivity of each splat across viewpoints and times.
    n = len(model)
    total = torch.zeros(6, n, device='cuda')
    view, alpha, scale, sh, peak, temporal = total.unbind()
    # A first-order estimate of deleting a splat is opacity times
    # dL/dopacity. Autograd gives dL/dlogit, so cancel the remaining
    # factor (1-opacity) with a floor near saturation.
    inv = (-model.opacities.detach().flatten()).sigmoid().clamp_min(1.e-5).reciprocal()
    for t, w, k, camera, weight in views:
        model.zero_grad(set_to_none=True)
        image, _, aux = fast_rgb(model, times[t], w, k, shape)
        if camera is not None:
            target = data[t, camera].rgb.cuda().float()[None] / 255
            pred = correctors([camera], image)
            x, y = (z.permute(0, 3, 1, 2).contiguous() for z in (pred, target))
            loss = .8 * (pred-target).abs().mean() + .2 * (1-fused_ssim(x, y, padding='valid'))
            loss.backward()
        else:
            # A random projection measures sensitivity even for well-fitted
            # pixels. No RGB observations are needed at interpolated poses.
            image.backward(torch.randn_like(image) * 1.e-6)
        v = aux['means2d'].grad[:, :2].norm(dim=1)
        a = model.opacities.grad.flatten().abs() * inv
        s = model.scales.grad.abs().sum(1)
        c = model.sh_0.grad.reshape(n, 3).abs().sum(1)
        view.add_(v, alpha=weight)
        alpha.add_(a, alpha=weight)
        scale.add_(s, alpha=weight)
        sh.add_(c, alpha=weight)
        # The sum of squares retains short-lived but strong effects.
        # Rescale the alpha and scale terms to screen-gradient units.
        peak.add_((v + 2000*a + 120*s).square(), alpha=weight)
        temporal.add_(model.times.grad.flatten(), alpha=weight)
    peak.sqrt_()
    return total.cpu()


torch.set_num_threads(2)
seed = int(os.environ.get('FTGS_PRUNING_SEED', os.environ.get('FTGS_SOURCE_SEED','6666').removeprefix('seed_')))
torch.manual_seed(seed)
scene = sys.argv[1]
root = Path(__file__).resolve().parents[2]
source = root/'omg4/weights'/scene
output = Path(os.environ['FTGS_RUN_DIR'])/scene
output.mkdir(parents=True, exist_ok=True)
config = Config.load(source/'config.toml')
data = MultiViewData.load_memmap(config.data.memmap_path)
model = Gaussians.load(source/'gaussians.pt').cuda()
correctors = torch.load(source/'color_correctors.pt', weights_only=False).cuda().requires_grad_(False)

started = time.perf_counter()
cameras = list(config.data.train_cameras.into_range())
samples = [data[0, c] for c in cameras]
shape = (samples[0].height, samples[0].width)
w2c = torch.stack([x.w2c for x in samples])
intrinsic = torch.stack([x.intrinsic for x in samples])
times = torch.stack([data[t, cameras[0]].time for t in range(300)]).cuda()
weights = camera_distribution(w2c)
vw, coeff = interior_views(w2c, 1536)
weights = .44 * weights + .56 * coeff.mean(0)
vk = (coeff @ intrinsic.flatten(1)).view(-1, 1, 3, 3).contiguous()
vw = vw[:, None].contiguous()
tw, tk = w2c[:, None].cuda(), intrinsic[:, None].cuda()

# Stagger the sampled times between cameras.
stride = 15
offsets = [(7*j)%stride for j in range(len(cameras))]
p = (weights*len(cameras)*.94 + .06).tolist()
samples = ((t, tw[j], tk[j], c, p[j]) for t in range(300)
           for j, c in enumerate(cameras) if t % stride == offsets[j])
train = scores(model, samples, times, shape, data, correctors)

w, k = vw.cuda(), vk.cuda()
samples = ((i%300, w[i], k[i], None, 1.) for i in range(600))
# For the Jacobian probes, keep opacity gradients resolvable in float32.
# This changes opacity by at most 0.000124 on the probe pass only.
with torch.no_grad():
    logits = model.opacities.clone()
    model.opacities.clamp_(max=9.)
probe = scores(model, samples, times, shape)
with torch.no_grad():
    model.opacities.copy_(logits)
torch.save(dict(view=train[0], temporal=train[5], train=train, probe=probe, vw=vw, vk=vk,
                weights=weights, seconds=time.perf_counter()-started), output/'scores.pt')
