# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Training loop for a single-view, explicit-velocity Gaussian model."""

import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from ftgspp.train.image_ops import configure_image_kernels, TrainingImage
from ftgspp.train.perceptual import AlexPerceptual
from fused_ssim import fused_ssim
from ftgspp.models.fast_rgb import camera_settings
from ftgspp.train.native_fit import GaussianFit
from ftgspp.train.phases import PhaseSamples
from ftgspp.train.state import TrainState
from ftgspp.train.static_prior import initialize_support
from ftgspp.train.training_data import CameraAffines, TrainingImages
from ftgspp.utils.math import scene_extent


@torch.no_grad()
def relocate_fit(fit, threshold):
    gs = fit.gs
    opacity = gs.opacities.sigmoid().flatten()
    dead = (opacity <= threshold).nonzero().flatten()
    if not len(dead):
        fit.state.zero_()
        return 0
    alive = (opacity > threshold).nonzero().flatten()
    if not len(alive):
        fit.state.zero_()
        return 0
    gradient = fit.state.grad2d_acc()
    weights = opacity / opacity.sum().clamp_min(1e-30) + gradient / gradient.sum().clamp_min(1e-30)
    src = alive[torch.multinomial(weights[alive], len(dead), replacement=True)]
    unique, counts = src.unique(return_counts=True)
    error = fit.lib.split_gaussians(len(unique), unique.data_ptr(), counts.data_ptr(),
                                    gs.opacities.data_ptr(), gs.scales.data_ptr(), threshold,
                                    fit.stream)
    if error:
        raise RuntimeError(f"Relocation launch failed ({error})")
    for param, m, v in zip(fit.params, fit.first, fit.second):
        param[dead] = param[src]
        m[unique] = 0
        v[unique] = 0
    fit.state.zero_()
    return len(dead)


class Cameras:
    def __init__(self, data):
        self.view = data.w2c.as_subclass(torch.Tensor)
        self.intr = data.intrinsic.as_subclass(torch.Tensor)
        self.fixed = (torch.equal(self.view, self.view[:1].expand_as(self.view))
                      and torch.equal(self.intr, self.intr[:1].expand_as(self.intr)))
        self.view, self.intr = self.view.cuda(), self.intr.cuda()
        self.height, self.width = data.height, data.width
        self.cache = {}

    def settings(self, frame, cam, degree, scale):
        key = (0 if self.fixed else frame, cam, scale)
        if key not in self.cache:
            k = self.intr[frame, cam].clone()
            k[:2] /= scale
            shape = (self.height // scale, self.width // scale)
            self.cache[key] = camera_settings(self.view[frame, cam], k, shape, 0)
        return self.cache[key]._replace(sh_degree=degree)


def explicit_fit(gs, output_correctors, train_set, iterations, lrs, lr_schedules,
                 loss_weights, relocation_threshold, run_path, logger):
    max_steps = 24100
    steps = min(iterations, max_steps)
    stop_relocation = 23500
    seed = int(os.environ.get("FTGSPP_SEED", "42"))
    views = random.Random(seed)
    frames = train_set.num_frames
    cameras = Cameras(train_set)
    camera_ids = [list(map(int, train_set[i].camera)) for i in range(train_set.num_frames)]
    times = train_set.time.as_subclass(torch.Tensor).reshape(train_set.num_frames, train_set.num_cameras).tolist()
    state = TrainState.new(len(gs))
    fit = GaussianFit(gs, lrs, lr_schedules, loss_weights, scene_extent(train_set[0].w2c), 27600, state)
    configure_image_kernels(fit.lib)
    affines = CameraAffines(output_correctors) if output_correctors is not None else None
    if affines is not None:
        color_optim = torch.optim.Adam(affines.parameters(), lr=lrs["color_correctors"],
                                       eps=1e-15, fused=True)
    perceptual = None
    if loss_weights["lpips"] > 0:
        perceptual = AlexPerceptual(fit.lib,fit.stream)
    ncam = train_set.num_cameras
    stride = max(1, round(ncam * .61803398875))
    while math.gcd(stride, ncam) != 1:
        stride -= 1
    from ftgspp.train.prefetch import PrefetchedViews
    strata = min(20,frames)
    plan = []
    for i in range(steps):
        sweep, slot = divmod(i,ncam)
        cam = (stride*slot+sweep)%ncam
        bin_id = (sweep+cam*7)%strata
        frame = views.randrange(bin_id*frames//strata,(bin_id+1)*frames//strata)
        plan.append((frame,cam))
    images = PrefetchedViews(train_set.rgb,plan)
    average = os.environ.get("FTGS_TAIL_AVERAGE") == "1"
    tail_sum = None
    tail_count = 0
    loss_log = []
    phases = PhaseSamples()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for it in range(steps):
        step = it + 1
        phases.begin(step)
        frame,cam,rgb = images.get()
        sweep=it//ncam
        scale = 2 if it < 1250 and min(cameras.height,cameras.width) >= 128 else 1
        degree = min(it // 850, gs.sh_degree)
        settings = cameras.settings(frame, cam, degree, scale)
        phases.mark("sample_and_transfer")
        raw = fit.forward(times[frame][cam], settings).requires_grad_()
        phases.mark("gaussians_and_raster_forward")
        affine = fit.empty
        if affines is not None and it > 2350:
            affine = affines.offset[camera_ids[frame][cam]]
            if affines.reference is not None:
                affine = affine - affines.offset[affines.reference].mean(0)
        pred,gt = TrainingImage.apply(raw,affine,rgb,scale,fit.lib,fit.stream)
        images.release()
        residual = pred - gt
        l1 = residual.abs().mean()
        rmse = (residual.square().mean()+1e-8).sqrt()
        loss = .77 * l1 + .075 * rmse + .22 * (1 - fused_ssim(pred, gt, padding="valid"))
        phases.mark("color_l1_ssim")
        if perceptual is not None and it % 2 == 0:
            perceptual_loss = perceptual(pred,gt)
            loss = loss + 2.15 * loss_weights["lpips"] * perceptual_loss
        phases.mark("lpips_forward")
        if affines is not None:
            loss = loss + loss_weights["color_correctors"] * affines.regularize()
        loss.backward()
        phases.mark("loss_backward")
        # Typical initial gate logits saturate their sigmoid. Give the learned
        # support parameters a larger step while fitting the initial geometry.
        fit.rates.lr[7] = fit.lrs[7] * (1 + 1.8*max(0.,1-it/1400))
        fit.step(raw.grad, step, it < stop_relocation)
        if affines is not None:
            color_optim.step()
            color_optim.zero_grad(set_to_none=True)
        phases.mark("raster_backward_and_update")
        if it % 100 == 0 and 500 < it < stop_relocation:
            relocated = relocate_fit(fit, relocation_threshold)
            logger.debug("Relocated %d Gaussians", relocated)
        if average and it >= 23550 and step % 65 == 0:
            parameters = list(gs.parameters()) + ([] if affines is None else list(affines.parameters()))
            with torch.no_grad():
                if tail_sum is None:
                    tail_sum = [p.detach().clone() for p in parameters]
                else:
                    torch._foreach_add_(tail_sum, parameters)
                tail_count += 1
        phases.mark("relocation_and_average")
        if step == 1 or step % 250 == 0:
            loss_log.append((step, float(loss.detach())))
            logger.info("step=%d loss=%.6f", step, loss_log[-1][1])
    torch.cuda.synchronize()
    images.worker.join()
    elapsed = time.perf_counter() - start
    print(f"Packed {fit.packed_steps}/{steps} steps, mean active {fit.packed_points/max(1,fit.packed_steps):.0f}",flush=True)
    phase_path = run_path / "phases.json"
    phases.save(phase_path)
    if phase_path.exists():
        summary = json.loads(phase_path.read_text())["summary"]
        print("Mean phase times (ms)", {k: round(v["mean_ms"], 3) for k,v in summary.items()},
              flush=True)
    (run_path / "timing.json").write_text(json.dumps(dict(seconds=elapsed, steps=steps,
                     ms_per_step=elapsed * 1000/steps, loss=loss_log)))
    if tail_count:
        with torch.no_grad():
            for p, summed in zip(parameters, tail_sum):
                p.copy_(summed.div_(tail_count))
    if affines is not None:
        affines.export(output_correctors)
        from ftgspp.train.color_gauge import canonicalize_exposure
        admitted = sorted({cam for row in camera_ids for cam in row})
        gain = canonicalize_exposure(gs,output_correctors,admitted)
        if gain is not None:
            logger.info("Canonical exposure gains %s",gain.tolist())
    return gs
