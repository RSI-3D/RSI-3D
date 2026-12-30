#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser, Namespace
from pathlib import Path
import math
import random
import sys
import time

import torch
from native import Renderer, Schedule, make_cameras, subsample
from arguments import ModelParams, PipelineParams, OptimizationParams
from scene import GaussianModel
from scene.training_views import load_training
from utils.general_utils import safe_state, build_rotation


def log(message):
    print(message, file=sys.stderr, flush=True)


def bias(t):
    return math.sqrt(1 - 0.999**t) / (1 - 0.9**t)


def reindex(engine, ids, original):
    """Transfer optimizer moments only for the surviving parents."""
    def select(arrays, clear):
        output = []
        for i, x in enumerate(arrays):
            axis = 1 if i == 4 else 0
            y = x.index_select(axis, ids)
            if clear and ids.numel() > original:
                y.narrow(axis, original, ids.numel()-original).zero_()
            output.append(y)
        return output
    engine.params = select(engine.params, False)
    engine.state = [select(s, True) for s in engine.state]
    engine.set_data()


def spatial_order(positions, radius):
    # Compress distant points continuously so nearby Gaussians tend to
    # occupy the same memory transactions even outside the camera hull.
    p = positions[:, :3] - positions[:, :3].mean(0)
    v = ((p/(p.abs() + radius) + 1) * 511.5).int()

    def spread(n):
        n = (n | (n << 16)) & 0x030000FF
        n = (n | (n << 8)) & 0x0300F00F
        n = (n | (n << 4)) & 0x030C30C3
        return (n | (n << 2)) & 0x09249249
    x, y, z = spread(v).unbind(1)
    return (x | (y << 1) | (z << 2)).argsort()


def refine(engine, opt, radius, reset, reorder, coarse, iteration):
    pos, scale, quat, _, _ = engine.params
    grad, abs_grad, count, hits = engine.stats.T
    # Focus early refinement on broad errors and relax the minimum
    # coverage as training brings finer details into view.
    min_hits = 1.72 + 2.7 * max(0., 1. - iteration/4200)
    good = (hits >= min_hits * 120 * (.28 if coarse else 1.)) & (count > 0)
    small = scale[:, :3].amax(1) <= math.log(opt.dense * radius)
    # Reserve the early splits for large gradients.
    scale_grad = 1. + 0.04 * max(0., 1.-iteration/3960)
    clone = good & small & (grad >= opt.grad_thresh * scale_grad * count)
    split = good & ~small & (abs_grad >= opt.grad_abs_thresh * scale_grad * count)
    # Retire splats which failed to regain opacity after a reset.
    logit_floor = (-3.1 if iteration<2500 else -2.70) if reset else -5.5
    # Use accumulated observations as evidence before pruning points
    # that may have had few opportunities to recover after a reset.
    cutoff = logit_floor - .6*(count < 10).float() if reset else logit_floor
    keep = (pos[:, 3] > cutoff) & ~split
    original, copies, parents = [x.nonzero().flatten() for x in (keep, clone, split)]
    indices = torch.cat((original, copies, parents, parents))
    n, m = original.numel(), parents.numel()
    if reorder:
        # Reorder only the surviving block so children stay at the end.
        ids = indices[:n]
        indices[:n] = ids[spatial_order(pos[ids], radius)]
    reindex(engine, indices, n)
    if m:
        # Split symmetrically along the longest principal axis. Keep both
        # daughters near the parent's surface and conserve its centroid.
        logs = scale[parents, :3]
        axis = logs.argmax(1)
        direction = torch.nn.functional.one_hot(axis, 3).float()
        offsets = .66 * logs.exp() * direction
        delta = torch.bmm(build_rotation(quat[parents]), offsets.unsqueeze(-1)).squeeze(-1)
        engine.params[0][-2*m:-m, :3].add_(delta)
        engine.params[0][-m:, :3].sub_(delta)
        shrink = .17 + .4 * direction
        engine.params[1][-2*m:-m, :3].sub_(shrink)
        engine.params[1][-m:, :3].sub_(shrink)
    engine.params[0][:, 3].clamp_(max=math.log(1/99) if reset else math.log(4))
    for s in engine.state:
        s[0][:, 3].zero_()


@torch.no_grad()
def training(dataset, opt):
    start = time.perf_counter()
    output = Path(dataset.model_path)
    output.mkdir(exist_ok=True, parents=True)
    (output / 'cfg_args').write_text(str(Namespace(**vars(dataset))))
    pc = GaussianModel(dataset.sh_degree)
    views = load_training(dataset, pc)
    fit = Renderer(pc, views, dataset.white_background)
    fit.align(spatial_order(fit.params[0], pc.spatial_lr_scale).int())
    log(f"Loaded {len(views)} training cameras in {time.perf_counter()-start:.2f}s, "
        f"shape {views[0].image.shape}, {fit.n} points, radius {pc.spatial_lr_scale:.3f}")
    # Downsample every training view for the first pass over the geometry.
    # Keep the angular field of view unchanged at every resolution.
    reduced = make_cameras([
        view._replace(image=torch.nn.functional.avg_pool2d(view.image, 2, 2))
        if view.image.size(1)%2 == view.image.size(2)%2 == 0 else
        view._replace(image=torch.nn.functional.interpolate(
            view.image[None], (view.image.size(1)//2, view.image.size(2)//2),
            mode="bilinear", align_corners=False)[0]) for view in views])
    # Subsample at full optical resolution for the middle stage. Moving
    # between phases covers every pixel while using one quarter per image.
    phases = [subsample(fit.cameras, dx, dy) for dy in range(2) for dx in range(2)]
    # Estimate bounded per-view offsets from robust, opaque pixel samples.
    # Center the RGB offsets and gain each epoch to retain the input color space.
    offsets = torch.zeros((len(views), 4), device='cuda')
    for cameras in [fit.cameras, reduced, *phases]:
        for i, c in enumerate(cameras):
            c.offset = offsets.data_ptr() + 16*i
    steps = max(len(views), min(9420, opt.iterations))
    order = []
    opacity_age = 0
    sh_age = 0
    overlaps = 0
    mean = None
    for it in range(1, steps+1):
        if not order:
            order = list(range(len(views)))
            random.shuffle(order)
            offsets.sub_(offsets.mean(0))
        coarse = it <= 1320
        strided = not coarse and (it<=5640 or
                                   (it<=7920 and it%9!=0) or
                                   (7920<it<=9140 and it%6!=0))
        fraction = it/steps
        decay = min(1., 0.1 + (1.-fraction)*4.0)
        poslr = .76 * pc.spatial_lr_scale * opt.position_lr_init * (
            opt.position_lr_final/opt.position_lr_init)**(fraction*(.68+.32*fraction**5))
        degree = min((it>=480)+(it>=1440)+(it>=3240), dataset.sh_degree)
        sh_lr = 0.
        if degree and it%60 == 0:
            sh_age += 1
            sh_lr = opt.highfeature_lr/5.45*bias(sh_age)*decay
        opacity_age += 1
        corr = bias(it)
        # Tighten footprint bounds early when large splats are common.
        coverage = (opt.mult if strided else .15 + .85 * opt.mult)
        coverage *= .66 + .34*min(1., fraction*1.17)
        # Increase pressure on high residuals as the predicted geometry
        # stabilizes and the view-dependent correction converges.
        polish = max(0., (fraction-.82)/.18)
        dssim = opt.lambda_dssim * (1.33 - .15 * polish)
        l2 = 1.27 if it <= 6240 else 7. + 6.*polish
        sched = Schedule(poslr*corr, 1.56*opt.scaling_lr*corr*decay,
                         1.65*opt.rotation_lr*corr*decay, 1.58*opt.opacity_lr*bias(opacity_age)*decay,
                         1.55*opt.lowfeature_lr*corr*decay, sh_lr, dssim,
                         coverage, degree, it, 1/pc.spatial_lr_scale)
        if strided:
            cameras = phases[(it*3 + it//8) % 4]
        else:
            cameras = reduced if coarse else fit.cameras
        camera = cameras[order.pop()]
        overlaps += fit.step(camera, sched, l2=l2, threshold=opt.loss_thresh*2.1)
        if 300 < it <= 6240 and it % 120 == 0:
            refine(fit, opt, pc.spatial_lr_scale, it in (1560, 3120, 4680), it % 720 == 0, coarse, it)
            opacity_age = 0
        if it == 6960:
            # Remove weak or unobserved elements before fine-tuning.
            score = fit.stats[:, 1]
            opacity = fit.params[0][:, 3]
            rare = fit.stats[:, 2] < 60
            keep = ((opacity > torch.where(rare, -3.1, -2.48)) &
                    (score>torch.where(rare, .00065, .0018))).nonzero().flatten()
            keep = keep[spatial_order(fit.params[0][keep], pc.spatial_lr_scale)]
            reindex(fit, keep, keep.numel())
        if steps-it < 288 and (steps-it)%36 == 0:
            # Smooth the late stochastic updates with a short running mean.
            if mean is None:
                mean = [p.clone() for p in fit.params]
                samples = 1
            else:
                samples += 1
                for a, x in zip(mean, fit.params):
                    a.lerp_(x, 1/samples)
        if it % 1000 == 0:
            torch.cuda.synchronize()
            log(f"{it} steps, {fit.n} points, {overlaps//1000} pairs, {time.perf_counter()-start:.2f}s")
            overlaps = 0
    if mean is not None:
        fit.params = mean
    fit.export(pc, output / 'point_cloud' / f'iteration_{opt.iterations}' / 'point_cloud.ply')
    log(f"Exported in {time.perf_counter()-start:.2f}s")


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--websockets", action='store_true', default=False)
    parser.add_argument("--benchmark_dir", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    training(lp.extract(args), op.extract(args))
