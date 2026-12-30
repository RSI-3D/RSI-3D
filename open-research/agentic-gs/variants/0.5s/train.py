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

import math
import random
import sys
import time

import torch
from optics import linear, quartic, pedestal, curve, learn_lens
from native import Renderer, Schedule


sep = 1.055
shrink = 0.519
other = 0.07196
fit_until = 0.444
revisit_cost = 0.277
revisit_history = 0.0
revisit_ceiling = 0.060
trim = 0.069
trim_time = 0.676
trim_detail = 0.040
trim_power = 0.62
trim_grad = 0.87
trim_prior = 1.0
smooth_l1 = 0.004
ss_contrast = 0.0301
ss_level = 0.0273
metric_start = 0.2882
reg_slope = -0.2227
chroma_grad = -0.565
focus = 0.097
exposure_update = 652
exposure_rate = 0.625
beta1 = 0.3988
inherit = 0
pos_momentum = 0.83
wide_rate = 0.9613
size_rate = 651.4
near_rate = 0.5435
rot_power = -0.1273
end_offset = 0.05926
pos_shape = 1.825
pos_ramp = 0.5543
alpha_ramp = -0.228
color_sh = 0.0
color_start = 0.479
harmonic_decay = 0.0
higher_rate = 0.9467
perceptual_luma = 0.13
occlude = 0.123
depth_guard = 1.043
depth_grid = 1
depth_period = 13
depth_start = 0.11
depth_radius = 4.0
depth_max = 7.0
min_transmit = 0.0033
transmit_ramp = 0.76
cull_alpha = 0.030
cull_size = 0.023
min_alpha = 0.0039215686
unpremultiply = 1
skip_grad = 0.042
grad_gate = 0.057
centering = 1.0
sh_decay = 1.0
angular_power = 0.87
angular_target = 0.44
angular_floor = 0.353
angular_limit = 1.24
angular_degree = 0.073
angular_timing = 0.0
radius_limit = 0.1273
radius_decay = 0.034
area_limit = 0.0
radius_begin = 0.0
radius_end = 1.0
relative_radius = 0.0
max_stretch = 0.0
verbose = 0
seed_voxel = 3.4
repeat_weight = 0.155
seed_contrast = 0.0
seed_trust = 0.0
match_loss = 1.0
match_support = 1.0
anchor_penalty = 0.27
candidate_floor = 0.014
seed_mixing = 0.35
target_tone = 0.0
sky = 20400
sky_radius = 12.8
sky_size = 0.87
sky_floor = 0.16
sky_alpha = -1.31
mass_power = 0.0
voxel_lod = 1.0
voxel_base = 0.0
candidate_temp = 1.285
seed_loose = 0.950
seed_confidence = 1.186
seed_agreement = 0.025
distribution_weight = 0.48
distant_weight = 0.26
sky_deviation = 0.0
sky_edge = 0.0
sky_light = 0.0
axis_power = 0.658
axis_norm = 0.93
axis_end = 0.501
depth_move = 1.0
lookahead = 0.238
look_shape = 1.0
look_alpha = 1.0
look_dc = 1.0
look_pos = 1.0
warm_eps = 0.0
color_rate = 0.0
relative_scale = 0.2042
transparency = -0.17
alpha_ceil = 2.592
alpha_factor = 0.204
shape_factor = -0.08932
split_fade = -0.068
width_fade = 0.0
alpha_fade = 0.0
prune_fade = 0.1154
size_fade = 0.0
split_rms = 1.50
edges = 0.593
edge_l2 = 3.07
ss_power = 0.0
texture_begin = 0.0702
cal_gain = 0.80
cal_offset = -0.017
light_back = 1
device_counts = 2.65
batch_steps = 10
pose_samples = 35
pose_history = 11
adapt = 0.148
align = 0.94
thin = 1.04
adjust = 0.805
texture_power = 1.22
support_power = 0.735
seed_bias = 0.00025
seed_thin = 0.49
detail_power = 1.115
area_power = 0.498
density_power = 0.387
visibility_power = 0.56
growth_rate = 0.60
texture_growth = 0.122
growth_threshold = 4800.0
growth_max = 1.34
growth_min = 1.0
mass_cap = 1230000
mono = 1
stride = 2
coarse_stride = 1
stride_end = 0.70
from optics import filter_var, alpha_filter

compensation_start = 0.0
coarse_filter = 0.265
coarse_factor = 0.1891
ramp_var = -0.014
sharpness = 0.945
degree2 = 0.305
degree3 = 1.1
coarse_end = 0.1568
beta = 0.9821
travel = 0.6766
local_lr = 0.64
sparse = 0
importance = 2
smallest = 392160
opacity_bias = 0.4268
radius_bias = 0.116
abs_mix = -0.6377
min_support = 2.0
stat_offset = 7.18
penalty = 0.0
contract = 0.09485
contract_late = 0.01336
contract_end = 0.5509
hits_power = 0.55
cancellation = 2.85
view_bias = 1.28
mass_floor = 0.2926
grad_floor = 0.000664
opacity_floor = -2.244
reset_opacity = 1
smooth_growth = 0.992
shrink_alpha = 0.703
adaptive_lr = 0.2099
footprint = 0.018
footprint_start = 0.18
footprint_limit = 0.706
coverage_begin = 0.121
coverage_end = 0.521
early_l2 = 3.22
polish = 0.492
alpha_decay = 1.7
pos_decay = 2.657
decay_rate = 2.718
full_start = 1.0

reorder = 1
seeds = 265000
spacing = 5
seed_size = 1.764
seed_logit = -1.39
rounds = 2
initial = -1.44
budget = 660000
growth = 0.48
lr_dc = 0.0092
lr_scale = 0.0317
lr_pos = 0.0001054
lr_quat = 0.005674
lr_alpha = 0.1323
lr_sh = 0.008028
sh_int = 18
reg = 0.42
late = 16.3
refine_until = 0.469
cycles = 6
full = 7


def log(message):
    if verbose:
        print(message, file=sys.stderr, flush=True)


def bias(t):
    return math.sqrt(1 - 0.999**t) / (1 - 0.9**t)


def spatial_order(positions, radius):
    # Compress distant points continuously so nearby Gaussians tend to
    # occupy the same memory transactions even outside the camera hull.
    p = positions[:, :3] - positions[:, :3].mean(0)
    v = ((p / (p.abs() + radius) + 1) * 511.5).int()

    def spread(n):
        n = (n | (n << 16)) & 0x030000FF
        n = (n | (n << 8)) & 0x0300F00F
        n = (n | (n << 4)) & 0x030C30C3
        return (n | (n << 2)) & 0x09249249

    x, y, z = spread(v).unbind(1)
    return (x | (y << 1) | (z << 2)).argsort()


def detail_budget(cameras, count):
    # A robust estimate of detail at the scale of a typical new splat.
    # Dense input clouds also tend to have higher projection cost per view.
    line = torch.stack([c.target[1, ::6, ::2] for c in cameras[:20]]).float()
    detail = (line[:, :, 1:] - line[:, :, :-1]).abs().clamp_max_(0.16).mean().item()
    area = cameras[0].width * cameras[0].height
    factor = (
        (area / 420000) ** area_power
        * (detail / 0.042) ** detail_power
        * (120000 / count) ** density_power
    )
    # When the initial sampling demand is modest, favor a few more
    # updates over a larger Gaussian set. Preserve detail for scenes
    # already approaching the cap. The same scale sets stereo density.
    demand = budget * factor
    load = min(1.0, max(0.0, (demand / mass_cap - 0.47) / 0.35))
    goal = int(max(smallest, min(mass_cap, demand * (0.86 + 0.14 * load))))
    samples = max(75000, int(goal * (seeds / budget)))
    log(f"detail {detail:.5f} factor {factor:.3f} budget {goal} seeds {samples}")
    return goal, samples, detail, area


def refine(engine, radius, coarse, degree, pulse, goal):
    from native import copy_model, rank_model, choose

    phase = 2.0 * pulse / max(1.0, cycles - 1.0) - 1.0
    score = rank_model(
        engine,
        hits_power,
        view_bias,
        stat_offset,
        abs_mix,
        opacity_bias,
        radius_bias + phase * size_fade,
        min_support,
        grad_floor,
        opacity_floor + prune_fade * phase,
        mass_floor,
        4.0 if coarse else 1.0,
        cancellation * (1.0 - 0.45 * phase),
    )
    if smooth_growth:
        remaining = cycles - pulse
        delta = goal - engine.n
        k = min(int(engine.n * growth), max(0, int(delta / (remaining**smooth_growth))))
    else:
        k = min(max(0, goal - engine.n), int(growth * engine.n))
    indices, parents = choose(score, engine.n, k)
    bands = 0 if degree == 0 else (3 if degree <= 2 else 6)
    copy_model(
        engine,
        indices,
        parents,
        (inherit << 1) | reset_opacity,
        bands,
        sep + phase * split_fade,
        shrink + phase * width_fade,
        other,
        alpha_ceil,
        alpha_factor,
        shape_factor,
        split_rms,
    )
    if shrink_alpha:
        engine.params[0][engine.n - 2 * parents :, 3].sub_(shrink_alpha + phase * alpha_fade)
    if reorder and pulse in (0, cycles - 1):
        copy_model(engine, spatial_order(engine.params[0], radius), bands=bands)


@torch.no_grad()
def training(ctx):
    start = ctx.start
    pc, views, fit = ctx.pc, ctx.views, ctx.engine
    reduced, phases, offsets = ctx.reduced, ctx.phases, ctx.offsets
    fit.__class__ = Renderer
    # Use shared luminance and learn chromatic variation after splitting.
    assert mono and align
    assert degree3 >= 1 and not color_sh
    radius = pc.spatial_lr_scale
    fit.params[0][:, 3].fill_(initial)
    goal, samples, detail, area = detail_budget(reduced, fit.n)
    anchors = fit.n
    strength = 1.0
    if seeds:
        from native import add_stereo

        # Repeated points are most costly in regions with high detail,
        # where a limited number of initial points has to capture many edges.
        textured = min(1.0, max(0.0, (detail - 0.022) / 0.027))
        spacing_factor = 1.0 - distribution_weight * (1.0 - textured)
        sky_min = sky_floor + distant_weight * (1.0 - textured)
        extra = add_stereo(
            fit,
            reduced,
            radius,
            samples,
            spacing,
            seed_size,
            seed_logit,
            rounds,
            texture_power,
            support_power,
            seed_bias,
            seed_thin,
            (sky, sky_radius, sky_size, sky_min, sky_alpha, sky_deviation, sky_edge, sky_light),
            (linear, quartic, pedestal) if learn_lens else None,
            (
                seed_voxel * spacing_factor,
                repeat_weight,
                seed_contrast,
                seed_trust,
                match_loss,
                match_support,
                anchor_penalty,
                candidate_floor,
                seed_mixing,
                target_tone,
                cal_gain,
                cal_offset,
                mass_power,
                voxel_lod,
                voxel_base,
                candidate_temp,
                seed_loose,
                seed_confidence,
                seed_agreement,
            ),
        )
        if learn_lens:
            observed = fit.calibration[0].item()
            strength = max(0.0, min(0.85, observed * cal_gain + cal_offset))
            log(f"radial response {observed:.4f}, using {strength:.4f}")
        torch.cuda.synchronize()
        log(f"stereo +{extra} in {time.perf_counter() - start:.4f}s")
    from native import fit_geometry

    order = spatial_order(fit.params[0], radius).int()
    fit_geometry(fit, order, anchors, adapt, align, thin, adjust)
    torch.cuda.synchronize()
    bins = torch.empty((fit.tiles, 4096), device="cuda", dtype=torch.int64)
    failures = {}
    if device_counts:
        # In this mode a tile overflow discards that step before the optimizer.
        # Route the camera to the synchronous path on its next visit.
        status = torch.zeros(len(views), device="cuda", dtype=torch.int)
        fit.reserve(max(fit.work.capacity, int(device_counts * goal) + 550000))
    limit_time = fit_until
    if occlude:
        pitch = ((max(c.width for c in phases[0]) + 7) // 8) * (1 << depth_grid)
        cells = pitch * ((max(c.height for c in phases[0]) + 7) // 8) * (4 if depth_grid == 2 else 2)
        zbuf = torch.full((len(views), cells), 1.0e8, device="cuda")
    import response

    field = None
    if response.START < 1.0:
        field = fit.field = response.Fit(fit, radius)
    warmup = time.perf_counter() - start
    order = []
    if pose_samples:
        from native import diverse_order

        poses = (type(reduced[0]) * len(views))(*reduced)
    visits = [0] * len(views)
    cycle_rng = random.Random(718)
    permutations = [cycle_rng.sample(range(4), 4) for c in views]
    fraction = trim * min(1.0, (detail / trim_detail) ** trim_power)
    pruning = fraction > 0
    sh_age = 0
    angular = 1.0
    final_degree = degree3
    start_degree = degree2
    it = 0
    epoch = 0
    pulse = 0
    last = 0
    pairs = 0
    last_check = warmup
    delivery = limit_time
    later = None
    end_split = None
    latest = [0] * len(views)
    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= limit_time:
            break
        # A long interruption can otherwise trigger two subdivisions
        # in adjacent steps. Compress the remaining schedule when a
        # batch stalls, without extending the delivery deadline.
        gap = elapsed - last_check
        if gap > 0.012:
            warmup += gap - 0.006
        last_check = elapsed
        f = (elapsed - warmup) / (limit_time + 0.002 - warmup)
        # Estimate a forward-only cycle from the observed cost after
        # refinement. Compress the LR tail continuously into the remaining
        # geometry budget, then refresh the oldest view bases first.
        if revisit_cost and field is not None:
            if later is None and f > 0.705 and end_split and it - last > 32:
                cost = (elapsed - end_split) / (it - last)
                limit_time -= min(revisit_ceiling, revisit_cost * cost * len(views))
                later = (elapsed, f)
            if later is not None:
                f = later[1] + (1.0 - later[1]) * (elapsed - later[0]) / max(
                    0.001, limit_time - later[0]
                )
        it += 1
        if not order:
            order = list(range(len(views)))
            random.shuffle(order)
            if pose_samples:
                order = diverse_order(poses, radius, order, pose_samples, pose_history)
            offsets.sub_(offsets.mean(0) * centering)
            if device_counts and epoch:
                failures = {i: v for i, v in enumerate(status.tolist()) if v}
            epoch += 1
        coarse = f < coarse_end
        strided = not coarse and (f < full_start or it % full != 0)
        decay = min(1.0, end_offset + (1.0 - f) * decay_rate)
        poslr = radius * lr_pos * math.exp(-pos_decay * f**pos_shape)
        degree = 0 if f < start_degree else (2 if f < final_degree else 3)
        sh_lr = 0.0
        if degree and it % sh_int == 0 and sh_age < 120 * (f - start_degree):
            sh_age += 1
            sh_lr = lr_sh * angular * bias(sh_age) * decay**sh_decay
        corr = math.sqrt(1 - beta**it) / (1 - beta1**it)
        duration = it - last if reset_opacity else it
        op_corr = math.sqrt(1 - beta**duration) / (1 - beta1**duration)
        if adaptive_lr:
            speed = min(2.0, max(0.5, (elapsed - warmup) * 2150 / it))
            corr *= speed**adaptive_lr
            op_corr *= speed**adaptive_lr
        coverage = coverage_begin + (coverage_end - coverage_begin) * f
        if footprint:
            # In sparse or smooth regions broad, low-contrast kernels
            # still influence many pixels. Train with less truncation there.
            demand = (0.041 - detail) / 0.018
            demand = min(1.0, max(-1.0, demand))
            coverage = max(
                0.086, min(footprint_limit, coverage + footprint * demand * (f + footprint_start))
            )
        dssim = reg
        l2 = early_l2 if f < polish else late
        lattice = 1
        if coarse:
            lattice = coarse_stride
        if strided and f < stride_end and stride > 2:
            lattice = stride
        phase = (it * 7 + it // 13) % (lattice * lattice)
        sched = Schedule(
            poslr * corr,
            lr_scale * corr * decay,
            lr_quat * corr * decay,
            lr_alpha * op_corr * decay**alpha_decay,
            lr_dc * corr * decay,
            sh_lr,
            dssim,
            coverage,
            degree,
            it,
            1 / radius,
            lattice,
            phase,
            mono,
            filter_var,
            sharpness,
            beta,
            travel,
            local_lr,
            penalty,
            importance,
            sparse,
        )
        if pulse >= cycles and light_back:
            sched.importance = -2 if pruning else -1
        if coarse:
            sched.filter_var = coarse_filter
            sched.compensation = coarse_factor
        else:
            sched.compensation = alpha_filter if f >= compensation_start else 0.0
            sched.filter_var = filter_var + ramp_var * (1 - f)
        sched.curve = curve
        sched.relative_scale = relative_scale
        sched.transparency = transparency
        sched.axis_power = axis_power if f < axis_end else 0.0
        sched.axis_norm = axis_norm
        sched.depth_move = depth_move - 1.0
        sched.look_pos = lookahead * look_pos
        sched.look_shape = lookahead * look_shape
        sched.look_dc = lookahead * look_dc
        sched.look_alpha = lookahead * look_alpha
        sched.epsilon = warm_eps * (1.0e-9 * (1 - f))
        sched.color_rate = color_rate
        if radius_begin <= f < radius_end:
            sched.radius_limit = radius_limit
            sched.area_limit = area_limit
            sched.radius_decay = radius_decay
            sched.max_stretch = max_stretch
            sched.relative_radius = relative_radius
        sched.skip_grad = skip_grad
        sched.grad_gate = grad_gate
        sched.contract = contract if f < contract_end else contract_late
        sched.cull_alpha = cull_alpha
        sched.cull_size = cull_size
        # Cover faint tails while estimating geometry. As the
        # footprint expands, terminate nearly opaque rays sooner.
        sched.tstop = min_transmit * math.exp((2.0 * f - 1.0) * transmit_ramp)
        sched.astop = min_alpha
        sched.unpremultiply = unpremultiply
        sched.chroma_sh = color_sh if pulse == cycles and f > color_start else 0.0
        sched.upper = higher_rate
        sched.regularize = harmonic_decay
        sched.luma = perceptual_luma
        sched.beta1 = beta1
        sched.position *= 1.0 - pos_ramp * max(0.0, 1.0 - f * 6.0)
        sched.opacity *= 1.0 - alpha_ramp * max(0.0, 1.0 - f * 6.0)
        sched.pos_momentum = pos_momentum
        sched.wide_rate = wide_rate
        sched.size_rate = size_rate
        sched.near_rate = near_rate
        sched.rot_power = rot_power
        sched.smooth = smooth_l1
        sched.sscontrast = ss_contrast
        sched.sslevel = ss_level
        # Update exposure on alternating steps after the first passes.
        sched.expstart = exposure_update if it % 2 == 0 else it
        sched.exprate = exposure_rate
        if f >= texture_begin:
            sched.edges = edges
            sched.edge_l2 = edge_l2
            sched.ss_power = ss_power
        if f > metric_start:
            sched.dssim += reg_slope * (f - 0.5)
            sched.chroma = chroma_grad
            sched.focus = focus
        sched.linear, sched.quartic, sched.pedestal = strength * linear, strength * quartic, pedestal
        sched.bins = bins.data_ptr()
        i = order.pop()
        latest[i] = it
        if strided and lattice == 1:
            # Each camera visits all four pixel offsets exactly once
            # per cycle, in an independently shuffled order.
            pick = permutations[i][visits[i] % 4]
            visits[i] += 1
            cameras = phases[pick]
        else:
            cameras = reduced if coarse else fit.cameras
        camera = cameras[i]
        if occlude and strided and lattice == 1 and f > depth_start:
            sched.zbuf = zbuf.data_ptr() + i * cells * 4
            sched.pitch = pitch
            sched.depth_grid = depth_grid
            sched.occlude = occlude
            # Refresh without culling periodically, including cameras which
            # were occluded by early, less accurate surfaces.
            sched.guard = 0.0 if (epoch + i) % depth_period == 0 else depth_guard
            sched.depth_radius = depth_radius
            sched.depth_max = depth_max
        if (
            device_counts
            and sched.bins
            and (coarse or strided)
            and (i not in failures or limit_time - elapsed < 0.022)
        ):
            sched.failed = status.data_ptr() + 4 * i
        pairs += fit.step(camera, sched, l2=l2, threshold=0.17)
        if field is not None and strided and f >= response.START:
            field.add(i, camera, sched)
        # Replenish the gradient statistics before another refinement
        # even if a slow batch crossed several time boundaries.
        if (
            pulse < cycles
            and f >= (refine_until / cycles) * (pulse + 1)
            and it - last >= min(48, max(2, it * 0.32 / (pulse + 1)))
        ):
            if not pulse and visibility_power:
                visibility = fit.stats[:, 2].mean().item() / it
                # Sparse visibility gives fewer independent observations
                # per splat. Adapt the rate of directional appearance learning.
                angular = max(
                    angular_floor, min(angular_limit, (visibility / angular_target) ** angular_power)
                )
                final_degree = degree3 + (1.0 - angular) * angular_degree
                start_degree = degree2 + (1.0 - angular) * angular_timing
                scale = max(0.76, min(1.135, (0.48 / max(0.02, visibility)) ** visibility_power))
                goal = min(mass_cap, max(smallest, int(goal * scale)))
                # Preserve more small surfaces in finely textured regions.
                # Keep the initial stereo density and the throughput check.
                texture = min(1.0, max(0.0, (detail - 0.023) / 0.025))
                goal = min(mass_cap, int(goal * (1.0 + texture_growth * texture)))
                # Use measured training throughput before densification.
                # Fast steps leave time to refine a larger set of splats.
                if growth_rate:
                    pace = it / max(1.0e-4, elapsed - warmup)
                    extra_growth = (pace / growth_threshold) ** growth_rate
                    factor = min(growth_max, max(growth_min, extra_growth))
                    goal = min(mass_cap, int(goal * factor))
                    log(f"initial steps/sec {pace:.0f} growth multiplier {factor:.2f}")
                log(f"visibility {visibility:.4f} goal {goal}")
            refine(fit, radius, coarse, degree, pulse, goal)
            pulse += 1
            if pulse == cycles:
                end_split = elapsed
            log(f"{elapsed:.3f}s it={it} n={fit.n} pairs={pairs // (it - last)}")
            pairs = 0
            last = it
        if pruning and pulse == cycles and f >= trim_time:
            from native import trim_points

            trim_points(fit, int(fit.n * (1.0 - fraction)), trim_grad, trim_prior)
            # Preallocate the outgoing core before the final updates.
            fit.delivery = torch.empty((43, fit.n), dtype=torch.uint8, device="cuda")
            pruning = False
        # Shorten the queue near the cut-off. Keep late steps on the
        # asynchronous path to avoid a last-second workspace resize.
        remaining = limit_time - elapsed
        if it % batch_steps == 0 or (remaining < 0.018 and (remaining < 0.004 or it % 3 == 0)):
            torch.cuda.synchronize()
    if later is not None and it:
        import ctypes

        sched.importance = -4
        sched.guard = 0.0
        sched.mult = coverage_end
        sched.filter_var = filter_var
        sched.zbuf = None
        field.history = ctypes.c_float(revisit_history)
        refreshed = 0
        for j in sorted(range(len(views)), key=latest.__getitem__):
            if time.perf_counter() - start >= delivery:
                break
            cam = phases[permutations[j][visits[j] % 4]][j]
            sched.failed = status.data_ptr() + 4 * j
            fit.step(cam, sched)
            field.add(j, cam, sched)
            refreshed += 1
            if refreshed % 8 == 0:
                torch.cuda.synchronize()
        log(f"refreshed {refreshed}/{len(views)} with {(delivery - limit_time) * 1000:.1f} ms reserved")
    if device_counts:
        log(f"fallback cameras={len(failures)}")
    log(f"it={it} n={fit.n} pairs={pairs // max(1, it - last)} sh={sh_age}")
    return fit, strength
