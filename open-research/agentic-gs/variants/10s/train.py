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


sep = 1.085
shrink = 0.519
other = 0.07196
# Reserve time for the final kernels, regression, encoding and delivery.
# The loop can also run past a polling point when the host is busy.
fit_until = 9.750
tail_samples = 10
tail_start = 0.80
tail_decay = 0.80
smooth_l1 = 0.004
ss_contrast = 0.03
ss_level = 0.02633
metric_start = 0.2882
reg_slope = -0.2227
chroma_grad = -0.4138
focus = 0.07657
exposure_update = 329
exposure_rate = 0.4715
beta1 = 0.5188
inherit = 0
pos_momentum = 0.8936
wide_rate = 0.9087
size_rate = 620.0
near_rate = 0.5571
rot_power = -0.1273
end_offset = 0.05926
pos_shape = 1.756
pos_ramp = 0.5543
alpha_ramp = 0.0
color_sh = 0.445
upper_chroma = 0.0
updates = 297.0
color_start = 0.08
harmonic_decay = 0.00130
angular_rate_cut = 0.26
angular_weight_decay = 0.00145
angular_upper_cut = 0.14
higher_rate = 0.995
perceptual_luma = 0.0
occlude = 0.123
depth_guard = 1.043
depth_grid = 1
depth_period = 5
depth_start = 0.17
depth_radius = 4.0
depth_max = 7.0
min_transmit = 0.0017
min_alpha = 0.0039215686
unpremultiply = 1
skip_grad = 0.058
centering = 1.0
sh_decay = 1.0
sparse_color = 1.42
angular_power = 0.87
angular_target = 0.44
angular_floor = 0.353
angular_limit = 1.24
angular_degree = 0.073
angular_timing = 0.0
radius_limit = 0.222
radius_decay = 0.034
area_limit = 0.0
radius_begin = 0.0
radius_end = 1.0
relative_radius = 0.0
max_stretch = 0.0
verbose = 1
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
seed_loose = 0.91
seed_confidence = 1.1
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
lookahead = 0.19
look_shape = 1.0
look_alpha = 1.0
look_dc = 1.0
look_pos = 1.0
warm_eps = 0.0
color_rate = 0.0
relative_scale = 0.21
transparency = -0.17
alpha_ceil = 2.592
alpha_factor = 0.1723
shape_factor = -0.08932
split_fade = -0.04289
width_fade = 0.0
alpha_fade = 0.0
prune_fade = 0.1154
size_fade = 0.0
child_color = 0.0
edges = 0.3944
edge_l2 = 2.16
ss_power = 0.0
texture_begin = 0.0702
cal_gain = 0.80
cal_offset = -0.017
light_back = 1
impact_trim = 0.145
device_counts = 2.65
batch_steps = 10
adapt = 0.0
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
mass_cap = 6900000
mono = 1
stride = 2
coarse_stride = 1
stride_end = 0.70
from optics import filter_var, alpha_filter

compensation_start = 0.0
coarse_filter = 0.265
coarse_factor = 0.235
ramp_var = 0.0
sharpness = 0.30
degree2 = 0.065
degree3 = 0.32
coarse_end = 0.1
beta = 0.9812
travel = 0.6348
local_lr = 0.515
sparse = 0
importance = 2
smallest = 1490000
opacity_bias = 0.4268
radius_bias = 0.2653
abs_mix = -0.6377
min_support = 2.0
stat_offset = 6.6

penalty = 0.0
hits_power = 0.371
view_bias = 1.151
cancellation = 0.0
mass_floor = 0.2926
grad_floor = 0.00028
opacity_floor = -2.375
reset_opacity = 1
smooth_growth = 0.963
shrink_alpha = 0.6527
adaptive_lr = 0.19
footprint = 0.063
footprint_start = 0.18
footprint_limit = 0.82
coverage_begin = 0.275
coverage_end = 0.718
early_l2 = 2.557
polish = 0.5582
alpha_decay = 1.561
pos_decay = 3.279
decay_rate = 2.666
full_start = 0.965

reorder = 1
seeds = 650000
spacing = 5
seed_size = 1.72
seed_logit = -2.24
rounds = 2
initial = -1.44
budget = 4850000
growth = 0.6
lr_dc = 0.00505
lr_scale = 0.02189
lr_pos = 0.0001136
lr_quat = 0.005358
lr_alpha = 0.09495
lr_sh = 0.00522
sh_int = 21
reg = 0.387
late = 12.71
refine_until = 0.385
cycles = 8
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


def pose_spacing(views, radius):
    # Measure both parallax and how much the optical axes differ. Express
    # translation relative to the reconstruction radius so the result is
    # independent of the units used by the input point cloud.
    centers = torch.stack([v.center for v in views]) / radius
    axes = torch.stack([v.matrix[:3, 2] for v in views])
    poses = torch.cat((centers, 0.4 * axes), dim=1)
    distances = (poses[:, None] - poses[None, :]).square().sum(-1)
    distances.fill_diagonal_(float("inf"))
    return distances.amin(1).sqrt().mean().item()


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
    goal = int(max(smallest, min(mass_cap, budget * factor)))
    samples = max(75000, int(goal * (seeds / budget)))
    log(f"detail {detail:.5f} factor {factor:.3f} budget {goal} seeds {samples}")
    return goal, samples, detail, area


def refine(engine, radius, coarse, degree, pulse, goal):
    from native import copy_model, select_points

    phase = 2.0 * pulse / max(1.0, cycles - 1.0) - 1.0
    if smooth_growth:
        remaining = cycles - pulse
        delta = goal - engine.n
        k = min(int(engine.n * growth), max(0, int(delta / (remaining**smooth_growth))))
    else:
        k = min(max(0, goal - engine.n), int(growth * engine.n))
    settings = (
        4.0 if coarse else 1.0,
        opacity_floor + prune_fade * phase,
        mass_floor,
        min_support,
        grad_floor,
        abs_mix,
        hits_power,
        stat_offset,
        view_bias,
        opacity_bias,
        radius_bias + phase * size_fade,
        cancellation,
    )
    indices, original, parents = select_points(engine, k, settings)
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
        child_color,
    )
    if shrink_alpha:
        engine.params[0][original:, 3].sub_(shrink_alpha + phase * alpha_fade)
    if reorder and pulse in (0, cycles - 1):
        copy_model(engine, spatial_order(engine.params[0], radius), bands=bands)


def tail_buffers(fit):
    # Borrow the first part of the export buffer for the running average
    # of centers, opacity, scales and rotations. No order changes after pruning.
    return fit.radiance.view(-1)[: 12 * fit.n].view(3, fit.n, 4).unbind()


@torch.no_grad()
def training(ctx, expand=False, collect=False):
    start = ctx.start
    pc, views, fit = ctx.pc, ctx.views, ctx.engine
    reduced, phases, offsets = ctx.reduced, ctx.phases, ctx.offsets
    fit.__class__ = Renderer
    registration = offsets.new_zeros((len(views), 128))
    # Share brightness through degree 3 with a separate rate for high-order color.
    assert mono and align and not upper_chroma
    radius = pc.spatial_lr_scale
    fit.params[0][:, 3].fill_(initial)
    goal, samples, detail, area = detail_budget(reduced, fit.n)
    from native import measure_color_shift

    fit.color_shift = measure_color_shift(fit.cameras)
    # Measure retained bandwidth in the training images. One-pixel
    # differences approach half the two-pixel differences on smooth ramps.
    # A high ratio favors a narrower minimum projected kernel.
    line = torch.stack([v.image[1, ::8] for v in views[:24]]).float()
    d1 = (line[:, :, 1:] - line[:, :, :-1]).abs().mean((1, 2))
    d2 = (line[:, :, 2:] - line[:, :, :-2]).abs().mean((1, 2))
    bandwidth = (d1 / (d2 + 1.0e-6)).mean().item()
    sharp = min(1.0, max(0.0, (bandwidth - 0.588) / 0.045))
    fit.bandwidth = round(sharp * 10000)
    band_filter = filter_var - 0.060 * sharp
    del line
    anchors = fit.n
    separation = pose_spacing(views, radius)
    from native import finish_model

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
    # One large list per 8x8 tile at the reduced sampling resolution,
    # plus a scratch run per persistent sort group. The infrequent
    # full-resolution views take the variable-size global sort.
    tile_count = max(
        ((c.width + 7) // 8) * ((c.height + 7) // 8) for cs in [reduced, *phases] for c in cs
    )
    bins = torch.empty((tile_count + 256, 16384), device="cuda", dtype=torch.int64)
    failures = {}
    if device_counts:
        # In this mode a tile overflow discards that step before the optimizer.
        # Route the camera to the synchronous path on its next visit.
        status = torch.zeros(len(views), device="cuda", dtype=torch.int)
        fit.reserve(max(fit.work.capacity, int(device_counts * goal) + 550000))
    limit_time = fit_until - 0.012 * max(0.0, (goal - 700000) / 1.0e6)
    if occlude:
        pitch = ((max(c.width for c in phases[0]) + 7) // 8) * (1 << depth_grid)
        cells = pitch * ((max(c.height for c in phases[0]) + 7) // 8) * (4 if depth_grid == 2 else 2)
        zbuf = torch.full((len(views), cells), 1.0e8, device="cuda")
    warmup = time.perf_counter() - start
    order = []
    visits = [0] * len(views)
    cycle_rng = random.Random(718)
    permutations = [cycle_rng.sample(range(4), 4) for c in views]
    # Keep the native gradient available at each subpixel phase. The
    # per-frame entry points at the green sample in that phase.
    greens = []
    for c in fit.cameras:
        ptr = c.image + 2 * c.width * c.height
        greens.append(tuple(ptr + 2 * ((k & 1) + c.width * (k >> 1)) for k in range(4)))
    sh_age = 0
    sparse_weight = 0.0
    angular = 1.0
    directional_reg = 0.0
    final_degree = degree3
    refinement_end = refine_until
    start_degree = degree2
    it = 0
    epoch = 0
    pulse = 0
    pruned = False
    observing = 0
    prune_time = 0.745
    min_mass = 0.026
    snapshots = 0
    tail_weight = 0.0
    last = 0
    pairs = 0
    import projected

    collecting = False
    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= limit_time:
            break
        f = (elapsed - warmup) / (limit_time + 0.002 - warmup)
        it += 1
        if not order:
            order = list(range(len(views)))
            random.shuffle(order)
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
        if degree and it % sh_int == 0 and sh_age < updates * (f - start_degree):
            sh_age += 1
            sh_lr = lr_sh * angular * (1.0 - 0.29 * sparse_weight) * bias(sh_age) * decay**sh_decay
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
            band_filter,
            sharpness,
            beta,
            travel,
            local_lr,
            penalty,
            importance,
            sparse,
        )
        if pulse >= cycles and light_back:
            if not pruned and f >= prune_time - 0.112:
                observing += 1
                if impact_trim:
                    sched.importance = 3
            else:
                sched.importance = -1
        if coarse:
            sched.filter_var = coarse_filter
            sched.compensation = coarse_factor
        else:
            sched.compensation = alpha_filter if f >= compensation_start else 0.0
            sched.filter_var = band_filter + ramp_var * (1 - f)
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
        sched.tstop = min_transmit
        sched.astop = min_alpha
        sched.unpremultiply = unpremultiply
        sched.chroma_sh = color_sh if f > color_start else 0.0
        sched.upper_chroma = upper_chroma
        sched.upper = higher_rate * (1.0 - angular_upper_cut * directional_reg)
        sched.sh *= 1.0 - angular_rate_cut * directional_reg
        sched.dc *= 1.0 - 0.29 * sparse_weight
        sched.regularize = (
            harmonic_decay + sparse_weight * 0.00075 + angular_weight_decay * directional_reg
        )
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
        sched.expstart = exposure_update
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
        sched.bins = bins.data_ptr() if (coarse or (strided and lattice == 1)) else None
        i = order.pop()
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
        if device_counts and sched.bins and (coarse or strided) and i not in failures:
            sched.failed = status.data_ptr() + 4 * i
        if f > 0.102:
            if strided and lattice == 1:
                sched.green = greens[i][pick]
                sched.pitch_full = fit.cameras[i].width
            sched.warp = registration.data_ptr() + i * 512
            sched.warp_rate = 0.535 if f < 0.61 else 0.122
        pairs += fit.step(camera, sched, l2=l2, threshold=0.17)
        if collect and pruned and strided and f >= 0.78:
            if not collecting:
                projected.allocate(fit, views, radius, zbuf, pitch)
                collecting = True
            projected.accumulate(fit, camera, sched, i)
        if pulse < cycles and f >= (refinement_end / cycles) * (pulse + 1):
            if not pulse and visibility_power:
                visibility = fit.stats[:, 2].mean().item() / it
                # Sparse visibility gives fewer independent observations
                # per splat. Adapt the rate of directional appearance learning.
                angular = max(
                    angular_floor, min(angular_limit, (visibility / angular_target) ** angular_power)
                )
                # Learn directional appearance more conservatively if the
                # average point is seen by a small fraction of the cameras.
                sparse_weight = max(0.0, min(1.0, (0.46 - visibility) / 0.32)) * sparse_color
                # Large gaps between training poses make directional color
                # less reliable. Dense landmarks reduce the risk that color
                # compensates for errors in the projected geometry.
                limited = max(0.0, min(1.0, (0.31 - visibility) / 0.18))
                landmarks = min(1.0, anchors / max(1.0, 0.16 * samples))
                spacing_weight = max(0.0, (separation - 0.075) / 0.08)
                directional_reg = max(
                    1.25 * limited, min(1.4, spacing_weight * (1.2 - 0.6 * landmarks))
                )
                # Points seen in fewer cameras need more time to gather
                # observations between splits.
                refinement_end = refine_until + 0.2 * max(0.0, 1.0 - angular)
                final_degree = degree3 + (1.0 - angular) * angular_degree
                start_degree = degree2 + (1.0 - angular) * angular_timing
                scale = max(0.76, min(1.135, (0.48 / max(0.02, visibility)) ** visibility_power))
                goal = min(mass_cap, max(smallest, int(goal * scale)))
                log(f"visibility {visibility:.4f} goal {goal}")
            refine(fit, radius, coarse, degree, pulse, goal)
            pulse += 1
            if pulse == cycles:
                # Release previous growth buffers before allocating the final
                # RGB SH coefficients, packed vertices and CUDA snapshot.
                torch.cuda.empty_cache()
                fit.radiance = torch.empty(
                    (fit.n, 3, 15 if expand else 4), device="cuda", dtype=torch.float32
                )
            log(f"{elapsed:.3f}s it={it} n={fit.n} pairs={pairs // (it - last)}")
            pairs = 0
            last = it
        if not pruned and f >= prune_time and observing:
            from native import copy_model

            mass = fit.stats[:, 3]
            op = fit.params[0][:, 3]
            # Visible alpha-integral in full-resolution pixels per training camera.
            preserve = (mass >= min_mass * observing) | (op > -0.7)
            preserve &= (mass > 0.0005 * observing) | (op > 1.35)
            preserve &= op > -3.4
            ids = preserve.nonzero().flatten()
            # Larger point sets have a larger effect on average storage
            # and frame time. Keep a greater fraction in compact models.
            cut_fraction = impact_trim * min(1.2, math.sqrt(ids.numel() / 4000000.0))
            cut = int(cut_fraction * ids.numel())
            if cut:
                # Keep high-contrast contributions and give broad surfaces
                # some weight even when their color matches the background.
                opacity_loss, color_loss, seen, _ = fit.stats.T
                effect = opacity_loss + 0.028 * color_loss
                area = (mass + 0.0005 * observing) / (seen + 0.05 * observing)
                utility = effect * op.sigmoid().sqrt() * area.pow(0.22)
                # Preserve the original spatial order for subsequent fitting.
                rank = utility.index_select(0, ids)
                remove = rank.topk(cut, largest=False, sorted=False).indices
                preserve.index_fill_(0, ids.index_select(0, remove), False)
                ids = preserve.nonzero().flatten()
            if ids.numel():
                del fit.radiance
                copy_model(fit, ids, bands=6)
                torch.cuda.empty_cache()
                fit.radiance = torch.empty(
                    (fit.n, 3, 15 if expand else 4), device="cuda", dtype=torch.float32
                )
            pruned = True
        # All subsequent updates preserve the order of the survivors.
        if (
            pruned
            and snapshots < tail_samples
            and f >= tail_start + (1.0 - tail_start) * snapshots / tail_samples
        ):
            tail_weight *= tail_decay
            if not snapshots:
                moving = tail_buffers(fit)
                for history, param in zip(moving, fit.params[:3]):
                    history.copy_(param)
            else:
                for history, param in zip(moving, fit.params[:3]):
                    history.lerp_(param, 1.0 / (1.0 + tail_weight))
            tail_weight += 1.0
            snapshots += 1
        # Shorter groups near the end keep the final drain predictable
        # even if an occasional view goes through the large-tile fallback.
        if it % batch_steps == 0 or (f > 0.978 and it % 3 == 0):
            torch.cuda.synchronize()
    if device_counts:
        log(f"fallback cameras={len(failures)}")
    log(f"it={it} n={fit.n} pairs={pairs // max(1, it - last)} sh={sh_age}")
    if snapshots:
        tail_weight *= tail_decay
        for param, history in zip(fit.params[:3], moving):
            param.lerp_(history, tail_weight / (1.0 + tail_weight))
    # Preserve the exact length encoding of the optical model and defer
    # RGB basis expansion to the decoder for compact deliveries.
    finish_model(fit, strength if learn_lens else 0.0, int(expand), 2, direct=expand)
    if collecting:
        projected.record_motion(fit, registration)
    fit.visibility = round(visibility * 10000)
    return fit
