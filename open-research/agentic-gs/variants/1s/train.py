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

sep = 1.03
shrink = 0.5372
other = 0.09699
fit_until = 0.905
backup_at = 0.702
tail_begin = 0.845
trim = 0.115
trim_detail = 0.042
trim_power = 1.48
trim_alpha = 1.0
trim_color = 1.08
trim_eps = 1.0
trim_time = 0.68
tail_n = 8
tail_geo = 1.0
tail_color = 1.0
tail_sh = 1.0
tail_fade = 0.741
smooth_l1 = 0.004
ss_contrast = 0.0301
ss_level = 0.02842
metric_start = 0.2648
reg_slope = -0.2317
chroma_grad = -0.4793
focus = 0.087
exposure_begin = 0.34
exposure_rate = 0.57
beta1 = 0.473
inherit = 0
pos_momentum = 0.8936
wide_rate = 0.876
size_rate = 620.0
near_rate = 0.5788
rot_power = -0.1273
end_offset = 0.148
pos_shape = 2.46
pos_ramp = 0.5185
alpha_ramp = 0.0
color_sh = 1.0
color_start = 0.54
harmonic_decay = 0.0
sparse_dc = 0.145
sparse_sh = 0.1015
sparse_decay = 0.0002625
dense_color = 0.15
higher_rate = 0.8903
perceptual_luma = 0.1575
occlude = 0.142
depth_guard = 1.022
depth_grid = 1
depth_period = 11
depth_start = 0.135
depth_radius = 3.0
depth_max = 10.0
min_transmit = 0.0038
min_alpha = 0.0039215686
unpremultiply = 1
skip_grad = 0.066
cull_alpha = 0.016
cull_size = 0.012
cull_start = 0.25
centering = 0.96
sh_decay = 1.132
angular_power = 1.0
angular_target = 0.4802
angular_floor = 0.2998
angular_limit = 1.195
angular_degree = 0.073
angular_timing = 0.0
radius_limit = 0.1974
radius_decay = 0.034
area_limit = 0.0
radius_begin = 0.0
radius_end = 1.0
relative_radius = 0.0
max_stretch = 0.0
verbose = 0
seed_voxel = 3.4
repeat_weight = 0.155
seed_contrast = 0.03
seed_trust = 0.36
match_loss = 1.0
match_support = 1.0
anchor_penalty = 0.27
candidate_floor = 0.014
seed_mixing = 0.86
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
axis_power = 0.84
axis_norm = 0.93
axis_end = 0.79
depth_move = 0.82
lookahead = 0.1947
look_shape = 1.0
look_alpha = 1.0
look_dc = 1.0
look_pos = 1.0
warm_eps = 0.0
color_rate = 0.0
relative_scale = 0.3194
transparency = -0.1609
alpha_ceil = 2.633
alpha_factor = 0.2148
shape_factor = -0.1047
split_fade = -0.05139
width_fade = 0.0
alpha_fade = 0.0
prune_fade = 0.1136
size_fade = 0.0
split_rms = 1.5
rms_pulses = 2
edges = 1.67
edge_l2 = 2.87
ss_power = -0.22
texture_begin = 0.05736
cal_power = 1.26
cal_limit = 1.0
cal_gain = 0.805
cal_offset = -0.016
light_back = 1
device_counts = 2.65
batch_steps = 10
adapt = 0.42
align = 0.94
thin = 1.103
adjust = 0.6782
texture_power = 0.94
support_power = 0.6805
seed_bias = 0.00025
seed_thin = 0.4001
detail_power = 1.115
area_power = 0.498
density_power = 0.387
visibility_power = 0.56
capacity_power = 0.498
capacity_rate = 3060.0
capacity_limit = 1.62
mass_cap = 1840000
mono = 1
stride = 2
coarse_stride = 1
stride_end = 0.70
from optics import filter_var, alpha_filter

compensation_start = 0.0
coarse_filter = 0.2525
coarse_factor = 0.2199
ramp_var = 0.0
sharpness = 1.06
degree2 = 0.1401
degree3 = 0.3963
coarse_end = 0.09
beta = 0.9842
travel = 0.6394
local_lr = 0.646
sparse = 0
importance = 2
smallest = 375000
opacity_bias = 0.4448
radius_bias = 0.2276
abs_mix = -0.6498
min_support = 2.0
stat_offset = 6.997

penalty = 0.0
contract = 0.072
contract_late = 0.012
contract_end = 0.52
logit_bias = -0.033
grad_gate = 0.047
gate_power = 2.6
gate_low = 0.018
gate_high = 0.065
cancellation = 2.3
pose_samples = 0
pose_history = 6
hits_power = 0.3724
view_bias = 1.175
mass_floor = 0.3191
grad_floor = 0.000746
opacity_floor = -2.359
reset_opacity = 1
smooth_growth = 1.065
shrink_alpha = 0.5426
adaptive_lr = 0.1569
footprint = 0.01248
footprint_start = 0.18
footprint_limit = 0.706
coverage_begin = 0.1274
coverage_end = 0.4969
early_l2 = 4.0
polish = 0.49
alpha_decay = 1.81
pos_decay = 2.84
decay_rate = 2.655
full_start = 1.0

reorder = 1
seeds = 350000
spacing = 5
seed_size = 1.875
seed_logit = -1.42
rounds = 3
initial = -1.493
budget = 1010000
growth = 0.48
lr_dc = 0.005
lr_scale = 0.027
lr_pos = 0.000121
lr_quat = 0.005487
lr_alpha = 0.08114
lr_sh = 0.0073
sh_int = 19
reg = 0.428
late = 16.2
refine_until = 0.49
cycles = 9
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


def image_spectrum(views, bases, radius):
    # Measure gradients at one and two sensor pixels. Center normalization
    # makes the spatial shape insensitive to the overall contrast.
    x = torch.stack([v.image[1, :-40:8] for v in views[:48]])
    center = x[:, :, :-40:8].float()
    step = (x[:, :, 1:-39:8].float() - center).abs()
    wide = (x[:, :, 2:-38:8].float() - center).abs()
    rms = step.square().mean((1, 2)).sqrt().mean()
    hi, lo = step.mean(), wide.mean()
    # Locate nearest angular support. Use a longitudinal adjustment to
    # favor camera motion that leaves surface detail at a similar position.
    eye = bases[:, 12:15] * (1.1 / radius)
    axis = bases[:, 8:11]
    off = eye[None, :, :] - eye[:, None, :]
    turn = axis[None, :, :] - axis[:, None, :]
    lateral = (off * off).sum(2)
    rotation = (turn * turn).sum(2)
    angle = (off * axis[:, None, :]).sum(2)
    cost = lateral + 0.255 * 0.255 * rotation + 0.255 * (off * turn).sum(2) - 0.45 * angle.square()
    cost.fill_diagonal_(1.0e6)
    support = lateral.gather(1, cost.argmin(1, keepdim=True)).sqrt().mean()
    angular = rotation.gather(1, cost.argmin(1, keepdim=True)).sqrt().mean()
    return torch.stack([hi / (rms + 1.0e-6), hi / (lo + 1.0e-6), support, angular]).tolist()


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
    # Spend extra capacity on fine texture without expanding the
    # low-detail floor. Keep the original ratio of stereo seeds
    # to the base budget, allowing more splits on detailed views.
    detail_scale = 1.0 + 0.115 * min(1.0, max(0.0, (detail - 0.029) / 0.022))
    target = budget * detail_scale
    goal = int(max(smallest, min(mass_cap, target * factor)))
    samples = max(75000, int(goal * (seeds / target)))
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
        split_rms if pulse < rms_pulses else 0.0,
    )
    if shrink_alpha:
        engine.params[0][original:, 3].sub_(shrink_alpha + phase * alpha_fade)
    if reorder and pulse in (0, cycles - 1):
        copy_model(engine, spatial_order(engine.params[0], radius), bands=bands)


@torch.no_grad()
def training(ctx, field=False, basis=2):
    start = ctx.start
    views, pc = ctx.views, ctx.pc
    # The common loader supplies buffers but its Python engine is a
    # different revision. Bind our workspace and update code explicitly.
    from native import Workspace

    fit = Renderer.__new__(Renderer)
    for name in ("params", "state", "background", "cameras"):
        setattr(fit, name, getattr(ctx.engine, name))
    fit.work = Workspace()
    fit.memory = {}
    fit.n_storage = 0
    fit.allocate()
    fit.set_data()
    reduced, phases, offsets = ctx.reduced, ctx.phases, ctx.offsets
    # Share brightness across channels and fit first-order chroma after splitting.
    assert mono and align
    radius = pc.spatial_lr_scale
    fit.params[0][:, 3].fill_(initial)
    goal, samples, detail, area = detail_budget(reduced, fit.n)
    # Low contrast gives a weak gradient on footprint size. Keep some
    # extra support there after growing and stabilizing the topology.
    smooth = min(1.0, max(0.0, (0.040 - detail) / 0.018))
    final_pressure = contract_late - 0.03000 * smooth
    # A large target can resolve narrower features. Gradually reduce
    # the training filter as center and scale estimates improve.
    density = min(1.0, max(0.0, (goal - 800000) / 650000.0))
    # The total sample count approximates the cost of a pass over the
    # training cameras. Make room for more revisits when both the pass
    # is expensive and a smaller model can resolve the observed detail.
    workload = min(1.0, area * len(views) * 1.0e-8)
    goal = max(smallest, int(goal * (1.0 - 0.225 * workload * (1.0 - density))))
    anchors = fit.n
    strength = 1.0
    extra_density = 0.0
    if seeds:
        from native import add_stereo

        # Repeated points are most costly in regions with high detail,
        # where a limited number of initial points has to capture many edges.
        textured = min(1.0, max(0.0, (detail - 0.022) / 0.027))
        spacing_factor = 1.0 - distribution_weight * (1.0 - textured)
        sky_min = sky_floor + distant_weight * (1.0 - textured)
        # The existing landmarks can be sparse relative to the detail
        # budget. Fill those gaps with more, slightly smaller stereo points.
        extra_density = min(1.0, max(0.0, (0.15 - anchors / goal) / 0.13))
        samples = int(samples * (1.0 + 0.187 * extra_density))
        size = seed_size * (1.0 - 0.075 * extra_density)
        logit = seed_logit - 0.14 * extra_density
        depth_scale = seed_thin - 0.159 * extra_density
        extra = add_stereo(
            fit,
            reduced,
            radius,
            samples,
            spacing,
            size,
            logit,
            rounds,
            texture_power + 0.169 * extra_density,
            support_power + 0.0925 * extra_density,
            seed_bias,
            depth_scale,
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
                target_tone + 0.54 * extra_density,
                cal_gain,
                cal_offset,
                mass_power,
                voxel_lod,
                voxel_base,
                candidate_temp - 0.055 * extra_density,
                seed_loose,
                seed_confidence,
                seed_agreement,
            ),
        )
        if learn_lens:
            observed = fit.calibration[0].item()
            # Suppress weak radial trends and allow stronger correction
            # when landmarks consistently darken at large image radii.
            response = 0.72 * max(0.0, observed / 0.72) ** cal_power
            strength = max(0.0, min(cal_limit, response * cal_gain + cal_offset))
            log(f"radial response {observed:.4f}, using {strength:.4f}")
        torch.cuda.synchronize()
        log(f"stereo +{extra} in {time.perf_counter() - start:.4f}s")
    from native import fit_geometry

    order = spatial_order(fit.params[0], radius).int()
    fit_geometry(
        fit, order, anchors, adapt, align, thin - 0.186 * extra_density, adjust - 0.1882 * extra_density
    )
    torch.cuda.synchronize()
    bins = torch.empty((fit.tiles, 8192), device="cuda", dtype=torch.int64)
    failures = {}
    if device_counts:
        # In this mode a tile overflow discards that step before the optimizer.
        # Route the camera to the synchronous path on its next visit.
        status = torch.zeros(len(views), device="cuda", dtype=torch.int)
        fit.reserve(max(fit.work.capacity, int(device_counts * goal) + 550000))
    limit_time = fit_until - 0.0030 * max(0.0, (goal - 700000) / 1.0e6)
    if occlude:
        pitch = ((max(c.width for c in phases[0]) + 7) // 8) * (1 << depth_grid)
        cells = pitch * ((max(c.height for c in phases[0]) + 7) // 8) * (4 if depth_grid == 2 else 2)
        zbuf = torch.full((len(views), cells), 1.0e8, device="cuda")
    if field:
        cols = max((c.width + 3) // 4 for c in fit.cameras)
        rows = max((c.height + 3) // 4 for c in fit.cameras)
        channels = 13
        fit.grid = torch.full((len(views), rows, cols, channels), -128, device="cuda", dtype=torch.int8)

        # Rotation, optical centre and intrinsics for the local bias bases.
        def descriptor(c):
            p = c.pose
            return [
                *p[:3],
                p[15] * 0.25,
                *p[3:6],
                p[16] * 0.25,
                *p[6:9],
                c.width * 0.125,
                *p[12:15],
                c.height * 0.125,
            ]

        fit.bases = torch.tensor([descriptor(c) for c in fit.cameras], device="cuda")
        fit.offsets = offsets
        fit.radius = radius
        fit.spectrum = image_spectrum(views, fit.bases, radius)
    warmup = time.perf_counter() - start
    if pose_samples:
        from native import diversify

        poses = (type(fit.cameras[0]) * len(views))(*fit.cameras)
    order = []
    visits = [0] * len(views)
    cycle_rng = random.Random(718)
    permutations = [cycle_rng.sample(range(4), 4) for c in views]
    from native import sample_tail

    snapshots, weight = 0, 0.0
    # Weight structural similarity more heavily on highly textured inputs.
    detail_level = min(1.0, max(0.0, (detail - 0.026) / 0.028))
    # Prune before the first snapshot so all averages use the same indices.
    # Less texture means smaller color derivatives even on useful surfaces.
    # Reduce the discarded fraction in proportion to the measured detail.
    fraction = trim * min(1.0, (detail / trim_detail) ** trim_power)
    pruning = fraction > 0 and trim_time < tail_begin
    # In textured views more independent samples contribute to each patch.
    # A tighter selection there speeds up fitting of fine details.
    cutoff = max(gate_low, min(gate_high, grad_gate * (detail / 0.046) ** gate_power))
    sh_age = 0
    angular = 1.0
    dc_gain, sh_gain, sh_penalty = 1.0, 1.0, 0.0
    opacity_weight = 0.33
    final_degree = degree3
    start_degree = degree2
    it = 0
    epoch = 0
    pulse = 0
    last = 0
    pairs = 0
    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= limit_time:
            break
        f = (elapsed - warmup) / (limit_time + 0.002 - warmup)
        it += 1
        if not order:
            order = list(range(len(views)))
            random.shuffle(order)
            if pose_samples:
                order = diversify(poses, order, radius, pose_samples, pose_history)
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
            sh_lr = lr_sh * angular * sh_gain * bias(sh_age) * decay**sh_decay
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
        dssim = reg + 0.035 * detail_level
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
            lr_alpha * op_corr * decay**alpha_decay * (1.0 + 0.58 * (f - 0.5)),
            lr_dc * corr * decay * dc_gain,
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
            sched.importance = -2 if pruning and trim_color else -1
        if coarse:
            sched.filter_var = coarse_filter
            sched.compensation = coarse_factor
        else:
            sched.compensation = alpha_filter if f >= compensation_start else 0.0
            sched.filter_var = filter_var + ramp_var * (1 - f) - density * (0.008 + 0.036 * f)
        sched.curve = curve
        sched.relative_scale = relative_scale
        sched.grad_gate = cutoff
        sched.contract = contract if f < contract_end else final_pressure
        sched.logit_bias = logit_bias * opacity_weight if f < contract_end else 0.0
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
        if f >= cull_start:
            sched.cull_alpha = cull_alpha
            sched.cull_size = cull_size
        sched.tstop = min_transmit
        sched.astop = min_alpha
        sched.unpremultiply = unpremultiply
        sched.chroma_sh = color_sh if pulse == cycles and f > color_start else 0.0
        sched.upper = higher_rate
        sched.regularize = harmonic_decay + sh_penalty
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
        # Start per-camera exposure fitting after the early geometry pass,
        # even for expensive scenes with relatively few training iterations.
        sched.expstart = 0 if f > exposure_begin else it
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
        if field and f >= backup_at and strided and lattice == 1:
            sched.backup = fit.grid.data_ptr() + i * rows * cols * channels
            sched.cols, sched.rows, sched.channels, sched.basis = cols, rows, channels, basis
            sched.phase = pick
        pairs += fit.step(camera, sched, l2=l2, threshold=0.17)
        # Clock jitter must not cause adjacent refinements with no
        # observations for the second split.
        if (
            pulse < cycles
            and f >= (refine_until / cycles) * (pulse + 1)
            and it - last >= min(48, max(2, it * 0.32 / (pulse + 1)))
        ):
            if not pulse and visibility_power:
                visibility = fit.stats[:, 2].mean().item() / it
                # Sparse visibility gives fewer independent observations
                # per splat. Adapt the rate of directional appearance learning.
                # When many points project into each training view, favor
                # lower opacity early to reduce occlusion by uncertain surfaces.
                # Scale color updates with the early observation rate.
                # A splat seen only occasionally needs extra regularization.
                sparse_weight = max(0.0, min(1.0, (0.46 - visibility) / 0.32))
                dense_weight = max(0.0, min(1.0, (visibility - 0.46) / 0.26))
                dc_gain = 1.0 - sparse_dc * sparse_weight + dense_color * dense_weight
                sh_gain = 1.0 - sparse_sh * sparse_weight + dense_color * dense_weight
                sh_penalty = sparse_decay * sparse_weight
                opacity_weight = max(0.12, min(1.0, (visibility - angular_target) * 4.0))
                angular = max(
                    angular_floor, min(angular_limit, (visibility / angular_target) ** angular_power)
                )
                final_degree = degree3 + (1.0 - angular) * angular_degree
                start_degree = degree2 + (1.0 - angular) * angular_timing
                scale = max(0.76, min(1.135, (0.48 / max(0.02, visibility)) ** visibility_power))
                # An inexpensive view leaves room for a denser reconstruction.
                # Estimate throughput only after the first interval of training.
                rate = it / max(1.0e-4, elapsed - warmup)
                extra = min(capacity_limit, max(1.0, (rate / capacity_rate) ** capacity_power))
                goal = min(mass_cap, max(smallest, int(goal * scale * extra)))
                if field:
                    # Estimate final resampling cost from dimensions, visible
                    # mass and the number of independent camera bases.
                    per_view = (
                        33.0
                        + 70.0 * (area / 420000)
                        + 252.0 * (goal * 1.0e-6) * max(0.01, visibility) ** 0.89
                    )
                    reserve = 0.0375 + 1.05e-6 * per_view * len(views)
                    limit_time -= min(0.18, reserve)
                log(f"visibility {visibility:.4f} goal {goal} limit {limit_time:.4f}")
            refine(fit, radius, coarse, degree, pulse, goal)
            pulse += 1
            if pulse == cycles:
                fit.radiance = torch.empty((fit.n, 3, 15), device="cuda", dtype=torch.float32)
            log(f"{elapsed:.3f}s it={it} n={fit.n} pairs={pairs // (it - last)}")
            pairs = 0
            last = it
        if pruning and f >= trim_time and pulse == cycles:
            from native import trim_points

            trim_points(fit, int(fit.n * (1.0 - fraction)), trim_alpha, trim_color, trim_eps)
            pruning = False
        if (
            snapshots < tail_n
            and pulse == cycles
            and f >= tail_begin + (1.0 - tail_begin) * snapshots / tail_n
        ):
            weight *= tail_fade
            sample_tail(fit, False, weight / (weight + 1.0), tail_geo, tail_color, tail_sh)
            weight += 1.0
            snapshots += 1
        # Drain the queue more often near the cutoff so the last
        # camera batch leaves time for SH expansion and delivery.
        if it % batch_steps == 0 or (f > 0.979 and it % 3 == 0):
            torch.cuda.synchronize()
    if device_counts:
        log(f"fallback cameras={len(failures)}")
    log(f"it={it} n={fit.n} pairs={pairs // max(1, it - last)} sh={sh_age}")
    if snapshots:
        weight *= tail_fade
        sample_tail(fit, True, weight / (weight + 1.0), tail_geo, tail_color, tail_sh)
    # Release the per-tile keys before assembling the output model.
    del bins
    fit.memory.clear()
    # Support for the directional correction grows with repeated
    # observation of the same lattice phases.
    fit.revisits = it / len(views)
    fit.detail = detail
    return fit, strength if learn_lens else 0.0
