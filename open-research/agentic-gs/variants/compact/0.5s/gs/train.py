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
from native import Renderer, Schedule, make_cameras, subsample

sep = 1.105
shrink = 0.571
other = 0.09699
fit_until = .730
backup_at = .702
tail_begin = .845
trim = 0
trim_detail = .042
trim_power = 1.48
trim_alpha = 1.
trim_color = 1.08
trim_eps = 1.
trim_time = .68
tail_n = 0
tail_geo = 1.
tail_color = 1.
tail_sh = 1.
tail_fade = .741
smooth_l1 = .004
ss_contrast = 0.0301
ss_level = 0.02842
metric_start = 0.2648
reg_slope = -0.2317
chroma_grad = -0.21
focus = 0.087
exposure_begin = 0.27
training_steps = 5200
registration_first = .597
registration_final = .207
registration_switch = .67
registration_gain = 1.215
registration_start = 0.204
registration_end = 1.
exposure_rate = 0.57
beta1 = 0.473
inherit = 0
pos_momentum = 0.8936
wide_rate = 0.876
size_rate = 620.
near_rate = 0.5788
rot_power = -0.1273
end_offset = 0.321
pos_shape = 2.13
pos_ramp = 0.5185
alpha_ramp = 0.
color_sh = 0.62
color_start = 0.4
harmonic_decay = 0.001
sparse_dc = .145
sparse_sh = .1015
sparse_decay = .0002625
dense_color = .15
higher_rate = 0.8903
perceptual_luma = 0.356
occlude = 0.142
depth_guard = 1.022
depth_grid = 1
depth_period = 11
depth_start = 0.135
depth_radius = 3.0
depth_max = 10.0
min_transmit = 0.005
min_alpha = .0039215686
unpremultiply = 1
skip_grad = 0.077
cull_alpha = 0.0105
cull_size = 0.012
cull_start = .25
centering = 0.96
sh_decay = 1.132
angular_power = 1.0
angular_target = 0.4802
angular_floor = 0.2998
angular_limit = 1.195
angular_degree = .073
angular_timing = .0
radius_limit = 0.1974
radius_decay = .034
area_limit = 0.
radius_begin = .0
radius_end = 1.
relative_radius = 0.
max_stretch = 0.
verbose = 0
seed_voxel = 3.18
repeat_weight = .155
seed_contrast = .03
seed_trust = .36
match_loss = 1.
match_support = 1.
anchor_penalty = .27
candidate_floor = 0.01
seed_mixing = .963
target_tone = 0.
sky = 20400
sky_radius = 12.8
sky_size = .87
sky_floor = .16
sky_alpha = -1.31
mass_power = 0.
voxel_lod = 1.
voxel_base = 0.
candidate_temp = 1.426
seed_loose = .91
seed_confidence = 1.1
seed_agreement = .025
distribution_weight = 0.36
distant_weight = .26
sky_deviation = 0.
sky_edge = 0.
sky_light = 0.
axis_power = 0.65
axis_norm = .93
axis_end = 0.79
depth_move = 0.82
lookahead = 0.1947
look_shape = 1.
look_alpha = 1.
look_dc = 1.
look_pos = 1.
warm_eps = 0.
color_rate = 0.
relative_scale = 0.3194
transparency = -0.1609
alpha_ceil = 2.633
alpha_factor = 0.2148
shape_factor = -0.1047
split_fade = -0.05139
width_fade = 0.
alpha_fade = 0.
prune_fade = 0.1136
size_fade = 0.
split_rms = 1.19
rms_pulses = 5
edges = 1.06
edge_l2 = 3.32
ss_power = -0.134
texture_begin = 0.05736
cal_power = 1.26
cal_limit = 1.0
cal_gain = 0.805
cal_offset = -0.016
light_back = 1
device_counts = 2.65
batch_steps = 20
in_flight = 4
adapt = 0.42
align = .94
thin = 1.103
adjust = 0.6782
texture_power = 1.092
support_power = 0.6805
seed_bias = .00025
seed_thin = 0.4001
detail_power = 1.115
area_power = .498
density_power = .387
visibility_power = .56
capacity_power = .498
capacity_rate = 3060.
capacity_limit = 1.62
mass_cap = 1840000
mono = 1
stride = 2
coarse_stride = 1
stride_end = .70
from optics import filter_var, alpha_filter, alpha_bias
compensation_start = 0.
coarse_filter = 0.2525
coarse_factor = 0.2199
ramp_var = 0.
sharpness = 0.56
degree2 = 0.148
degree3 = 0.376
coarse_end = 0.133
beta = 0.9842
travel = 0.6394
local_lr = 0.646
sparse = 0
importance = 2
smallest = 260000
opacity_bias = 0.4448
radius_bias = 0.2276
abs_mix = -0.6498
min_support = 2.
stat_offset = 6.997

penalty = 0.
contract = 0.076
contract_late = .012
contract_end = 0.41
logit_bias = -.033
grad_gate = 0.041
gate_power = 2.6
gate_low = 0.018
gate_high = 0.08
cancellation = 2.3
pose_samples = 6
pose_history = 9
hits_power = 0.3724
view_bias = 1.175
mass_floor = 0.3191
grad_floor = .000248
opacity_floor = -2.359
reset_opacity = 1
smooth_growth = 1.065
shrink_alpha = 0.715
adaptive_lr = 0.08
footprint = 0.01248
footprint_start = .18
footprint_limit = .706
coverage_begin = 0.117
coverage_end = 0.63
early_l2 = 5.5
polish = 0.49
alpha_decay = 1.43
pos_decay = 2.71
decay_rate = 3.05
full_start = 1.0

reorder = 1
seeds = 228000
spacing = 5
seed_size = 1.875
seed_logit = -1.42
rounds = 3
initial = -1.493
budget = 650000
growth = .48
lr_dc = 0.00475
lr_scale = 0.025
lr_pos = 0.000118
lr_quat = 0.00515
lr_alpha = 0.079
lr_sh = 0.006
sh_int = 18
reg = 0.373
late = 26.0
refine_until = 0.260
cycles = 7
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
    v = ((p/(p.abs() + radius) + 1) * 511.5).int()

    def spread(n):
        n = (n | (n << 16)) & 0x030000FF
        n = (n | (n << 8)) & 0x0300F00F
        n = (n | (n << 4)) & 0x030C30C3
        return (n | (n << 2)) & 0x09249249
    x, y, z = spread(v).unbind(1)
    return (x | (y << 1) | (z << 2)).argsort()


def image_spectrum(views,bases,radius):
    # Measure gradients at one and two sensor pixels. Center normalization
    # makes the spatial shape insensitive to the overall contrast.
    x=torch.stack([v.image[1,:-40:8] for v in views[:48]])
    center=x[:,:,:-40:8].float()
    step=(x[:,:,1:-39:8].float()-center).abs()
    wide=(x[:,:,2:-38:8].float()-center).abs()
    rms=step.square().mean((1,2)).sqrt().mean()
    hi,lo=step.mean(),wide.mean()
    # Locate nearest angular support. Use a longitudinal adjustment to
    # favor camera motion that leaves surface detail at a similar position.
    eye=bases[:,12:15]*(1.1/radius)
    axis=bases[:,8:11]
    off=eye[None,:,:]-eye[:,None,:]
    turn=axis[None,:,:]-axis[:,None,:]
    lateral=(off*off).sum(2)
    rotation=(turn*turn).sum(2)
    angle=(off*axis[:,None,:]).sum(2)
    cost=lateral+.255*.255*rotation+.255*(off*turn).sum(2)-.45*angle.square()
    cost.fill_diagonal_(1.e6)
    support=lateral.gather(1,cost.argmin(1,keepdim=True)).sqrt().mean()
    angular=rotation.gather(1,cost.argmin(1,keepdim=True)).sqrt().mean()
    return torch.stack([hi/(rms+1.e-6),hi/(lo+1.e-6),support,angular]).tolist()


def detail_budget(cameras, count):
    # A robust estimate of detail at the scale of a typical new splat.
    # Dense input clouds also tend to have higher projection cost per view.
    line = torch.stack([c.target[1,::6,::2] for c in cameras[:20]]).float()
    detail = (line[:,:,1:]-line[:,:,:-1]).abs().clamp_max_(.16).mean().item()
    area = cameras[0].width*cameras[0].height
    factor = (area/420000)**area_power * (detail/.042)**detail_power * (120000/count)**density_power
    # Spend extra capacity on fine texture without expanding the
    # low-detail floor. Keep the original ratio of stereo seeds
    # to the base budget, allowing more splits on detailed views.
    detail_scale = 1. + .115 * min(1.,max(0.,(detail-.029)/.022))
    target = budget * detail_scale
    goal = int(max(smallest, min(mass_cap, target*factor)))
    samples = max(75000,int(goal*(seeds/target)))
    log(f"detail {detail:.5f} factor {factor:.3f} budget {goal} seeds {samples}")
    return goal, samples, detail, area


def refine(engine, radius, coarse, degree, pulse, goal):
    from native import copy_model, select_points
    phase=2.*pulse/max(1.,cycles-1.)-1.
    if smooth_growth:
        remaining = cycles - pulse
        delta = goal-engine.n
        k = min(int(engine.n*growth), max(0, int(delta/(remaining**smooth_growth))))
    else:
        k = min(max(0,goal-engine.n), int(growth*engine.n))
    settings = (4. if coarse else 1., opacity_floor+prune_fade*phase,
                mass_floor, min_support, grad_floor, abs_mix, hits_power,
                stat_offset, view_bias, opacity_bias, radius_bias+phase*size_fade, cancellation)
    indices, original, parents = select_points(engine, k, settings)
    bands = 0 if degree==0 else (3 if degree<=2 else 6)
    copy_model(engine, indices, parents, (inherit<<1)|reset_opacity, bands,
               sep+phase*split_fade, shrink+phase*width_fade, other,
               alpha_ceil,alpha_factor,shape_factor,split_rms if pulse<rms_pulses else 0.)
    if shrink_alpha:
        engine.params[0][original:,3].sub_(shrink_alpha+phase*alpha_fade)
    if reorder and pulse in (0,cycles-1):
        copy_model(engine, spatial_order(engine.params[0],radius), bands=bands)



@torch.no_grad()
def training(ctx, field=False, basis=2, control=None):
    start = ctx.start
    views, pc = ctx.views, ctx.pc
    position_step = getattr(control, 'position_step', lr_pos)
    color_step = getattr(control, 'color_step', lr_dc)
    # Fitting already owns an initialized renderer and its workspace.
    fit = ctx.engine
    reduced, phases, offsets = ctx.reduced, ctx.phases, ctx.offsets
    # Share brightness across channels and fit first-order chroma after splitting.
    assert mono and align
    radius = pc.spatial_lr_scale
    fit.params[0][:,3].fill_(initial)
    goal, samples, detail, area = detail_budget(reduced, fit.n)
    # Low contrast gives a weak gradient on footprint size. Keep some
    # extra support there after growing and stabilizing the topology.
    smooth = min(1., max(0., (.040-detail)/.018))
    final_pressure = contract_late - .006*smooth
    # A large target can resolve narrower features. Gradually reduce
    # the training filter as center and scale estimates improve.
    goal,samples=control.setup(detail)
    begin_motion=registration_start-.074*min(1.,control.high*2.6)
    density = min(1., max(0., (goal-800000)/650000.))
    # The total sample count approximates the cost of a pass over the
    # training cameras. Make room for more revisits when both the pass
    # is expensive and a smaller model can resolve the observed detail.
    workload = min(1., area*len(views)*1.e-8)

    anchors = fit.n
    from native import finish_model
    strength = 1.
    extra_density = 0.
    if seeds:
        from native import add_stereo
        # Repeated points are most costly in regions with high detail,
        # where a limited number of initial points has to capture many edges.
        textured = min(1., max(0., (detail-.022)/.027))
        spacing_factor = 1.-distribution_weight*(1.-textured)
        sky_min = sky_floor + distant_weight*(1.-textured)
        # The existing landmarks can be sparse relative to the detail
        # budget. Fill those gaps with more, slightly smaller stereo points.
        extra_density = min(1., max(0., (.15-anchors/goal)/.13))
        samples = int(samples*(1.+.187*extra_density))
        size = seed_size*(1.-.075*extra_density)
        logit = seed_logit-.14*extra_density
        depth_scale = seed_thin-.159*extra_density
        extra=add_stereo(fit,reduced,radius,samples,spacing,size,logit,rounds,
                         texture_power+.169*extra_density,support_power+.0925*extra_density,seed_bias,depth_scale,(sky,sky_radius,sky_size,sky_min,sky_alpha,sky_deviation,sky_edge,sky_light),
                         (linear,quartic,pedestal) if learn_lens else None,
                         (seed_voxel*spacing_factor,repeat_weight,seed_contrast,seed_trust,match_loss,match_support,
                          anchor_penalty,candidate_floor,seed_mixing,target_tone+.54*extra_density,cal_gain,cal_offset,
                          mass_power,voxel_lod,voxel_base,candidate_temp-.055*extra_density,seed_loose,seed_confidence,seed_agreement))
        if learn_lens:
            observed = fit.calibration[0].item()
            # Suppress weak radial trends and allow stronger correction
            # when landmarks consistently darken at large image radii.
            response = .72 * max(0., observed / .72)**cal_power
            strength = max(0., min(cal_limit, response*cal_gain+cal_offset))
            log(f"radial response {observed:.4f}, using {strength:.4f}")
        torch.cuda.synchronize()
        log(f"stereo +{extra} in {time.perf_counter()-start:.4f}s")
    from native import fit_geometry
    order = spatial_order(fit.params[0],radius).int()
    fit_geometry(fit,order,anchors,adapt,align,thin-.186*extra_density,adjust-.1882*extra_density)
    torch.cuda.synchronize()
    bins = torch.empty((fit.tiles,4096),device='cuda',dtype=torch.int32)
    failures = {}
    if device_counts:
        # In this mode a tile overflow discards that step before the optimizer.
        # Route the camera to the synchronous path on its next visit.
        status = torch.zeros(len(views),device='cuda',dtype=torch.int)
        fit.reserve(max(fit.work.capacity, int(device_counts*goal)+550000))
    limit_time=control.cutoff-0.0030*max(0., (goal-700000)/1.e6)
    if occlude:
        pitch=((max(c.width for c in phases[0])+7)//8)*(1<<depth_grid)
        cells=pitch*((max(c.height for c in phases[0])+7)//8)*(4 if depth_grid==2 else 2)
        zbuf=torch.full((len(views),cells),1.e8,device='cuda')
    if field:
        cols=max((c.width+3)//4 for c in fit.cameras)
        rows=max((c.height+3)//4 for c in fit.cameras)
        channels = 13
        fit.grid=torch.full((len(views),rows,cols,channels),-128,device='cuda',dtype=torch.int8)
        # Rotation, optical centre and intrinsics for the local bias bases.
        def descriptor(c):
            p=c.pose
            return [*p[:3],p[15]*.25,*p[3:6],p[16]*.25,*p[6:9],c.width*.125,*p[12:15],c.height*.125]
        fit.bases=torch.tensor([descriptor(c) for c in fit.cameras],device='cuda')
        fit.offsets=offsets
        fit.radius=radius
        fit.spectrum=image_spectrum(views, fit.bases, radius)
    warmup = time.perf_counter()-start
    # If stereo initialization took unusually long, leave a short but
    # useful fitting pass. All extra work counts in the measured total.
    if hasattr(ctx,'fit_seconds'):
        limit_time=max(limit_time,warmup+.088)
    if pose_samples:
        from native import diversify
        poses = (type(fit.cameras[0])*len(views))(*fit.cameras)
    order = []
    visits = [0]*len(views)
    cycle_rng=random.Random(718)
    permutations=[cycle_rng.sample(range(4),4) for c in views]
    from native import sample_tail
    snapshots, weight = 0, 0.
    # Weight structural similarity more heavily on highly textured inputs.
    detail_level = min(1.,max(0.,(detail-.026)/.028))
    # Prune before the first snapshot so all averages use the same indices.
    # Less texture means smaller color derivatives even on useful surfaces.
    # Reduce the discarded fraction in proportion to the measured detail.
    fraction = trim * min(1., (detail / trim_detail)**trim_power)
    pruning = fraction>0 and trim_time<tail_begin
    # In textured views more independent samples contribute to each patch.
    # A tighter selection there speeds up fitting of fine details.
    cutoff=max(gate_low,min(gate_high,grad_gate*(detail/.046)**gate_power))
    fit.registration=offsets.new_zeros((len(views),128)) if registration_gain else None
    greens=[]
    for c in fit.cameras:
        item=1 if c.rgb8 else 2
        ptr=c.image+item*c.width*c.height
        greens.append(tuple(ptr+item*((k&1)+c.width*(k>>1)) for k in range(4)))
    sh_age = 0
    angular = 1.
    dc_gain, sh_gain, sh_penalty = 1., 1., 0.
    opacity_weight = .33
    final_degree = degree3
    start_degree = degree2
    it = 0
    epoch = 0
    fence = torch.cuda.Event() if in_flight else None
    pulse = 0
    last = 0
    pairs = 0
    # On short fits a subset of the cameras has no measurement of
    # the final residual yet. Keep some time for forward-only refreshes.
    refresh=min(getattr(control,'refresh',0.),max(0.,(limit_time-warmup-.025)*.069))
    finish=limit_time
    limit_time-=refresh
    latest=[-1]*len(views)
    prev_elapsed = warmup
    # Keep some of the first pass if an early batch stalls. This is
    # additional wall time, charged in full on this request.
    recover=.048 if hasattr(ctx,'fit_seconds') else 0.
    while True:
        elapsed = time.perf_counter()-start
        if recover and elapsed-prev_elapsed>.021 and elapsed-warmup<.144 and pulse<cycles:
            bonus=min(recover,elapsed-prev_elapsed-.008)
            limit_time+=bonus
            finish+=bonus
            recover-=bonus
        if elapsed >= limit_time:
            break
        # Preserve the annealing interval after an early initialization stall.
        if elapsed-prev_elapsed>.012 and elapsed<limit_time-.024 and pulse<cycles:
            warmup+=elapsed-prev_elapsed-.005
        prev_elapsed=elapsed
        f = (elapsed-warmup)/max(.001,limit_time+.002-warmup)
        it += 1
        if not order:
            order = list(range(len(views)))
            random.shuffle(order)
            if pose_samples:
                order = diversify(poses, order, radius, pose_samples, pose_history)
            offsets.sub_(offsets.mean(0)*centering)
            if device_counts and epoch:
                failures = {i:v for i,v in enumerate(status.tolist()) if v}
            epoch += 1
        coarse = f<coarse_end
        strided = not coarse and (f<full_start or it%full!=0)
        if control.display and f>=control.begin_display and it%control.display_stride==0:strided=False
        decay = min(1., end_offset + (1.-f)*decay_rate)
        poslr = radius * position_step * math.exp(-pos_decay*f**pos_shape)
        degree = 0 if f<start_degree else (2 if f<final_degree else 3)
        sh_lr = 0.
        if degree and it%sh_int == 0 and sh_age < control.sh_budget*(f-start_degree):
            sh_age += 1
            sh_lr = lr_sh*angular*sh_gain*bias(sh_age)*decay**sh_decay
        corr = math.sqrt(1-beta**it)/(1-beta1**it)
        duration = it-last if reset_opacity else it
        op_corr = math.sqrt(1-beta**duration)/(1-beta1**duration)
        if adaptive_lr:
            speed=min(2.,max(.5, (elapsed-warmup)*2150/it))
            corr*=speed**adaptive_lr
            op_corr*=speed**adaptive_lr
        coverage = coverage_begin+(coverage_end-coverage_begin)*f
        if footprint:
            # In sparse or smooth regions broad, low-contrast kernels
            # still influence many pixels. Train with less truncation there.
            demand = (.041-detail)/.018
            demand=min(1.,max(-1.,demand))
            coverage=max(.086,min(footprint_limit, coverage+footprint*demand*(f+footprint_start)))
        dssim = reg+.035*detail_level
        l2 = early_l2 if f<polish else late
        lattice = 1
        if coarse:
            lattice = coarse_stride
        if strided and f<stride_end and stride>2:
            lattice = stride
        phase = ((it*7+it//13) % (lattice*lattice))
        sched = Schedule(poslr*corr, lr_scale*corr*decay,
                         lr_quat*corr*decay,lr_alpha*op_corr*decay**alpha_decay*(1.+.58*(f-.5)),
                         color_step*corr*decay*dc_gain,sh_lr,dssim,
                         coverage, degree, it, 1/radius,
                         lattice,phase,mono,filter_var,sharpness,beta,
                         travel,local_lr,penalty,importance,sparse)
        if coarse:
            sched.filter_var=coarse_filter
            sched.compensation=coarse_factor
        else:
            sched.compensation=alpha_filter if f>=compensation_start else 0.
            sched.filter_var=filter_var+ramp_var*(1-f)-density*(.008+.036*f)
        sched.fill=getattr(control,"fill",0.)
        sched.curve=curve
        sched.relative_scale=relative_scale
        sched.grad_gate=cutoff
        sched.contract=contract if f<contract_end else final_pressure
        sched.logit_bias=logit_bias*opacity_weight if f<contract_end else 0.
        sched.transparency=transparency
        sched.axis_power=axis_power if f<axis_end else 0.
        sched.axis_norm=axis_norm
        sched.depth_move=depth_move-1.
        sched.look_pos=lookahead*look_pos
        sched.look_shape=lookahead*look_shape
        sched.look_dc=lookahead*look_dc
        sched.look_alpha=lookahead*look_alpha
        sched.epsilon=warm_eps*(1.e-9*(1-f))
        sched.color_rate=color_rate
        if radius_begin<=f<radius_end:
            sched.radius_limit=radius_limit
            sched.area_limit=area_limit
            sched.radius_decay=radius_decay
            sched.max_stretch=max_stretch
            sched.relative_radius=relative_radius
        sched.skip_grad = skip_grad
        if f>=cull_start:
            sched.cull_alpha=cull_alpha
            sched.cull_size=cull_size
        sched.tstop=min_transmit
        sched.astop=min_alpha
        sched.unpremultiply=unpremultiply
        sched.chroma_sh=color_sh if pulse==cycles and f>color_start else 0.
        sched.upper=higher_rate
        sched.regularize=harmonic_decay+sh_penalty
        sched.luma=perceptual_luma
        sched.beta1=beta1
        sched.position*=1.-pos_ramp*max(0.,1.-f*6.)
        sched.opacity*=1.-alpha_ramp*max(0.,1.-f*6.)
        sched.pos_momentum=pos_momentum
        sched.wide_rate=wide_rate
        sched.size_rate=size_rate
        sched.near_rate=near_rate
        sched.rot_power=rot_power
        sched.smooth=smooth_l1
        sched.sscontrast=ss_contrast
        sched.sslevel=ss_level
        # Start per-camera exposure fitting after the early geometry pass,
        # even for expensive scenes with relatively few training iterations.
        sched.expstart = 0 if f>exposure_begin else it
        sched.exprate=exposure_rate
        if f>=texture_begin:
            sched.edges=edges
            sched.edge_l2=edge_l2
            sched.ss_power=ss_power
        if f>metric_start:
            sched.dssim+=reg_slope*(f-.5)
            sched.chroma=chroma_grad
            sched.focus=focus
        sched.linear,sched.quartic,sched.pedestal=strength*linear,strength*quartic,pedestal
        sched.bins = bins.data_ptr() if fit.n<=524288 else None
        i = order.pop()
        if strided and lattice==1:
            # Each camera visits all four pixel offsets exactly once
            # per cycle, in an independently shuffled order.
            pick = permutations[i][visits[i] % 4]
            visits[i] += 1
            cameras = phases[pick]
        else:
            cameras = reduced if coarse else fit.cameras
        camera = cameras[i]
        if not strided and not coarse and lattice==1:control.sample(sched,f)
        if occlude and strided and lattice==1 and f>depth_start:
            sched.zbuf = zbuf.data_ptr()+i*cells*4
            sched.pitch = pitch
            sched.depth_grid=depth_grid
            sched.occlude = occlude
            # Refresh without culling periodically, including cameras which
            # were occluded by early, less accurate surfaces.
            sched.guard = 0. if (epoch+i)%depth_period==0 else depth_guard
            sched.depth_radius=depth_radius
            sched.depth_max=depth_max
        if device_counts and sched.bins and (coarse or strided) and i not in failures:
            sched.failed = status.data_ptr() + 4*i
        if field and f>=backup_at and strided and lattice==1:
            sched.backup=fit.grid.data_ptr()+i*rows*cols*channels
            sched.cols,sched.rows,sched.channels,sched.basis=cols,rows,channels,basis
            sched.phase=pick
        if fit.registration is not None and f>=begin_motion:
            if strided and lattice==1:
                sched.green=greens[i][pick]
                sched.pitch_full=fit.cameras[i].width
            sched.warp=fit.registration.data_ptr()+512*i
            sched.warp_rate=registration_gain*(registration_first if f<registration_switch else registration_final) if f<registration_end else 0.
            if f<exposure_begin:
                sched.expstart=0
                sched.exprate=.12
        # At high revisit counts, alternate registration and geometry-only
        # updates. Always retain the estimated displacement in projection.
        if ctx.clock==.5 and epoch>=4 and (epoch+i)%2:
            sched.expstart=it
        if pulse==cycles:
            control.step(fit,sched,f,it,i)
            if sched.backup:latest[i]=it
        pairs += fit.step(camera, sched, l2=l2, threshold=.17)
        # Clock jitter must not cause adjacent refinements with no
        # observations for the second split.
        if (pulse<cycles and f >= (refine_until/cycles)*(pulse+1)
                and it-last >= min(48, max(2, it*.32/(pulse+1)))):
            if not pulse and visibility_power:
                visibility = fit.stats[:,2].mean().item()/it
                # Sparse visibility gives fewer independent observations
                # per splat. Adapt the rate of directional appearance learning.
                # When many points project into each training view, favor
                # lower opacity early to reduce occlusion by uncertain surfaces.
                # Scale color updates with the early observation rate.
                # A splat seen only occasionally needs extra regularization.
                sparse_weight=max(0.,min(1.,(.46-visibility)/.32))
                dense_weight=max(0.,min(1.,(visibility-.46)/.26))
                dc_gain=1.-sparse_dc*sparse_weight+dense_color*dense_weight
                sh_gain=1.-sparse_sh*sparse_weight+dense_color*dense_weight
                sh_penalty=sparse_decay*sparse_weight
                opacity_weight=max(.12,min(1.,(visibility-angular_target)*4.))
                angular=max(angular_floor,min(angular_limit,(visibility/angular_target)**angular_power))
                final_degree=degree3+(1.-angular)*angular_degree
                start_degree=degree2+(1.-angular)*angular_timing
                scale=max(.76,min(1.135,(.48/max(.02,visibility))**visibility_power))
                # An inexpensive view leaves room for a denser reconstruction.
                # Estimate throughput only after the first interval of training.
                rate = it / max(1.e-4, elapsed - warmup)
                extra = min(capacity_limit,max(1.,(rate/capacity_rate)**capacity_power))
                goal = control.goal
                if field:
                    # Estimate final resampling cost from dimensions, visible
                    # mass and the number of independent camera bases.
                    per_view = 33. + 70.*(area/420000) + 252.*(goal*1.e-6)*max(.01,visibility)**.89
                    reserve = .0375 + 1.05e-6 * per_view * len(views)
                    limit_time -= min(.18,reserve)
                log(f"visibility {visibility:.4f} goal {goal} limit {limit_time:.4f}")
            refine(fit, radius, coarse, degree, pulse, goal)
            pulse += 1
            if pulse==cycles and (field or tail_n or trim):
                fit.radiance=torch.empty((fit.n,3,15),device='cuda',dtype=torch.float32)
            log(f"{elapsed:.3f}s it={it} n={fit.n} pairs={pairs//(it-last)}")
            pairs=0
            last = it
        control.reduce(fit,f,it,strength)
        if pruning and f >= trim_time and pulse == cycles:
            from native import trim_points
            trim_points(fit, int(fit.n*(1.-fraction)), trim_alpha, trim_color, trim_eps)
            pruning = False
        if (snapshots < tail_n and pulse==cycles and
                f >= tail_begin+(1.-tail_begin)*snapshots/tail_n):
            weight *= tail_fade
            sample_tail(fit, False, weight/(weight+1.), tail_geo, tail_color, tail_sh)
            weight += 1.
            snapshots += 1
        # Drain the queue more often near the cutoff so the last
        # camera batch leaves time for SH expansion and delivery.
        if fence is not None and f<.964:
            # Wait for a previous camera while the CUDA stream processes
            # its successors. The queue stays bounded, and a few steps
            # can execute while the next batch is being prepared.
            if (it+in_flight)%batch_steps==0:fence.record()
            if it%batch_steps==0:fence.synchronize()
        elif it%batch_steps==0 or (f>.979 and it%3==0):
            torch.cuda.synchronize()
    if refresh and it and control.lamp.grid is not None and pulse==cycles:
        sched.importance=-8
        sched.sh=0.
        sched.stride=1
        sched.mult=coverage_end
        sched.filter_var=filter_var
        sched.warp_rate=0.
        sched.samples=None
        sched.angular=None
        sched.zbuf=None
        sched.guard=0.
        sched.bins=bins.data_ptr() if fit.n<=524288 else None
        for count,i in enumerate(sorted(range(len(views)),key=latest.__getitem__)):
            if count%6==0:torch.cuda.synchronize()
            if time.perf_counter()-start>=finish:break
            pick=permutations[i][visits[i]%4]
            if fit.registration is not None:sched.warp=fit.registration.data_ptr()+512*i
            sched.failed=status.data_ptr()+4*i if sched.bins else None
            control.lamp.collect(sched,1.,i)
            sched.basis=949 if latest[i]>=0 else 1000
            fit.step(phases[pick][i],sched)
    if device_counts:
        log(f"fallback cameras={len(failures)}")
    log(f"it={it} n={fit.n} pairs={pairs//max(1,it-last)} sh={sh_age}")
    if snapshots:
        weight *= tail_fade
        sample_tail(fit, True, weight/(weight+1.), tail_geo, tail_color, tail_sh)
    # Release the per-tile keys before assembling the output model.
    del bins
    fit.it=it
    fit.sh_age=sh_age
    fit.angular=angular
    fit.gains=(dc_gain,sh_gain)
    fit.failures=failures
    # Support for the directional correction grows with repeated
    # observation of the same lattice phases.
    fit.revisits = it/len(views)
    fit.detail = detail
    return fit, strength if learn_lens else 0.
