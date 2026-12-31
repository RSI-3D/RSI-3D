"""Reduced-view stereo seeds and deadline-limited DC fitting on the 200 ms path."""
import math, random, time, os
import torch
import train as T
from native import add_stereo, fit_geometry, Schedule
import quickfile


def init_stereo(ctx,target):
    m=ctx.engine
    n=m.n
    radius=ctx.pc.spatial_lr_scale
    m.params[0][:,3].fill_(-.28)
    budget=max(0,target-m.n)
    if budget>1800:
        sky=min(7400,budget//12)
        config=(T.seed_voxel,T.repeat_weight,T.seed_contrast,T.seed_trust,T.match_loss,T.match_support,
                T.anchor_penalty,T.candidate_floor,T.seed_mixing,T.target_tone,T.cal_gain,T.cal_offset,
                T.mass_power,T.voxel_lod,T.voxel_base,T.candidate_temp,T.seed_loose,T.seed_confidence,T.seed_agreement)
        add_stereo(m,ctx.reduced,radius,budget-sky,8,2.3,-.49,1,1.04,.79,T.seed_bias,.55,
                   (sky,T.sky_radius,T.sky_size,T.sky_floor,-.33,T.sky_deviation,T.sky_edge,T.sky_light),
                   None,config)
    order=T.spatial_order(m.params[0],radius).int()
    fit_geometry(m,order,n,.46,.85,.96,.61)


def optimize(ctx,deadline):
    m=ctx.engine
    r=ctx.pc.spatial_lr_scale
    bins=torch.empty((m.tiles,4096),device='cuda',dtype=torch.int32)
    status=torch.zeros(len(ctx.views),device='cuda',dtype=torch.int)
    start=time.perf_counter()
    order=[]
    it=0
    while True:
        if it%6==0:
            torch.cuda.synchronize()
            now=time.perf_counter()
            if now>=deadline:break
            f=(now-start)/max(1.e-5,deadline-start)
        if not order:
            order=list(range(len(ctx.views)))
            random.shuffle(order)
        i=order.pop()
        it+=1
        gain=(1.-.64*f)*((1.-.983**it)**.5)/(1.-.49**it)
        s=Schedule(.00031*r*gain,.066*gain,.0095*gain,.18*gain,.019*gain,0.,
                   .28,.18+.26*f,0,it,1./r,1,0,1,.24,.74,.983,
                   T.travel,T.local_lr,T.penalty,0,T.sparse)
        s.bins=bins.data_ptr()
        s.failed=status.data_ptr()+4*i
        s.color_rate=1.
        s.grad_gate=.043
        s.skip_grad=.046
        s.tstop=.008
        s.astop=.008
        s.beta1=.49
        s.smooth=.006
        s.axis_norm=T.axis_norm
        s.sscontrast=.03
        s.sslevel=.027
        s.peak=1.
        s.pos_momentum=.84
        s.size_rate=T.size_rate
        s.near_rate=T.near_rate
        s.wide_rate=T.wide_rate
        s.rot_power=T.rot_power
        s.expstart=it
        m.step(ctx.reduced[i],s,l2=12.)
    return it


def fit(ctx):
    limit=int(os.environ['RD_TARGET_BYTES'])
    m=ctx.engine
    it=0
    target=min(144000,quickfile.capacity(ctx,limit))
    # Leave extra delivery time as both the learned rows and grids grow.
    reserve=.054+min(1.,target/144000)*.009+.010*limit/8e6
    if ctx.reduced:
        init_stereo(ctx,target)
        it=optimize(ctx,ctx.deadline-reserve)
    else:
        # Use the estimated tangent planes directly on a tight clock.
        m.params[0][:,3].fill_(-.96)
        m.params[1][:,:3].add_(-.36).clamp_max_(math.log(.031*ctx.pc.spatial_lr_scale))
    return quickfile.encode(ctx,limit,it)


def fit_short(ctx,limit):
    """Preserve DC updates on unusually slow RGB uploads in the 500 ms tier."""
    m=ctx.engine
    target=min(117000,quickfile.capacity(ctx,limit))
    reserve=min(.040+.007*limit/8e6,max(.012+.006*limit/8e6,ctx.limit_s*.395))
    if ctx.limit_s>reserve+.015:
        init_stereo(ctx,target)
    else:
        m.params[0][:,3].fill_(-.84)
        m.params[1][:,:3].add_(-.36).clamp_max_(math.log(.031*ctx.pc.spatial_lr_scale))
    it=optimize(ctx,ctx.deadline-reserve)
    return quickfile.encode(ctx,limit,it)
