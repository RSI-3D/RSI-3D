"""Fit one base model. Prune in small steps and adapt every lower rate to the images."""
import torch
import math,random,os,json,time
from native import Schedule,copy_model,sample_tail
import train as T
from rd_codec import Frame,Settings
from rsi_package import package

class Plan:
    mid_steps=693
    end_steps=3072
    interval=.054
    split=0.
    split_cap=2.95
    split_sep=.86
    split_by='gradient'
    split_min=0.
    split_soft=.2
    position=.000036
    scale=.016
    rotate=.0025
    opacity=.059
    dc=.00484
    sh=.00411
    strength=1.29
    final=.21
    harmonic_penalty=.0026
    interval_sh=19
    full=0
    full_final=0
    error=24.
    structure=.295
    edge=.84
    edge2=3.3
    sharp=.44
    visits=0
    support=.73
    angpow=1.
    late_ema=0
    gate=.012
    contrast=-.44
    ss_power=-.072
    shape_prior=0.
    axis=.37
    random_phase=False
    slow=0.
    lowpass=.385
    focus=.08
    cull=.005
    skip=.039
    relscale=.22
    grad_decay=.984
    first=.53
    alpha_decay=0.
    contract=0.
    init_steps=775
    l2exp=.96
    per_view=0.
    per_mass=0.
    align=0.
    weighted=0.
    absolute=0.
    diagnostics=False
    measure=2.18
    rate_pressure=0.
    color_rate=0.
    momentum=.88
    width_rate=.9
    local_scale=.59
    depth_move=0.
    registration_steps=0
    registration_rate=.178
    registration_taper=.16
    registration_level=0
    trans=-.16
    peak=2.49
    peak_at=394000.
    peak_start=1.
    peak_slope=.342
    collect=2.37
    reset=.81

class Continuation:
    def __init__(self,ctx,engine,strength):
        self.ctx=ctx
        self.radius=ctx.pc.spatial_lr_scale
        self.fit=engine
        self.motion_age=0
        self.strength=strength
        self.center=torch.stack([v.center for v in ctx.views]).mean(0)
        self.opt=Settings()
        self.plan=Plan()
        # High-frequency training inputs require more points and tolerate
        # a coarser quantizer. Use one continuous rule across the batch.
        detail=max(0.,min(1.,(engine.detail-.022)/.030))
        self.detail=detail
        self.opt.scale=.159+.035*detail
        self.opt.xyz=.000283+.000089*detail
        self.opt.alpha=21-round(4*detail)
        self.opt.y_step=.0126+.0029*detail
        self.opt.c_step=.0116+.0024*detail
        self.opt.extra=-2
        self.opt.dictionary=1.46-.52*detail
        self.opt.price=.000145+.00021*detail
        self.opt.pos_steps=1160
        self.opt.dc_steps=900
        self.history=[]
        self.effect=None
        self.changes=None
        self.peak=1.
        self.lighting=True
        self.benefit=None
        self.ranking="energy"
        self.measure_angles=self.opt.visible
        self.rng=random.Random(2771)
        self.status=torch.zeros(len(ctx.views),device='cuda',dtype=torch.int)
        self.bins=torch.empty((engine.tiles,8192),device='cuda',dtype=torch.int64)
        self.order=[]
        self.visit=[random.randrange(4) for c in ctx.views]
        self.failures=engine.failures

    def smaller(self,target):
        m=self.fit
        if target>=m.n:
            return
        # Preserve coverage, sensitivity to DC, opacity and fine detail.
        grad,absgrad,views,hits=m.stats.T
        op=m.params[0][:,3].sigmoid()
        color=m.params[1][:,3]
        priority=(op+.01).pow(.82)*(color+.15).pow(.68)*(hits+.5).pow(.16)*(absgrad+.01).pow(.13)
        if self.effect is not None:
            mass,delta,delta2,loss=self.effect.T
            old=priority
            # Compare deletion sensitivity, alpha mass and derivatives on
            # exactly the same state in development.
            if self.ranking=="energy":
                cfg=self.plan
                p,q=delta2+1.e-7,delta+1.e-5
                if self.changes is not None:
                    weighted,align,adj,absolute=self.changes.T
                    if cfg.align:
                        corrected=(p+cfg.align*align).clamp_min(0.)
                        p=torch.maximum(.15*p,corrected)
                        weighted=torch.maximum(.15*weighted,weighted+cfg.align*adj)
                    if cfg.weighted:
                        relative=((weighted+1.e-5)/p).clamp(1.,36.)
                        p=p*relative.pow(cfg.weighted)
                        q=q*relative.pow(cfg.weighted)
                    if cfg.absolute:
                        q=q*((absolute+1.e-6)/(delta+1.e-5)).clamp(.06,1.).pow(cfg.absolute)
                priority=p.pow(cfg.l2exp)*q.pow(1.-cfg.l2exp)
                if cfg.per_mass:priority*= (mass+.2).pow(cfg.per_mass)
                if cfg.per_view:priority*= (views+6.).pow(cfg.per_view)
                if cfg.rate_pressure:
                    spread=m.params[1][:,:3].amax(1)-m.params[1][:,:3].amin(1)
                    priority*=(1.+spread.clamp_max(5.)*.056).pow(-cfg.rate_pressure)
            elif self.ranking=="mass":
                priority=(mass+1.e-5).pow(.63)*(color+.1).pow(.31)*(op+.02).pow(.25)
            elif self.ranking=="mix":
                priority=(delta2+.0004).pow(.33)*(loss+.001).pow(.20)*(mass+.01).pow(.20)*old.pow(.31)
            elif self.ranking=="cost":
                priority=(delta2+.0012*mass+1.e-6).pow(.52)*(loss+.0001).pow(.25)*old.pow(.18)
            elif callable(self.ranking):
                priority=self.ranking(m,self.effect,old)
        self.allocate(priority,target)
        self.effect=None
        self.changes=None

    def allocate(self,priority,target):
        m=self.fit
        cfg=self.plan
        splits=min(int(target*cfg.split),target//3,int((m.n-target)*.6))
        order=torch.topk(priority,target-splits,sorted=False).indices.sort().values
        if splits:
            # Reinvest a small part of each pruning budget in resolving
            # edges on broad Gaussians which have survived the cull.
            grad,mag,views,hits=m.stats.T
            cancel=(mag+.001)/(grad+.11*mag+.001)
            size=m.params[1][:,:3].max(1).values
            op=m.params[0][:,3].sigmoid()
            if cfg.split_by=='color':
                score=priority*cancel.pow(1.2)*size.mul(.3).exp()
            elif cfg.split_by=='mass':
                score=(hits+1).pow(.95)*(mag+.001).pow(.45)/(views+10).pow(.6)
            else:
                score=(mag+.001)*(hits+1).pow(.36)*cancel.pow(1.35)*op.pow(.45)*size.mul(.25).exp()/(views+9).pow(1.08)
            scores=score[order]
            choice=torch.topk(scores,splits,sorted=False).indices
            alive=torch.ones_like(order,dtype=torch.bool)
            alive[choice]=False
            chosen=order[choice]
            put=torch.cat([order[alive],chosen,chosen])
            copy_model(m,put,splits,0,7,cfg.split_sep,.55,.045,cfg.split_cap,.26,-.1,.45)
            m.params[0][-2*splits:,3].clamp_(max=cfg.split_cap).sub_(cfg.split_soft)
        else:
            copy_model(m,order,bands=7)
        self.effect=None

    def sample_error(self,camera,index,s):
        # Estimate the residual noise floor of the base model. High
        # remaining error favors spending bytes on additional splats.
        w,h=camera.width,camera.height
        x=torch.arange(3,w,8,device='cuda')-.5*(w-1)-camera.dx
        y=torch.arange(3,h,8,device='cuda')-.5*(h-1)-camera.dy
        r=(x.square()+y.square()[:,None])/(w*w)
        gain=s.linear*(.119-r)+s.quartic*(.022-r.square())
        target=camera.target[:,3::8,3::8].float()
        corrected=target
        for _ in range(2):
            corrected=target-gain*(corrected+s.pedestal+(.25*corrected-.98*corrected.square().square())*s.curve)
        offset=self.ctx.offsets[index]
        t=corrected*(1+offset[3])+offset[:3,None,None]-.45*offset[3]
        rgb=self.fit.memory['colors'][:h*w].view(h,w,4)[3::8,3::8,:3]
        err=(t-rgb.permute(2,0,1)).clamp(-.6,.6)
        return -10.*err.square().mean().clamp_min(1.e-7).log10()

    def opacity_range(self):
        cfg=self.plan
        if cfg.peak==1.:return
        n=self.fit.n
        if cfg.peak_at:
            f=min(1.,max(0.,math.log2(cfg.peak_at/n)*cfg.peak_slope))
            peak=cfg.peak_start+f*(cfg.peak-cfg.peak_start)
        else:
            peak=cfg.peak
        if self.peak!=peak:
            # Preserve the old field when introducing the extended range.
            t=self.fit.params[0][:,3]
            t.copy_((t.sigmoid()*(self.peak/peak)**cfg.reset).clamp(.0002,.9998).logit())
            self.peak=peak
            self.opt.peak=peak

    def export_fields(self):
        # The final columns of the scale and DC buffers are an importance
        # weight and iteration stamp. Keep them out of parameter averaging.
        p,s,q,d,h=self.fit.params
        return [p,s[:,:3],q,d[:,:3],h[0],h[1],h[3]]

    def adapt(self,steps,adjust=0,observe=False,sample=False,frame=None):
        ctx=self.ctx
        m=self.fit
        strength=self.strength
        if not adjust:self.opacity_range()
        radius=self.radius
        dc_gain,sh_gain=m.gains
        cfg=self.plan
        if observe and self.measure_angles:
            m.info=torch.zeros((143,m.n),device='cuda')
            extent=min(steps,round(len(ctx.views)*self.opt.passes))
        if not adjust and self.ranking!='base':
            if self.effect is None:
                self.effect=torch.zeros_like(m.stats)
            if self.changes is None and (cfg.diagnostics or cfg.align or cfg.weighted or cfg.absolute):
                self.changes=torch.zeros_like(m.stats)
                if not hasattr(self,'pixel_errors'):self.pixel_errors=torch.empty_like(m.memory['colors'])
            window=min(steps,round(cfg.measure*len(ctx.views))+2)
        noise=[]
        mean=cfg.collect if observe else 0.
        if mean:
            length=min(round(steps*.60),max(1,round(len(ctx.views)*mean)))
            stride=max(1,length//14)
            events=set(range(steps-1,steps-length-1,-stride))
            buf=None
            seen=0
        pulses=None
        if frame is not None and frame.opt.pulses:
            import softshape
            opt=frame.opt
            count=opt.pulses
            pulses={int(steps*(opt.snap_stop-(opt.snap_stop-opt.snap_start)*k/max(1,count-1))):
                    1.-.56*k/count for k in range(count)}
        # A new rate inherits the optimizer state and iteration stamps.
        for j in range(steps):
            f=j/steps
            if not self.order:
                self.order=list(range(len(ctx.views)))
                self.rng.shuffle(self.order)
                ctx.offsets.sub_(ctx.offsets.mean(0)*.96)
                self.failures.update({i:v for i,v in enumerate(self.status.tolist()) if v})
            i=self.order.pop()
            self.visit[i]+=1
            use_full=(cfg.full and j%cfg.full==0) or (cfg.full_final and (adjust or observe) and j%cfg.full_final==0)
            c=m.cameras[i] if use_full else ctx.phases[self.visit[i]%4][i]
            m.it+=1
            sh=0.
            if m.it%cfg.interval_sh==0 and not adjust:
                m.sh_age+=1
                sh=cfg.sh*sh_gain*m.angular**cfg.angpow*T.bias(m.sh_age)*(.88-.57*f)
            step=(.89-(.89-cfg.final)*f)*cfg.strength if not adjust else 0.
            if adjust==1:
                step=.44*(1.-.77*f)
            s=Schedule(radius*cfg.position*step if not adjust else 0.,cfg.scale*step,cfg.rotate*step,cfg.opacity*step,
                       dc_gain*(cfg.dc*(.91-.62*f) if not adjust else (.0048 if adjust==1 else .0026)*(1.-.85*f)),
                       sh,cfg.structure,cfg.support,3,m.it,1/radius,1,0,1,.274,cfg.sharp,cfg.grad_decay,
                       .64,cfg.local_scale,0.,2,0)
            s.compensation=T.alpha_filter
            s.fill=self.opt.fill
            s.peak=self.peak
            s.curve=T.curve
            s.relative_scale=cfg.relscale
            s.logit_bias=cfg.alpha_decay if not adjust else 0.
            s.contract=cfg.contract if not adjust else 0.
            s.depth_move=cfg.depth_move
            s.color_rate=cfg.color_rate
            s.grad_gate=cfg.gate
            s.axis_power=cfg.axis if not adjust else 0.
            s.axis_norm=.92
            s.transparency=cfg.trans
            s.look_pos=s.look_alpha=s.look_shape=s.look_dc=.18
            s.radius_limit=.235 if adjust!=2 else 0.
            s.radius_decay=.02
            s.skip_grad=cfg.skip
            s.cull_alpha=cfg.cull
            s.tstop=.002
            s.astop=T.min_alpha
            s.unpremultiply=1
            s.chroma_sh=.45
            s.upper=.82
            s.regularize=cfg.harmonic_penalty
            s.luma=.1
            s.beta1=cfg.first
            s.pos_momentum=cfg.momentum
            s.wide_rate=cfg.width_rate
            s.size_rate=590.
            s.near_rate=.60
            s.rot_power=-.11
            s.smooth=.004
            s.sscontrast=.030
            s.sslevel=.027
            s.exprate=.46 if not adjust else .13
            s.edges=cfg.edge
            s.edge_l2=cfg.edge2
            s.ss_power=cfg.ss_power
            s.chroma=cfg.contrast
            s.focus=cfg.focus
            # Dampen slowly varying residuals that can be corrected by
            # the projected lighting packet. Keep most of the DC loss
            # when fitting the final constant colors with shape fixed.
            s.lowpass=cfg.lowpass*(.52 if adjust==2 else 1.)
            if self.benefit is not None:
                s.lowpass*=min(1.53,.65+7.4*self.benefit)
            s.linear,s.quartic,s.pedestal=strength*T.linear,strength*T.quartic,T.pedestal
            s.bins=self.bins.data_ptr()
            if m.registration is not None:
                s.warp=m.registration.data_ptr()+i*512
                if not adjust and self.motion_age<cfg.registration_steps and m.n>=cfg.registration_level and not use_full:
                    # Camera motion update on the current phased image. The
                    # gradient source is the corresponding full-resolution
                    # green plane. Do not continue calibration in a checkout.
                    cam=m.cameras[i]
                    u=self.visit[i]%4
                    s.green=cam.image+2*(cam.width*cam.height+(u&1)+cam.width*(u>>1))
                    s.pitch_full=cam.width
                    s.warp_rate=cfg.registration_rate*(1.-(1.-cfg.registration_taper)*self.motion_age/cfg.registration_steps)
                    self.motion_age+=1
                    if hasattr(self,'warp_bytes'):del self.warp_bytes
            if i not in self.failures:
                s.failed=self.status.data_ptr()+4*i
            if not adjust and self.effect is not None and j>=steps-window:
                s.effect=self.effect.data_ptr()
                if self.changes is not None:
                    s.changes=self.changes.data_ptr()
                    s.residual=self.pixel_errors.data_ptr()
            if observe and self.measure_angles and j>=steps-extent:
                s.angular=m.info.data_ptr()
            m.step(c,s,l2=cfg.error,threshold=.17)
            if mean and j in events:
                seen+=1
                xs=self.export_fields()
                if buf is None:
                    buf=[x.to(dtype=torch.float32,copy=True) for x in xs]
                else:
                    for dest,var in zip(buf,xs):
                        dest.lerp_(var.float(),1./seen)
            if pulses and j in pulses:softshape.project(frame,m,pulses[j])
            if sample and j%4==0:
                noise.append(self.sample_error(c,i,s))
            if j%48==47:torch.cuda.synchronize()
        if mean:self.tail=buf
        if noise:
            score=float(torch.stack(noise).nan_to_num(28.).median())
            self.detail=.32*self.detail+.68*max(0.,min(1.,(34.5-score)/9.))
            T.log(f'Base training PSNR {score:.2f}, detail {self.detail:.3f}')

    def checkout(self):
        m=self.fit
        self.keep=(m.params,m.state,m.stats,m.sh_grad,m.ptrs,m.it,m.sh_age,
                   self.ctx.offsets.clone(),self.order.copy(),self.visit.copy(),self.rng.getstate())
        copy_model(m,torch.arange(m.n,device='cuda',dtype=torch.int32),bands=7)
        m.params[1][:,3].copy_(self.keep[0][1][:,3])
        m.stats.copy_(self.keep[2])

    def restore(self):
        m=self.fit
        (m.params,m.state,m.stats,m.sh_grad,m.ptrs,m.it,m.sh_age,
         offsets,self.order,self.visit,state)=self.keep
        self.ctx.offsets.copy_(offsets)
        self.rng.setstate(state)
        del self.keep

    def freeze(self,level,opt=None,illuminate=False):
        m=self.fit
        if opt is None:opt=self.opt
        opt.peak=self.peak
        self.checkout()
        # Only the export copy changes. The next pruning step continues
        # from a model whose optimizer state still matches its parameters.
        if opt.average:
            for old,target in zip(self.export_fields(),self.tail):
                old.copy_(torch.lerp(old.float(),target,opt.average))
        frame=Frame(m,self.center,self.radius,self.strength,opt)
        frame.position(m)
        frame.directions(m)
        self.adapt(opt.pos_steps,1,frame=frame)
        frame.shape(m)
        if opt.neighbors:
            import response
            split=opt.dc_steps//(opt.sweeps+1)
            for step in range(opt.sweeps):
                self.adapt(split,2)
                response.update(self,frame,opt,step)
            self.adapt(opt.dc_steps-split*opt.sweeps,2)
        else:
            self.adapt(opt.dc_steps,2)
        if opt.exposure:frame.calibrate(self.ctx)
        if m.registration is not None:
            import motion
            frame.registration=motion.packet(self,level)
        data,parts=frame.stream(m.params[3][:,:3])
        self.restore()
        if illuminate:
            decoded=frame.decoded
            del frame
            extra,correction=self.light(data,decoded,level)
            # The top two bits of the camera count signal optional
            # motion and postfilter blocks, each fully paid per file.
            data=data[:15]+bytes([data[15]|64])+data[16:]+extra+correction
            parts['lighting']=len(extra)
            parts['display']=len(correction)
        return data,parts

    def fraction(self,level):
        if not self.lighting:return 0.
        if self.benefit is None or level>=10000000:
            return .087
        # Estimate the payoff from projected corrections in a training
        # leave-one-out test. High-frequency geometry errors usually
        # have weak support from neighboring rays.
        u=max(0.,min(1.,(self.benefit-.014)/.158))**.87
        octave=max(0.,math.log2(level/500000))
        low=.003+.0018*octave+.00043*octave**2
        high=.065+.010*octave+.0022*octave**2
        return max((2200+11*len(self.ctx.views))/level,low+u*high)

    def light(self,data,decoded,level):
        import rd_codec,rsi_model,lighting as light
        opt=light.Options()
        reserve=self.fraction(level)
        # As the number of coded coefficients grows, extend the
        # spatial bandwidth. The camera projection grid stays fixed.
        budget=level*reserve
        opt.width=192 if budget<85000 else 240 if budget<315000 else 288
        # The transform may use more samples than the projection
        # geometry requires. Keep the atlas aspect ratio independent
        # of the extra level of wavelet analysis.
        rows,cols=self.ctx.views[0].image.shape[-2:]
        h0=max(16,16*round((rows/cols)*opt.width/16))
        opt.aspect=h0/opt.width
        if budget>=73000:
            opt.width=320
            opt.depth=5
        opt.limit=.36
        opt.atlas=448
        opt.chroma=.418
        opt.falloff=.239
        opt.precision=1.19
        opt.delta=.115
        u=min(1.,max(0.,((self.benefit if self.benefit is not None else .12)-.018)/.112))
        opt.gain=.954+.075*u
        opt.motion=0.
        opt.coherence=.21
        opt.confidence=222.
        opt.level=.055
        opt.occlude=100.
        opt.direction=45.
        opt.power=1.78+.33*u
        views=self.ctx.views
        poses=light.pose_data(views)
        pkg=rd_codec.unpack(data,full=True,decoded=decoded)
        draw=rsi_model.prepare(pkg)
        del pkg
        grid=light.measure(draw,views,opt)
        if self.benefit is None:
            w=opt.atlas
            h=2*round(opt.aspect*w/2)
            light.initialize(draw.renderer,poses,h,w,opt)
            light.upload(draw.renderer,grid)
            _,benefit,noise=light.assess(draw,views,steps=68)
            self.benefit=round(max(0.,min(.4,benefit)),5)
            T.log(f'Angular hold-one-out training improvement {self.benefit:.4f} residual {noise:.5f}')
        goal=int(.977*budget)
        packet=light.encode(grid,poses,opt,goal)
        fitted,p,h,w,cfg=light.decode(packet,len(views),grid.device)
        if not draw.renderer.field.texture:
            light.initialize(draw.renderer,p,h,w,cfg)
        light.upload(draw.renderer,fitted)
        import tone
        return packet,tone.fit_filter(draw,views)


    def fidelity(self,level):
        # At high rates the model has enough points to resolve most of
        # the image. Spend more of each additional byte on precision.
        h=max(0.,min(1.,math.log2(level/1300000)*.39))
        d=self.detail
        return h*(1.-.33*d)

    def at_precision(self,level):
        from copy import copy
        h=self.fidelity(level)
        d=self.detail
        a=copy(self.opt)
        a.scale=.155+.045*d-.017*h
        a.xyz=(.000277+.000106*d)*(1.-.177*h)
        a.cap=round(29.-5.*d+2.*h)
        a.alpha=round(21-4.5*d+4.5*h)
        if self.peak>1.18:
            # Retain precision on translucent details when supporting
            # larger opaque interiors. The field class and number of
            # reconstruction levels share one signed header element.
            a.curve_alpha=2
            a.alpha=round(a.alpha*1.38)
        a.y_step=.0124+.0037*d-.0037*h
        a.c_step=.0111+.0035*d-.00285*h
        a.extra=-2+int(h>.59 and d<.73)-int(h<.2 and d>.83)
        a.joint=3
        a.group=2 if level<=1000000 else int(level<=4000000)
        a.limit_size=12
        a.axis_offset=round(-3.+4.*h)
        a.roll_offset=round(.95*h)
        a.book_step=4-round(2*h)
        a.xyz*=1.22-.10*h
        a.y_step*=1.16-.09*h
        a.c_step*=1.09-.04*h
        a.dc_cost=.72-.38*h
        a.metric=.068
        a.dc_round=.78
        a.stabilizer=.10
        a.rotation_price=(.00103+.00037*d)*(1.-.65*h)
        a.protect=.36
        a.dictionary=(1.48-.54*d)*(1.+.285*h)
        a.price=(.000135+.00022*d)*(1.-.53*h)
        a.dictionary*=.817+.192*h
        a.price*=2.17-1.08*h
        # Near the lower endpoint more distinct angular vectors compete
        # with the budget for spatial detail. Relax this limit towards
        # the middle of the curve. Use the dense training residual to
        # emphasize the same trade where point density is limiting.
        low=max(0.,min(1.,math.log2(2050000/level)*.72))
        mid=max(0.,1.-abs(math.log2(level/2000000))*.48)
        a.dictionary*=1.-.292*low-.056*d
        a.price*=1.+.664*low+.57*d
        a.rotation_price*=1.+.45*d
        a.dc_cost*=1.+.67*d
        a.alpha=round(a.alpha*(1.-.195*mid-.090*low))
        a.ridge=.024-.013*h
        a.shrink=.010-.005*h
        a.ksteps=11
        a.average=1.-.58*max(0.,min(1.,math.log2(level/3000000)*.73))
        a.pulses=5
        a.snap=.26
        a.pos_steps=1475
        a.dc_steps=1030
        if level<=1000000:
            # One local search between two color refits. With larger
            # point sets the subpixel changes interact more strongly.
            a.neighbors=3
            a.measurements=1.32
            a.update_strength=.46
            a.damping=.32
            a.angle_price=.00076
        return a

    def target(self,level):
        bpp=8.17-.48*self.detail
        if self.history:
            prev=self.history[-1]
            bpp=(prev['bytes']-prev['parts'].get('lighting',0)-prev['parts'].get('alignment',0))/prev['n']
            bpp+=.335*math.log2(prev['rate']/level)
            bpp+=1.22*(self.fidelity(level)-self.fidelity(prev['rate']))
            # Also charge for the change in the directional budget.
            def budget(k):return max(0.,min(1.,math.log2(2050000/k)*.72))
            bpp-=.188*(budget(level)-budget(prev['rate']))
            bpp+=.15*(self.at_precision(level).extra-self.at_precision(prev['rate']).extra)
        extra=0
        if self.fit.registration is not None:
            import motion
            extra=len(motion.packet(self,level))
        return max(1,int(((.981-self.fraction(level))*level-extra)/bpp))

    def shrink(self,n):
        cfg=self.plan
        # Each deletion changes more pixels in the sparse model. Allow
        # the survivors to move further, then decay the learning rate
        # and spend more steps refitting before the next cull.
        t=max(0.,min(1.,math.log2(806000/n)*1.31))
        cfg.mid_steps=round(693+997*t)
        cfg.end_steps=round(3072+2904*t)
        cfg.interval=.054-.015*t
        # More strongly penalize large edge errors in sparse models.
        sparse=min(1.,max(0.,math.log2(242000/n)*.58))
        cfg.edge=.84-.57*sparse
        cfg.edge2=3.3+10.85*sparse
        cfg.structure=.295+.046*t
        cfg.strength=1.29+.307*t
        cfg.final=.21-.084*t
        cfg.dc=.00484+.00039*t
        cfg.sh=.00411+.00019*t
        self.fit.info=None
        self.tail=None
        while self.fit.n>n*(1.004/(1.-cfg.interval)):
            self.smaller(max(n,int(self.fit.n*(1.-cfg.interval))))
            self.adapt(max(cfg.mid_steps,len(self.ctx.views)+30))
        self.smaller(n)
        self.fit.info=None
        self.adapt(cfg.end_steps,observe=True)
        self.fit.effects=self.effect

    def at_rate(self,level):
        n=self.target(level)
        self.shrink(n)
        data,parts=self.freeze(level,self.at_precision(level),self.lighting)
        if level>=10000000 and len(data)<.83*level:
            # Give the endpoint finer geometry and a larger appearance
            # palette if a scene reaches the count ceiling early.
            alt=Settings()
            alt.xyz*=.28
            alt.extra+=4
            alt.scale*=.55
            alt.alpha=64
            alt.dictionary*=2.
            alt.y_step*=.65
            alt.c_step*=.65
            data,parts=self.freeze(level,alt,self.lighting)
        if len(data)>1.16*level:
            self.shrink(max(1,int(.98*self.fit.n*level/len(data))))
            data,parts=self.freeze(level,self.at_precision(level),self.lighting)
        rec=dict(rate=level,bytes=len(data),n=self.fit.n,parts=parts,detail=round(self.detail,4),evidence=self.benefit)
        self.history.append(rec)
        T.log(f'{rec} time {time.perf_counter()-self.ctx.start:.3f}')
        return data

    def run(self):
        if self.ranking!='base':
            self.adapt(max(len(self.ctx.views),self.plan.init_steps),sample=True)
        levels=json.loads(os.environ['RD_LEVELS'])
        base={400000,500000,707107,1000000,1414214,2000000,2828427,4000000,5656854,8000000,10000000}
        files={}
        count=0
        for level in sorted(base.union(levels),reverse=True):
            if level<min(levels):break
            data=self.at_rate(level)
            if level in levels:
                files['b'+str(level)]=data
                count+=self.fit.n
        return package(files,counts=count,metadata=dict(
            count_rule='Sum of Gaussian counts of all standalone files.',curve=self.history))

def fit(ctx):
    engine,strength=T.training(ctx,False)
    return Continuation(ctx,engine,strength).run()
