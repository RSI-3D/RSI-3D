"""Stereo, angular quantization and a bounded color recovery pass at 500 ms."""
from compact_fit import Brief
from compress import ramp
import time
import motion
import relight
import train as T


class Half(Brief):
    iterations=3
    begin_display=.813
    display_stride=10

    def __init__(self,ctx,level):
        super().__init__(ctx,level)
        self.fill=.72
        self.guard=min(.096+.022*self.high+.019*(level>=1000000),
                       max(.052,ctx.limit_s*(.375 if self.small else .43)))
        self.fraction=ramp((ctx.limit_s-self.guard-.086)/.176)
        self.price=.57
        self.first_select=.284
        self.last_select=.513
        self.lock_directions=.76
        self.lock_shape=.861
        self.color_step=.01095 if self.small else .0095
        self.position_step=.00017 if self.small else .000146
        T.cycles=2
        T.coverage_begin=.115
        T.sky=20400
        T.rounds=2
        T.refine_until=.195
        T.sh_int=11
        T.degree2=.18
        T.lr_sh=.0075
        T.batch_steps=10
        T.in_flight=2
        T.registration_start=.422
        T.exposure_begin=.355
        T.coarse_end=.14
        T.coarse_stride=1
        T.stride=3
        T.stride_end=.171
        T.initial=-1.42
        T.seed_logit=-1.23
        T.seed_thin=.464
        T.sky_alpha=-1.09
        T.shrink_alpha=.572
        T.pose_samples=15
        T.beta=.981
        T.grad_gate=.041
        T.pos_decay=2.83
        T.reg=.326
        T.pos_ramp=.395
        T.polish=.279
        T.edges=.93
        T.late=44.
        T.early_l2=10.
        T.lr_alpha=.241
        T.lr_scale=.0365
        T.beta1=.439
        T.pos_momentum=.861
        T.coverage_end=.568
        T.cull_alpha=.022
        T.cull_size=.022
        T.occlude=0.
        T.reorder=0
        T.gate_low=.029
        T.adaptive_lr=.13
        T.split_rms=1.31
        if self.lamp:
            self.lamp.start=.459-.107*self.high
            self.lamp.mix=.751
            self.lamp.amount=.902
            self.lamp.gpu_only=True

    def setup(self,detail):
        super().setup(detail)
        d,p=self.detail,self.fraction
        if self.small:
            # Recycle some DC and lighting capacity into spatial detail.
            self.count=round(self.count*(1.038+.021*d))
            T.lr_alpha=.205
            T.lr_scale=.038
            T.initial=-1.27
            T.seed_logit=-1.115
            T.shrink_alpha=.64
        else:
            T.cull_alpha=.032
            T.cull_size=.032
            T.skip_grad=.096
            T.grad_gate=.053
            T.coverage_end=.464
            T.coverage_begin=.108
        T.occlude=.111 if self.ctx.limit_s>.14 else 0.
        T.depth_guard=1.03
        T.depth_radius=2.8
        # A few camera visits cannot cover an overcomplete model well.
        # Allocate more initial stereo samples to homogeneous regions on
        # smooth inputs. Slightly widen them to avoid early coverage holes.
        T.candidate_floor=.013+.009*(1.-d)
        T.texture_power=1.03-.11*(1.-d)
        T.seed_contrast=.082+.06*(1.-d)
        T.candidate_temp=1.36-.096*(1.-d)
        T.seed_size=1.929+.125*(1.-p)
        if p>.36:
            T.coarse_stride=1
        if self.ctx.limit_s<.157:
            T.rounds=1
            T.cycles=1
            T.spacing=11
            T.initial=-1.19
            T.seed_logit=-1.09
            T.pose_samples=12
            T.seed_size=2.09
            self.goal=round(self.count+(26500+25500*d))
            self.rounds=self.stages=2
            self.first_select=.313
            self.last_select=.517
            self.covariance=False
            self.lamp.start=.32
            return self.goal,round(self.goal*.56)
        area=self.ctx.reduced[0].width*self.ctx.reduced[0].height*self.camera_count
        T.spacing=max(5,min(10,round((area/(1280000+340000*p))**.5)))
        self.count=min(self.count,round((163000+25000*p+20000*self.high)*(.948+.158*d)))
        self.goal=self.count+int((45100+47500*d)*(.65+.35*p))
        self.rounds=self.stages=3 if self.small else 2
        self.iterations=4
        return self.goal,int(self.goal*.539)

    def step(self,m,s,f,it,i):
        super().step(m,s,f,it,i)
        visits=it/max(.04,f)/self.camera_count
        gain=ramp((8.-visits)/6.)*ramp((.79-f)*4.)
        s.position*=1.+.12*gain
        s.scale*=1.+.16*gain
        s.dc*=1.+.23*gain
        s.opacity*=1.+.08*gain
        s.sh*=1.+.22*gain
        if self.shaped:
            s.exprate=0.

    def short_export(self,m):
        # Retain the fitted ellipsoids. If very few training visits
        # remain, encode the filtered training evidence at a finer spatial
        # sampling instead of estimating a sparse wavelet field from it.
        import quickfile
        self.ctx.engine=m
        return quickfile.encode(self.ctx,self.level,m.it)

    def export(self,m,strength):
        if not getattr(self,'synthetic',False):
            remaining=self.ctx.deadline-time.perf_counter()
            if (self.lamp.grid is None or m.it<48 or
                    (not hasattr(self.ctx,'fit_seconds') and remaining<.018+.014*self.high)):
                return self.short_export(m)
        return super().export(m,strength)

    def snap(self,m,strength):
        super().snap(m,strength)
        # Camera motion is frozen once the angular palette is fixed.
        # Code it before the final shape and color recovery passes.
        if m.registration is not None:
            self.frame.registration=motion.packet(self,self.level)

    def shape(self,m):
        super().shape(m)
        # While geometry is encoded, estimate the exposure interpolation
        # weights. Freeze exposure for all remaining base color updates.
        self.frame.calibrate(self.ctx,companded=True)
        self.frame.calibrated=True
        if self.lamp:
            self.lamp.gate=relight.profile(self.frame.calibration,self.frame.companded)
