"""Wall-clock-limited optimizer for the one-second tier."""
from compress import Control,ramp
import train as T


class Brief(Control):
    # Retune convergence speed for a small number of visits per training view.
    # Adapted from the short schedules in realtime codec #19.
    predict_motion=1.085
    sh_budget=180
    first_select=.355
    last_select=.600
    lock_directions=.792
    lock_shape=.895
    angular_stride=2
    display_stride=9
    reserve_high=.046
    extra=.039
    memory=.38
    mix=.916
    iterations=5

    def __init__(self,ctx,level):
        super().__init__(ctx,level)
        # Reserve the largest margin for the final high-rate field.
        self.tight=level<=1000000
        self.guard=.122+.029*self.high**1.35+.006*self.large
        self.method='vector'
        self.align=.026 if self.tight else .018
        self.memory=.433 if self.tight else .38
        self.mix=.86 if self.tight else .916
        self.camera_count=len(ctx.views)
        self.salience=1.-.49*self.high
        pressure=ramp((.66-ctx.limit_s+self.guard)/.34)
        self.pressure=pressure
        self.position_step=.000144+.000025*pressure
        self.color_step=.00667+.00272*pressure
        T.lr_alpha=.108+.030*pressure
        T.lr_scale=.0278+.007*pressure
        T.lr_quat=.00598+.00112*pressure
        T.lr_sh=.0076+.0021*pressure
        T.cull_alpha=.013
        T.grad_gate=.036
        T.sh_int=13 if pressure<.5 else 9
        T.registration_gain=1.15
        T.coarse_end=.12
        T.degree2=.129
        T.early_l2=6.9
        T.late=27.
        T.end_offset=.18
        T.sharpness=.59
        T.adaptive_lr=.148 if self.tight else .18
        T.reg=.356
        T.alpha_decay=1.5
        T.pos_decay=3.05
        T.grad_floor=.000204
        T.cycles=5
        T.refine_until=.234
        T.shrink_alpha=.671
        T.rounds=2
        T.batch_steps=11
        T.in_flight=2
        T.chroma_grad=-.244
        T.perceptual_luma=.322
        T.contract=.073
        self.small=level<=500000
        if self.small:
            # Reduce stereo overshoot when most hypotheses will be removed.
            self.first_select=.305
            self.last_select=.562
            self.lock_directions=.804
            self.lock_shape=.901
            T.reg=.365
            T.smooth_l1=.0047
            T.refine_until=.211
            T.smooth_growth=.95
            T.sh_int=12 if pressure<.4 else 9
            T.sharpness=.62
            T.pos_decay=3.02
        # Emphasize squared error only after stereo growth. Keep a
        # structural term and the paired edge gradients through the
        # final refinement, and reduce the pixel sharpening bias.
        T.polish=.407
        T.late=40. if self.tight else 42.
        T.reg=.334
        T.reg_slope=-.216
        T.smooth_l1=.0055
        T.edges=.97
        T.edge_l2=3.09
        T.sharpness=.493 if self.tight else .465
        T.focus=.068
        if self.lamp:
            self.lamp.start=.639-.045*pressure-.094*self.high
            self.lamp.mix=.70

    def setup(self,detail):
        super().setup(detail)
        d,h,p=self.detail,self.high,self.pressure
        self.count=min(self.count,round((292000+53000*h-72900*p)*(.9+.16*d)))
        self.count=round(self.count*(1.028+.035*h-.048*p))
        overshoot=(175000+126000*d)*(1.-.35*p)*(1.-.16*h)
        if self.small:
            overshoot=(112000+113000*d)*(1.-.37*p)
        self.goal=self.count+int(overshoot)
        self.rounds=self.stages=round(6.-1.68*h-1.35*p)
        return self.goal,int(self.goal*(.452 if self.small else .401+.012*h))

    def precision(self):
        opt=super().precision()
        opt.spacing=2.9
        opt.xyz*=.96
        opt.oblique=.708
        opt.prior=.159
        opt.fill=.72
        # Camera visits are scarcer than on a long fit. Increase chroma
        # sensitivity but keep a stronger prior on unobserved directions.
        opt.balanced=True
        opt.ridge=.009-.003*self.high
        opt.shrink=.0045-.0017*self.high
        opt.price*=.88+.06*self.detail
        return opt

    def step(self,m,s,f,it,i):
        super().step(m,s,f,it,i)
        s.fill=.72
        s.local_contrast=(-.159 if self.tight else -.092)*self.salience
        s.relative_error=(.131 if self.tight else .080)*self.salience
        s.contrast_scale=95. if self.tight else 85.
        # At the same remaining wall time, a larger sweep can have
        # fewer than half as many independent updates per camera. Measure
        # throughput from the first growth pass and increase the learning
        # rates when only a few observations will support each direction.
        passes=it/(max(.05,f)*self.camera_count)
        scarce=ramp((17.-passes)*.081)
        before_lock=1.-ramp((f-.68)*3.75)
        boost=scarce*before_lock*(.63 if self.tight else .08)
        s.scale*=1.+.174*boost
        s.opacity*=1.+.146*boost
        s.position*=1.+.147*boost
        s.sh*=1.+.223*boost
        s.dc*=1.+.236*boost
        if f>.4:
            d=1.+(.065+.127*(f-.4))*(.59+.41*self.pressure)
            s.position*=1.11
            s.scale*=d
            s.rotation*=d
            s.opacity*=d
            s.sh*=d
            s.dc*=d

    def shape(self,m):
        super().shape(m)
        self.frame.stage_geometry()
