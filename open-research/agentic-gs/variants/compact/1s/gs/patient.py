"""Long-clock schedule. Allocate extra views to selection, fine detail and recovery."""
from compress import Control,ramp
import train as T


class Patient(Control):
    position_step=.000105
    color_step=.00465
    first_select=.333
    last_select=.64
    sh_budget=650
    angular_stride=4
    iterations=10
    memory=.32
    mix=.936
    begin_display=.884
    display_stride=14
    predict_motion=1.06

    def __init__(self,ctx,level):
        super().__init__(ctx,level)
        self.salience=1.-.52*self.high
        if level<=4000000:
            self.method='vector'
            self.align=.018
        # Every fit is independent and has its own worker.
        T.lr_scale=.022
        T.lr_quat=.0048
        T.lr_alpha=.085
        T.lr_sh=.0047
        T.alpha_decay=1.1
        T.end_offset=.137
        T.pos_decay=3.5
        T.decay_rate=1.93
        T.coarse_end=.082
        T.degree2=.11
        T.degree3=.306
        T.cycles=10
        T.refine_until=.229
        T.grad_gate=.032
        T.registration_first=.42
        T.registration_final=.112
        T.exposure_rate=.43
        self.rounds=self.stages=round(27-13*self.high)
        self.core=1000000<=level<=4000000
        if self.core:
            # Combine a longer history of deletion costs with a later
            # transition toward mean-squared photometric error.
            self.memory=.411
            self.mix=.836
            self.align=.032
            self.salience=1.-.31*self.high
            self.rounds=self.stages=round(34-17*self.high)
            T.polish=.423
            T.late=38.5 if level==1000000 else 34.
            T.reg=.353
            T.reg_slope=-.225
            T.smooth_l1=.005
            T.sharpness=.524
            T.focus=.074
        if self.lamp:
            self.lamp.start=.754-.048*self.high
            self.lamp.mix=.32

    def setup(self,detail):
        goal,_=super().setup(detail)
        # The longer clock can search more stereo proposals before pruning.
        self.count=round(self.count*(1.037+.054*self.high))
        self.goal=self.count+int((goal-self.count)*1.31)
        return self.goal,int(self.goal*.35)

    def precision(self):
        opt=super().precision()
        opt.oblique=.708
        opt.spacing=2.85
        opt.xyz*=.95
        opt.prior=.142
        if self.level<8000000:
            opt.balanced=True
            opt.ridge=.0062-.0026*self.high
            opt.shrink=.0034-.0014*self.high
            opt.price*=.83+.07*self.detail
        else:
            opt.ridge=.016-.008*self.high
            opt.shrink=.009-.005*self.high
        return opt

    def step(self,m,s,f,it,i):
        super().step(m,s,f,it,i)
        s.local_contrast=(-.231 if self.core else -.16)*self.salience
        s.relative_error=(.181 if self.core else .13)*self.salience
        s.contrast_scale=96. if self.core else 85.
        if f>.42:
            s.grad_gate=min(s.grad_gate,.019)
            s.scale*=1.12
            s.opacity*=1.10
            s.position*=1.25
            s.dc*=1.12
            s.exprate*=.72
            s.lowpass=(.18+.205*self.high)*(.5 if self.shaped else 1.)
            if self.shaped:
                s.dc*=1.55
        if f>.85:
            s.exprate*=.37

    def shape(self,m):
        super().shape(m)
        # Keep the entropy encoder busy while base color is still moving.
        self.frame.stage_geometry()
