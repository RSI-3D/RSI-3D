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
            if self.level<=2000000:
                # Favor a reliable base color when the budget leaves
                # few bits to identify rare angular terms.
                pressure=1.-.29*self.detail
                if self.level==2000000:pressure*=.26
                opt.price*=1.+.78*pressure
                opt.dictionary*=1.-.132*pressure
                opt.ridge*=1.+.35*pressure
                opt.shrink*=1.+.32*pressure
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

    def calibrate_output(self,m,data,display,parts):
        """Refit the display filter on decoded training views, suppressing
        each camera's own illumination basis when estimating the residual."""
        from types import SimpleNamespace
        import numpy as np
        import struct,time,torch
        import direct,lighting,relight,tone
        if self.ctx.deadline-time.perf_counter()<.365 or not parts.get('lighting'):
            return data,display
        camera=m.cameras[0]
        pin=SimpleNamespace(fx=camera.pose[15],fy=camera.pose[16],
                            width=camera.width,height=camera.height)
        draw=direct.prepare(data+display,pin)
        field=draw.renderer.field
        field.display=None
        strength=field.amount
        exposure=field.exposure
        off=len(data)-parts['lighting']
        header=list(relight.HEADER.unpack_from(data,off))
        profile=header[-1]<0
        gen=torch.Generator(device='cuda').manual_seed(5312)
        views=self.ctx.views
        order=torch.randperm(len(views),generator=gen,device='cuda')[:64].tolist()
        gram=None
        count=0
        for i in order:
            field.omit=i+1
            view=views[i]
            cam=lighting.camera(view)
            x=draw(cam)
            if profile:
                # Suppress the exposure offsets alone. The difference
                # includes the lens correction, clipping and filter.
                field.exposure=0.
                base=draw(cam)
                field.exposure=exposure
            field.amount=0.
            y=draw(cam)
            field.amount=strength
            _,h,w=x.shape
            u=torch.randint(2,w-2,(4096,),generator=gen,device='cuda')
            v=torch.randint(2,h-2,(4096,),generator=gen,device='cuda')
            features,widths,rgb=tone.samples(x,u,v)
            assert sum(widths[:4])==36
            error=view.image[:,v,u].T.float()-rgb
            light=rgb-y[:,v,u].T
            photo=rgb-base[:,v,u].T if profile else torch.zeros_like(light)
            z=torch.cat((features[:,:36],light,photo,error),1)
            weight=(1.+95.*error.square().sum(1,keepdim=True)).rsqrt()
            value=z.T@(z*weight)
            gram=value if gram is None else gram+value
            count+=1
            if count%8==0:
                torch.cuda.synchronize()
                if self.ctx.deadline-time.perf_counter()<.273:break
        if count<12:return data,display
        # Share both gains across RGB. Eliminate the 36 independent
        # display features first, leaving a single 2 by 2 problem.
        H=gram.cpu().double().numpy()/(4096*count)
        A=H[:36,:36]+np.eye(36)*6.e-6
        D=H[:36,36:]
        prior=np.frombuffer(display,dtype='<f2').astype(np.float64).reshape(36,3)
        beta=np.linalg.solve(A,D)
        schur=H[36:,36:]-D.T@beta
        inner=np.einsum('icjc->ij',schur.reshape(3,3,3,3))
        gains=np.linalg.solve(inner[:2,:2]+np.diag([.000033,.000082]),inner[:2,2])
        rel=np.clip(gains[0],-.52,.34)*.68
        tint=np.clip(gains[1],-.62,.45)*.62 if profile else 0.
        coeff=beta[:,6:]-rel*beta[:,:3]-tint*beta[:,3:6]
        coeff[:11]*=.69
        coeff[11:18]*=.93
        coeff[18:]*=.84
        if not (np.isfinite(coeff).all() and np.isfinite(rel)):return data,display
        weight=.57 if self.level<=1000000 else .734
        coeff=weight*coeff+(1.-weight)*prior
        display=coeff.clip(-4.,4.).astype('<f2').tobytes()
        # The wavelet header already stores both gains.
        buf=bytearray(data)
        if profile:
            # Reuse the trained strength slot. Keep the camera kernel width.
            _,power=divmod(int(-header[-1]),4096)
            scale=round(1024*np.clip(exposure*(1.+tint),.20,1.56))
            header[-1]=float(-(scale*4096+power))
        header[7]=strength*(1.+rel)
        relight.HEADER.pack_into(buf,off,*header)
        self.mark('calibrate',count)
        return bytes(buf),display
