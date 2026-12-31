"""Rate-specific fit with selection, quantization and recovery on the training clock."""
import math
import os
import time
import torch
from native import copy_model,sample_tail
from rsi_package import package
from rd_codec import Frame,Settings
import train as T
import motion
import rounding
import relight
import independent

def ramp(x):
    return max(0.,min(1.,x))

class Control:
    sh_budget=172
    first_select=.413
    last_select=.667
    lock_directions=.806
    lock_shape=.925
    lighting=1.
    reserve=.035
    reserve_high=.052
    extra=.12
    display=True
    begin_display=.838
    display_stride=10
    covariance=True
    compact_angular=True
    angular_stride=3
    price=.66
    count_boost=.087
    iterations=7
    method='gradient'
    align=0.
    direct_end=True
    mix=.91
    memory=.24
    mass_power=0.
    reset=.83
    def __init__(self,ctx,level):
        self.ctx=ctx
        self.display=level>=500000
        # Transport the full prefix color for the most aggressive cuts.
        if level<=1000000:
            self.method='vector'
            self.align=.018
        self.level=level
        self.radius=ctx.pc.spatial_lr_scale
        self.center=torch.stack([v.center for v in ctx.views]).mean(0)
        h=self.high=ramp(math.log2(level/1500000)*.4)
        # Initialization scales with sensor area and camera count. Leave
        # more time for cold setup and packet processing on larger inputs.
        megapixels=ctx.views[0].image[0].numel()*len(ctx.views)*1.e-6
        workload=.63*megapixels+.37*1.52*len(ctx.views)
        self.large=ramp((workload-196.)/182.)
        # The marginal setup cost grows on large input collections.
        # The highest rate also needs more room for the decode and export.
        x=self.large
        guard=ramp((level-8000000)/2000000.)
        self.cutoff=1.278-.132*x-.088*x*x-.163*h**1.5-.055*guard
        self.fine=ramp(math.log2(level/2650000)*.525)
        self.reserve=int(level*(self.reserve+self.reserve_high*h)*self.lighting)
        self.lamp=relight.Field(ctx.views,self.reserve) if self.reserve else None
        if self.lamp:
            self.lamp.start-=.133*h*self.large
        self.count=int((level-self.reserve-43*len(ctx.views)-3200)/(9.37+.35*h+2.95*self.fine))
        self.count=round(self.count*(1.+self.count_boost*(1.-.93*ramp(h*1.7+.44*ramp(math.log2(level/600000)*.61)))))
        self.imp=None
        self.priority=None
        self.weight=0.
        self.next_sample=.716
        self.peak=1.
        self.frame=None
        self.shaped=False
        self.times=[]
        self.observed=0
        # Break up large reductions in count. Several small removals
        # leave recovery steps between consecutive lifetime estimates.
        self.rounds=round(8-3*h+min(1.,max(0.,math.log2(1300000/level))))
        self.stages=self.rounds

    def setup(self,detail):
        self.detail=d=ramp((detail-.022)/.032)
        # More spatial samples for sharp edges, particularly in the
        # middle of the curve where the DC plane has some room.
        middle=1.-ramp(abs(math.log2(self.level/1850000))*.55)
        self.count=round(self.count*(1.+(.048*d+.035*middle)*(1.-self.high)))
        # Allow more hypotheses for a sparse cloud or sharp texture.
        # A dense seed cloud on a large input leaves less time to refine
        # each hypothesis before the next selection.
        density=ramp((len(self.ctx.engine.params[0])-63000)/155000)
        growth=1.+.29*d-.35*density-.265*density*self.large
        self.goal=int(self.count+(300000+115000*d)*growth)
        self.goal=max(self.goal,int(self.count*1.24))
        # Increase the set of proposals for high-rate files. Pruning
        # returns to the same coded count and leaves the format unchanged.
        surplus=self.goal-self.count
        extra=.06+.35*ramp(.5*math.log2(self.level/500000.))
        self.goal+=round(surplus*extra)
        if self.ctx.clock<=1.:
            # Keep enough observations per splat at high rates. Match
            # proposal count to the remaining optimization time.
            ratio=ramp((self.cutoff-.22)/.47)
            self.count=min(self.count,round((259000+151000*ratio)*(1.+.12*d)))
            self.goal=self.count+int((self.goal-self.count)*(.39+.38*ratio))
            self.goal=min(self.goal,round((475000+243000*ratio)*(1.+.11*d)))
            self.iterations=5
            self.rounds=self.stages=max(4,round(self.rounds*(.76+.21*ratio)))

        return self.goal,int(self.goal*.331)

    def mark(self,key,n):
        torch.cuda.synchronize()
        t=round(time.perf_counter()-self.ctx.start,5)
        self.times.append((key,n,t))
        T.log(f'{t:.4f} {key} {n}')

    def sample(self,s,f):
        if not self.display or f<self.begin_display:return
        if not self.observed:
            self.gram=torch.zeros((48,48),device='cuda')
            self.samples=torch.empty((48,3,2048),device='cuda',dtype=torch.half)
        s.samples=self.samples.data_ptr()
        s.gram=self.gram.data_ptr()
        self.observed+=1

    def precision(self):
        opt=Settings()
        h,d=self.high,self.detail
        opt.scale=.154+.032*d-.017*h
        opt.xyz=(.00031+.00012*d)*(1.-.18*h)
        opt.cap=round(28.-4.*d+3.*h)
        opt.alpha=round((20-3*d+5*h)*(1.35 if self.peak>1.16 else 1.))
        opt.curve_alpha=2 if self.peak>1.16 else 0
        opt.y_step=.0135+.004*d-.0035*h
        opt.c_step=(.012+.003*d-.003*h)*(1.+.28*ramp(math.log2(1550000/self.level)))
        opt.extra=-2+int(h>.64 and d<.73)
        opt.joint=3
        opt.group=2 if self.level<=1000000 else int(self.level<=4000000)
        opt.limit_size=12
        opt.axis_offset=round(-2.+3.*h)
        opt.roll_offset=round(.95*h)
        opt.rotation_price=(.00123+.00056*d)*(1.-.62*h)
        opt.peak=self.peak
        # Retain finer geometry when the count required by the base
        # precision would take too many camera visits away from training.
        fine=self.fine+min(.65,max(0.,(self.count/self.fit.n-1.)*3.9))
        opt.xyz*=2**(-2.08*fine)
        opt.scale*=2**(-.885*fine)
        opt.alpha=min(220,round(opt.alpha*(.90+.10*h)*2**(2.55*fine)))
        opt.extra+=round(5*fine)
        opt.cap=min(90,round(opt.cap*2**(.83*fine)))
        opt.rotation_price*=2**(-3.2*fine)
        opt.visible=self.covariance and getattr(self.fit,'info',None) is not None
        opt.ridge=.033-.012*h
        opt.shrink=.016-.008*h
        low=ramp(math.log2(2050000/self.level)*.72)
        opt.price=(1.+.27*low)*self.price*(.000135+.00022*d)*(1.-.53*h)*(2.17-1.08*h)*(1.+.664*low+.57*d)
        opt.dictionary=.92-.14*d
        opt.ksteps=self.iterations
        return opt

    def step(self,m,s,f,it,i):
        if self.lamp is not None:self.lamp.collect(s,f,i)
        if self.rounds:
            if self.imp is None:
                self.imp=torch.zeros_like(m.stats)
                self.start=it
            if self.method!='stats':
                s.effect=self.imp.data_ptr()
                if self.method=='gradient':s.importance=3
                if self.method=='vector':s.importance=4
        else:
            s.importance=2 if self.frame is None else -2
            if self.frame is None:
                if getattr(m,'info',None) is None:
                    shape=(13,m.n,4) if self.compact_angular and self.covariance else (137 if self.covariance else 23,m.n)
                    m.info=torch.zeros(shape,device='cuda')
                    self.angular_start=it
                if not self.covariance or (it-self.angular_start)%self.angular_stride==0:
                    s.angular=m.info.data_ptr()
                    s.covariance=int(self.covariance)*(2 if self.compact_angular else 1)
                else:s.importance=-2
        s.peak=self.peak
        if self.frame is not None:
            if self.direct_end:s.importance=-4 if self.shaped else -3
            s.position=0.
            s.sh=0.
            s.grad_gate=.019
            s.skip_grad=.035
            s.tstop=.002
            s.warp_rate=0.
        if self.shaped:
            s.opacity=s.scale=s.rotation=s.contract=s.radius_limit=0.
        if f>=.4:
            mult=.85-.34*(f-.4)/.6
            s.position*=.53
            s.scale*=mult
            s.rotation*=mult
            s.opacity*=mult
            s.sh*=mult
            s.dc*=mult
            s.contract=0.
            s.axis_power=min(.32,s.axis_power)
            s.lowpass=.32*self.high*(.5 if self.shaped else 1.)

    def cull(self,m,take):
        effect=self.imp if self.method!='stats' else None
        keep,self.priority=rounding.select(m,take,effect,self.priority,self.mix,self.memory,self.mass_power,self.align)
        if take<m.n:copy_model(m,keep,bands=7)
        self.imp=None
        peak=1.+1.32*ramp(math.log2(334000/m.n)*.38)
        if peak>self.peak:
            rounding.change_peak(m,(self.peak/peak)**self.reset)
            self.peak=peak
        self.mark('select',m.n)

    def average(self,m,last=False):
        # Only accumulate between topology and lattice changes. Use the
        # current mass and optimizer stamp, which are not model fields.
        if not self.weight:
            if last:return
            m.radiance=torch.empty(m.n,8,4,device='cuda')
        self.weight*=.87
        t=self.weight/(1.+self.weight)
        if last:
            mass=m.params[1][:,3].clone()
            stamp=m.params[3][:,3].clone()
        sample_tail(m,last,t,0. if self.shaped else .86,.92,0. if self.frame else .9)
        if last:
            m.params[1][:,3].copy_(mass)
            m.params[3][:,3].copy_(stamp)
            self.weight=0.
        else:self.weight+=1.

    def snap(self,m,strength):
        self.average(m,True)
        self.next_sample=.860
        self.fit=m
        if self.compact_angular and self.covariance and getattr(m,'info',None) is not None and m.info.ndim==3:
            from native import lib, addr
            import ctypes as C
            info=torch.empty((137,m.n),device='cuda')
            lib.expandProducts.argtypes=[C.c_int,C.c_void_p,C.c_void_p]
            rounding.check(lib.expandProducts(m.n,addr(m.info),addr(info)))
            m.info=info
        frame=Frame(m,self.center,self.radius,strength,self.precision())
        frame.k=min(1728,frame.k)
        rounding.snap(frame,m)
        self.frame=frame
        self.mark('dictionary',frame.k)

    def shape(self,m):
        self.average(m,True)
        self.next_sample=.952
        rounding.shape(self.frame,m)
        self.shaped=True
        self.mark('shape',m.n)

    def reduce(self,m,f,it,strength):
        # A few more camera visits before fixing the angular dictionary.
        if not self.rounds and self.frame is None:
            f-=.024-.012*self.high
        if not self.rounds and f>=self.next_sample:
            self.average(m)
            self.next_sample=f+.012
        if self.rounds:
            due=self.first_select+(self.last_select-self.first_select)*(self.stages-self.rounds)/(self.stages-1)
            if f<due or self.imp is None or it-self.start<12:return
            take=min(m.n,round(m.n*(self.count/m.n)**(1./self.rounds)))
            self.rounds-=1
            self.cull(m,take)
        elif self.frame is None and f>self.lock_directions:
            self.snap(m,strength)
        elif self.frame is not None and not self.shaped and f>self.lock_shape:
            self.shape(m)

    def export(self,m,strength):
        self.average(m,True)
        self.fit=m
        if self.rounds:self.cull(m,min(m.n,self.count))
        if self.frame is None:self.snap(m,strength)
        if not self.shaped:self.shape(m)
        frame=self.frame
        if not getattr(frame,'calibrated',False):
            frame.calibrate(self.ctx)
            if m.registration is not None:
                frame.registration=motion.packet(self,self.level)
        if os.getenv("PRODUCT_MODE","single") == "progressive":
            from layers import encode
            frame.lamp=self.lamp
            frame.ctx=self.ctx
            if self.observed:
                import tone
                frame.display_correction=tone.solve_fast(self.gram,self.observed)
            else:frame.display_correction=b''
            if hasattr(self,'delivery'):self.delivery(frame,m)
            return encode(frame,m,self.priority)
        display=b''
        if self.observed:
            import tone
            display=tone.solve_fast(self.gram,self.observed)
            frame.display=True
        self.mark('camera',len(self.ctx.views))
        data,parts=frame.stream(m.params[3][:,:3],self.level-independent.SIZE-self.reserve-len(display),self.priority)
        self.mark('packed',len(data))
        if self.lamp is not None:
            # Choose the camera interpolation bandwidth by predicting each
            # TRAINING offset in turn from its neighbors. No query RGB.
            if not getattr(frame,'calibrated',False) and (self.ctx.clock<=1. or 1000000<=self.level<=4000000):
                self.lamp.gate=relight.profile(frame.calibration,frame.companded)
            available=self.level-independent.SIZE-len(data)-len(display)
            self.lamp.fast=self.ctx.clock<=1.
            budget=min(available,int(self.reserve+self.extra*self.level))
            if self.lamp.fast:
                budget=available
            light=self.lamp.encode(budget)
            if not self.lamp.fast and available-len(light)>self.level//8:
                # If many points shared the same symbols, move more of
                # the unexpected savings to the finer lighting bands.
                self.lamp.fast=True
                light=self.lamp.encode(available)
            parts['lighting']=len(light)
            data+=light
            self.mark('lighting',len(light))
        if display:
            if hasattr(self,'calibrate_output'):
                data,display=self.calibrate_output(m,data,display,parts)
            parts['display']=len(display)
            data+=display
        data=independent.wrap(data,m.cameras[0])
        parts["envelope"]=independent.SIZE
        assert sum(parts.values())==len(data)<=self.level
        if len(data)*8<self.level*7 and not getattr(self,'synthetic',False):
            if hasattr(self,'short_export'):
                return self.short_export(m)
            raise ValueError(f"Insufficient coded observations for size band ({len(data)} bytes, {parts})")
        info='One Gaussian per decoded row. Charged bytes for the standalone model include '+', '.join(
               f'{k}={v} B' for k,v in parts.items())
        return package({'b'+str(self.level):data},counts=frame.used,
                       metadata=dict(count_rule=info,n=frame.used,parts=parts,
                                     it=m.it,y=frame.actual_y,detail=self.detail,stages=self.times))

def fit(ctx):
    level=8000000 if os.environ.get("PRODUCT_MODE")=="progressive" else int(os.environ["RD_TARGET_BYTES"])
    if os.environ.get("PRODUCT_MODE")=="progressive":
        from progressive import Progressive
        ctrl=Progressive(ctx)
        m,strength=T.training(ctx,control=ctrl)
        return ctrl.export(m,strength)
    if ctx.clock>2.:
        from patient import Patient
        ctrl=Patient(ctx,level)
    elif ctx.clock==.5:
        from dense_fit import choose as Half
        if ctx.limit_s<(.072 if level>=1000000 else .089):
            import sprint
            return sprint.fit_short(ctx,level)
        ctrl=Half(ctx,level)
    else:
        from compact_fit import Brief
        ctrl=Brief(ctx,level)
    # At the mean-time tier the front end budgets the optimizer from
    # the training pixel load and elapsed cost of this independent file.
    if ctx.clock>2.:
        reserve=.456+.059*level/1e6+.048*ctrl.large
    else:
        reserve=ctrl.guard
    ctrl.cutoff=getattr(ctx,'fit_seconds',ctx.limit_s-reserve)
    m,strength=T.training(ctx,control=ctrl)
    return ctrl.export(m,strength)
