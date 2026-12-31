"""Fit the delivery population directly, without an entropy target or a late shape lock."""
import math,time
import torch
import dense,independent,relight,rounding,rd_codec,motion,tone
from half_fit import Half
from compress import ramp
from native import lib,addr,copy_model
from flashsfm.lib import call
from rsi_package import package
import train as T


class Dense(Half):
    def __init__(self,ctx,level):
        super().__init__(ctx,level)
        self.fill=dense.FILL
        self.wide=level==8000000
        # The wall clock includes all transfers and synchronization.
        # Scale the last reserve with the remaining time, while still
        # fitting as many cameras as possible on an expensive upload.
        remaining=ctx.limit_s
        if self.wide:
            self.guard=min(.068,max(.055,remaining*.271),max(.036,remaining*.374))
        elif level==4000000:
            self.guard=min(.074,max(.059,remaining*.311),max(.036,remaining*.395))
        else:
            self.guard=min(.068,max(.037,remaining*.391))
        self.fraction=ramp((ctx.limit_s-self.guard-.072)/.174)
        self.compact=self.wide and self.fraction>.37
        self.width=26 if self.compact else 29 if self.wide else 17
        self.refresh=.009 if self.wide else .006
        self.lock_directions=.768
        self.begin_display=.794
        self.display_stride=13
        self.position_step=.000178
        self.color_step=.01028
        self.labels=None
        self.book=None
        self.live=False
        self.lamp.start=.492
        self.lamp.mix=.851
        self.lamp.amount=.884+.056*self.fraction
        # Dampen the first residual estimate when capture began before
        # geometry and camera alignment had finished converging.
        self.lamp.fade=.561
        self.sh_budget=89 if self.wide else 116
        T.lr_alpha=.324
        T.lr_scale=.0348
        T.lr_quat=.0066
        T.lr_sh=.00664
        T.beta1=.418
        T.pos_momentum=.85
        T.degree2=.274
        T.degree3=.692
        T.sh_int=16 if self.wide else 14
        T.cycles=2
        T.refine_until=.342
        T.initial=-1.438
        T.seed_logit=-1.31
        T.sky_alpha=-1.24
        T.sky=17000
        T.seed_thin=.426
        T.pose_samples=23
        T.pose_history=11
        T.cull_alpha=.031
        T.cull_size=.031
        T.coarse_stride=1
        T.coarse_end=.149
        T.stride_end=.163
        T.reg=.347
        T.early_l2=10.
        T.polish=.319
        T.late=42.
        T.sharpness=.602
        T.focus=.196
        T.ss_power=.045
        T.reg_slope=-.147
        T.registration_start=.545
        T.exposure_begin=.465
        T.pos_ramp=.45
        T.adaptive_lr=.164
        T.end_offset=.081
        T.pos_decay=3.018
        T.alpha_decay=1.62
        T.beta=.981
        T.batch_steps=11
        T.in_flight=3
        T.coverage_begin=.108
        T.coverage_end=.482
        T.reorder=0
        T.occlude=.129 if remaining>.145 else .084
        T.depth_guard=1.032
        T.depth_grid=1
        T.depth_max=12.
        T.depth_radius=2.62
        T.skip_grad=.082
        T.grad_gate=.051
        T.gate_low=.035
        T.radius_limit=.099
        T.contract=.091
        T.contract_late=.016
        T.edges=.80
        T.seed_mixing=.67
        T.seed_voxel=2.35
        T.target_tone=.33
        T.split_rms=1.36
        T.grad_floor=.000274
        T.shrink_alpha=.598
        T.split_fade=-.064
        T.sep=1.069
        T.shrink=.54
        T.other=.082

    def initialize(self,detail):
        self.detail=d=ramp((detail-.022)/.032)
        p=self.fraction
        T.texture_power=1.378-.18*(1.-d)
        T.seed_contrast=.052
        T.seed_trust=.235
        T.candidate_temp=1.31
        T.candidate_floor=.008+.005*(1.-d)
        T.spacing=max(5,min(10,round((self.camera_count*self.ctx.reduced[0].height*self.ctx.reduced[0].width/1310000)**.5)))
        T.seed_size=1.518+.17*(1.-p)
        self.count=round((219000 if self.wide else 198000)+(19000 if self.wide else 15900)*p+24000*d)
        if self.compact:
            self.count+=round((27200+27600*d)*(.68+.32*p))
            T.cycles=3
            T.refine_until=.382
        self.goal=self.count
        if p<.29:
            T.coarse_end=.15
            T.stride_end=.181
            T.sh_int=11
            T.refine_until=.288
            self.lamp.start=.387
        if self.level<4000000:
            # A late start leaves little time for pruning an overcomplete
            # working set. Split once and deliver the rounded rows directly.
            tiny=self.level==1000000
            T.rounds=1
            T.cycles=1
            T.spacing=12 if tiny else 11
            T.sky=4100 if tiny else 9200
            T.initial=-.97 if tiny else -1.12
            T.seed_logit=-.86 if tiny else -1.04
            T.sky_alpha=-.91
            T.pose_samples=14
            T.refine_until=.25
            T.sh_int=13
            T.degree2=.337
            T.degree3=.707
            T.coarse_stride=1
            T.coarse_end=.104
            T.stride_end=.141
            T.seed_size=2.49 if tiny else 2.086
            T.shrink_alpha=.44
            T.lr_alpha=.331
            T.lr_scale=.038
            T.lr_sh=.00785
            T.reg=.361
            T.late=32.
            T.occlude=0.
            self.lamp.start=.336
            self.refresh=.002
            self.lock_directions=.804
            self.goal=round((51000 if tiny else 104500)*(.973+.065*d))
            return self.goal,max(14000 if tiny else 31500,round(.70*self.goal)-self.ctx.engine.n)
        if self.ctx.limit_s<.174:
            # Use one stereo pass. Space the two smaller growth steps
            # apart so early evidence arrives from more camera poses.
            T.rounds=1
            T.spacing=10 if self.ctx.limit_s>.145 else 11
            T.cycles=2
            T.refine_until=.389
            T.initial=-1.21
            T.seed_logit=-1.13
            T.lr_alpha=.352
            T.seed_size=1.985
            T.pose_samples=14
            T.coarse_stride=1
            T.coarse_end=.111
            T.stride_end=.143
            self.lamp.start=.31
            self.refresh=.003
            T.sky=11300
            T.sh_int=14
            T.degree2=.32
            T.degree3=.714
            T.color_sh=.52
            T.registration_start=.474
            T.exposure_begin=.47
            self.goal=round((181000+23000*d)*(1.+.148*self.wide))
            if self.wide:
                T.occlude=.154
                T.depth_grid=2
                T.depth_guard=1.022
                T.depth_radius=2.39
                T.coverage_end=.437
                T.min_transmit=.0091
                T.min_alpha=.00553
            if self.ctx.limit_s<.123:
                T.spacing=13
                T.sky=8100
                T.seed_size=2.185
                T.seed_logit=-.96
                T.initial=-1.
                self.goal=round((159000+17800*d)*(1.+.112*self.wide))
                self.lamp.start=.277
                if self.ctx.limit_s<.095:
                    T.cycles=1
                    T.refine_until=.244
            return self.goal,max(42000,round(self.goal*.63)-self.ctx.engine.n)
        return self.goal,min(round(self.goal*.612),max(50000,round(.77*self.goal)-self.ctx.engine.n))

    def setup(self,detail):
        goal,n=self.initialize(detail)
        self.maximum=int((self.level*.965-160*self.camera_count-14000)/self.width)
        self.effects=None
        self.select_time=0.
        if self.ctx.limit_s<.145:return goal,n
        if self.level<4000000:
            # Develop a larger population from multiple stereo views.
            # Reserve the last half for fitting survivors and their dictionary.
            T.cycles=2
            T.refine_until=.277
            T.occlude=.124
            T.coverage_end=.436
            T.seed_logit=-1.17
            T.initial=-1.27
            T.pose_samples=18
            T.sky=6800
            T.cull_size=.032
            T.cull_alpha=.032
            T.spacing=10
            T.seed_size=1.959 if self.level<2000000 else 1.817
            if self.ctx.limit_s>.201:
                T.rounds=2
                T.spacing=8
            ratio=1.48
        elif self.wide and self.detail>.33 and self.ctx.limit_s>.254:
            # Accumulating sensitivity on very large clouds is costly.
            # Limit this to fits with adequate camera coverage.
            ratio=1.124
        elif not self.wide and self.detail>.19 and self.ctx.limit_s>.209:
            ratio=1.323
        else:
            return goal,n
        self.select_time=.488
        self.goal=round(ratio*self.maximum)
        count=max(22500,round(self.goal*(.729 if self.level<4000000 else .76))-self.ctx.engine.n)
        return self.goal,min(round(self.goal*.68),count)

    def step(self,m,s,f,it,i):
        self.live=True
        # Recover late angular residuals over roughly the last three passes.
        if (1.-f)*it<=3.35*f*self.camera_count or f>.727:
            self.lamp.collect(s,f,i)
        s.importance=-1
        if not self.wide:
            if self.labels is None and f>.49 and it%3==0:
                if getattr(m,'info',None) is None:
                    m.info=torch.zeros((23,m.n),device='cuda')
                s.angular=addr(m.info)
                s.importance=2
            elif self.labels is not None:
                s.sh=0.
                s.importance=-3
                s.grad_gate=.027
        if self.select_time>0. and not hasattr(self,'bounded') and m.n>self.maximum:
            if self.effects is None:
                self.effects=torch.zeros_like(m.stats)
                self.began=it
            s.effect=self.effects.data_ptr()
            s.importance=4
        s.fill=self.fill
        s.peak=1.
        s.lowpass=.17*ramp((f-.54)*3.6)
        if f>.76:s.warp_rate=0.
        if hasattr(self,'camera_blob'):s.exprate=0.

    def dictionary(self,m):
        n,k=m.n,256
        def buf(*shape,dtype=torch.float32):
            return torch.empty(shape,dtype=dtype,device='cuda')
        self.labels=buf(n,dtype=torch.int32)
        self.book=buf(k,21,dtype=torch.uint8)
        info=getattr(m,'info',None)
        work=[buf(n,32,dtype=torch.half),buf(n),buf(k,32,dtype=torch.half),buf(k),buf(k,32)]
        rounding.check(lib.snapSH(n,m.ptrs,k,5,addr(self.labels),addr(self.book),
                                  *map(addr,work),addr(info) if info is not None else None,.96))

    def bound(self,m):
        maximum=self.maximum
        if m.n>maximum:
            keep,_=rounding.select(m,maximum,self.effects,None,.931,.35,0.,.024)
            self.effects=None
            if getattr(m,'info',None) is not None:
                m.info=m.info.index_select(1,keep.long()).contiguous()
            copy_model(m,keep,bands=7)

    def reduce(self,m,f,it,strength):
        if not self.live:return
        if not hasattr(self,'bounded'):
            # The samples are drawn after all splits. Defer palette fitting
            # until the rows have been selected so indices stay aligned.
            if f<self.select_time or (self.effects is not None and it<self.began+12 and f<.66):
                return
            self.bound(m)
            self.bounded=True
        if not self.wide and self.labels is None and f>=self.lock_directions:
            self.dictionary(m)
        if f>=.79 and not hasattr(self,'motion'):
            self.fit=m
            self.motion=motion.packet(self,self.level)
        if f>.82 and not hasattr(self,'camera_blob'):self.camera_packet(m,strength)
        if f>.879 and f>=self.next_sample:
            self.average(m)
            self.next_sample=f+.018

    def camera_packet(self,m,strength):
        # Freeze camera-dependent metadata before the last shape and
        # color steps. Only the per-view residuals continue to change.
        frame=rd_codec.Frame(m,self.center,self.radius,strength,rd_codec.Settings())
        frame.calibrate(self.ctx,companded=False)
        self.lamp.gate=relight.profile(frame.calibration,False)
        self.camera_blob=frame.calibration
        self.field_header=self.lamp.header(shared=True)

    def export(self,m,strength):
        if not getattr(self,'synthetic',False) and (self.lamp.grid is None or
                (not hasattr(self.ctx,'fit_seconds') and self.ctx.deadline-time.perf_counter()<.010)):
            return self.short_export(m)
        self.average(m,True)
        self.fit=m
        self.bound(m)
        if not self.wide and self.labels is None:self.dictionary(m)
        # The all-zero code is implicit. Transmit only the other centers
        # used by at least one surviving Gaussian.
        if not self.wide:
            used=torch.zeros(256,device='cuda',dtype=torch.int32)
            used.scatter_(0,self.labels.long(),1)
            used[0]=0
            remap=used.cumsum(0,dtype=torch.int32)
            self.labels=remap[self.labels.long()]
            self.book=self.book[used.bool()]
        center=self.center.tolist()
        n=m.n
        rows=torch.empty((self.width,n),device='cuda',dtype=torch.uint8)
        call('dense_pack',n,*m.params,self.labels,int(self.compact),*center,float(self.radius),rows)
        if not hasattr(self,'camera_blob'):self.camera_packet(m,strength)
        if not hasattr(self,'motion'):self.motion=motion.packet(self,self.level)
        display=tone.solve_fast(self.gram,self.observed) if self.observed else b''
        tag=dense.COMPACT if self.compact else dense.SCALAR if self.wide else dense.VQ
        head=dense.HEADER.pack(tag,n,self.camera_count+(32768 if display else 0),*center,self.radius,strength)
        book=b'' if self.wide else bytes([len(self.book)])+self.book.cpu().numpy().tobytes()
        parts=dict(envelope=independent.SIZE,header=len(head),camera=len(self.camera_blob),
                   geometry=n*13,dc=n*3,directional=n*(self.width-16),dictionary=len(book),
                   motion=len(self.motion),display=len(display))
        def upload(x):
            return torch.frombuffer(bytearray(x),dtype=torch.uint8).cuda()
        extra=self.field_header
        available=self.level-sum(parts.values())-len(extra)
        grid=self.lamp.grid
        target=min(grid.numel()//2,round(.465*available))
        coeff=relight.analyze(grid,self.lamp.spec,target,True)
        if not len(coeff):return self.short_export(m)
        encoded=relight.compress_bright(coeff,grid.numel(),available,device=True)
        parts['lighting']=len(extra)+len(encoded)
        suffix=[upload(self.motion+extra),encoded]
        if display:suffix.append(upload(display))
        stream=independent.wrap_device(head+self.camera_blob+book,rows,torch.cat(suffix),m.cameras[0])
        assert sum(parts.values())==len(stream)<=self.level
        if 8*len(stream)<7*self.level:return self.short_export(m)
        return package({'b'+str(self.level):stream},counts=n,metadata=dict(
            count_rule="One plane-coded Gaussian per sample index.",parts=parts,it=m.it,n=n))


def choose(ctx,level):
    # The plane code at 2 MB preserves extra spatial detail. When
    # initialization consumed most of the window, direct coding buys
    # more training views before delivery.
    direct=level>=4000000 or (level==1000000 and ctx.limit_s<.129)
    if level==2000000:
        # On smoother training images the additional camera visits are
        # also useful with a long fit. Textured crops benefit from more
        # spatial samples and a finer angular palette.
        direct=ctx.limit_s<.224 or T.detail_budget(ctx.reduced,ctx.engine.n)[2]<.037
    return (Dense if direct else Half)(ctx,level)
