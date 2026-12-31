"""Train one nested Gaussian cloud at a collection of operating points."""
import random
import lod
import torch
from compress import Control, ramp
from native import copy_model
import rounding

class Progressive(Control):
    position_step=.000143
    color_step=.00524
    sizes=(53100, 109000, 220000, 386000)
    min_points=383000
    max_points=495000
    predict_motion=1.14
    peak_target=1.55
    compensation=0.825
    rates=(0,1,1,2,2,3,4,4)
    rate_stride=3
    delta_step=.0021
    delta_decay=.006
    delta_start=.751
    delta_groups=3
    delta_tail=.45
    delta_gain=.67
    delta=None
    goal_base=158000
    goal_detail=163000
    sample_ratio=.378
    target_base=49500
    steps=11
    prune_rounds=2
    begin=0.305
    end=0.580
    power=.13
    history_scale=.67
    use_vector=True
    score_align=.012
    precedence=.91
    active_steps=0
    stage_peak=0.40
    contrast=-0.21
    estimate=0.16
    contrast_scale=85.
    inner=1.
    joint=1.
    initial_alpha=0.756
    unstable=1.40
    lr_mult=0.77
    freeze=0.
    jitter=.019
    bias=.002
    snap_shift=.006
    display=True
    book_rate=.369
    price=.59
    angle=4
    pre_geometry=.952
    encode_guard=0.305
    rebalance=(.690,.751)
    prior=.47
    trials=1.02
    update=None
    update_align=.019
    grain=16384
    ordinal=None
    def __init__(self,ctx):
        super().__init__(ctx,2000000)
        # Reserve time for the full packet, transfer and a fresh client.
        # If little time remains, avoid spending it on marginal proposals.
        # Allow extra export and client time when loading and camera
        # recovery have already consumed a large fraction of the clock.
        pressure=ramp((1.52-ctx.limit_s)/.19)
        self.cutoff=max(.42,ctx.limit_s-self.encode_guard-.054*pressure)
        self.short=ramp((1.035-self.cutoff)/.30)
        self.lamp.start=.712
        self.lamp.mix=.67
        self.display=type(self).display
        # Spread the five budgets across visits to each training camera.
        # Distinct start phases preserve a mixture of rates at every epoch.
        phase=random.Random(270)
        self.next_rate=[phase.randrange(len(self.rates)) for _ in ctx.views]
        self.rng=random.Random(169)
        self.rounds=self.stages=self.prune_rounds+self.steps
        self.next_sample=.735
        self.target=None
        self.method='vector' if self.use_vector else 'gradient'
        self.align=self.score_align
        self.mass_power=self.power
        self.memory=self.history_scale
        self.mix=self.precedence
        self.angular_stride=self.angle
        self.iterations=12
        self.schedule=list(self.rebalance)
        self.bands=[]

    def setup(self,detail):
        self.detail=d=ramp((detail-.022)/.032)
        # Extra spatial records are worth more when the training photos
        # contain sharp texture. For smooth inputs, spend the difference on
        # recovery passes, earlier corrections and the lighting packet.
        rich=ramp((detail-.023)/.031)
        # In highly textured frames the cost of holes in the coarse
        # prefixes is larger than the effect of a modest colour step.
        # Increase the first three groups together so a wider initial
        # group does not squeeze the next two budgets.
        self.cover=ramp((rich-.55)/.26)
        self.sizes=tuple(round((1.-self.cover)*v+self.cover*t)
                         for v,t in zip(self.sizes,(58654,118269,230769,self.sizes[3])))
        capacity=self.min_points+(self.max_points-self.min_points)*rich
        self.count=round(capacity*(1.-.095*self.short)/1000)*1000
        last=self.target_base
        steps=self.steps
        self.markers=[round(self.count*(last/self.count)**(i/steps)/500)*500 for i in range(1,steps+1)]
        self.sizes=(*self.sizes[:3],min(self.sizes[3],self.count-16000))
        # The encoder can add a few percent extra records when the
        # entropy budget permits. Center the active prefix distribution
        # on typical coded lengths, including the last short cohort.
        self.request=[v*(1.+.70*(.025 if j==3 else .04))
                      for j,v in enumerate(self.sizes)]
        self.goal=self.count+round((self.goal_base+self.goal_detail*d)*(1.-.17*self.short))
        return self.goal,int(self.goal*self.sample_ratio)

    def precision(self):
        opt=super().precision()
        opt.fill=self.compensation
        opt.ridge=0.006
        opt.shrink=0.003
        # Keep more precision in the shared position grid, with a
        # higher bit cost on orientation and directional labels.
        opt.price*=.968
        opt.xyz*=.94
        opt.rotation_price*=1.22
        opt.dictionary=self.book_rate+(.29-self.book_rate)*self.cover
        opt.cover=(self.cover,round(self.sizes[0]*1.04),round(self.sizes[1]*1.04))
        return opt

    def step(self,m,s,f,it,i):
        super().step(m,s,f,it,i)
        if self.frame is not None and hasattr(self.frame,'prepared_light'):
            s.backup=None
        amp=self.joint if not self.rounds else self.inner if self.target else 1.
        s.local_contrast=self.contrast*amp
        s.relative_error=self.estimate*amp
        s.contrast_scale=self.contrast_scale
        if self.rounds:
            if self.target:
                if self.active_steps and it%self.active_steps==0:
                    s.effect=None
                    s.importance=-2
                else:
                    s.active=self.target
                    # As the point count falls, avoid teaching the surviving
                    # primitives to grow into the entire missing area.
                    fraction=ramp((self.count-self.target)/(self.count-self.target_base))
                    s.peak*=1.+self.stage_peak*fraction
                    s.scale*=self.unstable
                    s.opacity*=self.unstable
            return
        j=self.next_rate[i]
        rate=self.rates[j]
        self.next_rate[i]=(j+self.rate_stride)%len(self.rates)
        if rate<4:
            jitter=self.bias+self.rng.uniform(-self.jitter,self.jitter)
            s.active=min(m.n,round(self.request[rate]*(1.+jitter)))
        if self.delta_step and not self.schedule and f>=self.delta_start:
            if self.delta is None:self.luma_basis(m)
            s.level_delta=self.delta.data_ptr()
            s.coarse_color=rate<=2
            s.delta_count=len(self.delta)
            s.delta_step=self.delta_step*(1.-(1.-self.delta_tail)*ramp((f-self.delta_start)/(1.-self.delta_start)))
            s.delta_decay=self.delta_decay
        s.fill=self.compensation
        self.maybe_collect(m,s)
        if rate<2:
            # Residuals caused by low-rate holes can bias the lighting
            # correction shared by all five layers.
            if s.channels==-3:s.basis=round(.48*s.basis)
            s.warp_rate=0.
            # Preserve the shared gain on coarse observations. A partial
            # exposure update would repeatedly shrink it towards zero.
            s.expstart=it
            s.guard=0.
        if rate<3 and self.freeze:
            s.exprate=0.
            s.warp_rate=0.
        radius,alpha=lod.adjust_factors(s.active or m.n,self.peak)
        s.peak*=alpha
        s.dilation=radius-1.
        if f<.82:
            s.scale*=1.38*self.lr_mult
            s.opacity*=1.32*self.lr_mult
            s.dc*=1.25*self.lr_mult
            s.position*=self.lr_mult

    def luma_basis(self,m):
        # During training the points are locally sorted within bands.
        # Center the basis using the expected inclusion frequency in each
        # cohort, so the underlying shared color remains well constrained.
        from layers import EXPAND
        ends=[min(m.n,round(v*r)) for v,r in zip(self.sizes,EXPAND)]
        ends=ends[:self.delta_groups]
        self.delta=torch.zeros((ends[-1],4),device=m.params[0].device)
        start=0
        for k,end in enumerate(ends):
            n=sum(r>=k for r in self.rates)
            self.delta[start:end,3]=sum(k<=r<=2 for r in self.rates)/max(1,n)
            start=end

    def maybe_collect(self,m,s):
        if not self.schedule or self.frame is not None:return
        if self.update is None:
            self.update=torch.zeros_like(m.stats)
        s.effect=self.update.data_ptr()
        s.importance=4
        self.bands.append(s.active or m.n)

    def arrange(self,m,ids):
        # Keep the exact ordering used for delivery separate from the point
        # layout used for GPU training. Each small contiguous band visits
        # its active points in Morton order.
        index=torch.arange(m.n,device='cuda',dtype=torch.int32)
        self.ordinal=(index+1).float()
        keys=self.keys[ids]
        # Put a band boundary close to each expected delivery cut so
        # training does not learn the wrong partial spatial neighborhood.
        bins=[]
        last=0
        for j,v in enumerate(self.sizes):
            y=int(v*(1.+.76*(.026 if j==3 else .04)))
            if y<=last:continue
            n=max(1,round((y-last)/self.grain))
            bins.extend(last+round((y-last)*k/n) for k in range(1,n+1))
            last=y
        bins.extend(range(last+self.grain,m.n,self.grain))
        cuts=torch.tensor(bins,device=index.device,dtype=torch.int32)
        grouped=torch.bucketize(index,cuts,out_int32=True,right=True)*m.n+keys
        reorder=grouped.argsort()
        self.ordinal=self.ordinal[reorder]
        self.keys=keys[reorder]
        return ids[reorder]

    def rebalance_now(self,m):
        self.schedule.pop(0)
        # Divisive normalization by the exact number of active observations
        # for each Gaussian, including the jitter on group boundaries.
        selected=torch.tensor(self.bands,device='cuda',dtype=torch.long)
        hist=torch.zeros(m.n+1,device='cuda',dtype=torch.float32)
        hist.scatter_add_(0,selected,-torch.ones_like(selected,dtype=torch.float32))
        hist[0]=len(self.bands)
        den=(hist[:-1].cumsum(0)+6.)/(len(self.bands)+6.)
        self.update.mul_(den.pow(-self.trials).unsqueeze(1))
        _,score=rounding.select(m,m.n,self.update,None,self.mix,0.,self.mass_power,self.update_align)
        old=torch.arange(1,m.n+1,dtype=torch.float32,device='cuda')
        # Geometric interpolation of old and new ranks limits expensive
        # changes to the coarse prefix shortly before fixing its geometry.
        idx=score.argsort(descending=True)
        rank=old.new_empty(old.size()).scatter_(0,idx,old)
        ids=torch.lerp((old if self.ordinal is None else self.ordinal).log(),rank.log_(),self.prior).argsort()
        if self.grain:
            ids=self.arrange(m,ids)
            self.priority=-self.ordinal
        self.average(m,True)
        copy_model(m,ids,bands=7)
        if getattr(m,'info',None) is not None:
            m.info=m.info[:,ids].contiguous()
        self.update=None
        self.bands.clear()
        self.mark('shuffle',m.n)

    def rank(self,m):
        active=self.target or m.n
        _,weight=rounding.select(m,m.n,self.imp,self.priority,self.mix,self.memory,self.mass_power,self.align)
        order=weight[:active].argsort(descending=True)
        take=min(active,self.markers.pop(0))
        head=order[:take].sort().values if self.markers else order[:take]
        ids=torch.cat((head,order[take:],torch.arange(active,m.n,device='cuda')))
        copy_model(m,ids,bands=7)
        if self.grain:
            if self.target is None:
                self.keys=torch.arange(m.n,device='cuda',dtype=torch.int32)
            self.keys=self.keys[ids]
        self.priority=weight[ids]
        self.imp=None
        self.target=take
        self.mark('nested',take)

    def reduce(self,m,f,it,strength):
        if self.rounds:
            progress=(self.stages-self.rounds)/max(1,self.stages-1)
            due=self.begin+(self.end-self.begin)*progress
            if self.imp is None or f<due or it-self.start<12:return
            if self.rounds>self.steps:
                take=min(m.n,round(m.n*(self.count/m.n)**(1./(self.rounds-self.steps))))
                self.cull(m,take)
            else:
                self.rank(m)
            self.rounds-=1
            if not self.rounds:
                if self.target:self.priority=torch.arange(m.n,0,-1,device='cuda',dtype=torch.float32)
                if self.grain:
                    ids=self.arrange(m,torch.arange(m.n,device='cuda'))
                    copy_model(m,ids,bands=7)
                    self.priority=-self.ordinal
                rounding.change_peak(m,(self.peak/self.peak_target)**self.initial_alpha)
                self.peak=self.peak_target
            return
        if self.schedule and self.update is not None and f>=self.schedule[0] and self.frame is None:
            self.rebalance_now(m)
        super().reduce(m,f+self.snap_shift,it,strength)
        if (f>=self.pre_geometry and self.shaped and self.priority is not None and
                not hasattr(self.frame,'prepared_geometry') and self.priority.numel()==m.n):
            from layers import stage_geometry
            self.delivery(self.frame,m)
            self.frame.prepared_geometry=stage_geometry(self.frame,self.priority)
        # Start CPU wavelet coding during the last colour-only iterations.
        # Once published to the worker the lighting grid remains read-only.
        if (f>=.982 and self.shaped and self.lamp is not None and
                self.lamp.grid is not None and not hasattr(self.frame,'prepared_light')):
            from layers import stage_light
            self.delivery(self.frame,m)
            self.frame.prepared_light=stage_light(self.frame,self.lamp)

    def delivery(self,frame,m):
        frame.sizes=[*self.sizes,m.n]
        frame.cover=self.cover
        frame.level_delta=self.delta
        frame.delta_gain=self.delta_gain
        frame.savings=max(0,type(self).sizes[3]-self.sizes[3])
        frame.more_light=6*max(0,self.max_points-m.n)
