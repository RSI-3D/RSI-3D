"""Select coordinates under a local projected metric, keeping the wire grid fixed."""
import torch
import geometry as geo

def metric(info,prior):
    # A small isotropic prior protects newly visible directions, and
    # displacements along depth can also affect the occlusion order.
    h=info[137:143].nan_to_num(0.).float().contiguous()
    avg=h[:3].mean(0).clamp_min(1.e-15)
    weight=h/avg
    weight[:3].add_(prior)
    return weight

def centers(p,center,unit,step,info,prior):
    q=metric(info,prior)
    c=((p-center)/unit).asinh()/step
    i=c.floor().clamp(-262144,262142)
    d0=((i*step).sinh()*unit+center-p)
    d1=(((i+1)*step).sinh()*unit+center-p)
    best=None
    for index in range(8):
        x=(d1 if index&1 else d0)[:,0]
        y=(d1 if index&2 else d0)[:,1]
        z=(d1 if index&4 else d0)[:,2]
        score=x*x*q[0]+y*y*q[1]+z*z*q[2]+2*(x*y*q[3]+x*z*q[4]+y*z*q[5])
        if best is None:
            best=score
            code=torch.zeros_like(x,dtype=torch.long)
        else:
            code=torch.where(score<best,index,code)
            best=torch.minimum(best,score)
    ijk=i.long()+262144+((code[:,None]>>torch.arange(3,device=i.device))&1)
    a,b,c=geo.expand3(ijk).unbind(1)
    return a|(b<<1)|(c<<2)

def color(frame,ids,dc,rgb):
    # Coordinates of the implicit RGB basis vectors are (1,1,1),
    # (1,0,-1) and (-1,1,-1). For fixed U, choose Y and V jointly.
    opt=frame.opt
    r,g,b=(dc*.28209479).unbind(1)
    y=.25*(r+b)+.5*g
    u=.5*(r-b)
    v=g-y
    ys,cs=frame.y_step*frame.mult,frame.c_step*frame.mult
    def options(v,a):
        x=(v/a+128).floor().clamp(0,254)
        return x,x+1
    low,high=options(y,ys)
    a,b=options(v,cs)
    price=opt.dc_cost
    if price:
        # The arithmetic model sees recent Morton neighbors. Estimate
        # candidate length from a smoothed predictor fitted to this file.
        # No predictor tables are sent to the decoder.
        p=frame.dc_weight.clamp_min(1.e-4)
        price=price*(p/p.median()).pow(-opt.dc_protect).clamp(.1,7.)
        ycost,ucost,vcost=costs(rgb,ids)
        ua,ub=options(u,cs)
        def ug(t):
            return 2*((t-128)-u/cs).square()+price*ucost(t)
        U=torch.where(ug(ua)<ug(ub),ua,ub).byte()
    else:
        U=rgb[1]
    best=None
    for Y,V in [(low,a),(high,b),(low,b),(high,a)]:
        dy=((Y-128)*ys-y)/cs
        dv=V-128-v/cs
        score=3*(dy.square()+dv.square())-2*opt.dc_round*dy*dv
        if opt.dc_cost:
            score=score+price*(ycost(Y)+vcost(V))
        if best is None:
            best=score
            yo,vo=Y,V
        else:
            yo=torch.where(score<best,Y,yo)
            vo=torch.where(score<best,V,vo)
            best=torch.minimum(score,best)
    return torch.stack([yo.byte(),U,vo.byte()])

def costs(rgb,ids):
    from torch.nn.functional import avg_pool1d
    def param(x,luma):
        z=x.float().index_select(0,ids)
        y=torch.cat([z[:1].expand(4),z])
        mean=avg_pool1d(y[None,:],4,stride=1)[0,:-1]
        # Recent rounded average plus a local activity bin.
        delta=avg_pool1d(y.square()[None,:],4,stride=1)[0,:-1]-mean.square()
        code=(mean.round().long().clamp(0,255)//2)*8+(delta.clamp_min(1.).log2()*.5).long().clamp(0,7)
        ctx=torch.empty_like(code).scatter_(0,ids,code)
        symbol=x.long()
        # Estimate marginal plus two conditional bit costs.
        def matrix(v,count):
            flat=torch.zeros(256*count,device=ids.device)
            flat.scatter_add_(0,v*256+symbol,torch.ones_like(z))
            return flat.view(count,256)
        a=matrix(ctx,1024)
        b=matrix(luma,128)
        marginal=(a.sum(0)+.3).log2()
        lp=(a+.27).log2()
        lq=(b+.8).log2()
        def length(s):
            k=s.long()
            return -(.62*lp[ctx,k]+.26*lq[luma,k]+.12*marginal[k])
        return length
    return [param(x,rgb[0].long()//2 if i else torch.zeros_like(ids)) for i,x in enumerate(rgb)]
