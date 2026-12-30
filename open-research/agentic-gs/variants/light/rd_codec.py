"""Single-file Gaussian model. All scene-dependent tables are carried inline."""
import math
import struct
from types import SimpleNamespace
import torch
import numpy as np
import geometry as geo
import palette
import prob

# Dimensions, rotation precision, world transform, position/scale sampling,
# radial response, color and opacity scales.
HEADER=struct.Struct('<IIiII11f')
COLS=11

def round_byte(v):
    return (v+128).round().clamp_(0,255).byte()

def opacity(symbol,levels):
    if levels>0:
        value=symbol.float()/levels
    else:
        # A coarser step in the flat interior of the opacity curve
        # buys more precision for translucent splats with weak support.
        x=symbol.float()/(int(-levels)&255)
        value=x.square() if levels<-255 else x*x.sqrt()
    return value.clamp_max(.9995).logit()

def encode_color(dc,y_step,c_step):
    r,g,b=(dc*.28209479).unbind(1)
    y=.25*(r+b)+.5*g
    return torch.stack([round_byte(y/y_step),round_byte((r-b)*(.5/c_step)),round_byte((g-y)/c_step)])

def decode_color(f,y_step,c_step):
    y,u,v=(f.float()-128).unbind(0)
    y=y*y_step
    u=u*c_step
    v=v*c_step
    return torch.stack([y+u-v,y+v,y-u-v],dim=1)*(1/.28209479)

class Settings:
    cap=256
    joint=0
    group=0
    rotation_price=0.
    protect=0.
    stabilizer=.10
    adaptive=0.
    limit_size=0
    axis_offset=0
    roll_offset=0
    book_step=0
    peak=1.
    metric=0.
    dc_round=0.
    dither=0.
    dc_cost=0.
    dc_protect=.3
    neighbors=0
    sweeps=1
    measurements=1.60
    average=0.
    update_strength=.65
    damping=.14
    contrast_weight=.29
    angle_price=.00026
    robust_bound=.12

    visible=True
    ridge=.032
    shrink=.014
    compensate=.94
    passes=1.65
    chroma_factor=.52
    price=0.
    exposure=True
    fill=0.
    xyz=.000245
    scale=.15
    extra=-1
    alpha=25
    curve_alpha=0
    y_step=.0086
    c_step=.0074
    dictionary=1.
    ksteps=7
    pulses=0
    snap=.38
    snap_scale=1.
    snap_alpha=1.
    snap_quat=1.
    snap_start=.28
    snap_stop=.944
    pos_steps=435
    dc_steps=510
    suffix=''

def precision(tag):
    # The tag occupies the high part of the spatial key. Sorting by this
    # key makes changes of precision infrequent. The additional positional
    # cost of using several grids is included in the actual Morton gaps.
    return torch.exp2(.45*tag.float())


class Frame:
    def __init__(self,m,center,radius,strength,opt):
        self.n=m.n
        self.opt=opt
        self.center=center
        self.radius=radius
        self.calibration=b""
        self.registration=b""
        if opt.dc_cost and getattr(m,'effects',None) is not None:
            self.dc_weight=m.effects[:,0]
        self.unit=center.new_tensor(radius*.72)
        self.strength=strength
        spatial=(150000/self.n)**.165
        self.xyzstep=center.new_tensor(opt.xyz*spatial)
        self.logstep=center.new_tensor(opt.scale)
        self.rotprec=opt.extra
        if opt.limit_size:
            assert opt.joint and not opt.adaptive
            h=round(128.*opt.scale/math.log(2.))
            self.rotprec=(opt.extra+16)+(h<<5)+(int(opt.limit_size)<<11)+((opt.roll_offset+16)<<16)+((opt.axis_offset+16)<<21)
        self.alpha=opt.alpha
        if opt.curve_alpha:
            assert opt.joint and 1<=opt.alpha<=255
            self.alpha=-opt.alpha-(opt.curve_alpha-1)*256
        self.k=min(self.n,8192,32*max(1,round(self.n**.58*opt.dictionary/32)))
        self.y_step=opt.y_step
        self.c_step=opt.c_step

    def calibrate(self,ctx):
        # Quantized centers, right / forward directions and RGB + gain.
        # All four exposure parameters are fitted using training cameras only.
        basis=torch.stack([v.matrix[:3,[0,2]].T.reshape(-1) for v in ctx.views])
        rot=(basis*127).round().clamp(-127,127).to(torch.int8)
        xyz=torch.stack([v.center for v in ctx.views])
        eye=((xyz-self.center)*(28672/self.radius)).round().clamp(-32767,32767).short()
        a=ctx.offsets.new_tensor([3600.,3600.,3600.,2000.])
        adjust=(ctx.offsets*a).round().clamp(-127,127).to(torch.int8)
        self.calibration=torch.cat([eye.contiguous().view(torch.int8),rot,adjust],dim=1).cpu().numpy().tobytes()

    def position(self,m):
        p=m.params[0][:,:3]
        if self.opt.adaptive:
            mass,delta,energy,loss=m.effects.T
            s=m.params[1][:,:3].median(1).values
            radius=(s-geo.reference_scale(p,self.center,self.unit)).clamp(-9.,-3.)
            log_energy=(energy+.001*mass+1.e-6).log2()
            log_mass=(mass+.001).log2()
            importance=.73*log_energy+.27*log_mass-.42*radius
            self.tag=(-(importance-importance.median())*self.opt.adaptive).round().clamp(-2,2).long()
        else:
            self.tag=torch.zeros(self.n,device=p.device,dtype=torch.long)
        self.mult=precision(self.tag)
        self.step=self.xyzstep*self.mult[:,None]
        self.logs=self.logstep*torch.sqrt(self.mult[:,None])
        self.bits=self.rotprec-self.tag
        if self.opt.metric:
            from lattice import centers
            key=centers(p,self.center,self.unit,self.step,m.info,self.opt.metric)
        else:
            key=geo.quantize_xyz(p,self.center,self.unit,self.step)
        self.morton=key | ((self.tag+2)<<57)
        self.xyz=geo.dequantize_xyz(key,self.center,self.unit,self.step)
        p.copy_(self.xyz)

    def directions(self,m):
        x=palette.read(m)
        # Use the measured integral of squared color derivatives on
        # the sampled rays. A weak gradient weight retains sensitivity
        # to detail that the current image has not yet explained.
        if getattr(m,'effects',None) is not None:
            importance=(m.effects[:,0]+.008).pow(.568)*(m.params[1][:,3]+.1).pow(.052)
        else:
            importance=(m.params[1][:,3]+.1).pow(.42)
        importance=(importance/importance.mean().clamp_min(1.e-5)).clamp(.08,10.)
        if self.opt.visible:
            from visible_palette import cluster,adjustment
            self.book,self.labels,mu=cluster(x,importance,self.k,m.info,self.opt)
            restored=palette.restore(self.book).index_select(0,self.labels)
            m.params[3][:,:3].add_(adjustment(mu,x-restored),alpha=self.opt.compensate)
        else:
            self.book,self.labels=palette.cluster(x,importance,self.k,self.opt.ksteps)
            restored=palette.restore(self.book).index_select(0,self.labels)
        palette.write(m,restored)

    def shape(self,m):
        p,s,q=m.params[:3]
        if self.opt.joint:
            import footprint
            footprint.quantize(self,m)
        else:
            self.a=(p[:,3].sigmoid()*self.alpha).round().clamp(1,self.alpha).byte()
            self.scales,self.rot,_=geo.encode_shapes(self.xyz,self.center,self.unit,s[:,:3],q,self.logs,self.bits,self.opt.cap)
        logs,quat=geo.decode_shapes(self.xyz,self.center,self.unit,self.scales,self.rot,self.logs,self.bits,self.opt.cap)
        q.copy_(quat)
        s[:,:3].copy_(logs)
        p[:,3].copy_(opacity(self.a,self.alpha))

    def stream(self,dc):
        n=self.n
        keys,ids=self.morton.sort()
        e,v=geo.codes_xyz(keys)
        rgb=encode_color(dc,self.y_step*self.mult,self.c_step*self.mult)
        if self.opt.dc_round or self.opt.dc_cost:
            from lattice import color
            rgb=color(self,ids,dc,rgb)
        attr=torch.cat((self.scales.byte(),self.a[None],rgb,(self.labels>>8)[None].byte(),self.labels[None].byte()),dim=0)
        attr=attr.index_select(1,ids)
        planes=torch.cat([e[None].byte(),attr],dim=0)
        assert planes.size(0)==COLS-1
        raw=torch.stack([v,self.rot[ids]])
        # Transfer exactly one copy of each column.
        a=planes.cpu().numpy()
        raw=raw.cpu().numpy()
        book=self.book.cpu().numpy()
        compact=self.opt.book_step if self.opt.visible else 0
        if compact:book=book[:int(((a[8].astype(np.int32)<<8)+a[9]).max())+1]
        nviews=len(self.calibration)//16+(int(bool(self.registration))<<31)+(int(bool(compact))<<29)
        if self.opt.peak>1.:nviews|=1<<28
        meta=HEADER.pack(n,len(book),self.rotprec,nviews,self.opt.cap,self.opt.fill,*self.center.tolist(),float(self.unit),float(self.xyzstep),float(self.logstep),self.strength,self.y_step,self.c_step,self.alpha)
        if self.opt.peak>1.:
            meta+=struct.pack('<f',self.opt.peak)
        payload,counts=prob.encode(a,raw,self.rotprec)
        # Preserve the exact quantized inputs briefly to allow a training
        # render of this file without a second entropy traversal.
        self.decoded=(a,raw,len(payload))
        b=prob.pack_book(book,compact) if compact else book.tobytes()
        parts=dict(meta=len(meta),camera=len(self.calibration),xyz=counts[0],
                   alpha=counts[1],scale=counts[2],rotation=counts[3],dc=counts[4:7].sum(),
                   index=counts[7],book=len(b))
        parts={k:int(x) for k,x in parts.items()}
        parts['alignment']=len(self.registration)
        data=meta+self.calibration+b+payload+self.registration
        assert len(data)==sum(parts.values())
        return data,parts

def unpack(data,device='cuda',full=False,decoded=None):
    n,k,rotprec,nv,cap,fill,cx,cy,cz,unit,step,logstep,strength,ys,cs,alpha=HEADER.unpack_from(data)
    if not (0<k<=min(n,65536) and n<10000000):raise ValueError('Invalid file dimensions')
    center=torch.tensor([cx,cy,cz],device=device)
    unit=center.new_tensor(unit)
    align=nv>>31
    correction=(nv>>30)&1
    compact=(nv>>29)&1
    peaked=(nv>>28)&1
    peak=struct.unpack_from('<f',data,HEADER.size)[0] if peaked else 1.
    metadata_size=HEADER.size+4*peaked
    nv&=0x0fffffff
    if correction:
        import tone
        display=tone.unpack(memoryview(data)[-tone.size:],device)
        data=memoryview(data)[:-tone.size]
    off=metadata_size+16*nv
    if compact:
        book,length=prob.read_book(memoryview(data)[off:],k)
        off+=length
    else:
        book=np.frombuffer(data,np.uint8,offset=off,count=k*21).copy().reshape(k,21)
        off+=k*21
    fields,r,length=prob.decode(memoryview(data)[off:],n,rotprec) if decoded is None else decoded
    off+=length
    plain=torch.from_numpy(fields).to(device)
    e=plain[0].long()
    scale=plain[1:4].long()
    v,rot=torch.from_numpy(r).to(device).unbind(0)
    morton=((1<<e)+v-1).cumsum(0)
    tag=(morton>>57)-2
    key=morton&((1<<57)-1)
    mult=precision(tag)
    xyz=geo.dequantize_xyz(key,center,unit,step*mult[:,None])
    logs,q=geo.decode_shapes(xyz,center,unit,scale,rot,logstep*mult[:,None].sqrt(),rotprec-tag,cap)
    op=opacity(plain[4],alpha)
    dc=decode_color(plain[5:8],ys*mult,cs*mult)
    l=(plain[8].long()<<8)+plain[9].long()
    h=palette.restore(torch.from_numpy(book).to(device)).index_select(0,l)
    g=torch.cat([xyz,op[:,None],logs,q*(1+strength),dc],dim=1)
    g=g.T.contiguous()
    h=h.half().T.contiguous()
    if not full:return g,h
    pkg=SimpleNamespace(buffers=dict(geometry=g,sh=h),metadata={'fill':fill,'peak':peak})
    if correction:pkg.buffers['display']=display
    if nv:
        assert nv<=1024
        f=np.frombuffer(data,np.int8,offset=metadata_size,count=nv*16).copy().reshape(nv,16)
        aux=torch.from_numpy(f).to(device)
        radius=float(unit)/.72
        bases=g.new_zeros(nv,16)
        bases[:,12:15]=aux[:,:6].contiguous().view(torch.int16).float()*(radius/28672)+center
        bases[:,:3]=aux[:,6:9].float()/127.
        bases[:,8:11]=aux[:,9:12].float()/127.
        adj=aux[:,12:16].float()/g.new_tensor([3600.,3600.,3600.,2000.])
        pkg.buffers['calibration']=(bases,adj)
        pkg.metadata['camera_radius']=radius
        if align:
            import motion
            pkg.buffers['alignment'],length=motion.unpack(memoryview(data)[off:],nv,device)
            off+=length
        if off<len(data):pkg.buffers['lighting']=data[off:]
    return pkg

def encode(state,target_bytes):
    b=state.buffers['b'+str(target_bytes)]
    return b if isinstance(b,bytes) else b.cpu().numpy().tobytes()

def prepare(data):
    import rsi_model
    return rsi_model.prepare(unpack(data,full=True))
