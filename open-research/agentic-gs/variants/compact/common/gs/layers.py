"""Shared scene parameters and quantized Gaussian cohorts in descending priority.

Each cut receives more points with its own Morton deltas. All cohorts use
the first cut's angular dictionary. The lighting packets carry disjoint
coefficient sets, in order of decreasing weighted amplitude.
"""
import struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import direct
import entropy
import rd_codec as rd
import relight
import scene_file
from rsi_package import package

MAGIC=b'PG07'
PREVIOUS=(b'PG02',b'PG03')
LEGACY=struct.Struct('<IIff')
import detail
CAPS=scene_file.CAPS
# Dictionary size and shared calibration, followed by the camera transform
# and the shape lattice. Luma and chroma steps are specific to each group.
COMMON=struct.Struct('<IIIiI10f')
GROUP=struct.Struct('<IIIIff')
UPGRADE=(0, 0, 0, 470000, 0)
EXPAND=(1.04,1.04,1.04,1.025)
MAX_GAIN=(1.48,1.54,1.68,1.78,1.60)
MIN_GAIN=.40
COLOR_WORKERS=2
COMPACT=True
ENABLE=True
PIPELINE=True
BACKGROUND=True
GROUP_THREADS=3
RESERVE=(17000, 41800, 138000, 410000, 976000)


def dictionary(frame):
    # Reorder the atoms once across all layers. The high and low index
    # bytes then follow similar distributions in each point cohort.
    labels=frame.labels
    x=torch.stack([labels>>8,labels]).byte().cpu().numpy()
    # The common atom reordering routine takes the geometry plane layout.
    planes=np.empty((7,frame.n),np.uint8)
    planes[5:7]=x
    book=entropy.reorder(planes,frame.book.cpu().numpy())
    mapped=torch.from_numpy(planes[5:7]).to(device=labels.device,dtype=torch.int32)
    frame.labels=(mapped[0]<<8)+mapped[1]
    return book


def boundary(frame,sizes,k,start):
    if k==4:return frame.n
    available=frame.n-(4-k)*max(1,min(frame.n//6,2500))
    return min(available,max(start+1,round(sizes[k]*EXPAND[k])))


def sorted_geometry(frame,subset):
    import rounding
    keys,indices=frame.morton[subset].sort()
    ids=subset[indices]
    a,raw=rounding.ordered(frame,keys,ids)
    return ids,a,raw


def pack_geometry(a,raw):
    ans,_=entropy.encode(a[:7],local=True)
    xyz=entropy.pack(raw[0],a[8])
    rot=entropy.pack(raw[1],a[7])
    return ans,xyz,rot


def stage_geometry(frame,importance):
    # Geometry stops moving before the last colour training passes. Pack
    # pending cohorts on a CPU worker while those passes complete. Keep
    # every GPU launch on the fitting thread.
    book=dictionary(frame)
    order=importance.flatten().argsort(descending=True)
    chunks=[]
    start=0
    pool=ThreadPoolExecutor(max_workers=1)
    try:
        for k in range(len(CAPS)):
            stop=boundary(frame,frame.sizes,k,start)
            ids,a,raw=sorted_geometry(frame,order[start:stop])
            chunks.append((start,stop,ids,pool.submit(pack_geometry,a,raw)))
            start=stop
    finally:
        pool.shutdown(wait=False)
    return book,order,chunks


def stage_colors(frame,dc,chunks):
    # Each nominal group first tries unit gain. Start those rANS
    # jobs in delivery order and keep CUDA work on the calling thread.
    import rounding
    guesses=[]
    pool=ThreadPoolExecutor(max_workers=COLOR_WORKERS)
    try:
        for _,_,ids,_ in chunks:
            rgb=rounding.color_tensor(dc,ids,max(.0060,frame.y_step),max(.0038,frame.c_step))
            guesses.append((rgb,pool.submit(entropy.encode,rgb.cpu().numpy())))
    finally:
        pool.shutdown(wait=False)
    return guesses


def code_points(frame,dc,subset,space,level,ready=None,initial=None):
    import rounding
    n=len(subset)
    for trial in range(8):
        if trial==0 and ready is not None:
            ids,(ans,xyz,rot)=ready
        else:
            ids,a,raw=sorted_geometry(frame,subset[:n])
            ans,xyz,rot=pack_geometry(a,raw)
        available=space-len(ans)-len(xyz)-len(rot)
        best=None
        gain=1.
        limit=MAX_GAIN[level]
        cover=getattr(frame,'cover',0.)
        if level<3:
            limit+=(2.10-limit)*cover
        # The DC stream has the only continuous precision adjustment
        # left after snapping the visible geometry. Keep its step bounded
        # and trim the point tail only when the last step is too large.
        diff=1.63-available/n
        if available>(1.05-.20*cover)*n:
            for attempt in range(4):
                ys=max(.0060,frame.y_step*gain)
                cs=max(.0038,frame.c_step*gain)
                if initial is not None and not trial and not attempt:
                    rgb,job=initial
                    codes,_=job.result()
                else:
                    rgb=rounding.color_tensor(dc,ids,ys,cs)
                    codes,_=entropy.encode(rgb.cpu().numpy())
                diff=(len(codes)-available)/n
                if diff<=0:
                    best=(codes,ys,cs,rgb)
                    if diff>-.08 or gain<=MIN_GAIN or attempt>=1:break
                if gain>=limit and diff>0:break
                gain=min(limit,max(MIN_GAIN,gain*2**(diff*2.62+.08)))
        if best is not None:
            codes,ys,cs,rgb=best
            return n,(ans,xyz,rot,codes),ys,cs,ids,rgb
        factor=space/(space+max(0,diff)*n)
        n=max(1,int(n*max(.53,factor*(.995 if not trial else .979))))
    raise ValueError("could not fit Gaussian layer")


def light_packets(lamp,budgets):
    # Analyze once. Each subsequent packet excludes all positions
    # transmitted at earlier cuts, including ties at the threshold.
    if lamp is None or lamp.grid is None:
        return [b'']*len(CAPS)
    header=lamp.header()
    volume=lamp.grid.numel()
    target=min(volume//5,round(.87*sum(budgets)))
    remaining=relight.analyze(lamp.grid,lamp.spec,target)
    available=list(budgets)
    first=next((i for i,b in enumerate(available) if b>len(header)+512),None)
    if first is None:return [b'']*len(CAPS)
    available[first]-=len(header)
    if PIPELINE:return relight.Pending(remaining,volume,available,header)
    result=relight.compress_series(remaining,volume,available)
    for i,packet in enumerate(result):
        if packet:
            result[i]=header+packet
            break
    return result


def stage_light(frame,lamp):
    reserve=RESERVE if lamp is not None and lamp.grid is not None else (0,)*5
    if reserve[-1]:
        reserve=(*reserve[:4],min(1900000,reserve[4]+getattr(frame,'more_light',0)))
    return light_packets(lamp,reserve)


def refinement_pieces(updates,start,stop):
    # The destination interval is addressed in bytes across immutable
    # records. Slices stay valid while later cohorts are appended.
    for part in updates:
        if stop<=0:break
        if start<len(part):
            yield memoryview(part)[max(0,start):stop]
        start-=len(part)
        stop-=len(part)


def encode(frame,m,importance):
    if importance is None or importance.numel()!=frame.n:
        importance=m.params[0][:,3].sigmoid()*m.params[1][:,:3].mean(1).exp()
    lamp=getattr(frame,'lamp',None)
    if lamp is not None and lamp.grid is not None:
        lamp.gate=relight.profile(frame.calibration)
    prepared=hasattr(frame,'prepared_light')
    packets=frame.prepared_light if prepared else stage_light(frame,lamp)
    if ENABLE and hasattr(frame,"detail_pool"):
        detail.prepare(frame,m,frame.detail_pool)
        del frame.detail_pool
    chunks=None
    if hasattr(frame,'prepared_geometry'):
        book,order,jobs=frame.prepared_geometry
        chunks=[(a,b,ids,future.result()) for a,b,ids,future in jobs]
    else:
        order=importance.flatten().argsort(descending=True)
        book=dictionary(frame)
    layers=[]
    display=getattr(frame,'display_correction',b'')
    cameras=frame.calibration+frame.registration+display
    nv=len(frame.calibration)//16
    flags=8*int(bool(frame.registration))+4*int(bool(display))
    atoms=len(book)//21
    if COMPACT:
        packed,_=entropy.encode(np.frombuffer(book,np.uint8).reshape(1,-1))
        if len(packed)<len(book):
            flags|=1
            book=packed
    common=COMMON.pack(atoms,nv+(flags<<28),len(cameras),frame.rotprec,
                     frame.opt.cap,frame.opt.fill,*frame.center.tolist(),float(frame.unit),
                     float(frame.xyzstep),float(frame.logstep),frame.strength,frame.alpha,frame.opt.peak)
    first=(MAGIC,common,cameras,book)
    end=scene_file.SIZE+sum(map(len,first))
    sizes=getattr(frame,'sizes',(48000,98000,196000,390000,frame.n))
    counts=[]
    cuts=[]
    start=0
    # The first enhancement pays for its own angular book. Consecutive
    # packets advance through the original decoder order, so every update
    # addresses an existing record without transmitting another index.
    updates=[]
    refinements=[]
    active=ENABLE and hasattr(frame,'correction')
    finer=frame.correction.book.cpu().numpy().tobytes() if active else b''
    refined=0
    dc=m.params[3][:,:3]
    corrected=dc
    delta=getattr(frame,'level_delta',None)
    if active and delta is not None:
        # Put the coarse value into the regular YUV record. The existing
        # six-byte detail symbol refines it toward the high-budget value.
        # Neither the optimizer state nor the learned difference is needed
        # by the decoder. The detail symbol retains its original semantics.
        early=m.params[3].clone()
        late=m.params[3].clone()
        amount=delta[:,0]*(frame.delta_gain/.28209479)
        n0=len(delta)
        early[:n0,:3].add_(((1.-delta[:,3])*amount)[:,None])
        late[:n0,:3].sub_((delta[:,3]*amount)[:,None])
        dc=early[:,:3]
        corrected=late[:,:3]
    guesses=stage_colors(frame,dc,chunks) if chunks is not None and COLOR_WORKERS else []
    for k,cap in enumerate(CAPS):
        space=cap-end-GROUP.size-len(packets[k])
        hold=UPGRADE[k]
        if k==3:hold=min(1360000,hold+round(8.65*getattr(frame,'savings',0)))
        budget=space-(hold if active else 0)
        stop=boundary(frame,sizes,k,start)
        # Entropy can force an earlier cut. Only reuse a predicted group
        # if both endpoints still match the final delivery order.
        ready=None
        if chunks is not None and chunks[k][:2]==(start,stop):
            ready=chunks[k][2:]
        initial=guesses[k] if ready and guesses else None
        n,points,ys,cs,ids,rgb=code_points(frame,dc,order[start:stop],budget,k,ready,initial)
        size=sum(map(len,points))
        advance=0
        if active:
            updates.append(detail.encode(frame,corrected,ids,rgb,ys,cs))
            if k>=2:
                free=space-size-len(finer)
                advance=max(0,min(start+n-refined,free//detail.BYTES))
        packet=packets[k]
        group=GROUP.pack(n,len(packet),size,advance,ys,cs)
        if prepared and k==0:
            # Install the final training-camera exposure controls. This
            # scalar has no influence on the wavelet coefficients.
            at=relight.HEADER.size
            packet=packet[:at-4]+struct.pack('<f',lamp.gate)+packet[at:]
        pieces=[group,packet,*points]
        if advance:
            pieces.append(finer)
            finer=b''
            pos=refined*detail.BYTES
            pieces.extend(refinement_pieces(updates,pos,pos+advance*detail.BYTES))
            refined+=advance
        refinements.append(refined)
        start+=n
        counts.append(start)
        end+=sum(map(len,pieces))
        cuts.append(end)
        layers.append((*first,*pieces) if not k else pieces)
    # A trimmed cohort invalidates later guesses. Join any unused jobs.
    for _,job in guesses:job.result()
    data=scene_file.assemble(layers,cuts,m.cameras[0])
    return package({"stream":data},counts=start,metadata=dict(
        count_rule="One Gaussian per decoded record, independently of correction depth",cuts=cuts,
        counts=counts,lighting=list(map(len,packets)),refined=refinements))


def combine(blocks):
    obj=blocks[0]
    if len(blocks)>1:
        n=sum(b.n for b in blocks)
        bands=torch.cat([b.sh.view(-1,3,32,16).transpose(1,2).reshape(-1,3,16)[:b.n] for b in blocks])
        bands=torch.nn.functional.pad(bands,(0,0,0,0,0,(-n)%32))
        obj.sh=bands.view(-1,32,3,16).transpose(1,2).contiguous().view(-1,48)
        obj.positions=torch.cat([b.positions for b in blocks])
        obj.cov=torch.cat([b.cov for b in blocks])
        obj.projected=obj.alloc(n,8)
        obj.large=obj.alloc(2*n,4,dtype=torch.int32)
        obj.n=n
    return obj


def decode_group(group,extra,k):
    n,ys,cs,fields,keys=group
    if keys is None:
        length=len(fields)
        fields,keys,size=rd.parse_body(fields,n,extra)
        if size!=length:raise ValueError('extra bytes in Gaussian layer')
    entropy.restore_keys(fields,keys,k)
    return n,ys,cs,fields,keys


def decode(data):
    k,nv,size,extra,cap,fill,cx,cy,cz,unit,step,delta,lens,levels,peak=COMMON.unpack_from(data,4)
    flag=nv>>28
    nv&=(1<<28)-1
    off=4+COMMON.size
    if not 0<nv<=1024 or not 0<k<=65536 or size<16*nv:
        raise ValueError('invalid common parameters')
    cameras=data[off:off+size]
    a=np.frombuffer(cameras,np.int8,count=nv*16).reshape(nv,16)
    off+=size
    if flag&1:
        book,length=entropy.decode(data[off:],1,k*21)
        off+=length
    else:
        book=np.frombuffer(data,np.uint8,offset=off,count=k*21).copy()
        off+=k*21
    table=direct.upload(book,'cuda')
    groups=[]
    light=[]
    updates=bytearray()
    finer=None
    total=0
    while off<len(data):
        legacy=data[:4] in PREVIOUS
        if legacy:
            n,amount,ys,cs=LEGACY.unpack_from(data,off)
            add=length=0
            off+=LEGACY.size
        else:
            n,amount,length,add,ys,cs=GROUP.unpack_from(data,off)
            off+=GROUP.size
        total+=n
        if not 0<n<1000000 or len(groups)>=5 or off+amount+length>len(data):
            raise ValueError('invalid layer')
        if amount:
            light.append(data[off:off+amount])
            off+=amount
        if legacy:
            fields,keys,size=rd.parse_body(data[off:],n,extra)
            groups.append((n,ys,cs,fields,keys))
            off+=size
        else:
            groups.append((n,ys,cs,data[off:off+length],None))
            off+=length
        if add:
            if finer is None:
                fine_size=detail.ATOMS*21
                finer=direct.upload(np.frombuffer(data,np.uint8,offset=off,count=fine_size).copy(),'cuda')
                off+=fine_size
            chunk=add*detail.BYTES
            if off+chunk>len(data) or len(updates)+chunk>total*detail.BYTES:
                raise ValueError('invalid correction record')
            updates+=data[off:off+chunk]
            off+=chunk
    if not groups or off!=len(data):
        raise ValueError('missing Gaussian layer')
    if finer is not None:
        updates=direct.upload(np.frombuffer(updates,np.uint8).reshape(-1,detail.BYTES),'cuda')
    blocks=[]
    first=0
    # Lighting and Gaussian planes share no entropy state. Only the caller
    # uses CUDA, so the current stream and client upload order stay fixed.
    decoded=None
    parallel=BACKGROUND and sum(map(len,light))>70000
    largest=sorted(range(len(groups)),key=lambda i:-groups[i][0])
    extra_workers=min(GROUP_THREADS-1,max(0,len(groups)-2))
    with ThreadPoolExecutor(max_workers=1+extra_workers) as pool:
        if parallel:
            job=pool.submit(relight.parse_light,light[0],nv,light[1:])
        # Keep parsing independent cohorts concurrent, and preserve the
        # exact submission order of CUDA uploads and model expansions.
        queued={i:pool.submit(decode_group,groups[i],extra,k) for i in largest[:extra_workers]}
        for i,group in enumerate(groups):
            n,ys,cs,fields,keys=queued[i].result() if i in queued else decode_group(group,extra,k)
            p=direct.Parameters(cx,cy,cz,unit,step,delta,lens,ys,cs,levels,peak,extra,int(cap))
            correction=(updates[first:first+n],finer) if first<len(updates) else None
            blocks.append(direct.setup(n,p,k,direct.upload(fields,'cuda'),direct.upload(keys,'cuda'),table,fill,correction))
            first+=n
        if parallel:decoded=job.result()
    obj=combine(blocks)
    if data[:4]!=b'PG02':
        import lod
        lod.adjust(obj,peak)
    direct.calibrate(obj,a,p,flag,cameras,nv*16)
    if light:
        relight.attach(obj,light[0],obj.bases.cpu().numpy(),light[1:],decoded)
    if data[:4]==MAGIC:
        lod.adjust_preview(obj.tune,obj.n)
    return obj


def prepare(data):
    data=scene_file.payload(memoryview(data))
    if data[:4] not in (MAGIC,b'PG06',b'PG04') and data[:4] not in PREVIOUS:return direct.prepare(data)
    obj=decode(data)
    bg=torch.zeros(3,device=obj.device)
    direct.initialize_draw(obj,bg)
    def draw(cam):return obj(cam,bg,.5)
    draw.renderer=obj
    return draw
