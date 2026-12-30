import json
import os
import random
import sys
import time
from pathlib import Path
import torch
from ftgspp.utils import Config
from ftgspp.models import Gaussians
from ftgspp.data.utils import MultiViewData
from ftgspp.models.fast_rgb import fast_rgb
from fused_ssim import fused_ssim

root=Path(__file__).resolve().parents[2]
scene=sys.argv[1]
out=Path(os.environ['FTGS_RUN_DIR'])/scene
base=root/'omg4/weights'/scene
cfg=Config.load(base/'config.toml')
data=MultiViewData.load_memmap(cfg.data.memmap_path)
views=list(cfg.data.train_cameras.into_range())
corr=torch.load(base/'color_correctors.pt',weights_only=False).cuda().requires_grad_(False)
ref=Gaussians.load(base/'gaussians.pt').cuda()
stats=torch.load(Path(os.environ['FTGS_RUN_DIR'])/scene/'scores.pt')
S,T=(stats[k].cuda() for k in ('view','temporal'))
torch.cuda.synchronize()
start=time.perf_counter()
print(f"recinfo source={len(ref)}", flush=True)
mode=os.environ.get('FTGS_PRUNE_MODE','two')
if mode=='direct':
    m=ref
    s,t=S,T
    print(f"recinfo direct stage_keep={len(m)}", flush=True)
else:
    rank=torch.empty_like(T).scatter_(0,T.argsort(stable=True),torch.arange(len(T),device='cuda').float())/(len(T)-1)
    score=(S-S.min())/(S.max()-S.min()).clamp_min(1e-12)*rank
    idx=score.argsort(descending=True,stable=True)[:len(score)//2].sort().values
    m=ref.mask(idx)
    s,t=S[idx],T[idx]
    print(f"recinfo stage0_keep={len(m)}", flush=True)
    del ref
source_seed=os.environ.get('FTGS_SOURCE_SEED')
seed=int(source_seed.removeprefix('seed_')) if source_seed else 6666
seed=int(os.environ.get('FTGS_PRUNING_SEED',seed))
torch.manual_seed(seed)
rng=random.Random(seed)
rates={'means':.00003,'times':.0001,'scales':.001,'opacities':.01,'quats':.0005,'sh_0':.0025,'sh_n':.000125,'velocity_model':.00005,'durations':.001,'marginal_gates':.001}
fresh_view=torch.zeros_like(s)
fresh_time=torch.zeros_like(t)
q1=float(os.environ.get('FTGS_PRUNE_Q','0.69'))
stage1_steps=int(os.environ.get('FTGS_PRUNE_STEPS','11000'))
direct_steps=int(os.environ.get('FTGS_DIRECT_STEPS','2000'))
direct_frac=float(os.environ.get('FTGS_DIRECT_FRAC','0.29'))
probe_every=int(os.environ.get('FTGS_PROBE_EVERY','4000'))
probe_frames=[0,75,150,225,299]
probe_cams=[1,9,17]
def probe(mm):
    ps=[]; ss=[]
    with torch.no_grad():
        for f in probe_frames:
            for c in probe_cams:
                x=data[f,c].cuda()
                img,_,_=fast_rgb(mm,x.time,x.w2c[None],x.intrinsic[None],(x.height,x.width))
                img=corr([c],img)
                gt=x.rgb.float()[None]/255
                ps.append((-10*torch.log10(((img-gt)**2).mean())).item())
                ss.append(fused_ssim(img.permute(0,3,1,2).contiguous(),gt.permute(0,3,1,2).contiguous(),padding='valid').mean().item())
    return sum(ps)/len(ps), sum(ss)/len(ss)
if mode=='direct':
    stages=[(0,direct_steps),(1,stage1_steps)]
else:
    stages=[(0,1000),(1,stage1_steps)]
for stage,n_steps in stages:
    if stage==1:
        s2,t2=fresh_view,fresh_time
        if mode=='direct':
            v=(s2-s2.min())/(s2.max()-s2.min()).clamp_min(1e-12)
            tr=torch.empty_like(t2).scatter_(0,t2.argsort(stable=True),torch.arange(len(t2),device='cuda').float())/(len(t2)-1)
            score2=v*tr
            k=max(1,int(len(score2)*direct_frac))
            keep=torch.zeros(len(score2),dtype=torch.bool,device='cuda')
            keep[score2.topk(k).indices]=True
            print(f"recinfo direct_frac={direct_frac} keep={int(keep.sum())}", flush=True)
        else:
            keep=(s2>=torch.quantile(s2,q1))|(t2>torch.quantile(t2,q1))
            print(f"recinfo stage1_q={q1} keep={int(keep.sum())}", flush=True)
        m=m.mask(keep)
    stage_start=time.perf_counter()
    print(f"recinfo stage{stage} start gaussians={len(m)} steps={n_steps}", flush=True)
    opt=torch.optim.Adam([dict(params=[v],lr=rates[k]) for k,v in m.named_parameters()])
    for i in range(n_steps):
        c=rng.choice(views);f=rng.randrange(300);x=data[f,c].cuda()
        if stage==0 and i==0:
            torch.cuda.synchronize(); t0=time.perf_counter()
            image,_,aux=fast_rgb(m,x.time,x.w2c[None],x.intrinsic[None],(x.height,x.width))
            torch.cuda.synchronize(); t1=time.perf_counter()
            image=corr([c],image)
            torch.cuda.synchronize(); t2=time.perf_counter()
            print("auxkeys "+str([(k,tuple(v.shape)) for k,v in aux.items() if torch.is_tensor(v)]), flush=True)
        else:
            image,_,aux=fast_rgb(m,x.time,x.w2c[None],x.intrinsic[None],(x.height,x.width))
            image=corr([c],image)
        gt=x.rgb.float()[None]/255
        loss=.75*(image-gt).abs().mean()+.25*(1-fused_ssim(image.permute(0,3,1,2).contiguous(),gt.permute(0,3,1,2).contiguous(),padding='valid'))
        opt.zero_grad(set_to_none=True);loss.backward()
        if stage==0:
            fresh_view += aux['means2d'].grad[:,:2].norm(dim=1).detach()
            fresh_time += m.times.grad.detach().flatten()
        opt.step()
        if stage==0 and i==0:
            torch.cuda.synchronize(); t3=time.perf_counter()
            print(f"recinfo first_step data={t0-stage_start:.2f} forward={t1-t0:.2f} corr={t2-t1:.2f} backward_step={t3-t2:.2f}", flush=True)
        if stage==1 and probe_every>0 and (i+1)%probe_every==0:
            p,q=probe(m)
            print(f"recinfo probe step={i+1} psnr={p:.4f} ssim={q:.5f} elapsed={time.perf_counter()-stage_start:.2f}", flush=True)
        if i % 200 == 0:
            print(f"recinfo stage{stage} step{i} elapsed={time.perf_counter()-stage_start:.2f}", flush=True)
    print(f"recinfo stage{stage} done gaussians={len(m)} seconds={time.perf_counter()-stage_start:.2f}", flush=True)
torch.cuda.synchronize()
(out/'native_recovery.seconds').write_text(str(time.perf_counter()-start))
m.save(out/'native_recovered.pt')
print(f"recinfo final={len(m)} total={time.perf_counter()-start:.2f}", flush=True)
