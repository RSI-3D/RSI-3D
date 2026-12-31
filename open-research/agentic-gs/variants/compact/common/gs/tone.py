"""Small analytic filter learned from the decoded training renders."""
import math,torch
import numpy as np
import lighting
from torch.nn import functional as F

def samples(rgb,x,y):
    c,h,w=rgb.shape
    z=rgb.reshape(3,h*w).T
    def read(a,b):
        return z[(y+b).clamp(0,h-1)*w+(x+a).clamp(0,w-1)]
    p=read(0,0)
    l,r,d,u=read(-1,0),read(1,0),read(0,1),read(0,-1)
    corners=read(1,1)+read(-1,1)+read(1,-1)+read(-1,-1)
    radius2=(read(2,0)+read(-2,0)+read(0,-2)+read(0,2))*.25
    hp=p-(l+r+d+u)*.25
    lap=p-(l+r+d+u)*.125-corners*.125
    band=p-radius2
    dx,dy=(r-l)*.5,(d-u)*.5
    a=(2*x.float()+1-w)[:,None]/w
    b=(2*y.float()+1-h)[:,None]/w
    r2=a.square()+b.square()-.48
    y0=p[:,:1]*.3+p[:,1:2]*.55+p[:,2:]*.15-.45
    def lum(x):
        return (x[:,:1]*.3+x[:,1:2]*.55+x[:,2:]*.15)
    gx,gy=lum(dx),lum(dy)
    ylap=lum(lap)
    contrast=((gx.square()+gy.square()+ylap.square())*290.+1.).rsqrt()
    one=torch.ones_like(y0)
    # The grouped features encode exposure and radial brightness, then
    # channel displacement, detail, and variation with edge contrast.
    features=[
        [one*.009,(p-.45)*.025,y0.square()*.045,y0**3*.085,r2*.014,r2.square()*.013,r2*y0*.048,a*.009,b*.009],
        [gx*.21,gy*.21,(a*gx+b*gy)*.36,(a*gx+b*gy)*r2*.38,(a*gy-b*gx)*.19,(a*gx-b*gy)*.16,(a*gy+b*gx)*.16],
        [hp*.51,lap*.43,band*.32],
        [lap*contrast*.61,band*contrast*.53,ylap*contrast.square()*.52,ylap*r2*.46,ylap*y0*.37],
        [gx*y0*.25,gy*y0*.25,gx*r2*.25,gy*r2*.25,dx*.16,dy*.16],
        [(p[:,0:1]-p[:,1:2])*y0*.12,(p[:,2:]-p[:,1:2])*y0*.12,r2*(p-.45)*.068,(p-.45).square()*.066]
    ]
    z=torch.cat([f for g in features for f in g],dim=1)
    widths=[sum(t.shape[1] for t in g) for g in features]
    return z,widths,p

def fit(draw,views,opts,seed=415):
    gen=torch.Generator(device='cuda').manual_seed(seed)
    Z=[]
    count=opts.get('n',3072)
    shift=opts.get('shift',False)
    ids=torch.randperm(len(views),device='cuda',generator=gen)[:opts.get('views',78)].tolist()
    for i in ids:
        v=views[i]
        draw.renderer.field.omit=i+1 if opts.get('omit',True) else 0
        x=draw(lighting.camera(v))
        w,h=x.size(2),x.size(1)
        a=torch.randint(2,w-3,(count,),device=x.device,generator=gen)
        b=torch.randint(2,h-3,(count,),device=x.device,generator=gen)
        if shift:
            a=torch.cat([a,a+1,a]);b=torch.cat([b,b,b+1])
        f,widths,p=samples(x,a,b)
        d=v.image[:,b,a].T.float()-p
        z=torch.cat([f,d],dim=1)
        if shift:
            X,x1,x2=z.chunk(3)
            z=torch.cat([X,(x1-X)*opts['shift'],(x2-X)*opts['shift']])
        w=(1.+d.square().sum(1,keepdim=True)*opts.get('robust',135.)).rsqrt()
        Z.append(z.T@(w*z))
    draw.renderer.field.omit=0
    # Tikhonov regularization in units of the expected correction amplitude.
    return torch.stack(Z).double().mean(0)/count,widths

def solve(stat,groups=6,ridge=6.e-6,weight=None):
    H,widths=stat
    k=sum(widths[:groups])
    A=H[:k,:k].clone()
    A.diagonal().add_(ridge)
    b=H[:k,-3:]
    q=torch.linalg.solve_ex(A,b)[0].float()
    if weight:
        for i,x in enumerate(weight[:groups]):
            q[sum(widths[:i]):sum(widths[:i+1])]*=x
    return F.pad(q,(0,0,0,sum(widths)-k)).half().float()


size=36*3*2
def fit_filter(draw,views):
    stat=fit(draw,views,dict(views=76,n=3072,omit=True,shift=.6))
    q=solve(stat,groups=4,weight=[.96,1.,.81,.81])
    q=q[:36].nan_to_num(0.).clamp_(-4.,4.).half()
    payload=q.contiguous().cpu().numpy().tobytes()
    assert len(payload)==size
    return payload

def unpack(data):
    # Keep the small transform on the host for the drawV2 launch.
    if len(data)!=size:
        raise ValueError("Invalid display coefficient byte count")
    return torch.from_numpy(np.frombuffer(data,dtype='<f2').astype(np.float32))

def solve_fast(gram,n):
    # A small SPD system with three right hand sides. Accumulation uses
    # the upper triangle only. Eliminate all three outputs together.
    H=gram.cpu().numpy().astype(np.float64)/(2048*n)
    k=36
    A=np.triu(H[:k,:k])
    A+=np.triu(A,1).T+np.eye(k)*.000006
    b=H[:k,k:k+3]
    for j in range(k):
        w=A[j+1:,j:j+1]/A[j,j]
        A[j+1:,j:] -= w*A[j,j:]
        b[j+1:]-=w*b[j]
    for j in range(k-1,-1,-1):
        b[j]/=A[j,j]
        b[:j]-=A[:j,j:j+1]*b[j]
    b[:11]*=.65
    b[11:18]*=.95
    b[18:]*=.81
    return np.nan_to_num(b).clip(-4.,4.).astype('<f2').tobytes()
