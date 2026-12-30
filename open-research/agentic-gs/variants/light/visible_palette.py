"""A palette that preserves colors in observed directions.

For a Gaussian with harmonics h and view basis b, the cost of replacing
h by code q after removing the best *constant* correction is
    (h - q)^T Cov(b) (h - q).
Each row has its own covariance. We take the lower triangle and linear
terms of these quadratics as features, so assigning the whole dictionary
is a matrix product. Only the fitted dictionary and indices are stored.
"""
import torch
from torch.nn import functional as F
import palette


def indices(device):
    i,j=torch.tril_indices(15,15,device=device)
    lookup=torch.zeros(15,15,device=device,dtype=torch.long)
    lookup[i,j]=torch.arange(len(i),device=device)
    lookup[j,i]=lookup[i,j]
    return i,j,lookup


def linear(A,h):
    return torch.cat([(A*h[:,None,:15]).sum(2),
                      (A[:,:3,:3]*h[:,None,15:18]).sum(2),
                      (A[:,:3,:3]*h[:,None,18:]).sum(2)],dim=1)


def features(h,info,idx,weight,ridge,shrink,dtype):
    """Encode the lower triangle including both equal off-diagonal terms."""
    i,j,lookup=idx
    off=1.+(i!=j).float()
    diag=1.-(i!=j).float()
    out=torch.empty(len(h),144,dtype=dtype,device=h.device)
    means=h.new_empty(len(h),15)
    for start in range(0,len(h),65536):
        sl=slice(start,start+65536)
        m=info[:,sl].T.contiguous()
        avg=m[:,1:136]/m[:,:1].clamp_min(1.e-5)
        mu=avg[:,:15].contiguous()
        means[sl]=mu
        # A small isotropic component protects unobserved angles. Shrink
        # towards a uniform angular prior for uncertain DC estimates.
        cov=(avg[:,15:]-(1.-shrink)*mu[:,i]*mu[:,j])*12.566370614359172
        cov.add_(diag*ridge)
        cov.mul_(weight[sl,None])
        A=cov[:,lookup]
        z=linear(A,h[sl])
        out[sl,:120]=cov*off
        out[sl,120:141]=-2*z
        out[sl,141:]=0
    return out,means


def code_features(q,idx):
    i,j,_=idx
    y=q[:,i]*q[:,j]
    a,b=i[:6],j[:6]
    y[:,:6]+=q[:,a+15]*q[:,b+15]+q[:,a+18]*q[:,b+18]
    return F.pad(torch.cat([y,q],dim=1),(0,3))


def assign(features,q,idx,price=None):
    dot=code_features(q,idx).to(features.dtype).T
    if price is not None:price=price.to(dot.dtype)
    count=max(1024,(24<<20)//len(q))
    def nearest(block):
        score=block@dot if price is None else torch.addmm(price,block,dot)
        return score.argmin(1)
    return torch.cat([nearest(b) for b in features.split(count)])


def update(centers,x,idx,label):
    """Solve one 15x15 and two shared 3x3 systems per symbol."""
    i,j,lookup=idx
    total=centers.new_zeros(len(centers),x.size(1))
    total.index_add_(0,label,x.float())
    A=(total[:,:120]/(1.+(i!=j).float()))[:,lookup]
    target=total[:,120:141]*(-.5)
    A.diagonal(dim1=1,dim2=2).add_(.0001)
    # Missing symbols keep the previous center. With positive ridge,
    # an occupied cell gives a positive definite regularized system.
    y=torch.linalg.solve_ex(A,target[:,:15].unsqueeze(2))[0].squeeze(2)
    rb=torch.linalg.solve_ex(A[:,:3,:3],target[:,15:].view(-1,2,3).transpose(1,2))[0]
    joint=torch.cat([y,rb.transpose(1,2).flatten(1)],dim=1)
    keep=(A[:,0,0]>.00011) & torch.isfinite(joint).all(1)
    return torch.where(keep[:,None],joint,centers).clamp_(-1.7,1.7)


def counts(k,labels):
    return torch.zeros(k,device=labels.device).scatter_add_(0,labels,torch.ones(len(labels),device=labels.device))


def cluster(x,weight,k,info,opt):
    n=len(x)
    gen=torch.Generator(device=x.device)
    gen.manual_seed(751)
    ids=torch.randperm(n,device=x.device,generator=gen)[:max(24576,k*52)]
    jac=x.new_ones((1,21))
    jac[:,15:]=opt.chroma_factor
    signal=(x.clamp(-.48,.48)*jac)*4
    idx=indices(x.device)
    desc,mu=features(signal,info,idx,weight,opt.ridge,opt.shrink,torch.float16 if x.is_cuda else torch.float32)
    z=desc.index_select(0,ids)
    centers=signal.index_select(0,ids[:k])
    centers[0]=0.
    price=None
    for it in range(opt.ksteps):
        # A sample suffices to initialize the dictionary. Refine every
        # code and its rate penalty against all points before freezing.
        if it==opt.ksteps-2:z=desc
        label=assign(z,centers,idx,price)
        centers=update(centers,z,idx,label)
        if opt.price:
            centers[0]=0.
            freq=counts(k,label)
            price=((freq.amax()+.25)/(freq+.25)).log2()*(16*opt.price)
            price[0]=0.
    step=getattr(opt,'book_step',0)
    if step>1:
        bound=127//step
        values=torch.asinh(centers*(8./jac))*(40./step)
        book=(values.round().clamp(-bound,bound)*step+128).byte()
    else:
        book=palette.quantize(centers*.25/jac)
    labels=assign(desc,palette.restore(book)*jac*4,idx,price)
    order=counts(k,labels).argsort(descending=True)
    return book[order],order.argsort()[labels],mu


def adjustment(mu,x):
    """Best DC compensation, expressed in units of the DC harmonic."""
    y=(mu*x[:,:15]).sum(1)
    r=(mu[:,:3]*x[:,15:18]).sum(1)
    b=(mu[:,:3]*x[:,18:]).sum(1)
    g=y-.3*r-.15*b
    return torch.stack((g+r,g,g+b),dim=1)*(1/.28209479177)
