"""Vector quantization for view-dependent luminance and two color differences."""
import torch

def read(m):
    h=m.params[4]
    return torch.cat([h[0],h[3,:,:7],h[1,:,:3],h[1,:,4:7]],dim=1).float().contiguous()

def write(m,sh):
    a=m.params[4]
    a[0].copy_(sh[:,:8])
    a[3,:,:7].copy_(sh[:,8:15])
    a[1,:,:3].copy_(sh[:,15:18])
    a[1,:,4:7].copy_(sh[:,18:])

def nearest(x,centers):
    # All coefficients have the same normalizing constant in integrated
    # squared error. Weight the two color differences separately upstream.
    dtype=torch.float16 if x.is_cuda else torch.float32
    centers=centers.to(dtype)
    bias=centers.square().sum(1)*(-.5)
    batch=max(1024,(24<<20)//len(centers))
    return torch.cat([torch.addmm(bias,block.to(dtype),centers.T).argmax(1) for block in x.split(batch)])

def quantize(centers):
    return (torch.asinh(centers*32)*40+128).round().clamp(0,255).byte()

def restore(data):
    return torch.sinh((data.float()-128)/40)/32

def cluster(x,weight,k,iterations=8,seed=751):
    n,d=x.shape
    gen=torch.Generator(device=x.device)
    gen.manual_seed(seed)
    ids=torch.randperm(n,device=x.device,generator=gen)[:max(24000,k*32)]
    jac=x.new_ones((1,d))
    jac[:,15:]=.52
    # Protect against unusually large foreground coefficients in the
    # sampled design used to fit this scene's dictionary.
    signal=(x.clamp(-.48,.48)*jac)*4
    z=signal.index_select(0,ids)
    w=weight.index_select(0,ids).reshape(-1,1)
    centers=z[:k]
    wz=torch.cat([z*w,w],dim=1)
    for _ in range(iterations):
        idx=nearest(z,centers)
        u=wz.new_zeros((k,d+1))
        u.index_add_(0,idx,wz)
        centers=torch.where(u[:,d:]>.0001,u[:,:d]/u[:,d:].clamp_min(1.e-5),centers)
    book=quantize(centers*.25/jac)
    # The final assignments use the stored centroids.
    labels=nearest(signal,restore(book)*jac*4)
    freq=torch.zeros(k,device=x.device).scatter_add_(0,labels,torch.ones(n,device=x.device))
    order=freq.argsort(descending=True)
    return book[order],order.argsort()[labels]
