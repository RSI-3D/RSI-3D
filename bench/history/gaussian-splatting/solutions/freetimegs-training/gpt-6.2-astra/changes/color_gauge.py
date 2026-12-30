# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Express raw radiance in the central exposure and white balance of the admitted cameras."""
import torch


@torch.no_grad()
def canonicalize_exposure(gs,correctors,cameras):
    if not cameras or getattr(correctors,"reference_views",None) is not None:
        return None
    # Diagonal positive color gains commute with the SH color clamp, Gaussian
    # compositing and the black background. Each camera absorbs the inverse.
    c0 = .28209479177387814
    sample = slice(None,None,max(1,len(gs)//32768))
    x = (.5+c0*gs.sh_0[sample,0]).clamp(0,1)
    opacity = gs.opacities[sample].sigmoid()
    midtone = ((x>.045)&(x<.90)).to(x.dtype)
    weight = opacity.sqrt()*midtone
    denom = (weight*x.square()).sum(0).clamp_min(1e-7)
    responses = []
    for i in cameras:
        camera = correctors._correctors[i]
        y = (x@(camera.eye+camera.mat)+camera.vec).clamp(0,1)
        responses.append(((weight*x*y).sum(0)/denom).clamp(.8,1.25).log())
    log_gain = torch.stack(responses).sort(dim=0).values
    trim = len(cameras)//6
    center = log_gain[trim:len(cameras)-trim].mean(0)
    gain = (.60*center).exp().clamp(.955,1.045)
    gs.sh_0.mul_(gain).add_((gain-1)*(.5/c0))
    gs.sh_n.mul_(gain)
    for i in cameras:
        camera = correctors._correctors[i]
        camera.mat.copy_((camera.eye+camera.mat)/gain[:,None]-camera.eye)
    return gain
