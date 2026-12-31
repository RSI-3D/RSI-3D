"""Shared level-of-detail rule for the fitting projection and clean client."""
import math

def adjust_factors(n,peak):
    # Positive for sparse prefixes. Reduce attenuation where missing layers
    # leave a transparent background, without changing centers or colors.
    x=max(-.44,min(1.,math.log2(210000/max(1,n))*.485))
    return 1.+.042*x, max(1./peak,1.+.222*x)

def adjust(obj,peak):
    import torch
    radius,alpha=adjust_factors(obj.n,peak)
    # In the packed renderer, the first six floats are the independent
    # covariance entries. The next half stores log2 of the peak opacity.
    obj.cov[:,:6].mul_(radius*radius)
    obj.positions[:,3].mul_(radius*max(1.,alpha**.3))
    obj.cov.view(torch.float16)[:,12].add_(math.log2(alpha))


def adjust_preview(tune,n):
    # Sparse layers have less overlap between neighboring footprints.
    # Fill residual transparency and damp local contrast at sharp edges.
    # Use the actual decoded count so the adjustment fades continuously
    # to zero as refinements arrive. No extra calibration is transmitted.
    if n>=202000:
        return
    w=min(1.,math.log2(202000/max(1,n))*.55)
    tune.slope -= 0.1421*w
    tune.boost -= 0.0594*w
    tune.soft += 0.0162*w
    tune.alpha -= 0.01*w
    tune.compensation += 0.02625*w
    tune.leak += 0.0348*w
