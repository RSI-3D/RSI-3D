"""Pose-Free Standard. The two workers share only the geometry delivery."""
import sys
import os
import gc
import torch

def warmup(ctx):
    torch.set_num_threads(1)
    if ctx.stage=='pose':
        import geometry
        geometry.warmup()
        if ctx.limit_s<=1.:geometry.warm_short()
    else:
        sys.path.insert(0,os.getenv('LOCAL_SFM_BUILD','/src'))
        import fitting
        fitting.warmup(ctx)
    # Reclaim the temporary synthetic fixtures before either worker opens RGB8.
    gc.collect()
    gc.freeze()

def estimate(ctx):
    import geometry
    return geometry.estimate(ctx)

@torch.no_grad()
def fit(ctx):
    import fitting
    return fitting.fit(ctx)
