"""Pose-Free Standard. The two workers share only the geometry delivery."""
import sys
import os
import time
import torch

def warmup(ctx):
    torch.set_num_threads(1)
    if ctx.stage=='pose':
        import geometry
        geometry.warmup()
    else:
        sys.path.insert(0,os.getenv('LOCAL_SFM_BUILD','/src'))
        import fitting
        fitting.warmup(ctx)

def estimate(ctx):
    import geometry
    return geometry.estimate(ctx)

@torch.no_grad()
def fit(ctx):
    import fitting
    return fitting.fit(ctx)
