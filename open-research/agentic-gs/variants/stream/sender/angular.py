# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Build the sender-side angular model in the mean camera coordinate system."""

import torch
from torch.nn.functional import normalize

SPAN = (0.14, 0.085)
GAIN = (0.65, 0.85)
LR = 0.005
REG = 0.0017
# depth order, logit, log radius, quaternion, DC, feature, clamp ordering, early-onset frame
SNAP = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

# real gradient, virtual gradient, energy term, detail gain, wide stencil
EDGES = (3.65, 1.06, 0.25, 0.085, 0.187)


def setup(e, ctx):
    views = ctx.w2c
    centers = -(views[:, :3, :3].transpose(1, 2) @ views[:, :3, 3:]).squeeze(-1)
    axes = normalize(views[:, :2, :3].mean(0), dim=1).tolist()
    desc = [*centers.mean(0).tolist(), *axes[0], *axes[1], *SPAN, *GAIN, LR, REG, *SNAP, *EDGES]
    e.pixel_variance = 0.24 / float(ctx.K[:, 0, 0].median().clamp_min(1.0)) ** 2
    e.angular.copy_(torch.tensor(desc, dtype=torch.float32))
    return network(axes)


def network(axes):
    w = [0.0] * 91
    for j in range(2):
        # sign(x)*clip(f,-abs(x),abs(x)) = (abs(x+f)-abs(x-f))/2.
        for pattern, (a, b) in enumerate([(1, 1), (-1, -1), (1, -1), (-1, 1)]):
            h = j * 4 + pattern
            w[8 * h + j] = SPAN[j] * b
            w[8 * h + 2 + j] = -a
            for c in range(3):
                w[8 * h + 4 + c] = a * axes[j][c]
                w[64 + 8 * c + h] = 0.5 * a * b * GAIN[j]
    return w
