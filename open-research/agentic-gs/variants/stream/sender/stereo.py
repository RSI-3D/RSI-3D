# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Calibrated multi-view plane sweep on the arriving RGB group."""

import ctypes as C

import torch

from .engine import Engine

FLAT = 1.8
# mixture, visibility power, dispersion, depth, sharpness, initial scales, confidence
SELECTION = (0.32, 0.0, 0.0, 0.0, 1.0, 0.2, 1.03, 0.0)


def ptr(*xs):
    return [C.c_void_p(x.data_ptr()) for x in xs]


def calibration(ctx):
    W = ctx.w2c[:, :3].float().contiguous()
    R = W[:, :, :3]
    centers = -(R.transpose(1, 2) @ W[:, :, 3:]).squeeze(-1)
    neighbors = torch.cdist(centers, centers).argsort(dim=1)[:, 1:5].int().contiguous()
    # Approximate scene scale from the closest point to the optical axes.
    a = R[:, 2, :]
    b = torch.eye(3) - a[:, :, None] * a[:, None, :]
    center = torch.linalg.solve(b.sum(0), (b @ centers.unsqueeze(-1)).sum(0)).view(3)
    d = float(((center - centers) * a).sum(-1).median().clamp(1, 1e3))
    K = ctx.K
    rays = torch.linalg.inv(K).transpose(1, 2) @ R
    cameras = torch.cat(
        [(K @ W).flatten(1), rays.flatten(1), centers, neighbors.view(torch.float32)], dim=1
    )
    return cameras.contiguous().cuda(), d, float(K[:, 0, 0].median())


def semiglobal(ctx, rgb, e, base):
    cams, d, fx = calibration(ctx)
    w, h, nc = ctx.width, ctx.height, len(rgb)
    num = nc * (w // 4) * (h // 4)
    pitch = ((w // 2 + 127) // 128) * 128
    raw = torch.empty((nc, h // 2, pitch, 4), dtype=torch.uint8, device="cuda")
    pixels = torch.empty_like(raw)
    costs = torch.empty((num, 128), dtype=torch.uint8, device="cuda")
    smoothed = torch.empty_like(costs)
    totals = torch.empty_like(costs, dtype=torch.int16)
    depths = torch.empty((num, 2), device="cuda")
    scores = torch.empty(num, device="cuda")
    points = torch.empty((num, 12), device="cuda")
    status = e.lib.stereoInit(
        *ptr(cams, rgb),
        w,
        h,
        nc,
        C.c_float(d),
        C.c_float(fx),
        *ptr(raw, pixels),
        pitch,
        *ptr(costs, depths, smoothed, totals, scores, points, e.support),
        (C.c_float * 8)(*SELECTION),
    )
    if status:
        raise RuntimeError(f"stereoInit {status}")
    ids = scores.topk(base, sorted=False).indices.sort().values
    pts = points.index_select(0, ids)
    e.p[13].fill_(-17)
    e.p[6:9].fill_(-5.0)
    e.p[9].fill_(1)
    e.p[16].fill_(1)
    e.p[:3, :base].copy_(pts[:, :3].T)
    e.p[6:9, :base].copy_(pts[:, 3])
    e.p[9].fill_(1)
    e.p[13, :base].copy_(pts[:, 7])
    e.p[16].fill_(1)
    e.p[9:13, :base].copy_(pts[:, 8:].T)
    e.p[8, :base].sub_(FLAT)
    e.p[17:20, :base].copy_(pts[:, 4:7].T)
    return cams, d, fx, raw


CAPACITY = 300000


def initialize(ctx, rgb, count=CAPACITY):
    h, w = ctx.height, ctx.width
    n = len(rgb)
    e = Engine(count, h, w, n)
    semiglobal(ctx, rgb, e, count)
    return e
