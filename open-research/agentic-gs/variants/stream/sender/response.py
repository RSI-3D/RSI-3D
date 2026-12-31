# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Sender color-response estimate from the fitted, retained camera set."""

from ctypes import c_float, c_void_p

import torch

MIX = 0.16
ROBUST = 2
TEMPERATURE = 3.75
TINT = 0.44
LUMA = 1.0
SCALE = 0.979
PREVIEW = 0.125


def weights(ctx):
    r = ctx.w2c[:, :3, :3]
    centers = -(r.transpose(1, 2) @ ctx.w2c[:, :3, 3:]).squeeze(-1)
    # A dense cluster of almost coincident cameras should not dominate
    # sensor response. Estimate its sampled area by the second-neighbor disk.
    spacing = torch.cdist(centers, centers).sort(1).values[:, 2].square()
    spacing = spacing / spacing.mean().clamp_min(1.0e-8)
    return (1.0 + MIX * (spacing - 1.0)).contiguous().cuda()


def transform(lib, state):
    cc = state["cc"]
    if "spacing" not in state:
        return cc.mean(0)
    out = torch.empty((4, 3), device=cc.device, dtype=cc.dtype)
    status = lib.estimateResponse(
        c_void_p(cc.data_ptr()),
        c_void_p(state["spacing"].data_ptr()),
        c_void_p(out.data_ptr()),
        len(cc),
        ROBUST,
        c_float(TEMPERATURE),
        c_float(TINT),
        c_float(LUMA),
    )
    if status:
        raise RuntimeError(("estimateResponse", status))
    return out


def size(t, count, capacity):
    # Approximate missing coverage from initialized real slots.
    return SCALE + PREVIEW * max(0.0, 1.0 - count / (0.865 * capacity))
