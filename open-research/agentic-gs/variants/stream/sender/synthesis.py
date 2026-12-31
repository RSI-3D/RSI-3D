# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Generate auxiliary viewpoints from the observed rig for online distillation."""

import ctypes as C
from time import perf_counter_ns

import torch
import torch.nn.functional as F

STEPS = 2
# count and layout for real and auxiliary views. 1 is a crop, 2 a full view.
NATIVE = (1, 2, 1, 2)
# Multiple depths, motion prior, visibility, blend, detail, chroma suppression
SUPERVISION = (1.0, 1.0, 1.0, 0.72, 1.0, 1.0)
BASE = 5
EARLY = 6

CENTER = 1.25
GAP = 1.35
RADIUS = 0.31
WEIGHT = 1.0


def poses(ctx):
    # Interpolate between overlapping cameras. Give broad unsampled
    # intervals more supervision, without depending on camera order.
    w = ctx.w2c[:, :3]
    R = w[:, :, :3]
    c = -(R.transpose(1, 2) @ w[:, :, 3:]).squeeze(-1)
    dist = torch.cdist(c, c)
    typical = dist.sort(1).values[:, 1].median().clamp_min(0.002)
    d = dist / typical
    i, j = torch.triu_indices(len(w), len(w), 1)
    mid = (c[i] + c[j]) * 0.5
    clearance = torch.cdist(mid, c).amin(1) / typical
    width = d[i, j]
    relative = (mid - c.mean(0)).square().sum(1) / (c - c.mean(0)).square().sum(1).mean().clamp_min(
        0.001
    )
    fwd = (R[i, 2] * R[j, 2]).sum(1).clamp(-1, 1)
    projection = ((c[j] - c[i]) * R.mean(0)[0]).sum(1).abs() / (typical * width).clamp_min(0.001)
    score = (
        -(width - 1.7).square() * 0.65
        - CENTER * relative
        - 6.0 * (1.0 - fwd)
        + GAP * clearance
        + projection
    )
    prob = score.softmax(0).cumsum(0)
    t = torch.arange(768, dtype=torch.float32)
    pick = torch.searchsorted(prob, ((t + 0.5) * 0.61803399) % 1).clamp_max_(len(i) - 1)
    a, b = i[pick], j[pick]
    f = 0.5 + RADIUS * (((t + 0.5) * 0.41421356) % 1 * 2.0 - 1.0)
    u = c[a].lerp(c[b], f[:, None])
    k = ctx.K[a].lerp(ctx.K[b], f[:, None, None])
    r = R[a].lerp(R[b], f[:, None, None])
    z = F.normalize(r[:, 2], dim=1)
    x = F.normalize(torch.cross(r[:, 1], z, dim=1), dim=1)
    r = torch.stack((x, torch.cross(z, x, dim=1), z), 1)
    shift = -(r @ u[:, :, None])
    flat = torch.cat([r, shift], 2).flatten(1)
    q = torch.cat([flat, u, k[:, 0, 0:1], k[:, 1, 1:2], k[:, :2, 2]], 1)
    return [row + [0.0, 10.0 / 6, 10.0] for row in q.tolist()]


def ptr(a):
    return C.c_void_p(a.data_ptr())


class Tutor:
    def __init__(self, ctx, e):
        self.views = poses(ctx)
        n = len(ctx.K)
        self.index = 0
        self.pitch = (e.w + 127) // 128 * 128
        self.history = torch.empty((n, e.h, e.w, 4), dtype=torch.int16, device="cuda")
        self.tex = torch.empty((n, e.h, self.pitch, 4), dtype=torch.uint8, device="cuda")

    def observe(self, e, rgb, t, change):
        status = e.lib.smoothRGB(
            ptr(rgb),
            ptr(self.history),
            ptr(self.tex),
            e.w,
            e.h * len(rgb),
            self.pitch,
            int(t == 0),
            ptr(e.support),
            e.h,
            None,
            ptr(change.score),
            ptr(e.selection),
            ptr(change.dynamic),
        )
        if status:
            raise RuntimeError("Observation history %d" % status)

    def fit(self, model, t, rgb, rates, start):
        e = model.e
        rates = {k: v * WEIGHT for k, v in rates.items()}
        rates["color_correctors"] = 0.0
        for it in range(STEPS):
            if perf_counter_ns() - start > 9700000:
                break
            view = self.views[self.index % len(self.views)]
            ph = (self.index // 3 + it) % 4
            self.index += 1
            model.step += 1
            e.configure(
                view,
                len(rgb),
                t / 30.0,
                model.step,
                0,
                rates,
                True,
                2,
                (ph % 2, ph // 2),
                native=(NATIVE[3] if it < NATIVE[2] else 0),
                side=(self.index // 2 + it),
            )
            e.render(rgb[0])
            status = e.lib.superviseFrame(
                e.options,
                e.view,
                e.pointers,
                ptr(model.change.cam),
                ptr(self.tex),
                self.pitch,
                e.h,
                ptr(model.change.dynamic),
                *[C.c_float(x) for x in SUPERVISION],
            )
            if status:
                raise RuntimeError("Synthesis %d" % status)
            _, grad = e.gradient()
            e.backward(grad)
