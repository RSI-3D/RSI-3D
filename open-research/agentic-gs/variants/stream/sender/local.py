# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Causal tile selection on visible light changes."""

from ctypes import c_float, c_void_p

import torch
import torch.nn.functional as F

FRACTION = 0.075
FLOW = (90.0, 0.4, 0.2, 1.1)
TEMPORAL = (0.15, 0.57)
BASE_RATE = 1.0
CHANGE_LIMIT = 5.5
EARLY_HISTORY = 0.28
EARLY_LOCAL_MIX = 0.32
EARLY_CENTER = 0.0
HISTORY_DURATION = 40


# Bidirectional consistency, squared-pixel tolerance, reverse pull,
# prior-based reacquisition, confidence drop for uncovered samples.
REVERSE = (0.1, 6.0, 0.6, 0.44, 0.0)


class Change:
    def __init__(self, e, rgb):
        n = len(rgb)
        rows = (e.h // 2 + 7) // 8
        cols = (e.w // 2 + 7) // 8
        self.shape = (n, rows * cols)
        self.k = round(rows * cols * FRACTION)
        self.score = torch.empty((n, 1, rows, cols), device="cuda")
        self.dynamic = torch.zeros_like(self.score)
        self.history = torch.empty((n, rows * cols, 16, 2), device="cuda")
        self.observe(e, rgb, True)

    def observe(self, e, rgb, reset=False):
        status = e.lib.change(
            c_void_p(rgb.data_ptr()),
            c_void_p(self.history.data_ptr()),
            c_void_p(self.score.data_ptr()),
            len(rgb),
            e.w,
            e.h,
            int(reset),
        )
        if status:
            raise RuntimeError(f"Change detection failed with CUDA error {-status}")
        if reset:
            return
        relevance = (self.score + 0.65 * F.avg_pool2d(self.score, 3, 1, 1)).view(self.shape)
        ranked = torch.topk(relevance, self.k, dim=1, sorted=True)
        top = ranked.indices
        valid = ranked.values > CHANGE_LIMIT
        self.top = torch.where(valid, top, -1).contiguous()
        mask = e.selection.view(-1)[: relevance.numel()].view(self.shape)
        mask.zero_().scatter_(1, top, valid.to(torch.uint8))
        moving = ((relevance - 3.0) * 0.09).clamp_(0.0, 1.0).view_as(self.score)
        pooled = F.avg_pool2d(moving, 3, 1, 1, count_include_pad=False)
        self.dynamic.mul_(0.65)
        torch.maximum(self.dynamic, 0.45 * moving + 0.55 * pooled, out=self.dynamic)
        e.activity.zero_()

    def seal(self, e, out, t, used):
        early = max(
            0.0, min(1.0, 1.0 - (t - HISTORY_DURATION * 0.5) / max(1.0, 0.5 * HISTORY_DURATION))
        )
        mix = TEMPORAL[0] + early * (EARLY_HISTORY - TEMPORAL[0])
        local = TEMPORAL[1] + early * (EARLY_LOCAL_MIX - TEMPORAL[1])
        status = e.lib.average(
            e.pointers,
            c_void_p(out.data_ptr()),
            e.n,
            max(1, used),
            c_float(mix),
            c_float(local),
            c_float(EARLY_CENTER * early),
        )
        if status:
            raise RuntimeError(f"Parameter averaging failed with CUDA error {-status}")

    def motion(self, e, rgb, views, stable=None, rate=1.0):
        n, h, w = rgb.shape[:3]
        if stable is None:
            self.cam = torch.tensor(views, dtype=torch.float32, device="cuda")
            self.now = torch.empty((5, n, (h + 3) // 4, w // 4), device="cuda")
            self.before = torch.empty_like(self.now)
            self.flow = torch.empty((2, n, self.shape[1], 4, 4), device="cuda")

        def ptr(x):
            return c_void_p(x.data_ptr())

        status = e.lib.trackPoints(
            e.pointers,
            ptr(rgb),
            ptr(self.cam),
            e.n,
            n,
            w,
            h,
            ptr(self.now),
            ptr(self.before),
            ptr(self.top) if stable is not None else None,
            self.k if stable is not None else 0,
            ptr(self.flow),
            ptr(stable) if stable is not None else None,
            c_float(rate * BASE_RATE),
            *[c_float(v) for v in (*FLOW, *REVERSE)],
        )
        if status:
            raise RuntimeError(f"Tracking failed with CUDA error {-status}")
        self.now, self.before = self.before, self.now
