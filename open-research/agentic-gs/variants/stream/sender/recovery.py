# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Photometric recovery on the LGS1 lattice, isolated from tracking and Adam."""

import ctypes as C
from time import perf_counter_ns

import torch

from . import synthesis
from .synthesis import ptr

REAL = 4
VIRTUAL = 1
VWEIGHT = 2.0
# damping, memory, moving damping and memory, max shift, prior,
# outlier coefficient, diagonal approximation, temporal target, detail lift
SETTINGS = (0.025, 0.72, 0.45, 0.45, 0.049, 0.21, 185.0, 0.4, 0.85, 0.27)


class Recover:
    def __init__(self, p):
        self.history = torch.zeros((p.shape[1], 4), device=p.device)
        self.stats = torch.empty_like(self.history)
        self.image = torch.empty_like(p)
        self.cursor = 0
        self.vindex = 7
        self.cfg = (C.c_float * 10)(*SETTINGS)

    def run(self, model, t, rgb, p, grid):
        e = model.e
        n = len(rgb)
        if not (REAL or VIRTUAL):
            return p
        m = model.tutor
        q = self.image
        status = e.lib.dcStage(
            e.n, ptr(p), ptr(q), ptr(e.activity), ptr(self.history), ptr(self.stats), grid, self.cfg
        )
        if status:
            raise RuntimeError(("dcStage", status))
        oldp = e.p
        e.p = q
        e.pointers[0] = q.data_ptr()
        try:
            for it in range(REAL + VIRTUAL):
                if it and perf_counter_ns() - model.begin > 16600000:
                    break
                virt = it < VIRTUAL
                if virt:
                    view = m.views[self.vindex % len(m.views)]
                    cam = n
                    self.vindex += 1
                else:
                    cam = (self.cursor * model.jump + 3) % n
                    self.cursor += 1
                    view = model.views[cam]
                ph = (t + it + cam * 3) % 4
                e.configure(
                    view, cam, t / 30.0, model.step, 0, model.rates, True, 2, (ph % 2, ph // 2)
                )
                e.options[10] = -1
                e.render(rgb[cam % n])
                if virt:
                    status = e.lib.superviseFrame(
                        e.options,
                        e.view,
                        e.pointers,
                        ptr(model.change.cam),
                        ptr(m.tex),
                        m.pitch,
                        e.h,
                        ptr(model.change.dynamic),
                        *[C.c_float(x) for x in synthesis.SUPERVISION],
                    )
                    if status:
                        raise RuntimeError(("dcTarget", status))
                status = e.lib.dcCollect(
                    e.options,
                    e.view,
                    e.pointers,
                    ptr(self.stats),
                    ptr(m.tex),
                    m.pitch,
                    ptr(model.change.dynamic),
                    C.c_float(VWEIGHT if virt else 1.0),
                    self.cfg,
                )
                if status:
                    raise RuntimeError(("dcCollect", status))
        finally:
            e.p = oldp
            e.pointers[0] = oldp.data_ptr()
        q[:17].copy_(p[:17])
        status = e.lib.dcFinish(
            e.n, ptr(p), ptr(q), ptr(e.impact), ptr(self.history), ptr(self.stats), self.cfg
        )
        if status:
            raise RuntimeError(("dcFinish", status))
        return q
