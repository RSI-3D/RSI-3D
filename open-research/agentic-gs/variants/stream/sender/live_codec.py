# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Closed-loop LGS1 encoder. The packet sections are formed on the GPU."""

import ctypes as C
import math
import struct

import torch

from . import angular, engine, recovery, response
from .lgs_packet import HEADER

UNIT = 0.00105
# Exponent on visible energy, contrast floor, shape sensitivity,
# angular weight, displacement, RGB, new coverage, activity, prior, floor.
TUNING = (0.92, 0.0022, 3.8, 2.9, 0.82, 1.0, 1.0, 1.6, 0.82, 0.0)
# Covariance, fixed-shape compensation, projected motion, dictionary passes, step
METRIC = (0.45, 0.5, 0.68, 1, 0.94)
PRICE_GAIN = 0.32
BOOK = 192
BLUR = 0.0
SEED = 0.69
BOOST = 1.0
FIRST_LIMIT = 1650000
RECOVER_FRAMES = 9
BURST = 240000
MAX_PACKET = 510000

# logit offset, detail / coverage log radius, motion, area gain, memory
MASS = (0.0, -0.045, 0.025, 0.012, 0.6, 0.85)
# Refine quantized scales and opacity, rotation candidates, covariance prior,
# relative opacity prior, weight for the separated supporting camera.
ELLIPSOID = (1.0, 9.0, 0.15, 0.18, 0.41)
# Decaying coverage reserve for the tighter transmission budgets.
# The steady allowance always uses actual bytes still available.
RAMP = (548000.0, 11.0, 990000)


class AdaptiveEncoder:
    def __init__(self, cap):
        self.cap = cap
        self.packet = MAX_PACKET
        self.unit = UNIT
        self.tuning = TUNING
        self.left = int(1250000 * cap)

    def init_buffers(self, state):
        self.lib = engine.library()
        p = state["points"]
        n = self.n = p.shape[1]
        self.lo = p[:3].amin(1, keepdim=True) - 0.65
        self.step = (p[:3].amax(1, keepdim=True) + 0.65 - self.lo) / 65535
        self.grid = self.lo.flatten().tolist(), self.step.flatten().tolist()
        self.par = (C.c_float * 31)(
            *self.grid[0],
            *self.grid[1],
            self.unit,
            *self.tuning,
            state.get("pixel_variance", 5.0e-7),
            *METRIC,
            PRICE_GAIN,
            0.0,
            *ELLIPSOID,
            response.SCALE,
        )
        if self.cap >= 45:
            self.par[21] = 0.0  # At high rates most significant corrections are direct.
        self.active = 0
        self.old = torch.zeros_like(p)
        self.shaped = torch.empty_like(p)
        self.spectrum = torch.zeros(n, device=p.device)
        self.control = (C.c_float * 7)(*MASS, response.SCALE)

        def buf(n, dtype=torch.uint8):
            return torch.empty(n, device=p.device, dtype=dtype)

        self.counts = buf(n, torch.int64)
        self.prefix = buf(n, torch.int64)
        self.bytes = buf(27 * n + 1792)
        self.fc = buf(n, torch.int32)
        self.fp = buf(n, torch.int32)
        self.feat = torch.zeros((n, 4), device=p.device, dtype=torch.int8)
        self.network = struct.pack("<91f", *state["weights"]) if angular.LR else b""

        self.buffers = [
            self.old,
            buf(64 * n),
            buf(32 * 256),
            buf(8197 * 4),
            buf(16 * n),
            self.counts,
            self.prefix,
            self.bytes,
            state["angular"],
            self.feat,
            buf(4 * n),
            buf(n, torch.int32),
            self.fc,
            self.fp,
            state["visible"],
            state["rig"],
        ]
        self.addresses = [a.data_ptr() for a in self.buffers]
        self.last = (0, 0, 0, 0)
        self.recoverDC = recovery.Recover(p)

    def allowance(self, t):
        if not t:
            goal = min(4900000, int(self.n * 20 * min(0.96, SEED + 0.011 * self.cap)))
            first = min(FIRST_LIMIT, goal)
            self.recover = goal - first
            return 116 + first
        # Spread part of the initialization across early updates. The
        # regular rate is computed from the balance after this reserve.
        if self.cap in (70, 100) and RAMP:
            boost, tau, ceiling = RAMP
            active = math.exp(-(t - 1) / tau)
            # A finite geometric sum gives the future cost of the reserve.
            tail = (1.0 - math.exp(-(300 - t) / tau)) / (1.0 - math.exp(-1.0 / tau))
            bonus = boost * active
            steady = max(480.0, (self.left - bonus * tail) / (300 - t))
            self.packet = int(min(ceiling, MAX_PACKET + bonus))
            return int(min(self.left - 480 * (299 - t), self.packet, steady + bonus))
        bonus = 0
        if self.recover and t <= RECOVER_FRAMES:
            bonus = min(BURST, 2 * self.recover // (RECOVER_FRAMES + 2 - t))
        rise = BOOST * max(0.0, 1.0 - (t - 1) / 45.0)
        average = (self.left - self.recover) / (300 - t + 0.5 * (47 - t) * rise)
        self.recover = max(0, self.recover - bonus) if t < RECOVER_FRAMES else 0
        return int(min(self.left - 480 * (299 - t), self.packet, average * (1.0 + rise) + bonus))

    def encode(self, t, state):
        if not t:
            self.init_buffers(state)
        n = self.n
        limit = self.allowance(t)
        weights = self.network if t else b""
        limit -= len(weights)
        self.par[24] = limit - 116
        if t >= 10 and PRICE_GAIN > 0:
            limit = min(self.packet, self.left - 480 * (299 - t)) - len(weights)
        k = BOOK if t and limit >= 7 * BOOK + 140 else 0
        points = state["points"]
        if any(MASS[:5]):
            self.shaped.copy_(points)
            args = [
                points,
                self.shaped,
                state["impact"],
                state["activity"],
                state["angular"],
                self.spectrum,
            ]
            err = self.lib.adaptShape(
                n,
                *[C.c_void_p(x.data_ptr()) for x in args],
                C.c_float(self.par[17]),
                t,
                self.control,
            )
            if err:
                raise RuntimeError(("adaptShape", err))
            points = self.shaped
        if t and "live" in state:
            points = self.recoverDC.run(state["live"], t, state["rgb"], points, self.par)
        inputs = [points, state["impact"], state["activity"]]
        ptr = (C.c_void_p * 19)(*[x.data_ptr() for x in inputs], *self.addresses)
        args = (ptr, self.par, n, t, k, limit - 116, len(state["rig"]))
        rc = self.lib.lgsChoose(*args)
        if rc:
            raise RuntimeError("CUDA proposal %d" % rc)
        torch.cumsum(self.counts, dim=0, out=self.prefix)
        torch.cumsum(self.fc, dim=0, out=self.fp)
        if not t:
            # All seed records have equal length. Fill a partially priced
            # bin in slot order, including the case of equal scores.
            allowed = (limit - 116) // 20
            self.counts.add_(self.fc & (self.fp + self.prefix[-1] <= allowed))
            torch.cumsum(self.counts, dim=0, out=self.prefix)
            self.fc.zero_()
        rc = self.lib.lgsPack(*args)
        if rc:
            raise RuntimeError("CUDA packet %d" % rc)
        cc = response.transform(self.lib, state)
        word = int(self.prefix[-1])
        a, d, v = (word & 1048575, (word >> 20) & 1048575, word >> 40)
        if not v:
            k = 0
        f = int(self.fp[-1]) if t else 0
        self.last = (a, d, v, k)
        size = 20 * a + 10 * d + 4 * v + 7 * k + 7 * f
        if size + 116 > limit or (t == 0 and not a):
            raise ValueError((limit, size, self.last))
        body = self.bytes[:size].cpu().numpy().tobytes()
        self.active = int(self.old[16].sum()) if t < 20 else self.n
        radius = response.size(t, self.active, self.n)
        header = HEADER.pack(
            b"LGS1",
            t,
            n,
            (round(255 * BLUR) << 8) + 2 * bool(weights),
            a,
            d,
            v,
            f,
            k,
            *self.grid[0],
            *self.grid[1],
            self.unit,
            radius,
            *cc.flatten().tolist(),
        )
        self.left -= size + 116 + len(weights)
        return header + weights + body
