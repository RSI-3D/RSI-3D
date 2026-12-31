# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Live fitting with local motion and sender-only virtual-view supervision.
CUDA rasterization, optimization and SSIM adapted from the FreeTimeGS benchmark.
No offline points, test poses or scene parameters.
"""

from ctypes import c_float, c_void_p
from time import perf_counter_ns

import torch

from . import angular, response, synthesis
from .engine import RATES, camera
from .local import Change
from .stereo import CAPACITY, initialize

ZERO = dict.fromkeys(RATES, 0.0)

INIT = dict(
    ZERO,
    means=0.0032,
    scales=0.042,
    quats=0.027,
    opacities=0.202,
    sh_0=0.044,
    color_correctors=0.0007,
)
GLOBAL = dict(
    ZERO,
    means=0.00027,
    scales=0.0016,
    quats=0.002,
    opacities=0.010,
    sh_0=0.005,
    color_correctors=0.00004,
)
LOCAL = dict(ZERO, means=0.0018, scales=0.008, quats=0.007, opacities=0.032, sh_0=0.014)


def ptr(x):
    return c_void_p(x.data_ptr())


# Front-load coverage, then reduce global rates and emphasize motion.
START_STEPS = 0
SPLIT_FRACTION = 0.16
SPLIT_MIN = -1.7
DONOR_MIN = -1.6
EXTRA_WEIGHT = 10.0
AVG_STEPS = 10
LOCAL_PART = 0.92
LOCAL_STEP = 0.99
# Damping for position, covariance and color, fractional activity, gradient prediction
TRUST = (0.6, 0.62, 0.25, 0.42, 0.0)


def grow(e, stable=None, early=False):
    k = int(e.n * SPLIT_FRACTION) if early else e.n // 20
    cutoff = SPLIT_MIN if early else -2.8
    score = e.grad_sum / (e.observations + EXTRA_WEIGHT)
    score.masked_fill_(e.p[13] < DONOR_MIN, 0.0)
    donor = score.argsort(descending=True)[:k]
    victim = e.p[13].argsort()[:k]
    # Snapshot disjoint eligibility before changing either side of a split.
    e.grad_sum.copy_(e.p[13])
    status = e.lib.splitPass(
        e.options,
        e.view,
        e.pointers,
        c_void_p(donor.data_ptr()),
        c_void_p(victim.data_ptr()),
        k,
        c_void_p(stable.data_ptr()) if stable is not None else None,
        c_float(cutoff),
    )
    if status:
        raise RuntimeError(f"Detail redistribution failed with CUDA error {-status}")
    e.grad_sum.zero_()
    e.observations.zero_()


class Live:
    def __init__(self, ctx):
        self.ctx = ctx
        self.views = [camera(v, k, 10.0, 10.0) for v, k in zip(ctx.w2c, ctx.K)]
        self.step = 0
        self.cursor = 0
        import math

        n = len(self.views)
        self.jump = next(j for j in (7, 5, 3, 1) if math.gcd(j, n) == 1)
        self.initial_steps = START_STEPS
        self.capacity = CAPACITY

    @torch.no_grad()
    def update(self, t, rgb):
        self.begin = start = perf_counter_ns()
        # Each projection synchronizes its scan length. Limit optional
        # refinement using elapsed sender time, keeping room for the
        # remaining local correction, packing and immutable handoff.
        if not t:
            self.e = initialize(self.ctx, rgb, self.capacity)
            if synthesis.STEPS:
                self.tutor = synthesis.Tutor(self.ctx, self.e)
            self.weights = angular.setup(self.e, self.ctx)
            self.spacing = response.weights(self.ctx)
            self.change = Change(self.e, rgb)
        else:
            self.change.observe(self.e, rgb)
        e = self.e
        self.change.motion(e, rgb, self.views, self.stable if t else None)
        n = len(rgb)
        iters = self.initial_steps if not t else (synthesis.EARLY if t < 36 else synthesis.BASE)
        if not t:
            rates = INIT
        else:
            factor = 1.0 + 3.0 * max(0.0, 1.0 - t / 45.0)
            rates = {k: v * factor for k, v in GLOBAL.items()}
        for i in range(iters):
            if i and perf_counter_ns() - start > (9000000 if t else 133000000):
                break
            if not t and i == 110:
                grow(e, early=True)
                rates = dict(
                    INIT,
                    means=0.0013,
                    scales=0.018,
                    opacities=0.095,
                    quats=0.013,
                    sh_0=0.021,
                    color_correctors=0.0004,
                )
            self.step += 1
            self.cursor += 1
            c = (self.cursor * self.jump) % n
            r = (self.cursor // n + 3 * c) % 4
            e.configure(
                self.views[c],
                c,
                t / 30.0,
                self.step,
                0,
                rates,
                True,
                2,
                (r % 2, r // 2),
                native=(synthesis.NATIVE[1] if t and i < synthesis.NATIVE[0] else 0),
                side=(self.cursor // n + 3 * self.cursor),
            )
            e.render(rgb[c])
            _, grad = e.gradient()
            e.backward(grad)
            if not t and iters >= AVG_STEPS and AVG_STEPS and i >= max(0, iters - AVG_STEPS):
                if i == max(0, iters - AVG_STEPS):
                    self.stable = e.p[:20].clone()
                else:
                    self.stable.lerp_(e.p[:20], 1.0 / (1 + i - max(0, iters - AVG_STEPS)))
        if synthesis.STEPS:
            self.tutor.observe(e, rgb, t, self.change)
            if t:
                self.tutor.fit(self, t, rgb, rates, start)
        if not t:
            if not hasattr(self, "stable"):
                self.stable = e.p[:20].clone()
            else:
                e.p[:20].copy_(self.stable)
        else:
            # Rotate through real cameras. The flow stage observes all
            # inputs on every frame before this local photometric solve.
            local = {k: v * LOCAL_STEP for k, v in LOCAL.items()}
            # Pass local fit controls in unused velocity / time / higher basis fields.
            local.update(
                zip(("velocity_model", "times", "durations", "marginal_gates", "sh_n"), TRUST)
            )
            visits = max(1, round(n * LOCAL_PART))
            used = 0
            for i in range(visits):
                if i and perf_counter_ns() - start > 12800000:
                    break
                self.step += 1
                c = (i * self.jump + t) % n
                used += 1
                r = (t + c) % 4
                e.configure(
                    self.views[c],
                    c,
                    t / 30.0,
                    self.step,
                    0,
                    local,
                    True,
                    2,
                    (r % 2, r // 2),
                    local=True,
                )
                e.render(rgb[c])
                e.backward()
            self.change.seal(e, self.stable, t, used)
        if not t:
            self.original = self.change.cam.clone()
        self.change.cam[:, 15:19].copy_(self.original[:, 15:19] + e.calibration[0])
        self.rates = rates
        return {
            "live": self,
            "rgb": rgb,
            "points": self.stable,
            "cc": e.cc,
            "activity": e.activity,
            "impact": e.impact,
            "visible": e.visible,
            "rig": self.change.cam,
            "angular": e.angular,
            "weights": self.weights,
            "spacing": self.spacing,
            "pixel_variance": e.pixel_variance,
        }


@torch.no_grad()
def _exercise(role):
    """Exercise fixed kernels and allocator bins with entirely synthetic data.

    Only the loaded code and CUDA allocator cache survive this function.
    """
    from types import SimpleNamespace

    n = 20
    h, w = 1014, 1352
    W = torch.eye(4).repeat(n, 1, 1)
    angle = torch.linspace(-0.32, 0.32, n)
    W[:, 0, 0] = W[:, 2, 2] = angle.cos()
    W[:, 0, 2] = angle.sin()
    W[:, 2, 0] = -angle.sin()
    W[:, 0, 3] = -9 * angle.sin()
    K = torch.tensor([[700.0, 0, w * 0.5], [0, 700.0, h * 0.5], [0, 0, 1.0]]).repeat(n, 1, 1)
    if role == "fit":
        rgb = torch.full((n, h, w, 3), 110, dtype=torch.uint8, device="cuda")
        obj = Live(SimpleNamespace(w2c=W, K=K, height=h, width=w, seed=0))
        obj.initial_steps = 3
        obj.update(0, rgb)
        sample = obj.update(1, rgb)
        from . import live_codec

        enc = live_codec.AdaptiveEncoder(100)
        enc.init_buffers(sample)
        obj.begin = perf_counter_ns()
        enc.recoverDC.run(obj, 1, rgb, sample["points"], enc.par)
        grow(obj.e, early=True)
        grow(obj.e, obj.stable)
    torch.cuda.synchronize()


def prepare(role):
    # All warm-up objects die here. Reclaim import-time cyclic references
    # while the process is still independent of the observations.
    import gc

    _exercise(role)
    gc.collect()
