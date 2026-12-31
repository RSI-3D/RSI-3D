# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Causal reconstruction and encoding. Each Sender serves one clip."""

from . import live_codec, rsi_model


def prepare(role):
    rsi_model.prepare(role)
    # Load the CUDA kernels for both absolute and differential packet selection.
    # Synthetic scratch only. No rig, input image, target rate or reference survives.
    if role == "fit":
        import torch

        from .stereo import CAPACITY

        points = torch.zeros((20, CAPACITY), device="cuda")
        points[6:9] = -4
        points[9] = 1
        points[13] = torch.linspace(-4, 3, CAPACITY, device="cuda")
        sample = dict(
            points=points,
            spacing=torch.ones(20, device="cuda"),
            visible=torch.zeros((20, CAPACITY), device="cuda"),
            rig=torch.zeros((20, 22), device="cuda"),
            impact=torch.ones((CAPACITY, 2), device="cuda"),
            activity=torch.zeros(CAPACITY, device="cuda"),
            angular=torch.zeros(28, device="cuda"),
            weights=[0.0] * 91,
            cc=torch.zeros((20, 4, 3), device="cuda"),
        )
        for rate in (10, 100):
            encoder = live_codec.AdaptiveEncoder(rate)
            encoder.encode(0, sample)
            points[0] += 0.013
            encoder.encode(1, sample)
        torch.cuda.synchronize()


class Sender:
    def __init__(self, ctx, cap):
        self.live = rsi_model.Live(ctx)
        self.live.initial_steps = 152
        # At low rates keep the surface small enough to establish visible
        # geometry without displacing too many subsequent motion updates.
        self.live.capacity = min(self.live.capacity, 192000 + 6400 * max(0, int(cap) - 10))
        self.cap = cap

    def update(self, t, rgb):
        return self.live.update(t, rgb)

    def encode(self, t, state):
        if t == 0:
            self.encoder = live_codec.AdaptiveEncoder(self.cap)
        return self.encoder.encode(t, state)
