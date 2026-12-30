# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Time-varying motion with a continuous inherited trajectory at the chunk boundary."""

import torch
from torch import nn


class AppearanceVelocity(nn.Module):
    """Integrate two endpoint velocities for SH DC and three log principal scales."""

    def __init__(self, base, start, end, *, curved=False, count=None):
        super().__init__()
        if end <= start:
            raise ValueError("Appearance velocity requires a positive chunk duration")
        self.start = float(start)
        self.length = float(end - start)
        self.first = nn.Parameter(
            base.means.new_zeros(len(base) if count is None else count, 6)
        )
        self.last = nn.Parameter(torch.zeros_like(self.first))
        if curved:
            self.middle_residual = nn.Parameter(torch.zeros_like(self.first))

    def displacement(self, time):
        # The base parameters describe the midpoint. Outside the window, coast
        # at the closest endpoint velocity during the short retirement period.
        if hasattr(self, "middle_residual"):
            # The held timestamp is stored as a Python float. Use the raster
            # dtype for both it and dataset tensors so the replay is bit exact.
            time = torch.as_tensor(
                time, dtype=self.first.dtype, device=self.first.device
            )
        dt = time - self.start
        active = (
            dt.clamp(0, self.length)
            if isinstance(dt, torch.Tensor)
            else min(max(dt, 0), self.length)
        )
        second = active * (dt - 0.5 * active) / self.length - self.length / 8
        first = dt - self.length / 2 - second
        delta = 1.5 * (first * self.first.tanh() + second * self.last.tanh())
        if hasattr(self, "middle_residual"):
            # Integrate the velocity residual 4u(1-u) from the midpoint.
            # It has zero endpoint velocity and a time-dependent acceleration.
            u = active / self.length
            integral = self.length * (2 * u**2 - (4 / 3) * u**3 - 1 / 3)
            delta = delta + (0.75 * integral) * self.middle_residual.tanh()
        return delta

    def values(self, dc, log_scales, time):
        delta = self.displacement(time)
        return dc + delta[:, None, :3], log_scales + delta[:, 3:]


class SparseAppearanceVelocity(AppearanceVelocity):
    """Fit trajectories on moving survivors and new splats, with static rows shared."""

    def __init__(self, base, start, end, ids):
        super().__init__(base, start, end, curved=True, count=len(ids))
        self.register_buffer("ids", ids)

    def values(self, dc, log_scales, time):
        d = self.displacement(time)
        return dc.index_add(0, self.ids, d[:, None, :3]), log_scales.index_add(
            0, self.ids, d[:, 3:]
        )


class ChunkMotion(nn.Module):
    def __init__(
        self, base, reference_times, old_centers, old_velocities, start, end, transition
    ):
        super().__init__()
        self.base = base
        self.start = start
        self.end = end
        self.transition = transition
        self.register_buffer("reference_times", reference_times)
        self.register_buffer("old_centers", old_centers)
        self.register_buffer("old_velocities", old_velocities)
        self.bend = nn.Parameter(torch.zeros_like(old_centers))

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name):
        if name in {"sh_degree", "scales", "quats", "sh_0", "sh_n", "opacities_t"}:
            return getattr(self.base, name)
        return super().__getattr__(name)

    def _weights(self, time):
        dt = time - self.start
        length = self.end - self.start
        u = torch.as_tensor(dt / length, device=self.bend.device).clamp(0, 1)
        h = torch.as_tensor(dt / self.transition, device=self.bend.device).clamp(0, 1)
        blend = h.square() * (3 - 2 * h)
        bump = 16 * (u * (1 - u)).square()
        return dt, u, h, blend, bump

    def means_t(self, time):
        dt, _, _, weight, bump = self._weights(time)
        n = len(self.bend)
        native = (
            self.base.means + (time - self.reference_times) * self.base.velocity_model
        )
        prior = self.old_centers + dt * self.old_velocities
        inherited = torch.lerp(prior, native[:n], weight) + bump * self.bend
        return torch.cat((inherited, native[n:]))

    def velocities_t(self, time):
        dt, u, h, weight, _ = self._weights(time)
        n = len(self.bend)
        v = self.base.velocity_model
        slope = 6 * h * (1 - h) / self.transition
        bump_slope = 32 * u * (1 - u) * (1 - 2 * u) / (self.end - self.start)
        # Use the same floating-point coordinates used by the renderer's lerp.
        native = self.base.means[:n] + (time - self.reference_times[:n]) * v[:n]
        prior = self.old_centers + dt * self.old_velocities
        offset = native - prior
        inherited = (
            torch.lerp(self.old_velocities, v[:n], weight)
            + slope * offset
            + bump_slope * self.bend
        )
        return torch.cat((inherited, v[n:]))
