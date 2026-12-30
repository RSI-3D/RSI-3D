# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Regularize view-dependent color using directions observed in training."""

import torch
from torch.nn import functional as F


# The real spherical harmonics basis used by the bundled FastGS renderer.
_DC = 0.28209479177387814
_LINEAR = 0.4886025119029199
_QUADRATIC = (
    1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
    -1.0925484305920792, 0.5462742152960396,
)
_CUBIC = (
    -0.5900435899266435, 2.890611442640554, -0.4570457994644658,
    0.3731763325901154, -0.4570457994644658, 1.445305721320277,
    -0.5900435899266435,
)


def _basis(direction):
    x, y, z = direction.unbind(-1)
    xx, yy, zz = x.square(), y.square(), z.square()
    return torch.stack((
        -_LINEAR * y, _LINEAR * z, -_LINEAR * x,
        _QUADRATIC[0] * x * y,
        _QUADRATIC[1] * y * z,
        _QUADRATIC[2] * (2 * zz - xx - yy),
        _QUADRATIC[3] * x * z,
        _QUADRATIC[4] * (xx - yy),
        _CUBIC[0] * y * (3 * xx - yy),
        _CUBIC[1] * x * y * z,
        _CUBIC[2] * y * (4 * zz - xx - yy),
        _CUBIC[3] * z * (2 * zz - 3 * xx - 3 * yy),
        _CUBIC[4] * x * (4 * zz - xx - yy),
        _CUBIC[5] * z * (xx - yy),
        _CUBIC[6] * x * (xx - 3 * yy),
    ), dim=-1)


@torch.no_grad()
def smooth_appearance(gs, training_views):
    if gs.sh_degree < 2:
        return
    views = training_views[::max(1, training_views.size(0) // 8)]
    rotations = views[..., :3, :3]
    translations = views[..., :3, 3:]
    centers = -(rotations.transpose(-2, -1) @ translations).squeeze(-1)
    centers = centers.mean(dim=0)
    width = min(gs.sh_n.size(1), 15)
    penalty = gs.means.new_tensor([1e-5] * 3 + [1e-4] * 5 + [3e-4] * 7)[:width].diag()

    for first in range(0, len(gs), 16384):
        rows = slice(first, first + 16384)
        directions = F.normalize(gs.means[rows, None, :] - centers[None], dim=-1)
        basis = _basis(directions)[..., :width].contiguous()
        mean_basis = basis.mean(dim=1, keepdim=True)
        centered = basis - mean_basis
        gram = (centered.mT @ centered) / len(centers)
        appearance = gs.sh_n[rows, :width]
        solution, info = torch.linalg.solve_ex(gram + penalty, gram @ appearance)
        solution = torch.where(info[:, None, None] == 0, solution, appearance)
        gs.sh_0[rows].add_(mean_basis @ (appearance - solution), alpha=1 / _DC)
        appearance.copy_(solution)
