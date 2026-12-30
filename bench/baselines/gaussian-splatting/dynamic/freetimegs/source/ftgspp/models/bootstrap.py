# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""First-chunk static classification using photometric stability in training views."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def static_candidates(gs, dataset, train_cameras):
    device = gs.means.device
    h, w = dataset.height, dataset.width
    static_votes = torch.zeros(len(gs), device=device)
    views = torch.zeros_like(static_votes)
    for cam in train_cameras:
        camera = dataset[0, cam]
        assert int(camera.camera) != 0
        frames = dataset.rgb[:30:3, cam].to(device).permute(0, 3, 1, 2).float() / 255
        frames = F.avg_pool2d(frames, 4, stride=4)
        spread = (frames - frames.median(dim=0).values).abs().mean(1).amax(0)
        v = camera.w2c.to(device)
        xyz = gs.means @ v[:3, :3].T + v[:3, 3]
        uv = xyz @ camera.intrinsic.to(device).T
        px = (uv[:, :2] / uv[:, 2:].clamp_min(1e-6)) / 4
        x, y = px.long().unbind(-1)
        valid = (
            (xyz[:, 2] > 0.01)
            & (px[:, 0] >= 0)
            & (px[:, 1] >= 0)
            & (x < w // 4)
            & (y < h // 4)
        )
        delta = spread[y.clamp(0, spread.shape[0] - 1), x.clamp(0, spread.shape[1] - 1)]
        static_votes += valid & (delta < 0.045)
        views += valid
    return (views >= 2) & (static_votes / views.clamp_min(1) >= 0.8)
