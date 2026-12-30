# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Estimate temporal support at the supplied Gaussian locations from admitted views."""

import torch
import torch.nn.functional as F


def morton_key(points):
    sample = points[::max(1, len(points) // 16000)]
    low, high = torch.quantile(sample, points.new_tensor([.01, .99]), dim=0)
    xyz = ((points - low) / (high - low).clamp_min(1e-6) * 1023).clamp(0, 1023).int()
    xyz = (xyz | (xyz << 16)) & 0x030000ff
    xyz = (xyz | (xyz << 8)) & 0x0300f00f
    xyz = (xyz | (xyz << 4)) & 0x030c30c3
    xyz = (xyz | (xyz << 2)) & 0x09249249
    return (xyz[:, 0] | (xyz[:, 1] << 1) | (xyz[:, 2] << 2)).long()


@torch.no_grad()
def initialize_support(gs, data, images, fixed_rig):
    if not fixed_rig or data.num_frames < 3 or not gs.marginal_gates.requires_grad:
        return gs
    from ftgspp.train.training_data import training_time_samples
    points = gs.means
    color = (.2820947918 * gs.sh_0[:, 0] + .5).clamp(0, 1)
    stable = torch.zeros_like(gs.opacities[:, 0])
    seen = torch.zeros_like(stable)
    support = torch.zeros_like(stable)
    sum_color = torch.zeros_like(points)
    color_weight = torch.zeros_like(stable)
    for cam in range(data.num_cameras):
        rgb = training_time_samples(images, cam, 16)
        pool = min(8, rgb.shape[1], rgb.shape[2])
        stack = F.avg_pool2d(rgb.permute(0, 3, 1, 2).float(), pool, pool) / 255
        median = stack.sort(0).values[(len(stack)-1)//2]
        deviation = (stack - median[None]).abs().mean(1).sort(0).values
        variation = deviation[max(0, len(stack)-2)]
        view, intr = data.w2c[0, cam].cuda(), data.intrinsic[0, cam].cuda()
        projected = (points @ view[:3, :3].T + view[:3, 3]) @ intr.T
        xy = projected[:, :2] / (pool * projected[:, 2:].clamp_min(1e-6))
        x, y = xy.floor().long().unbind(-1)
        h, w = variation.shape
        valid = (projected[:, 2] > .01) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
        x, y = x.clamp(0,w-1), y.clamp(0,h-1)
        quiet = variation[y, x] < .035
        target = median[:, y, x].T
        distance = (target - color).abs().mean(-1)
        seen += valid
        stable += valid & quiet
        support += valid & quiet & (distance < .10)
        weight = (valid & quiet) * torch.exp(-distance / .055)
        sum_color += weight[:, None] * target
        color_weight += weight

    reliable = (stable >= .9 * seen) & (support >= (.38 * seen).clamp_min(2))
    probable = (stable >= .68 * seen) & (support >= 2)
    gs.velocity_model[probable] *= .1
    gs.velocity_model[reliable] = 0
    gs.marginal_gates.fill_(-.32)
    gs.marginal_gates[probable] = .055
    gs.marginal_gates[reliable] = 6
    blend = (.45 * color_weight / (color_weight + 2))[:, None]
    new_color = color.lerp(sum_color / color_weight[:, None].clamp_min(1e-6), blend)
    gs.sh_0[:, 0] = (new_color - .5) / .2820947918

    # Samples seen at many times describe the same static surface. Thin those
    # redundant observations and retain the complete uncertain population.
    keep = ~reliable | (torch.rand(len(gs), device=points.device) < .60)
    order = torch.argsort(morton_key(points), stable=True)
    order = order[keep[order]]
    print(f"Static support {int(reliable.sum())}, probable {int(probable.sum())}, "
          f"retained {len(order)}/{len(gs)}", flush=True)
    return gs.mask(order)
