"""Score float RGB renders before conversion to PNG, using only the held-out camera."""

import json
import time
from itertools import islice
from statistics import fmean

import torch
import torch.nn.functional as F

from .clip import FRAMES, STEADY, mbps, packets
from .n3dv import H, W, load_rig, read_frames
from .player.lgs import Player


def ssim(x, y):
    """RGB SSIM, 11x11 Gaussian window, reflected edges and unit data range."""
    t = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    g = torch.exp(-0.5 * (t / 1.5) ** 2)
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous()
    stats = torch.cat((x, y, x * x, y * y, x * y))
    a, b, x2, y2, xy = F.conv2d(F.pad(stats, (5,) * 4, mode="reflect"), kernel, groups=3).chunk(5)
    vx, vy = (x2 - a * a).clamp_min(0), (y2 - b * b).clamp_min(0)
    return (
        ((2 * a * b + 0.0001) * (2 * (xy - a * b) + 0.0009))
        / ((a * a + b * b + 0.0001) * (vx + vy + 0.0009))
    ).mean((1, 2, 3))


@torch.no_grad()
def evaluate(args):
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    torch.cuda.set_device(0)
    rig = load_rig(args.scene)
    pose = rig.view(0)
    network = None
    if args.lpips:
        import lpips

        network = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    player = Player()
    pred = torch.empty((6, 3, H, W), device="cuda")
    clock = time.monotonic_ns
    rows = []
    with args.input.open("rb") as f:
        source = packets(f)
        for gt in read_frames(rig.files[:1], FRAMES, len(pred), 1):
            batch = list(islice(source, len(pred)))
            if not batch:
                break
            n = len(batch)
            for i, (t, payload) in enumerate(batch):
                dst = pred[i].data_ptr()
                begin = clock()
                player.push(t, payload)
                decoded = clock()
                player.render(pose["w2c"], pose["K"], dst)
                drawn = clock()
                rows.append(
                    dict(
                        frame=t,
                        payload_bytes=len(payload),
                        decode_ns=decoded - begin,
                        render_ns=drawn - decoded,
                    )
                )
            target = torch.from_numpy(gt[:n, 0]).cuda().permute(0, 3, 1, 2).float() / 255
            rgb = pred[:n]
            mse = (rgb - target).square().mean((1, 2, 3))
            metrics = dict(psnr=-10 * mse.clamp_min(1e-12).log10(), ssim=ssim(rgb, target))
            if network is not None:
                metrics["lpips"] = network(rgb, target, normalize=True).flatten()
            for key, values in metrics.items():
                for row, value in zip(rows[-n:], values.tolist(), strict=True):
                    row[key] = value
            if n < len(pred):
                break
        # Exhaust the generator even for exactly 300 frames to check trailing bytes.
        if next(source, None) is not None:
            raise ValueError("Too many packets")
    total = sum(r["payload_bytes"] for r in rows)
    summary = dict(
        frames=len(rows),
        held_out="cam00",
        payload_bytes=total,
        actual_mbps=mbps(total, len(rows)) if len(rows) == FRAMES else None,
        **{k: fmean(r[k] for r in rows) for k in metrics},
    )
    if len(rows) > STEADY:
        for stage in ("decode", "render"):
            summary[stage + "_ms"] = fmean(r[stage + "_ns"] for r in rows[STEADY:]) / 1e6
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x") as f:
            json.dump(dict(summary=summary, frames=rows), f, indent=2, allow_nan=False)
            f.write("\n")
    return summary
