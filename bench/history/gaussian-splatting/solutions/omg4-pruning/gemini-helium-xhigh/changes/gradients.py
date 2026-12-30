import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import GaussianRasterizer, camera_settings
from ftgspp.utils import Config


def build_cam_cache(data, frames, views, sh_degree, device):
    f0, f1 = frames[0], frames[-1]
    static = True
    cache = {}
    for c in views:
        s0 = data[f0, c]
        s1 = data[f1, c]
        if (s0.w2c - s1.w2c).abs().max().item() > 0 or (s0.intrinsic - s1.intrinsic).abs().max().item() > 0:
            static = False
            break
        w2c = s0.w2c.to(device)
        K = s0.intrinsic.to(device)
        shape = (s0.height, s0.width)
        cache[c] = (camera_settings(w2c, K, shape, sh_degree), w2c, K, shape)
    return static, cache


def main():
    started = time.perf_counter()
    scene = sys.argv[1]
    root = Path(__file__).resolve().parents[2]
    source = root / "omg4/weights" / scene
    output = Path(os.environ["FTGS_RUN_DIR"]) / scene
    output.mkdir(parents=True, exist_ok=True)

    config = Config.load(source / "config.toml")
    data = MultiViewData.load_memmap(config.data.memmap_path)
    model = Gaussians.load(source / "gaussians.pt").cuda()
    model.requires_grad_(False)
    views = list(config.data.train_cameras.into_range())
    frames = list(config.data.frames.into_range())
    n_pts = len(model)

    source_seed = os.environ.get("FTGS_SOURCE_SEED")
    seed = int(source_seed.removeprefix("seed_")) if source_seed else 6666
    seed = int(os.environ.get("FTGS_PRUNING_SEED", seed))

    static_cams, cam_cache = build_cam_cache(data, frames, views, model.sh_degree, "cuda")

    num_score_frames = min(len(frames), 60)
    frame_idxs = sorted({
        frames[int(round(i * (len(frames) - 1) / max(1, num_score_frames - 1)))]
        for i in range(num_score_frames)
    })

    del_l2 = torch.zeros(n_pts, device="cuda", dtype=torch.float32)
    max_op_t = torch.zeros(n_pts, device="cuda", dtype=torch.float32)

    gen = torch.Generator(device="cuda").manual_seed(seed + 1337)
    sh_n_det = model.sh_n.detach()
    rot_det = F.normalize(model.quats.detach(), dim=-1)
    scales_det = model.scales.detach()
    has_dc_for_view = hasattr(model, "dc_for_view")
    has_app = hasattr(model, "appearance")

    s_init = data[frame_idxs[0], views[0]]
    h0, w0 = s_init.height, s_init.width
    bank_size = 16
    z_bank = torch.empty((bank_size, 3, h0, w0), device="cuda", dtype=torch.float32)
    z_bank.bernoulli_(0.5, generator=gen).mul_(2.0).sub_(1.0)
    z_idx = 0

    for frame in frame_idxs:
        with torch.no_grad():
            t = data[frame, views[0]].time.cuda()
            means_t = model.means_t(t).detach()
            op_t = model.opacities_t(t).detach()
            torch.maximum(max_op_t, op_t.flatten(), out=max_op_t)
            if has_app:
                dc_base, log_scales_t = model.appearance.values(model.sh_0.detach(), scales_det, t)
                scales_exp = log_scales_t.exp()
            else:
                dc_base = model.sh_0.detach()
                scales_exp = scales_det.exp()

        for c in views:
            if static_cams:
                settings, _, _, (h, w) = cam_cache[c]
            else:
                s = data[frame, c]
                h, w = s.height, s.width
                settings = camera_settings(s.w2c.cuda(), s.intrinsic.cuda(), (h, w), model.sh_degree)

            if h == h0 and w == w0:
                z = z_bank[z_idx % bank_size]
                z_idx += 1
            else:
                z = torch.empty((3, h, w), device="cuda", dtype=torch.float32)
                z.bernoulli_(0.5, generator=gen).mul_(2.0).sub_(1.0)

            o_leaf = op_t.detach().requires_grad_(True)
            with torch.no_grad():
                dc_v = model.dc_for_view(means_t, settings.campos) if has_dc_for_view else dc_base
            screen = means_t.new_zeros((n_pts, 4), requires_grad=False)

            img, _, _, _ = GaussianRasterizer(settings)(
                means3D=means_t,
                means2D=screen,
                opacities=o_leaf,
                dc=dc_v,
                shs=sh_n_det,
                scales=scales_exp,
                rotations=rot_det,
            )
            (img * z).sum().backward()

            with torch.no_grad():
                if o_leaf.grad is not None:
                    d_o = (op_t * o_leaf.grad).flatten()
                    del_l2.addcmul_(d_o, d_o)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    print(
        f"gradients done: scene={scene} N={n_pts} views={len(frame_idxs)*len(views)} "
        f"sec={elapsed:.2f} nonzero_del={(del_l2>0).sum().item()} op01={(max_op_t>0.01).sum().item()}",
        flush=True,
    )
    torch.save(
        dict(
            view=del_l2.sqrt().cpu(),
            temporal=max_op_t.cpu(),
            del_l2=del_l2.cpu(),
            max_op_t=max_op_t.cpu(),
            seconds=elapsed,
        ),
        output / "scores.pt",
    )


if __name__ == "__main__":
    main()
