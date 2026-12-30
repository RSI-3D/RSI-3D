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

C0 = 0.28209479177387814


def build_cam_cache(model, data, views):
    s0 = data[0, views[0]]
    s1 = data[1, views[0]]
    static_cams = (
        torch.equal(s0.w2c, s1.w2c)
        and torch.equal(s0.intrinsic, s1.intrinsic)
        and s0.height == s1.height
        and s0.width == s1.width
    )
    settings_cache = {}
    if static_cams:
        for c in views:
            sc = data[0, c]
            settings_cache[c] = camera_settings(
                sc.w2c.cuda(), sc.intrinsic.cuda(), (sc.height, sc.width), model.sh_degree
            )
    return static_cams, settings_cache


def compute_err2_scores(model, data, views, static_cams, settings_cache, cams_per_frame=6, seed=0):
    n = len(model)
    device = model.means.device
    err2 = torch.zeros(n, device=device, dtype=torch.float32)
    err2_ssim = torch.zeros(n, device=device, dtype=torch.float32)
    w2 = torch.zeros(n, device=device, dtype=torch.float32)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    with torch.no_grad():
        scales = model.scales.exp()
        rotations = F.normalize(model.quats, dim=-1)
        shs = model.sh_n
        has_dc_fn = hasattr(model, "dc_for_view")
        has_app = hasattr(model, "appearance")
        base_dc = model.sh_0

    n_views = len(views)
    cam_stride = max(1, n_views // cams_per_frame)
    for frame in range(300):
        t_val = data[frame, views[0]].time.cuda().view(1, 1)
        with torch.no_grad():
            means = model.means_t(t_val)
            opacity = model.opacities_t(t_val)
            if has_app:
                app_dc, app_log_scales = model.appearance.values(base_dc, model.scales, t_val)
                frame_scales = app_log_scales.exp()
            else:
                app_dc = base_dc
                frame_scales = scales

        base_cam = frame % n_views
        for k in range(cams_per_frame):
            c = views[(base_cam + k * cam_stride) % n_views]
            settings = settings_cache[c] if static_cams else camera_settings(
                data[frame, c].w2c.cuda(), data[frame, c].intrinsic.cuda(),
                (data[frame, c].height, data[frame, c].width), model.sh_degree
            )
            with torch.no_grad():
                dc_val = model.dc_for_view(means, settings.campos) if has_dc_fn else app_dc

            opacity_leaf = opacity.detach().requires_grad_(True)
            dc_leaf = dc_val.detach().requires_grad_(True) if k == 0 else dc_val
            screen = means.new_zeros((n, 4), requires_grad=True)
            image, _, _, _ = GaussianRasterizer(settings)(
                means3D=means, means2D=screen, opacities=opacity_leaf,
                dc=dc_leaf, shs=shs, scales=frame_scales, rotations=rotations,
            )
            z = torch.randint(0, 2, image.shape, generator=gen, device=device, dtype=torch.float32)
            z.mul_(2.0).sub_(1.0)
            img_det = image.detach()
            clamp_mask = (img_det <= 0.0) | (img_det >= 1.0)
            if k % 3 != 2:
                # 2/3 passes: exact MSE err2
                z.masked_fill_(clamp_mask, 0.0)
                image.backward(z)
                with torch.no_grad():
                    delta_c = (opacity_leaf * opacity_leaf.grad).squeeze(-1)
                    err2.addcmul_(delta_c, delta_c)
                    if k == 0:
                        w_term = dc_leaf.grad[:, 0, :] * (1.0 / C0)
                        w2.add_(w_term.square().mean(dim=-1))
            else:
                # 1/3 passes: SSIM-aware local-variance weighted err2
                with torch.no_grad():
                    img_c = img_det.clamp(0.0, 1.0)[None]
                    mu = F.avg_pool2d(img_c, 11, stride=1, padding=5)
                    mu2 = F.avg_pool2d(img_c * img_c, 11, stride=1, padding=5)
                    var = (mu2 - mu * mu).clamp_min(0.0)
                    w_pix = torch.sqrt(1.0 + 0.002 / (2.0 * var + 0.0009))[0]
                    w_pix = w_pix * (1.0 / w_pix.mean().clamp_min(1e-6))
                    z.mul_(w_pix)
                    z.masked_fill_(clamp_mask, 0.0)
                image.backward(z)
                with torch.no_grad():
                    delta_c = (opacity_leaf * opacity_leaf.grad).squeeze(-1)
                    err2_ssim.addcmul_(delta_c, delta_c)

    return err2, err2_ssim, w2


if __name__ == "__main__":
    t0 = time.perf_counter()
    scene = sys.argv[1]
    root = Path(__file__).resolve().parents[2]
    source = root / "omg4/weights" / scene
    output = Path(os.environ["FTGS_RUN_DIR"]) / scene
    output.mkdir(parents=True, exist_ok=True)
    config = Config.load(source / "config.toml")
    data = MultiViewData.load_memmap(config.data.memmap_path)
    views = list(config.data.train_cameras.into_range())
    model = Gaussians.load(source / "gaussians.pt").cuda()

    static_cams, settings_cache = build_cam_cache(model, data, views)

    torch.cuda.synchronize()
    started = time.perf_counter()
    err2, err2_ssim, w2 = compute_err2_scores(model, data, views, static_cams, settings_cache, cams_per_frame=6, seed=0)
    torch.cuda.synchronize()
    sec = time.perf_counter() - started

    print(f"SCORING sec={sec:.2f}s total={time.perf_counter()-t0:.2f}s nonzero={int((err2 > 0).sum())}/{len(model)}", flush=True)
    torch.save(
        dict(view=err2.cpu(), temporal=err2_ssim.cpu(), w2=w2.cpu(), seconds=sec),
        output / "scores.pt",
    )
