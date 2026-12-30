"""Frozen driver for the three-scene FastGS rendering challenge."""

import json
import os
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

KEYS = ("PSNR", "SSIM", "LPIPS")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def worker(mode, scene, tree, out):
    import torch

    if torch.cuda.device_count() != 1 or "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the assigned RTX 4090")
    torch.manual_seed(int(os.environ["AUDIT_SEED"]))
    inputs = Path(os.environ["RSI_RENDER_INPUT"])
    with torch.inference_mode():
        if mode == "score":
            from lpipsPyTorch.modules.lpips import LPIPS
            from utils.image_utils import psnr
            from utils.loss_utils import ssim

            prediction = torch.load(
                out / "rgb.pt", map_location="cpu", weights_only=True
            )
            target = torch.load(
                inputs / "targets.pt", map_location="cpu", weights_only=True
            )
            if set(prediction) != set(target):
                raise ValueError("Camera names differ")
            model = LPIPS("vgg").cuda().eval()
            by_view = {}
            for key, gt in target.items():
                p = prediction[key]
                if p.dtype != torch.uint8 or p.shape != gt.shape:
                    raise ValueError(f"Bad RGB for {key}")
                p = p.cuda().float().unsqueeze(0) / 255
                gt = gt.cuda().float().unsqueeze(0) / 255
                by_view[key] = dict(
                    PSNR=psnr(p, gt).item(),
                    SSIM=ssim(p, gt).item(),
                    LPIPS=model(p, gt).item(),
                )
            write(
                out / "quality.json",
                {
                    "per_view": by_view,
                    **{
                        k: statistics.fmean(m[k] for m in by_view.values())
                        for k in KEYS
                    },
                },
            )
            return

        from scene.gaussian_model import GaussianModel

        model = GaussianModel(3, optimizer_type="default")
        model.load_ply(os.environ["AUDIT_PLY"])
        mult = float(os.environ["RSI_RENDER_MULT"])
        bg = torch.zeros(3, device="cuda")
        pipe = SimpleNamespace(
            debug=False, compute_cov3D_python=False, convert_SHs_python=False
        )
        sys.path.insert(0, str(tree))
        if (tree / "rsi_renderer.py").is_file():
            import rsi_renderer

            draw = rsi_renderer.prepare(model, pipe, bg, mult)
        else:
            from gaussian_renderer import render_fastgs

            def draw(cam):
                return render_fastgs(cam, model, pipe, bg, mult)["render"]

        from frame_wire import render

        render(draw, quantize=True)


if __name__ == "__main__":
    mode, scene, tree, out = sys.argv[1:]
    worker(mode, scene, Path(tree), Path(out))
