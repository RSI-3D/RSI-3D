import argparse
import json
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from gaussian_renderer import render_fastgs
from lpipsPyTorch.modules.lpips import LPIPS
from scene.dataset_readers import readColmapSceneInfo
from scene.gaussian_model import GaussianModel
from utils.camera_utils import loadCam
from utils.image_utils import psnr
from utils.loss_utils import ssim


def png_values(image):
    return image.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8).float().div_(255)


@torch.inference_mode()
def score(dataset, checkpoint, subset="all", mult=0.5):
    torch.cuda.set_device(0)
    scene = readColmapSceneInfo(str(dataset), "images", True)
    model = GaussianModel(3, optimizer_type="default")
    model.load_ply(str(checkpoint))
    if not len(model.get_xyz) or not all(
        torch.isfinite(array).all().item()
        for array in (model.get_xyz, model.get_features, model.get_scaling,
                      model.get_rotation, model.get_opacity)
    ):
        raise ValueError("The checkpoint contains no valid Gaussian scene")
    pipeline = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    camera_args = SimpleNamespace(resolution=-1, data_device="cuda")
    background = torch.zeros(3, device="cuda")
    perceptual_loss = LPIPS("vgg").cuda().eval()
    per_view = {}
    for index, camera_info in enumerate(scene.test_cameras):
        if subset != "all" and index % 2 != int(subset == "final"):
            continue
        camera = loadCam(camera_args, index, camera_info, 1.0)
        rendered = render_fastgs(camera, model, pipeline, background, mult)["render"]
        if not torch.isfinite(rendered).all().item():
            raise ValueError(f"Non-finite pixels for camera {camera.image_name}")
        prediction = png_values(rendered).unsqueeze(0)
        target = png_values(camera.original_image[:3]).unsqueeze(0)
        per_view[camera.image_name] = {
            "PSNR": psnr(prediction, target).item(),
            "SSIM": ssim(prediction, target).item(),
            "LPIPS": perceptual_loss(prediction, target).item(),
        }

    total = len(scene.test_cameras)
    expected = {"all": total, "dev": (total + 1) // 2, "final": total // 2}[subset]
    if not expected or len(per_view) != expected or any(not math.isfinite(value) for view in per_view.values() for value in view.values()):
        raise ValueError(f"Expected {expected} held-out views with finite metrics")
    return {
        "gaussians": len(model.get_xyz),
        "views": len(per_view),
        "mean": {key: statistics.fmean(view[key] for view in per_view.values())
                 for key in ("PSNR", "SSIM", "LPIPS")},
        "per_view": per_view,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--subset", choices=("all", "dev", "final"), default="all")
    parser.add_argument("--mult", type=float, default=0.5)
    args = parser.parse_args()
    args.result.write_text(json.dumps(score(args.dataset, args.checkpoint, args.subset, args.mult), indent=2) + "\n")
