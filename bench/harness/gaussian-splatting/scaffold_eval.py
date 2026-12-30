import hashlib
import importlib
import json
import os
import random
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from benchmark_anchor_cache import load

k = int(sys.argv[1])
scene = sys.argv[2]
root = Path(os.environ["RSI_CK"])
c = "tandt" if scene in ("truck", "train") else "mipnerf"
a = SimpleNamespace(
    method="scaffold",
    repo=Path(os.environ["RSI_TREE"]),
    checkpoint=root,
    source_path=Path(os.environ["RSI_DATA"]),
    iteration=30000,
)
random.seed(k)
np.random.seed(k)
torch.manual_seed(k)
torch.set_num_threads(2)

assets = json.loads(os.environ["RSI_ASSET_HASHES"])
for filename, expected in assets.items():
    with open(filename, "rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    assert digest.hexdigest() == expected
with torch.inference_mode():
    mode = sys.argv[4]
    if mode == "draw":
        import argparse
        import inspect

        from benchmark_anchor_cache import saved_config

        other = root / "code/COSA-GS"
        sys.path[:] = [str(a.repo)] + [
            p for p in sys.path if Path(p).resolve() != other
        ]
        from arguments import ModelParams, PipelineParams
        from scene import GaussianModel

        parser = argparse.ArgumentParser()
        m, p = ModelParams(parser), PipelineParams(parser)
        settings = vars(parser.parse_args([]))
        settings.update(saved_config(a.checkpoint / "cfg_args"))
        args = SimpleNamespace(**settings)
        dataset = m.extract(args)
        pipe = p.extract(args)
        model = GaussianModel(
            **{
                k: getattr(dataset, k)
                for k in inspect.signature(GaussianModel).parameters
                if hasattr(dataset, k)
            }
        )
        model.set_appearance(int(os.environ["RSI_TRAIN_VIEWS"]))
        weights = a.checkpoint / "point_cloud/iteration_30000"
        model.load_ply_sparse_gaussian(str(weights / "point_cloud.ply"))
        model.load_mlp_checkpoints(str(weights))
        model.eval()
        white = dataset.white_background
    else:
        model, pipe, cams, _, it, white = load(a)
        if mode == "cameras":
            fields = (
                "image_width",
                "image_height",
                "FoVx",
                "FoVy",
                "znear",
                "zfar",
                "image_name",
                "uid",
                "colmap_id",
                "world_view_transform",
                "projection_matrix",
                "full_proj_transform",
                "camera_center",
            )
            torch.save(
                [
                    {
                        k: getattr(cam, k).cpu()
                        if torch.is_tensor(getattr(cam, k))
                        else getattr(cam, k)
                        for k in fields
                    }
                    for cam in cams
                ],
                sys.argv[3],
            )
            sys.exit(0)
    rend = importlib.import_module("gaussian_renderer")
    bg = model.get_anchor.new_full((3,), float(white))

    def draw(cam):
        mask = rend.prefilter_voxel(cam, model, pipe, bg)
        return rend.render(cam, model, pipe, bg, visible_mask=mask)["render"]

    out = Path(sys.argv[3])
    if sys.argv[4] == "draw":
        if hasattr(rend, "prepare"):
            draw = rend.prepare(model, pipe, bg)
        from frame_wire import render

        render(draw, quantize=False)
    else:
        import lpips
        from utils.loss_utils import ssim

        metric = lpips.LPIPS(net="vgg").eval().cuda()
        frames = torch.load(out / "rgb.pt", weights_only=True, map_location="cpu")
        if set(frames) != {cam.image_name for cam in cams}:
            raise ValueError("Incorrect view set")
        scores = []
        for cam in cams:
            x = frames[cam.image_name].cuda()[None]
            y = cam.original_image[:3].to(x)[None]
            if x.shape != y.shape:
                raise ValueError("Invalid image dimensions")
            scores.append(
                [
                    float(-10 * (x - y).square().mean().log10()),
                    float(ssim(x, y)),
                    float(metric(x, y, normalize=True)),
                ]
            )
        (out / "quality.json").write_text(
            json.dumps(
                dict(
                    zip(("psnr", "ssim", "lpips"), map(statistics.mean, zip(*scores)))
                ),
                allow_nan=False,
            )
        )
