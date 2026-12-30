"""Read-only native RGB8 evaluation with the reference VGG and image metrics."""

import json
import math
import os
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# This worker can be mounted alone, without the host-side harness.
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "baselines" / HERE.name / "perf-balanced"
sys.path.insert(0, str(BASE / "scorelib"))
from image_utils import psnr
from loss_utils import ssim
from lpipsPyTorch.modules.lpips import LPIPS


def tensor(image):
    return (
        torch.from_numpy(np.array(image))
        .cuda()
        .permute(2, 0, 1)
        .contiguous()[None]
        .float()
        / 255
    )


def main():
    data, folder = map(Path, sys.argv[1:])
    rows = json.loads((folder / "native_views.json").read_text())
    approved = json.loads(os.environ["RSI_APPROVED_VIEWS"])
    assert sorted(Path(row["image_name"]).stem for row in rows) == sorted(approved)
    scores = {}
    with torch.inference_mode():
        net = LPIPS("vgg").cuda().eval()
        for row in rows:
            name = Path(row["image_name"])
            assert name.name == str(name)
            with (
                Image.open(folder / "native_views" / row["render_png"]) as pred,
                Image.open(data / "images" / name) as gt,
            ):
                scale = max(1.0, gt.width / 1600)
                size = (int(gt.width / scale), int(gt.height / scale))
                assert pred.size == size, (pred.size, size)
                x = tensor(pred.convert("RGB"))
                y = tensor(gt.resize(size).convert("RGB"))
            scores[name.stem] = dict(
                PSNR=psnr(x, y).item(), SSIM=ssim(x, y).item(), LPIPS=net(x, y).item()
            )
    assert all(math.isfinite(v) for row in scores.values() for v in row.values())
    means = {
        key: statistics.mean(row[key] for row in scores.values())
        for key in ("PSNR", "SSIM", "LPIPS")
    }
    (folder / "quality_native.json").write_text(
        json.dumps(dict(per_view=scores, mean=means), indent=2)
    )


if __name__ == "__main__":
    main()
