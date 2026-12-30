import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.utils import Config
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream"))


@torch.inference_mode()
def evaluate(scene, geometry_only=False):
    root = Path(os.environ["RSI_DYNAMIC"])
    source = root / "omg4/weights" / scene
    out = Path(os.environ["FTGS_RUN_DIR"]) / scene
    cfg = Config.load(source / "config.toml")
    data = MultiViewData.load_memmap(cfg.data.memmap_path)
    held = [data[f, 0] for f in range(300)]
    cameras = [
        (s.time.cuda(), s.w2c[None].cuda(), s.intrinsic[None].cuda()) for s in held
    ]
    original = Gaussians.load(source / "gaussians.pt").cuda().eval()
    scores = torch.load(Path(os.environ["FTGS_RUN_DIR"]) / scene / "scores.pt")
    S, T = (scores[k].cuda() for k in ("view", "temporal"))
    torch.cuda.synchronize()
    start = time.perf_counter()
    rank = torch.empty_like(T).scatter_(
        0, T.argsort(stable=True), torch.arange(len(T), device="cuda").float()
    ) / (len(T) - 1)
    score = (S - S.min()) / (S.max() - S.min()).clamp_min(1e-12) * rank
    ids = score.argsort(descending=True, stable=True)[: len(score) // 2].sort().values
    s, t = S[ids], T[ids]
    mask = torch.zeros(len(S), device="cuda", dtype=torch.bool)
    mask[ids[(s >= torch.quantile(s, 0.6)) | (t > torch.quantile(t, 0.6))]] = True
    if "--recover" in sys.argv:
        decoded = (
            torch.load(out / "native_recovered.pt", weights_only=False).cuda().eval()
        )
    else:
        decoded = original.mask(mask).eval()
    torch.cuda.synchronize()
    mask_seconds = time.perf_counter() - start
    height, width = held[0].height, held[0].width
    lpips = (
        LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
        .cuda()
        .eval()
    )
    transform = None
    if os.environ["RSI_COLOR"] == "mean_training":
        corr = torch.load(source / "color_correctors.pt", weights_only=False).cuda()
        transform = corr.mean_transform(list(cfg.data.train_cameras.into_range()))

    def draw(i, compressed):
        t, w, k = cameras[i]
        image = (decoded if compressed else original)(t, w, k, (height, width))[0]
        if transform is not None:
            image = (image @ transform[0] + transform[1]).clamp(0, 1)
        return image

    results = {}
    for label, compressed in [("source", False), ("decoded", True)]:
        for i in range(10):
            draw(i, compressed)
        times = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for i in range(300):
                draw(i, compressed)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        psnr = []
        percept = []
        structure = []
        for i, s in enumerate(held):
            img = draw(i, compressed).permute(0, 3, 1, 2)
            target = s.rgb.cuda().permute(2, 0, 1)[None].float() / 255
            psnr.append(float(-10 * torch.log10((img - target).square().mean())))
            structure.append(float(ssim(img, target, data_range=1.0)))
            percept.append(float(lpips(img, target)))
            lpips.reset()
        results[label] = dict(
            ssim=statistics.mean(structure),
            psnr=statistics.mean(psnr),
            lpips=statistics.mean(percept),
            fps=300 / statistics.median(times),
            seconds_per_300=times,
            points=len(decoded.means if compressed else original.means),
        )
    results["mask_seconds"] = mask_seconds
    (
        out
        / (
            "native_recovered_metrics.json"
            if "--recover" in sys.argv
            else "native_mask_metrics.json"
        )
    ).write_text(json.dumps(results, indent=2))
    print(results)


evaluate(sys.argv[1], "--geometry" in sys.argv)
