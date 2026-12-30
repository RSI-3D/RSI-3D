# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
import argparse
import json
from pathlib import Path
import torch
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity
from ftgspp.models import Gaussians
from ftgspp.eval import make_lpips_metric
from ftgspp.data.utils import MultiViewData
from ftgspp.utils import Config, camera_indexer


@torch.inference_mode()
def evaluate(run, fast, mean_training_color=False):
    config = Config.load(run / "config.toml")
    dataset = MultiViewData.load_memmap(config.data.memmap_path)
    heldout = dataset.at(
        config.data.frames.into_slice(), camera_indexer(config.data.eval_cameras)
    )
    gs = Gaussians.load(run / "gaussians.pt").cuda().eval()
    color_transform = None
    if mean_training_color:
        correctors = torch.load(run / "color_correctors.pt", map_location="cuda", weights_only=False)
        selection = camera_indexer(config.data.train_cameras)
        positions = list(range(dataset.num_cameras))
        if isinstance(selection, slice):
            positions = positions[selection]
        else:
            positions = selection
        camera_ids = dataset[0].camera
        train_views = [int(camera_ids[position]) for position in positions]
        color_transform = correctors.mean_transform(train_views)
    metric = (
        LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
        .cuda()
        .eval()
    )
    release_lpips = make_lpips_metric("alex")
    if fast:
        from functools import partial
        from ftgspp.models.fast_rgb import fast_rgb

        render = partial(fast_rgb, gs)
    else:
        render = gs
    mask_dir = Path(__file__).resolve().parent / "motion_masks" / run.parent.name
    with_motion = (
        fast
        and run.name == "fast_sh16"
        and all((mask_dir / f"{i:03}.npz").is_file() for i in range(30, 300, 30))
    )
    motion = []
    if with_motion:
        from motion_eval import load_chunk_masks, region_metrics
    rows = []
    for sample in heldout.flatten():
        assert int(sample.camera) == 0
        sample = sample.cuda()
        output = render(
            t=sample.time,
            w2c=sample.w2c[None],
            intrinsic=sample.intrinsic[None],
            shape=(sample.height, sample.width),
        )[0]
        if color_transform is not None:
            matrix, bias = color_transform
            output = (output @ matrix + bias).clamp(0, 1)
        output = output.permute(0, 3, 1, 2)
        gt = sample.rgb.permute(2, 0, 1)[None].float() / 255
        error = (output - gt).square()
        psnr = -10 * error.mean().log10()
        frame = int(sample.frame)
        if with_motion and frame >= 30:
            if frame % 30 == 0:
                masks, union = load_chunk_masks(mask_dir, frame)
            motion.append(
                region_metrics(frame, error[0].mean(0), masks[frame % 30], union)
            )
        perceptual = metric(output, gt)
        metric.reset()
        rows.append(
            dict(
                frame=int(sample.frame),
                psnr=psnr.item(), ssim=float(ssim(output,gt,data_range=1.0)),
                lpips=perceptual.item(),
                lpips_release_input01=release_lpips(output, gt),
            )
        )
    assert [s["frame"] for s in rows] == list(range(300))
    result = {
        k: sum(s[k] for s in rows) / len(rows)
        for k in ("psnr", "ssim", "lpips", "lpips_release_input01")
    }
    result.update(camera=0, frames=rows)
    if with_motion:
        assert [r["frame"] for r in motion] == list(range(30, 300))
        tmp = run / "motion_metrics.tmp"
        tmp.write_text(json.dumps(motion, indent=2))
        tmp.replace(run / "motion_metrics.json")
    metrics_name = "metrics_mean_training_color" if mean_training_color else "metrics"
    tmp = run / f"{metrics_name}.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(run / f"{metrics_name}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--mean-training-color", action="store_true",
                        help="Apply the average learned training-camera color transform.")
    args = parser.parse_args()
    evaluate(args.run, args.fast, args.mean_training_color)
