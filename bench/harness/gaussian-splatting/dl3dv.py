"""Three separate stages. Only input.pt and the model source enter reconstruction."""

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import gsplat
import gsplat_cuda
import numpy as np

gsplat.csrc = gsplat_cuda
from easydict import EasyDict
from omegaconf import OmegaConf

P = argparse.ArgumentParser()
P.add_argument("stage", choices=["prepare", "infer", "judge"])
P.add_argument("method", choices=["tttlrm"])
P.add_argument("folder", type=Path)
P.add_argument("--manifest", type=Path)
P.add_argument("--index", type=int)
P.add_argument("--seed", type=int, required=True)
args = P.parse_args()
folder = args.folder
ff = Path(os.environ["RSI_FF"])
src = ff / "tttlrm/upstream"
os.chdir(src)
sys.path.insert(0, str(src))
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True


def seed():
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)


def config():
    cfg = OmegaConf.load("configs/dl3dv_full.yaml")
    cfg.merge_with(
        OmegaConf.from_dotlist(
            [
                "evaluation=true",
                "training.num_views=35",
                "training.num_input_views=16",
                "training.num_target_views=16",
                "training.num_virtual_views=16",
                "training.target_has_input=false",
                "training.sample_ar=false",
                "training.sample_mixed_length=false",
                "training.data_repeat=1",
                "training.reset_training_state=false",
                "training.perceptual_loss_weight=0",
                "kmeans_input=true",
                "sp_size=1",
                "model.use_anything=false",
                "training.view_selector.type=kmeans",
                "model.act_ckpt=false",
                "model.gaussians.usage_threshold=0.001",
                "num_frames=8",
            ]
        )
    )
    return EasyDict(OmegaConf.to_container(cfg))


def prepare():
    paths = json.loads(args.manifest.read_text())
    path = Path(paths[args.index])
    cfg = config()
    from data.dataset_scene import Dataset

    cfg.training.dataset_path = str(args.manifest)
    item = Dataset(cfg)[args.index]
    ids = item["index"][:, 0].tolist()
    cameras = json.loads(path.read_text())
    targets = list(range(0, len(cameras["frames"]), 8))
    if ids != cameras["fold_8_kmeans_16_input"] + targets or set(ids[:16]) & set(
        targets
    ):
        raise ValueError("Invalid input/target split")
    fields = ("image", "c2w", "fxfycxcy")
    for filename, select in [
        ("input.pt", slice(0, 16)),
        ("target.pt", slice(16, None)),
    ]:
        batch = {k: item[k][select].unsqueeze(0).clone() for k in fields}
        torch.save(batch, folder / filename)
    (folder / "views.json").write_text(
        json.dumps({"scene": path.parent.name, "targets": targets})
    )


def infer():
    cfg = config()
    import torch.distributed as dist
    from utils import sp_support

    dist.init_process_group(
        "nccl", init_method="file:///tmp/rsi-rendezvous", rank=0, world_size=1
    )
    sp_support.init_sp_group(1)
    spec = importlib.util.spec_from_file_location(
        "model.rsi_reconstruct", "/candidate/model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.tttLRM(cfg)
    weights = Path(os.environ["RSI_WEIGHTS"])
    state = torch.load(weights, weights_only=False, map_location="cpu")
    (missing, _) = model.load_state_dict(state["model"], strict=False)
    if missing:
        raise ValueError(f"Missing weights: {missing}")
    del state
    model.cuda()
    model.eval()

    def check_weights():
        weights = [
            w
            for (k, w) in model.named_parameters()
            if not k.startswith(("depth_anything.", "perceptual_loss_module."))
        ]
        if not weights or any((not w.is_cuda for w in weights)):
            raise ValueError(
                "tttLRM reconstruction weights must stay on the assigned GPU"
            )

    check_weights()

    def reconstruct(x):
        virtual = EasyDict(
            c2w=x.c2w,
            fxfycxcy=x.fxfycxcy,
            input_indices=torch.arange(16, device="cuda")[None],
        )
        return model.reconstruct(EasyDict(x), virtual)

    (h, w) = (536, 960)
    warm = EasyDict(
        image=torch.zeros(1, 16, 3, h, w, device="cuda"),
        c2w=torch.eye(4, device="cuda").repeat(1, 16, 1, 1),
        fxfycxcy=torch.tensor(
            [w, h, w / 2, h / 2], dtype=torch.float32, device="cuda"
        ).repeat(1, 16, 1),
    )
    warm.c2w[0, :, 0, 3] = torch.linspace(-1, 1, 16, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        reconstruct(warm)
        del warm
        check_weights()
        seed()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        from gpu_meter import receive_inputs

        receive_inputs()
        x = EasyDict(
            torch.load("/delivery/input.pt", map_location="cuda", weights_only=True)
        )
        start = time.perf_counter()
        gs = reconstruct(x)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
    check_weights()
    from gaussian_wire import send_snapshot

    send_snapshot(args.method, gs)
    (folder / "timing.json").write_text(
        json.dumps(dict(seconds=seconds, peak_GiB=peak / 2**30))
    )


def judge():
    cfg = config()
    from gaussian_wire import read_snapshot

    g = read_snapshot(folder, args.method)
    target = torch.load(folder / "target.pt", weights_only=True, map_location="cuda")
    y = target["image"][0]
    (h, w) = y.shape[-2:]
    gc = cfg.model.gaussians
    xyz = [g[k] for k in ("xyz", "feature", "scale", "rotation", "opacity")]
    with torch.no_grad():
        from model.model import Renderer
        from utils import metrics as m

        with torch.autocast("cuda", dtype=torch.bfloat16):
            rgb = Renderer(cfg)(
                *xyz,
                target["c2w"],
                target["fxfycxcy"],
                w,
                h,
                gc.sh_degree,
                gc.get("near_plane", 0.1),
                gc.get("far_plane", 1000.0),
            )["render"][0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vals = {
                name: getattr(m, "compute_" + name)(rgb.float(), y.float())
                .double()
                .mean()
                .item()
                for name in ("psnr", "ssim", "lpips")
            }
    (folder / "quality.json").write_text(json.dumps(vals, allow_nan=False))


seed()
{"prepare": prepare, "infer": infer, "judge": judge}[args.stage]()
