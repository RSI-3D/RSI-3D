"""Data visible to an agent. The judge receives targets on a separate path."""

import os
import shutil
from pathlib import Path

from runtime import (
    depth_checkpoint,
    HOME,
    RUNTIME,
    TORCH,
    WEIGHTS,
    direct,
    environment,
    read,
    save,
)
from scene_inputs import build_once, dynamic_input, static_input
from suite import SPEC, TASKS, python_root, split


def posed(root, dst):
    cameras = read(root / "opencv_cameras.json")
    ids = cameras["fold_8_kmeans_16_input"]
    if (
        len(ids) != 16
        or len(set(ids)) != 16
        or any(
            type(i) is not int or not 0 <= i < len(cameras["frames"]) or i % 8 == 0
            for i in ids
        )
    ):
        raise ValueError("Expected 16 distinct training views")
    (dst / "images").mkdir()
    frames = []
    for j, i in enumerate(ids):
        frame = cameras["frames"][i]
        p = (root / frame["file_path"]).resolve()
        if not p.is_relative_to(root.resolve()):
            raise ValueError("Invalid posed image path")
        name = f"images/input-{j:02d}" + p.suffix
        shutil.copyfile(p, dst / name)
        frames.append(
            dict(
                file_path=name,
                **{k: frame[k] for k in ("w", "h", "fx", "fy", "cx", "cy", "w2c")},
            )
        )
    save(dst / "cameras.json", dict(frames=frames))


def visible(task):
    from training import names

    kind = SPEC[task][2]
    dev = HOME / "dev"
    for scene in split(task, "dev"):
        prefix = Path("/dev-data") / scene
        if kind == "static":
            raw = dev / "static" / scene
            yield (static_input(raw, names(raw)), prefix)
            if task == "fastgs-rendering":
                yield (
                    dev / "fastgs" / scene / "model.ply",
                    Path("/checkpoints") / scene / "model.ply",
                )
            if task == "scaffold-rendering":
                yield (dev / "scaffold" / scene, Path("/checkpoints") / scene)
        elif kind == "dynamic":
            raw = dev / scene
            safe = dynamic_input(raw / "memmap")
            dest = HOME / "prepared/dev/config" / scene
            with build_once(dest) as tmp:
                if tmp:
                    config = (
                        (raw / "config.toml")
                        .read_text()
                        .replace("/inputs/", str(prefix) + "/")
                    )
                    (tmp / "config.toml").write_text(config)
            yield (safe, prefix / "memmap")
            yield (dest / "config.toml", prefix / "config.toml")
            for f in (
                ["init.pt"]
                if task == "freetimegs-training"
                else ["gaussians.pt", "color_correctors.pt"]
            ):
                yield (raw / f, prefix / f)
        else:
            dest = HOME / "prepared/dev/posed" / scene
            with build_once(dest) as tmp:
                if tmp:
                    posed(dev / "posed" / scene, tmp)
            yield (dest, prefix)


def development_env(task, uuid):
    from static_eval import anchor_paths, perf_paths
    from training import EXT, dynamic_paths

    method, _, _, base = TASKS[task]
    rt = python_root(task)
    env = environment(uuid, 0)
    env.update(
        RSI_DEV_TASK=task,
        PATH=f"{rt}/bin:{env['PATH']}",
        HOME="/agent-home",
        PYTHONPATH="/work/src",
    )
    ro = direct([rt, WEIGHTS])
    ro += [(base if base.is_dir() else base.parent, "/baseline")]
    if method in ("fastgs", "render"):
        ext = (
            TORCH
            / "extensions"
            / ("fastgs-train" if method == "fastgs" else "fastgs-render")
        )
        # Local profiling can use the prebuilt extension in this second read-only checkout.
        clone = (
            HOME
            / "prepared/dev"
            / ("train-source" if method == "fastgs" else "render-source")
        )
        with build_once(clone) as tmp:
            if tmp:
                shutil.copytree(base, tmp, dirs_exist_ok=True)
                shutil.copytree(ext, tmp, dirs_exist_ok=True)
        ro.append((clone, "/compiled"))
        env["PYTHONPATH"] = f"/work/src:/compiled/{EXT}:/compiled:{TORCH}/native"
    elif method == "balanced":
        env.update(
            PYTHONPATH=perf_paths("/work/src/src"),
            VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json",
        )
    elif method == "scaffold":
        env["PYTHONPATH"] = f"/work/src:/baseline:{anchor_paths()}"
    elif rt == RUNTIME:
        paths = dynamic_paths()
        ro.extend(direct([paths[0]]))
        env.update(
            PYTHONPATH=os.pathsep.join(map(str, ["/work/src", *paths])),
            FTGS_BALANCED_SAMPLER="1",
            FTGS_TAIL_AVERAGE="1",
            FTGSPP_SEED="0",
            FTGS_PRUNING_SEED="0",
            FTGS_RECOVERY_STEPS="10000",
            FTGSPP_VARIANT="fastgs",
        )
    else:
        ro += [
            (HOME / "runtime/ff-support", "/ff-support"),
            (HOME / "shared/ttt-model/dl3dv_full.pt", "/checkpoints/dl3dv_full.pt"),
            (
                depth_checkpoint(),
                "/baseline/upstream/depth_anything_v2/depth_anything_vits.pth",
            ),
        ]
        env["PYTHONPATH"] = "/baseline/upstream:/ff-support"
    return ro + list(visible(task)), env
