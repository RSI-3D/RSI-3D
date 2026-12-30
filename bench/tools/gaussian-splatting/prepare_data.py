"""Prepare trusted, train-only views or validate a private split. No agent or model call."""

import argparse
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "harness" / HERE.name))
from assets import require_assets
from runtime import HOME, TORCH, read
from suite import SPEC, split


def validate(tasks):
    folder = HOME / "test"

    def require_file(p):
        if (
            not p.is_file()
            or not p.stat().st_size
            or not p.resolve().is_relative_to(folder)
        ):
            raise ValueError(f"Missing or unsafe Test input {p}")

    for task in tasks:
        scenes = split(task, "test")
        kind = SPEC[task][2]
        for name in scenes:
            if kind == "static":
                r = folder / "static" / name
                for file in (
                    "images.bin",
                    "cameras.bin",
                    "points3D.bin",
                    "points3D.ply",
                ):
                    require_file(r / "sparse/0" / file)
                if not (r / "images").is_dir():
                    raise ValueError(f"No images in {name}")
                if task == "perf-gs-quality":
                    size = read(folder / "split.json").get("sizes", {}).get(name)
                    if (
                        not size
                        or len(size) != 2
                        or not all(type(x) is int and x > 0 for x in size)
                    ):
                        raise ValueError(
                            "Provide the PERF-GS output dimensions under sizes in split.json"
                        )
                if task == "scaffold-rendering":
                    checkpoint = folder / "scaffold" / name
                    require_file(checkpoint / "cfg_args")
                    require_file(
                        checkpoint / "point_cloud/iteration_30000/point_cloud.ply"
                    )
                if task == "fastgs-rendering":
                    for seed in range(5):
                        require_file(
                            folder / "fastgs" / name / f"seed-{seed}/model.ply"
                        )
            elif kind == "dynamic":
                p = folder / name
                for file in (
                    "config.toml",
                    "memmap/_tensordict/meta.json",
                    "memmap/_tensordict/rgb.memmap",
                ):
                    require_file(p / file)
                if not re.search(
                    r'(?m)^memmap_path\s*=\s*"/inputs/memmap"',
                    (p / "config.toml").read_text(),
                ):
                    raise ValueError(
                        "The dynamic config must use /inputs/memmap in the sandbox"
                    )
                for f in (
                    ("init.pt",)
                    if task == "freetimegs-training"
                    else ("gaussians.pt", "color_correctors.pt")
                ):
                    require_file(p / f)
            else:
                p = folder / "posed" / name
                require_file(p / "opencv_cameras.json")
                cam = read(p / "opencv_cameras.json")
                ids = cam["fold_8_kmeans_16_input"]
                if (
                    len(ids) != 16
                    or len(set(ids)) != 16
                    or any(
                        type(i) is not int
                        or i % 8 == 0
                        or not 0 <= i < len(cam["frames"])
                        for i in ids
                    )
                ):
                    raise ValueError(f"Invalid views in {name}")
                for index, row in enumerate(cam["frames"]):
                    if index in ids or index % 8 == 0:
                        require_file(p / row["file_path"])
        print(f"Test inputs  {task}  {len(scenes)} scenes")


def main():
    from cli import selector

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=selector, default="all")
    parser.add_argument("--validate-test", action="store_true")
    args = parser.parse_args()
    if args.validate_test:
        return validate(args.tasks)
    os.environ["RSI_SPLIT"] = "dev"
    require_assets(args.tasks)
    exe = TORCH / "bin/python"
    if Path(sys.executable).resolve() != exe.resolve():
        os.execv(
            str(exe), [str(exe), "-IBu", str(Path(__file__).resolve()), *sys.argv[1:]]
        )
    from dev_data import visible
    from scene_inputs import static_views
    from static_eval import perf_training_input, prepare_data
    from training import names

    done = set()
    for task in args.tasks:
        family = SPEC[task][2]
        if family not in done:
            list(visible(task))
            done.add(family)
            print(f"Prepared  {family}", flush=True)
        if family == "static" and (task == "perf-gs-quality" or "checked" not in done):
            for scene, expected in zip(
                split(task, "dev"), [(272, 39), (161, 24), (219, 32)]
            ):
                raw = HOME / "dev/static" / scene
                counts = tuple(map(len, static_views(names(raw))))
                if counts != expected:
                    raise ValueError(f"Unexpected split for {scene}")
                print(f"{scene}  {counts[0]} training views  {counts[1]} targets")
                if task == "perf-gs-quality":
                    perf_training_input(raw, prepare_data(scene, "", True))
            done.add("checked")


if __name__ == "__main__":
    main()
