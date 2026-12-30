"""Train compatible local Dev PLYs from authorized static scenes, using the frozen training baseline."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "harness" / HERE.name))
from runtime import INPUTS, HOME, digest
from track_paths import LAUNCHER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=INPUTS,
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--scene", choices=["room", "garden", "truck"])
    a = parser.parse_args()
    HOME.mkdir(parents=True, exist_ok=True)
    for scene in [a.scene] if a.scene else ["room", "garden", "truck"]:
        dest = a.inputs.expanduser().resolve() / "fastgs" / scene / "model.ply"
        if dest.is_file() and dest.stat().st_size > 0:
            print("Keeping existing checkpoint", dest)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=HOME) as td:
            run = Path(td) / "run"
            subprocess.run(
                [
                    LAUNCHER,
                    "smoke",
                    "fastgs-training",
                    "--scene",
                    scene,
                    "--gpu",
                    str(a.gpu),
                    "--keep",
                    "--out",
                    run,
                ],
                check=True,
            )
            row = json.loads((run / "seed-0/result.json").read_text())["rows"][0]
            files = list(
                (run / "seed-0").glob(
                    f"trial-*/measurement/{scene}/model/point_cloud/iteration_*/point_cloud.ply"
                )
            )
            matches = [f for f in files if digest(f) == row["sha256"]]
            if row["scene"] != scene or not matches:
                raise ValueError("No verified export found")
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                copy = Path(tmp) / "model.ply"
                shutil.copyfile(matches[0], copy)
                os.link(copy, dest)
            print("Locally generated", scene, row["sha256"])


if __name__ == "__main__":
    main()
