"""Re-render a saved run through its raw payload and verify each RGB8 hash."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from profiles import canonical_profile, check_codec


def verify(run, temp):
    fit = json.loads((run / "fit.json").read_text())
    kind = canonical_profile(fit["profile"])
    check_codec(kind, fit.get("trial"))
    metrics = json.loads((run / "metrics.json").read_text())
    if not metrics.get("per_view"):
        raise ValueError("Evaluate this run first")
    with tempfile.TemporaryDirectory(dir=temp) as tmp:
        work = Path(tmp)
        poses = work / "poses.json"
        shutil.copyfile(run / "cameras.json", poses)
        if kind == "light":
            raw = work / "scene.bin"
            shutil.copyfile(run / "model/scene.bin", raw)
            if raw.stat().st_size != fit["model_bytes"]:
                raise ValueError("Compressed file size mismatch")
            profile = []
        else:
            raw = work / "model"
            shutil.copytree(run / "model", raw)
            profile = ["--profile", fit["profile"]]
        frames = work / "frames"
        subprocess.run(
            [
                sys.executable,
                "-B",
                ROOT / "agentic_gs.py",
                "render",
                "--model",
                raw,
                *profile,
                "--cameras",
                poses,
                "--out",
                frames,
            ],
            check=True,
            cwd=work,
        )
        expected = metrics["per_view"]
        if len(list(frames.glob("*.png"))) != len(expected):
            raise ValueError(f"Incomplete output for {run}")
        for name, record in expected.items():
            with Image.open(frames / (Path(name).stem + ".png")) as im:
                rgb = np.asarray(im.convert("RGB")).transpose(2, 0, 1)
            if hashlib.sha256(rgb.tobytes()).hexdigest() != record["rgb_sha256"]:
                raise ValueError(f"RGB mismatch at {run}, {name}")
    print(f"{run} matched all {len(expected)} views from the standalone payload.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+", help="evaluated run directories")
    p.add_argument(
        "--temp", type=Path, help="use a filesystem with room for the payload and rendered PNGs"
    )
    args = p.parse_args()
    for run in args.runs:
        verify(run, args.temp)


if __name__ == "__main__":
    main()
