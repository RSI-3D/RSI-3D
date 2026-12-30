"""Build a frozen release variant and reduce its per-scene measurements."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace


def evaluate(request):
    params = request["parameters"]
    profile = params["profile"]
    if profile not in {"0.5s", "1s", "10s", "light"}:
        raise ValueError("Unknown Agentic GS profile")
    root = Path("/out/runtime")
    shutil.copytree("/support", root)
    shutil.copytree("/src", root / "variants" / profile)
    subprocess.run(
        [
            sys.executable,
            "-B",
            root / "build.py",
            "--only",
            profile,
            "--arch",
            params["arch"],
        ],
        check=True,
    )
    sys.path.insert(0, str(root))
    import benchmark as gs

    args = SimpleNamespace(
        out=Path("/out/fits"),
        data=Path(os.environ["RSI_DATA"]),
        seed=request["seed"],
        summarize_only=False,
        quick=False,
        no_lpips=False,
    )
    measurements = []
    scenes = {}
    for scene in request["scenes"]:
        rates = gs.RATES if profile == "light" else [None]
        rows = []
        if profile == "light":
            gs.fit_rates(args, scene, rates)
        for target in rates:
            row = gs.measure(args, scene, profile, target)
            rows.append(row)
        # Retain shared outputs until the last file is measured.
        shutil.rmtree(args.out / scene)
        measurements.extend(rows)
        if profile == "light":
            area = gs.areas(rows)
            scenes[scene] = {
                "coverage": int(bool(area)),
                "rates": len(rows),
                **(area or {}),
            }
        else:
            row = rows[0]
            scenes[scene] = {
                key: row[key]
                for key in (
                    "seconds",
                    "psnr",
                    "ssim",
                    "lpips",
                    "ms_per_frame",
                    "gaussians",
                )
            }
            scenes[scene]["stable_rgb"] = int(
                row["sweeps"] == 3 and row.get("identical_rgb") is not False
            )
    summary = gs.summarize(measurements)
    if profile == "light":
        rd = summary["rd"]
        if rd["score"] is None:
            raise ValueError(
                "Incomplete rate coverage for " + str(rd.get("insufficient_coverage"))
            )
        metrics = {"rd_score": rd["score"], **rd["mean_area"]}
    else:
        fit = summary[profile]
        metrics = {
            k: fit[k] for k in ("psnr", "ssim", "lpips", "fps", "gaussians", "seconds")
        }
        # Keep a measured score for failed deadlines. Host constraints exclude these.
        metrics["score"] = gs.speed_score(fit)
    return {"metrics": metrics, "scenes": scenes}


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(evaluate(request), allow_nan=False))
