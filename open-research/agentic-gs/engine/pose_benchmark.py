"""Measure native Pose-Free packages and summarize the published scene data."""

import csv
import itertools
import json
import math
import os
from statistics import fmean, harmonic_mean
import subprocess
import sys

from agentic_gs import ROOT, dump, sha
from profiles import POSE_FREE, COMPACT_SEEDS

ARCHIVE = ROOT / "reference/pose-free.csv"


def summary(records, profiles, scenes, seeds):
    wanted = set(itertools.product(profiles, seeds, scenes))
    for r in records:
        name = r["profile"]
        key = name, int(r["seed"]), r["scene"]
        if key not in wanted or int(r["trial"]) != POSE_FREE[name]:
            raise ValueError(f"Duplicate or unexpected case {key}")
        wanted.remove(key)
        meta = scenes[r["scene"]]
        if (int(r["train_views"]) != meta["train_views"] or int(r["views"]) != meta["held_views"]
                or int(r["registered"]) != meta["train_views"] + meta["held_views"]):
            raise ValueError(f"Inconsistent view counts for {key}")
        if (not 0 < float(r["camera_s"]) <= float(r["seconds"]) or float(r["fps"]) <= 0
                or int(r["model_bytes"]) <= 0 or int(r["gaussians"]) <= 0
                or any(not math.isfinite(float(r[k])) for k in
                       ("psnr", "ssim", "lpips", "fps", "seconds") if r.get(k) is not None)):
            raise ValueError(f"Invalid measurement for {key}")
    if wanted:
        raise ValueError(f"Missing measurements for {sorted(wanted)}")
    result = []
    for name in profiles:
        rows = [r for r in records if r["profile"] == name]
        budget = int(name.removeprefix("pose-free-")[:-1])
        row = dict(profile=name, trial=POSE_FREE[name], scenes=len(scenes), fits=len(rows),
                   on_time=sum(float(r["seconds"]) <= budget for r in rows),
                   mean_MB=fmean(int(r["model_bytes"]) for r in rows) / 1e6,
                   fps=harmonic_mean(float(r["fps"]) for r in rows))
        for k in ("camera_s", "seconds", "psnr", "ssim", "lpips"):
            if all(r.get(k) is not None for r in rows):
                row[k] = fmean(float(r[k]) for r in rows)
        result.append(row)
    return result


def measure(args, name, seed, scene, meta):
    out = args.out / name / f"seed-{seed}" / scene
    root = args.data / meta["path"] if args.data else None
    fit, metrics = out / "fit.json", out / "metrics.json"

    def cli(*cmd):
        env = dict(os.environ, PYTHONHASHSEED=str(seed))
        subprocess.run([sys.executable, "-B", ROOT / "agentic_gs.py", *map(str, cmd)], env=env, check=True)

    if not fit.is_file() and not args.summarize_only:
        cli("pose-free", "--scene", root, "--seconds", name.removeprefix("pose-free-")[:-1],
            "--seed", seed, "--out", out)
    r = json.loads(fit.read_text())
    if (r["profile"], r["trial"], r["seed"], r["all_views"], r["held_views"]) != (
            name, POSE_FREE[name], seed, False, meta["held_views"]):
        raise ValueError(f"Fit does not match request in {out}")
    cameras = json.loads((out / "cameras.json").read_text())
    if [p["name"] for p in cameras] != meta["holdout"]:
        raise ValueError(f"Unexpected evaluation split in {out}")
    parts = [out / "model" / k for k in ("manifest.json", "data.bin")]
    if ({f.name: sha(f) for f in parts} != r["hashes"]
            or sum(f.stat().st_size for f in parts) != r["model_bytes"]):
        raise ValueError(f"Model changed in {out}")
    if not metrics.is_file() and not args.summarize_only:
        cli("evaluate", "--scene", root, "--model", out, *([] if args.no_lpips else ["--lpips"]))
    m = json.loads(metrics.read_text())
    if (m["profile"] != name or m["model_hashes"] != r["hashes"] or len(m["sweep_ms"]) != 3
            or not m["identical_rgb"] or not m["first_frame_matches"]
            or set(m["per_view"]) != set(meta["holdout"]) or ("lpips" not in m and not args.no_lpips)):
        raise ValueError(f"Incomplete or mismatched render in {out}")
    return dict(profile=name, trial=r["trial"], seed=seed, scene=scene, registered=r["registered"],
                train_views=r["train_views"], views=m["views"], camera_s=r["camera_s"],
                seconds=r["seconds"], on_time=r["on_time"], model_bytes=r["model_bytes"],
                gaussians=r["gaussians"], psnr=m["psnr"], ssim=m["ssim"], lpips=m.get("lpips"),
                fps=m["fps"], input_sha256=r["input_sha256"],
                model_descriptor_sha256=r["hashes"]["manifest.json"])


def run(args, scenes, parser):
    if args.quick or args.check_inputs:
        parser.error("Pose-Free uses three render sweeps and checks the split while fitting")
    seeds = COMPACT_SEEDS if args.four_seeds else [args.seed]
    selected = {k: scenes[k] for k in args.scenes}
    if args.reference:
        if args.data or args.out or args.no_lpips or args.seed not in COMPACT_SEEDS:
            parser.error("Archived measurements use seeds 42, 0, 1 and 2. Omit data and output paths.")
        with ARCHIVE.open() as f:
            records = [r for r in csv.DictReader(f) if r["profile"] in args.profiles
                       and r["scene"] in selected and int(r["seed"]) in seeds]
    else:
        if not args.out or not (args.data or args.summarize_only):
            parser.error("Pose-Free requires --out with --data or --summarize-only")
        records = [measure(args, p, z, s, selected[s])
                   for p, z, s in itertools.product(args.profiles, seeds, selected)]
    values = summary(records, args.profiles, selected, seeds)
    if not args.reference:
        dump(args.out / "pose-free-summary.json", values)
        with (args.out / "pose-free.csv").open("w", newline="") as stream:
            w = csv.DictWriter(stream, list(records[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    print(json.dumps(values, indent=2, allow_nan=False))
