"""CPU reference summaries and resumable fresh fits for the independent RGB pipelines."""

from collections import defaultdict
import csv
import itertools
import json
import math
import os
from pathlib import Path
from statistics import fmean, harmonic_mean, stdev
import subprocess
import sys

from agentic_gs import ROOT, dump, sha
from profiles import COMPACT, COMPACT_RATES, COMPACT_SEEDS

REF = ROOT / "reference"
FIELDS = ("psnr", "ssim", "lpips", "file_s", "first_s")


def summary(records, scene_names, seeds):
    """Report all observations, including late files. Check each seed separately."""
    groups = defaultdict(list)
    index = set()
    for r in records:
        profile, target, scene, seed = r["profile"], int(r["target_bytes"]), r["scene"], int(r["seed"])
        key = (profile, target, seed, scene)
        if key in index or scene not in scene_names or seed not in seeds:
            raise ValueError(f"Duplicate or unexpected case {key}")
        index.add(key)
        if int(r["trial"]) != COMPACT[profile] or target not in COMPACT_RATES:
            raise ValueError(f"Incorrect Compact operating point {key}")
        if not all(math.isfinite(float(r[k])) for k in (*FIELDS, "fps") if r.get(k) is not None):
            raise ValueError(f"Non-finite measurement {key}")
        groups[profile, target].append(r)
    result = []
    for (profile, cap), group in groups.items():
        limit = float(profile[8:-1])
        means = []
        valid = 0
        evaluated = len(scene_names) == 13 or limit != 0.5
        for seed in seeds:
            batch = [r for r in group if int(r["seed"]) == seed]
            if len(batch) != len(scene_names):
                raise ValueError(f"Incomplete scene set for {profile}, {cap} bytes, seed {seed}")
            seconds = [float(r["file_s"]) for r in batch]
            in_time = (fmean(seconds) if limit == 0.5 else max(seconds)) <= limit
            other = all(cap * 7 // 8 <= int(r["model_bytes"]) <= cap and float(r["fps"]) >= 1000
                        and float(r["file_s"]) > 0 for r in batch)
            valid += int(in_time and other)
            means.append({k: fmean(float(r[k]) for r in batch) for k in FIELDS
                          if all(r.get(k) is not None for r in group)})
        row = dict(profile=profile, trial=COMPACT[profile], target_bytes=cap,
                   scenes=len(scene_names), seeds=len(seeds), files=len(group),
                   attempts=sum(int(r.get("attempts", 1)) for r in group),
                   mean_MB=fmean(int(r["model_bytes"]) for r in group) / 1e6,
                   fps=harmonic_mean(float(r["fps"]) for r in group),
                   max_file_s=max(float(r["file_s"]) for r in group),
                   seeds_in_limits=valid if evaluated else None)
        for k in means[0]:
            values = [m[k] for m in means]
            row[k] = fmean(values)
            row[k + "_seed_sd"] = stdev(values) if len(values) > 1 else None
        result.append(row)
    return result


def read_archive():
    with (REF / "compact.csv").open() as f:
        return list(csv.DictReader(f))


def measure(args, profile, scene, seed, cap, meta):
    run = args.out / profile / f"seed-{seed}" / scene / str(cap)
    root = args.data / meta["path"] if args.data else None
    fit, metrics = run / "fit.json", run / "metrics.json"

    def cli(*cmd):
        env = dict(os.environ, PYTHONHASHSEED=str(seed))
        subprocess.run([sys.executable, "-B", ROOT / "agentic_gs.py", *map(str, cmd)], env=env, check=True)

    if not fit.is_file() and not args.summarize_only:
        cli("compact", "--scene", root, "--seconds", profile[8:-1], "--bytes", cap,
            "--seed", seed, "--out", run)
    record = json.loads(fit.read_text())
    if (record["profile"], record["trial"], record["seed"], record["target_bytes"],
        record["all_views"], record["train_views"], record["held_views"]) != (
            profile, COMPACT[profile], seed, cap, False, meta["train_views"], meta["held_views"]):
        raise ValueError(f"Fit does not match request in {run}")
    cameras = json.loads((run / "cameras.json").read_text())
    if [p["name"] for p in cameras] != meta["holdout"]:
        raise ValueError(f"Unexpected evaluation split in {run}")
    blob = run / "model" / "scene.bin"
    if sha(blob) != record["hashes"]["scene.bin"] or blob.stat().st_size != record["model_bytes"]:
        raise ValueError(f"Model changed in {run}")
    if not metrics.is_file() and not args.summarize_only:
        cli("evaluate", "--scene", root, "--model", run, *([] if args.no_lpips else ["--lpips"]))
    m = json.loads(metrics.read_text())
    if (m["model_hashes"] != record["hashes"] or len(m["sweep_ms"]) != 3 or not m["identical_rgb"]
            or not m["first_frame_matches"] or set(m["per_view"]) != set(meta["holdout"])
            or ("lpips" not in m and not args.no_lpips)):
        raise ValueError(f"Incomplete or mismatched replay in {run}")
    return dict(profile=profile, trial=record["trial"], scene=scene, seed=seed, target_bytes=cap,
                model_bytes=record["model_bytes"], file_s=record["file_s"], first_s=record["first_s"],
                psnr=m["psnr"], ssim=m["ssim"], lpips=m.get("lpips"), fps=m["fps"])


def run(args, scenes, parser):
    if args.quick or args.check_inputs:
        parser.error("Compact uses all three sweeps and checks the image split while fitting")
    seeds = list(COMPACT_SEEDS) if args.four_seeds else [args.seed]
    if any(t not in COMPACT_RATES for t in args.rates):
        parser.error("Compact supports 500000, 1000000, 2000000, 4000000 and 8000000 bytes")
    wanted = list(itertools.product(args.profiles, args.rates, seeds, args.scenes))
    if args.reference:
        if args.data or args.out or args.no_lpips or args.seed not in COMPACT_SEEDS:
            parser.error("For archived Compact results select seed 42, 0, 1 or 2, or --four-seeds")
        indexed = {(r["profile"], int(r["target_bytes"]), int(r["seed"]), r["scene"]): r
                   for r in read_archive()}
        records = [indexed[k] for k in wanted]
    else:
        if not args.out or not (args.data or args.summarize_only):
            parser.error("Compact requires --out with --data or --summarize-only")
        records = [measure(args, p, scene, z, b, scenes[scene]) for p, b, z, scene in wanted]
    values = summary(records, args.scenes, seeds)
    if not args.reference:
        dump(args.out / "compact-summary.json", values)
        with (args.out / "compact.csv").open("w", newline="") as stream:
            w = csv.DictWriter(stream, list(records[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    print(json.dumps(values, indent=2, allow_nan=False))
