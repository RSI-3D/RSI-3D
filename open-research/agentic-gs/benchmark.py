"""Fit and measure a reproducible subset of the 13 scenes, or tabulate archived results."""

from argparse import ArgumentParser
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess
import tempfile
import sys

from agentic_gs import ROOT, dump, sha
from profiles import COMPACT, COMPACT_RATES, POSE_FREE, UNPOSED, PROFILES, RATES, TRIAL, canonical_profile, expand_profiles

REF = ROOT / "reference"
SCENES = json.loads((REF / "scenes.json").read_text())
METRICS = ("psnr", "ssim", "lpips")
FIELDS = (
    "profile",
    "trial",
    "seed",
    "scene",
    "views",
    "target_bytes",
    "model_bytes",
    "seconds",
    "on_time",
    "export_s",
    "fit_and_export_s",
    "psnr",
    "ssim",
    "lpips",
    "ms_per_frame",
    "fps",
    "gaussians",
    "identical_rgb",
    "sweeps",
    "decoder",
)


def archived():
    result = []
    for name in ("reconstruction", "compression"):
        with (REF / (name + ".csv")).open() as f:
            for d in csv.DictReader(f):
                row = {
                    k: (
                        v
                        if k in ("profile", "scene")
                        else float(v)
                        if k in (*METRICS, "seconds", "ms_per_frame", "fps")
                        else int(v)
                    )
                    for k, v in d.items()
                }
                if row["profile"] in PROFILES:
                    row["on_time"] = row["seconds"] <= float(row["profile"][:-1])
                    row["sweeps"] = 3
                result.append(row)
    return result


def areas(rows):
    """Exact normalized trapezoids in log2 bytes with no extrapolation or hull."""
    knots = {}
    for r in rows:
        knots.setdefault(r["model_bytes"], r)
    order = sorted(knots)
    if not order or order[0] > 500000 or order[-1] < 8000000:
        return None
    keys = [k for k in METRICS if all(k in r for r in rows)]
    total = dict.fromkeys(keys, 0.0)
    for i, j in zip(order, order[1:]):
        lo, hi = max(i, 500000), min(j, 8000000)
        if lo >= hi:
            continue
        if j > 2 * i:
            return None
        span = math.log2(j / i)
        mid = (math.log2(lo / i) + math.log2(hi / i)) / (2 * span)
        for k in keys:
            total[k] += ((1 - mid) * knots[i][k] + mid * knots[j][k]) * math.log2(hi / lo) / 4
    return total


def speed_score(d):
    return (
        10 * (d["psnr"] - 27)
        + 250 * (d["ssim"] - 0.83)
        + 250 * (0.23 - d["lpips"])
        + 0.8 * math.log2(d["fps"] / 1000)
        + 0.2 * math.log2(1e6 / d["gaussians"])
    )


def rd_summary(rows):
    anchors = {r["scene"]: r for r in archived() if r["profile"] == "1s"}
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r["scene"]].append(r)
    curves = {s: areas(group) for s, group in by_scene.items()}
    incomplete = [s for s, c in curves.items() if not c]
    if incomplete:
        return {"insufficient_coverage": incomplete, "score": None}
    avg = {
        k: fmean(v[k] for v in curves.values()) for k in METRICS if all(k in c for c in curves.values())
    }
    score = None
    if "lpips" in avg:
        weights = dict(psnr=10, ssim=125, lpips=-50)
        score = 100 + sum(
            w * (avg[k] - fmean(anchors[s][k] for s in curves)) for k, w in weights.items()
        )
    return {"scene_areas": curves, "mean_area": avg, "score": score}


def summarize(rows):
    groups = defaultdict(list)
    compressed = []
    for row in rows:
        target = row.get("target_bytes")
        key = row["profile"]
        if target:
            key += "-" + str(target)
            compressed.append(row)
        groups[key].append(row)
    result = {}
    for key, group in groups.items():
        entry = dict(scenes=len(group), views=sum(r["views"] for r in group))
        for name in (
            *METRICS,
            "ms_per_frame",
            "model_bytes",
            "seconds",
            "export_s",
            "fit_and_export_s",
        ):
            if all(name in r for r in group):
                entry[name] = fmean(r[name] for r in group)
        if "ms_per_frame" in entry:
            entry["fps"] = 1000 / entry["ms_per_frame"]
        if key in PROFILES:
            entry["gaussians"] = fmean(r["gaussians"] for r in group)
            entry["max_seconds"] = max(r["seconds"] for r in group)
            entry["over_budget"] = [r["scene"] for r in group if not r["on_time"]]
            valid = (
                not entry["over_budget"]
                and "lpips" in entry
                and all(r["sweeps"] == 3 and r.get("identical_rgb") is not False for r in group)
            )
            entry["score"] = speed_score(entry) if valid else None
        result[key] = entry
    if compressed:
        result["rd"] = rd_summary(compressed)
    return result


def validate_input(scene, row, poses):
    expected = SCENES[scene]
    for k in ("train_views", "held_views", "initial_points", "cloud_sha256", "resolution"):
        if row[k] != expected[k]:
            raise ValueError(
                f"{scene} differs from the published inputs ({k}). Check the data version."
            )
    if [p["name"] for p in poses] != expected["holdout"]:
        raise ValueError(f"Incorrect held-out views for {scene}")


def cli(*cmd):
    subprocess.run([sys.executable, "-B", ROOT / "agentic_gs.py", *map(str, cmd)], check=True)


def fit_rates(args, scene, rates):
    """Publish the missing rates of one scene only after the shared fit succeeds."""
    if args.summarize_only:
        return
    folder = args.out / scene
    missing = [v for v in rates if not (folder / f"light-{v}").exists()]
    if not missing:
        return
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        group = Path(tmp) / "group"
        cli("compress", "--rates", *missing, "--scene", args.data / SCENES[scene]["path"],
            "--seed", args.seed, "--out", group)
        for v in missing:
            item = group / f"light-{v}"
            item.rename(folder / item.name)


def measure(args, scene, profile, target):
    suffix = f"light-{target}" if target else profile
    run = args.out / scene / suffix
    fit, metrics = run / "fit.json", run / "metrics.json"
    source = args.data / SCENES[scene]["path"] if args.data else None
    if not fit.exists() and not args.summarize_only:
        mode = ("compress", "--bytes", target) if target else ("train", "--profile", profile)
        cli(*mode, "--scene", source, "--seed", args.seed, "--out", run)
    row = json.loads(fit.read_text())
    row["profile"] = canonical_profile(row["profile"])
    if (
        row["profile"],
        row["trial"],
        row["seed"],
        row["scene"],
        row["all_views"],
        row.get("target_bytes"),
    ) != (profile, TRIAL[profile], args.seed, scene, False, target):
        raise ValueError(f"Incompatible run in {run}. Choose a fresh output directory.")
    poses = json.loads((run / "cameras.json").read_text())
    validate_input(scene, row, poses)
    files = {p.name: p for p in (run / "model").iterdir()}
    if (
        set(files) != set(row["hashes"])
        or sum(f.stat().st_size for f in files.values()) != row["model_bytes"]
        or any(sha(f) != row["hashes"][n] for n, f in files.items())
        or (target and (row["model_bytes"] <= 0 or
                        row.get("margin_bytes") != target - row["model_bytes"]))
    ):
        raise ValueError(f"Incorrect payload in {run}")

    def matching(m):
        return (
            canonical_profile(m.get("profile")) == profile
            and len(m.get("sweep_ms", [])) == (1 if args.quick else 3)
            and ("lpips" in m) == (not args.no_lpips)
            and m["views"] == row["held_views"]
            and list(m["per_view"]) == SCENES[scene]["holdout"]
            and m.get("model_hashes") == row["hashes"]
        )

    m = json.loads(metrics.read_text()) if metrics.exists() else {}
    if not matching(m) and not args.summarize_only:
        flags = (["--quick"] if args.quick else []) + ([] if args.no_lpips else ["--lpips"])
        cli("evaluate", "--model", run, "--scene", source, *flags)
        m = json.loads(metrics.read_text())
    if not matching(m):
        raise ValueError(f"Missing or incompatible evaluation at {run}. Check metric options.")
    row.update(m, profile=profile, sweeps=len(m["sweep_ms"]))
    return {k: row[k] for k in FIELDS if k in row}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="root of mip_nerf360, tandt and db")
    p.add_argument("--out", type=Path, help="run root, resumed when settings match")
    p.add_argument(
        "--profiles", nargs="+", type=canonical_profile, choices=(*TRIAL, "fast", "compact", "pose-free", *UNPOSED),
        default=list(TRIAL), help="fast selects 0.5s, 1s and 10s. light selects Solo17. pose-free and compact start from RGB."
    )
    p.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    p.add_argument(
        "--rates",
        type=int,
        nargs="+",
        choices=RATES,
        default=None,
        help="Target bytes (default all 11 Light rates or 5 Compact rates)",
    )
    seed_choice = p.add_mutually_exclusive_group()
    seed_choice.add_argument("--seed", type=int)
    seed_choice.add_argument("--four-seeds", action="store_true", help="Unposed replay on 42, 0, 1 and 2")
    p.add_argument("--quick", action="store_true", help="one sweep instead of three")
    p.add_argument("--no-lpips", action="store_true", help="skip LPIPS and composite scores")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--summarize-only", action="store_true", help="recheck complete local runs without a GPU"
    )
    mode.add_argument(
        "--reference", action="store_true", help="print archived results without training"
    )
    mode.add_argument("--check-inputs", action="store_true", help="check published scene inputs on CPU")
    a = p.parse_args()
    families = {"compact": COMPACT, "pose-free": POSE_FREE}
    a.profiles = [x for n in a.profiles for x in families.get(n, expand_profiles([n]))]
    compact = any(k in COMPACT for k in a.profiles)
    native = any(k in POSE_FREE for k in a.profiles)
    if compact and not all(k in COMPACT for k in a.profiles):
        p.error("Run Compact separately from other profiles")
    if native and (any(k not in POSE_FREE for k in a.profiles) or a.rates):
        p.error("Run Pose-Free separately without --rates")
    if a.four_seeds and not (compact or native):
        p.error("--four-seeds applies only to Pose-Free and Compact")
    if a.seed is None:
        a.seed = 0
        if a.reference and (compact or native):
            a.four_seeds = True
    if a.rates is None:
        a.rates = COMPACT_RATES if compact else RATES
    for items in (a.profiles, a.scenes, a.rates):
        if len(set(items)) != len(items):
            p.error("Each profile, scene and target may appear only once")
    if native:
        from pose_benchmark import run

        return run(a, SCENES, p)
    if compact:
        from compact_benchmark import run

        return run(a, SCENES, p)
    if a.check_inputs:
        from agentic_gs import inspect_input

        if not a.data:
            p.error("--check-inputs needs --data")
        for scene in a.scenes:
            record, poses = inspect_input(a.data / SCENES[scene]["path"])
            validate_input(scene, record, poses)
            print(
                scene,
                record["train_views"],
                "training views,",
                record["held_views"],
                "held out,",
                record["initial_points"],
                "initial points",
            )
        return
    if a.reference:
        if a.seed != 0 or a.quick or a.no_lpips or a.out or a.data:
            p.error("Archived results use seed 0 and full evaluation. Omit data and output paths.")
        rows = [
            r
            for r in archived()
            if r["profile"] in a.profiles
            and r["scene"] in a.scenes
            and (r["profile"] != "light" or r["target_bytes"] in a.rates)
        ]
        print(json.dumps(summarize(rows), indent=2))
        return
    if not a.out or not (a.data or a.summarize_only):
        p.error("Provide --out and either --data or --summarize-only")
    rows = []
    for scene in a.scenes:
        for profile in a.profiles:
            if profile == "light":
                fit_rates(a, scene, a.rates)
            for rate in a.rates if profile == "light" else [None]:
                rows.append(measure(a, scene, profile, rate))
    stats = summarize(rows)
    with (a.out / "results.csv").open("w") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    dump(a.out / "summary.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
