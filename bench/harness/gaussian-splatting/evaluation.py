"""Machine-local references and judge-owned evaluation of an immutable overlay."""

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean, stdev

from assets import identity
from baseline_stats import statistics_for
from cpu_plan import timed_cores
from feedback import effect, projected_quality
from measure import measure, stage
from runtime import HOME, STATIC, H, assigned_gpu, digest, read, save
from track_paths import ROOT
from scoring import score
from suite import CALIBRATION_SEEDS, CARDS, EVALUATION_SEEDS, VERSION, packages, split

from rsi3d.scoring import evaluate as final_score
from rsi3d.scoring import points

PAIR_FIELDS = (
    "psnr",
    "ssim",
    "lpips",
    "seconds",
    "ms_per_frame",
    "peak_GiB",
    "setup_seconds",
    "setup_GiB",
    "gaussians",
)


def fingerprint(task, which, scenes):
    files = [*sorted(H.glob("*.py")), H / "rsi3d/scoring.py"]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + digest(f).encode())
    # Also bind the non-editable sources and helpers used by this task.
    sources = [STATIC / CARDS[task]["source"]]
    if task == "fastgs-training":
        sources.extend([STATIC / "common", STATIC / "fastgs-render"])
    if task == "perf-gs-quality":
        sources = [
            STATIC / "perf-balanced",
            STATIC / "common/colmap_io.py",
        ]
    if task in ("omg4-pruning", "freetimegs-training"):
        sources.append(STATIC / "dynamic/freetimegs")
    if task.startswith("tttlrm-"):
        sources = [STATIC / "tttlrm"]
    for p in sources:
        for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
            if f.is_file() and "__pycache__" not in f.parts:
                h.update(f.relative_to(ROOT).as_posix().encode() + digest(f).encode())
    tests = None
    if which == "test":
        from runtime import test_key

        tests = test_key()
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0]
    details = [
        VERSION,
        CARDS[task],
        driver,
        scenes,
        tests,
        [identity(k) for k in packages(task)],
    ]
    h.update(json.dumps(details, sort_keys=True).encode())
    return h.hexdigest()


def per_seed(task, source, path, gpu, uuid, seed, scenes, which, ref=None, keep=False):
    path.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=path, prefix="trial-"))
    print(f"GPU {gpu}  {task}  {which}  seed {seed}  {folder}", flush=True)
    try:
        with (
            timed_cores(gpu)
            if task == "perf-gs-quality"
            else contextlib.nullcontext() as cpus
        ):
            tree, revision, build = stage(task, source, folder, gpu, uuid, seed)
            if source is None and revision != CARDS[task]["baseline_source_sha256"]:
                raise ValueError(
                    "Modified reference source. Restore v1 before calibration"
                )
            rows = measure(
                task,
                tree,
                folder / "measurement",
                gpu,
                uuid,
                seed,
                scenes,
                ref,
                paired=which != "dev",
                # Preserve judge-owned credits when the temporary worker tree is removed.
                credit_dir=path if task == "perf-gs-quality" and which == "dev" else None,
            )
            if task in (
                "fastgs-training",
                "freetimegs-training",
                "omg4-pruning",
                "perf-gs-quality",
            ):
                for row in rows:
                    row["seconds"] += build / len(rows)
            item = dict(
                version=VERSION,
                task=task,
                split=which,
                seed=seed,
                revision=revision,
                gpu=uuid,
                cpus=cpus,
                build_seconds=build,
                rows=rows,
            )
    except BaseException:
        print(f"Failed worker retained at {folder}", file=sys.stderr)
        raise
    save(path / "result.json", item)
    if not keep:
        # Only this invocation's temporary work tree is disposable.
        shutil.rmtree(folder)
    return item


def render_summary(samples):
    if len(samples) != 5:
        raise ValueError("Five rendering measurements required")
    first = samples[0]
    for idx, row in enumerate(first["rows"]):
        peers = [s["rows"][idx] for s in samples]
        for key in ("scene", "views", "delivery_protocol", "input_sha256", "sha256"):
            if any(p.get(key) != row.get(key) for p in peers):
                raise ValueError(f"Render control changed {key}")
        timing = {
            k: [p[k] for p in peers]
            for k in ("ms_per_frame", "setup_seconds", "setup_GiB")
        }
        row.update(
            timing_samples=timing,
            ms_per_frame=mean(timing["ms_per_frame"]),
            ms_per_frame_sd=stdev(timing["ms_per_frame"]),
            setup_seconds=mean(timing["setup_seconds"]),
            setup_GiB=max(timing["setup_GiB"]),
        )
    return first


def refs(task, which, gpu, uuid, create=True):
    scenes = split(task, which)
    # Replay uses Dev inputs. PERF changes the repeated timing protocol for final evaluation.
    label = "dev" if which == "replay" and task != "perf-gs-quality" else which
    stamp = fingerprint(task, label, scenes)
    root = HOME / "references" / uuid / label / task / stamp
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in CALIBRATION_SEEDS:
        file = root / f"seed-{seed}.json"
        if file.exists():
            item = read(file)
        else:
            if not create:
                raise FileNotFoundError(f"Calibrate {task} on GPU {gpu} first")
            count = 5 if task.endswith("-rendering") else 1
            samples = []
            for i in range(count):
                trial = root / f"seed-{seed}" / f"rep-{i}"
                if (trial / "result.json").is_file():
                    result = read(trial / "result.json")
                else:
                    result = per_seed(task, None, trial, gpu, uuid, seed, scenes, label)
                samples.append(result)
            item = render_summary(samples) if count > 1 else samples[0]
            save(file, item)
        if any(
            item.get(k) != v
            for k, v in dict(
                version=VERSION,
                gpu=uuid,
                task=task,
                split=label,
                seed=seed,
                revision=CARDS[task]["baseline_source_sha256"],
            ).items()
        ):
            raise ValueError(f"Invalid calibration identity in {file}")
        records.append(item)
    stats = statistics_for(task, scenes, records)
    save(root / "statistics.json", stats)
    return root, records, stats


def assemble(task, which, scenes, records, runs, stats, diagnostic=False):
    if [r["seed"] for r in runs] != list(EVALUATION_SEEDS[which]):
        raise ValueError("Wrong seeds")
    if len({r["revision"] for r in runs}) != 1:
        raise ValueError("Mixed source revisions")
    result = dict(
        version=VERSION,
        task=task,
        split=which,
        source_sha256=runs[0]["revision"],
        gpu=runs[0]["gpu"],
        scenes=scenes,
        diagnostic=diagnostic,
        measurements=[r["rows"] for r in runs],
    )
    pairs = []
    for run in runs:
        seed = run["seed"]
        ref = records[seed]
        br = {r["scene"]: r for r in ref["rows"]}
        if [r["scene"] for r in run["rows"]] != scenes:
            raise ValueError("Scene coverage mismatch")
        if which == "dev":
            result["baseline"] = [br[k] for k in scenes]
            result.update(
                score(
                    task,
                    [br[k] for k in scenes],
                    run["rows"],
                    scenes,
                    stats["deviations"],
                )
            )
            result["eligible"] = result["passed"] and not diagnostic
            result["failed"] = [
                f"{s}/{k}"
                for s, m in result["margins"].items()
                for k, x in m.items()
                if x < -1e-12
            ]
            result["paired_baseline"] = {s: br[s] for s in scenes}
            result["failed_constraints"] = [
                dict(scene=s, metric=k, margin=x)
                for s, margins in result["margins"].items()
                for k, x in margins.items()
                if x < -1e-12
            ]
            if not diagnostic:
                result["three_seed_preview"] = projected_quality(task, run["rows"], records, scenes)
                result["performance"] = effect(
                    task, run["revision"], result["passed"], result["score"], [ref]
                )
            return result
        one = []
        for i, cand in enumerate(run["rows"], 1):
            b = br[cand["scene"]]
            for key in (
                "views",
                "input_sha256",
                "delivery_protocol",
                "timing_protocol",
            ):
                if b.get(key) != cand.get(key):
                    raise ValueError(f"Mismatched {key}")

            def numeric(row):
                return {k: row[k] for k in PAIR_FIELDS if k in row}

            one.append(dict(scene=i, baseline=numeric(b), candidate=numeric(cand)))
        pairs.append(dict(seed=seed, source_sha256=run["revision"], pairs=one))
    record = dict(task=task, source_sha256=result["source_sha256"], seeds=pairs)
    verdict = final_score(
        record, scene_count=len(scenes) if which == "replay" else None
    )
    total = points(task, verdict["objective"])
    result.update(
        verdict,
        paired=record,
        points=total,
        strict_points=total if verdict["passed"] else 0.0,
    )
    return result


def run_eval(
    task,
    gpu,
    which,
    out,
    src=None,
    scene=None,
    smoke=False,
    keep=False,
    create=True,
    only_calibrate=False,
):
    from submission import freeze_request

    os.environ["RSI_SPLIT"] = which
    scenes = split(task, which)
    if scene is not None and (which != "dev" or scene not in scenes):
        raise ValueError("Diagnostics require a valid Dev scene")
    if not only_calibrate:
        out.mkdir(parents=True, exist_ok=False)
        if src is not None:
            if out.is_relative_to(src.resolve()):
                raise ValueError("Output must be outside the candidate directory")
            freeze_request(task, src, out / "submission")
            src = out / "submission"
    with assigned_gpu(gpu) as uuid:
        if smoke:
            chosen = scene or ("truck" if "truck" in scenes else scenes[0])
            result = per_seed(
                task, src, out / "seed-0", gpu, uuid, 0, [chosen], "dev", keep=keep
            )
            result.update(smoke=True, eligible=False)
        else:
            root, records, stats = refs(task, which, gpu, uuid, create=create)
            if only_calibrate:
                print(f"Calibration ready at {root}", flush=True)
                return stats
            if scene:
                scenes = [scene]
            runs = [
                per_seed(
                    task,
                    src,
                    out / f"seed-{seed}",
                    gpu,
                    uuid,
                    seed,
                    scenes,
                    which,
                    records[seed],
                    keep,
                )
                for seed in EVALUATION_SEEDS[which]
            ]
            result = assemble(task, which, scenes, records, runs, stats, bool(scene))
            result["reference_id"] = root.name
    save(out / "result.json", result)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("paired", "measurements", "margins")
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return result
