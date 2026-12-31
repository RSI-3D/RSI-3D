#!/usr/bin/env python3
"""Agentic GS reconstruction, rate-constrained fitting and novel-view synthesis."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from profiles import COMPACT, COMPACT_RATES, POSE_FREE, UNPOSED, PROFILES, RATES, TRIAL, canonical_profile, check_codec
from variants.stream.cli import add_stream_commands

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine"
sys.path.insert(0, str(ENGINE))
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTHONHASHSEED", "0")


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_build(profile, training):
    if profile in UNPOSED:
        src = ROOT / "build" / profile / "gs"
        libs = ["inference.so"]
        if profile in COMPACT:
            libs.append("libentropy.so")
        elif training:
            libs.append("knn.so")
        if training:
            libs += ["libflashsfm.so", "fit.so"]
        if any(not (src / name).is_file() for name in libs):
            raise ValueError(f"Build this profile first with python build.py --only {profile}")
        return
    if profile not in TRIAL:
        raise ValueError("Unknown profile")
    src = ROOT / "variants" / profile
    required = [src / "inference.so"]
    if training or profile == "0.5s":
        required.append(src / "fit.so")
    if training:
        required.extend(ENGINE / "bootstrap" / f for f in ("fit.so", "knn.so"))
    if profile == "light":
        required.append(src / "libprob.so")
    if any(not p.is_file() for p in required):
        raise ValueError(f"Build the kernels first with python build.py --only {profile}")


def scene_split(scene, all_views=False):
    from dataset import scene_split as cameras

    return cameras(scene, all_views)


def train(args):
    from delivery import fit

    profile = args.profile
    check_build(profile, True)
    if args.out.exists():
        raise FileExistsError(f"{args.out} already exists. Choose a new run directory.")
    target = (args.rates or [args.target]) if profile == "light" else 0
    train_views, held = scene_split(args.scene, args.all_views)
    if not (args.scene / "images").is_dir():
        raise ValueError(f"Missing {args.scene / 'images'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".agentic-") as tmp:
        work = Path(tmp) / "run"
        work.mkdir()
        row = fit(profile, args.scene, work, args.seed, target, args.all_views)
        row.update(json.loads((work / "inputs.json").read_text()))
        if row["train_views"] != len(train_views) or row["held_views"] != len(held):
            raise RuntimeError("Inconsistent input split")
        row.update(
            profile=profile,
            trial=TRIAL[profile],
            seed=args.seed,
            scene=args.scene.name,
            all_views=args.all_views,
            clock="common-ready-to-private-open-gs-v1",
        )
        if target:
            # One shared fit, with a separately readable file for each requested rate.
            rates = args.rates or [args.target]
            for rate in rates:
                dest = work / f"light-{rate}" if args.rates else work
                dest.mkdir(exist_ok=True)
                start = time.perf_counter()
                subprocess.run([sys.executable, "-B", ENGINE / "encode.py", work, str(rate), dest], check=True)
                elapsed = time.perf_counter() - start
                stream = dest / "model/scene.bin"
                size = stream.stat().st_size
                if not args.rates and size > rate:
                    raise ValueError(f"File size {size} exceeds the requested cap {rate}")
                with stream.open("rb") as f:
                    count = int.from_bytes(f.read(4), "little")
                record = dict(row, target_bytes=rate, model_bytes=size, margin_bytes=rate-size,
                              gaussians=count, export_s=elapsed, fit_and_export_s=row["seconds"]+elapsed,
                              hashes={"scene.bin": sha(stream)}, shared_rates=rates)
                dump(dest / "cameras.json", held)
                dump(dest / "fit.json", record)
            shutil.rmtree(work / "state")
            row = record if not args.rates else dict(row, shared_rates=rates)
        else:
            row["budget_s"] = float(profile[:-1])
            row["on_time"] = row["seconds"] <= row["budget_s"]
            files = sorted((work / "model").iterdir())
            row.update(
                model_bytes=sum(p.stat().st_size for p in files), hashes={p.name: sha(p) for p in files}
            )
            dump(work / "cameras.json", held)
            dump(work / "fit.json", row)
        (work / "inputs.json").unlink()
        work.rename(args.out)
    print(json.dumps(row, indent=2))


def model_path(run, override):
    if (run / "fit.json").is_file():
        metadata = json.loads((run / "fit.json").read_text())
        profile = canonical_profile(metadata["profile"])
        if override and override != profile:
            raise ValueError("Profile differs from fit.json")
        for name, digest in metadata["hashes"].items():
            if Path(name).name != name or sha(run / "model" / name) != digest:
                raise ValueError("Model checksum mismatch")
        check_codec(profile, metadata.get("trial"))
        path = run / "model"
    else:
        path = run
        if path.is_file() and not override:
            with path.open("rb") as f:
                if f.read(4) == b"AGS1":
                    raise ValueError("Select the matching Compact decoder with --profile")
        profile = override or ("light" if path.is_file() else None)
        if profile is None:
            raise ValueError("For a raw reconstruction package supply --profile")
    check_build(profile, False)
    if (profile == "light" or profile in COMPACT) and path.is_dir():
        path = path / "scene.bin"
    return profile, path


def render(args):
    import evaluate

    profile, path = model_path(args.model, args.profile)
    if args.task == "evaluate":
        if args.out is None and not (args.model / "fit.json").is_file():
            raise ValueError("For a raw model give --out metrics.json")
        if profile in UNPOSED:
            from compact import photo_split

            if not (args.model / "fit.json").is_file():
                raise ValueError("Unposed evaluation needs its run directory and estimated cameras")
            meta = json.loads((args.model / "fit.json").read_text())
            poses = json.loads((args.model / "cameras.json").read_text())
            aliases, _, _, held = photo_split(args.scene, meta["seed"])
            if meta["all_views"] or [cam["name"] for cam in poses] != [aliases[n] for n in held]:
                raise ValueError("Unposed evaluation requires matching held-out images")
        else:
            _, poses = scene_split(args.scene)
        if profile not in UNPOSED and (args.model / "fit.json").exists():
            meta = json.loads((args.model / "fit.json").read_text())
            if meta["all_views"] or poses != json.loads((args.model / "cameras.json").read_text()):
                raise ValueError("Evaluation requires the matching held-out split")
        images = args.images
    else:
        if not args.cameras and not (args.model / "cameras.json").is_file():
            raise ValueError("For a standalone model provide --cameras poses.json")
        source = args.cameras or args.model / "cameras.json"
        poses = json.loads(source.read_text())
        images = args.out
    if not poses:
        raise ValueError("Provide query cameras with --cameras when fitting all views")
    names = [v["name"] for v in poses]
    if len({Path(n).stem for n in names}) != len(names) or any(Path(n).name != n for n in names):
        raise ValueError("Camera names must have unique, flat stems")
    row = evaluate.run(
        profile, path, poses, args.scene, images, args.lpips, repeats=1 if args.quick else 3
    )
    row.update(profile=profile)
    if args.task == "evaluate":
        if (args.model / "fit.json").exists():
            row["model_hashes"] = meta["hashes"]
        if profile in UNPOSED:
            first_hash = row["per_view"][poses[0]["name"]]["rgb_sha256"]
            row["first_frame_matches"] = first_hash == meta["first_rgb_sha256"]
            if not row["first_frame_matches"] or row["identical_rgb"] is False:
                raise ValueError("Independent rendering mismatch")
        dest = args.out or args.model / "metrics.json"
        dump(dest, row)
    print(json.dumps({k: v for k, v in row.items() if k != "per_view"}, indent=2))


def inspect_input(scene):
    from dataset import cloud, cloud_hash

    train_views, held = scene_split(scene)
    xyz, rgb = cloud(scene / "sparse/0", {c["id"] for c in train_views})
    names = [c["name"] for c in train_views + held]
    missing = [n for n in names if not (scene / "images" / n).is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} images, including {missing[0]}")
    result = dict(
        scene=scene.name,
        resolution=[held[0]["render_width"], held[0]["render_height"]],
        train_views=len(train_views),
        held_views=len(held),
        initial_points=len(xyz),
        cloud_sha256=cloud_hash(xyz, rgb),
    )
    return result, held


def inspect_scene(args):
    result, held = inspect_input(args.scene)
    if args.out:
        dump(args.out, held)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    add_stream_commands(tasks)
    for name, help_text in [
        ("train", "Fit an Agentic GS Fast model at a chosen time budget"),
        ("pose-free", "Estimate poses and fit a native Gaussian model from RGB photos"),
        ("compact", "Estimate poses and deliver one size-limited scene from RGB photos"),
        ("compress", "Fit Agentic GS Light (Solo17) and encode standalone streams"),
        ("evaluate", "Compute held-out metrics and synchronized render FPS"),
        ("render", "Render a camera list to PNGs without training inputs"),
        ("inspect", "Check COLMAP input and optionally export held-out cameras"),
    ]:
        cmd = tasks.add_parser(name, help=help_text)
        cmd.set_defaults(scene=None, lpips=False, quick=(name == "render"))
        if name != "render":
            cmd.add_argument("--scene", type=Path, required=True, help="root with images/" if name in ("compact", "pose-free") else "scene root")
        if name in ("train", "compress", "compact", "pose-free"):
            cmd.add_argument("--seed", type=int, default=0)
            cmd.add_argument(
                "--all-views", action="store_true", help="fit all cameras for custom rendering only"
            )
            cmd.add_argument("--out", type=Path, required=True, help="new run directory")
            if name == "pose-free":
                cmd.add_argument("--seconds", choices=(1, 10), type=int, default=1)
            elif name == "compact":
                cmd.add_argument("--seconds", choices=(0.5, 1, 10), type=float, default=1)
                cmd.add_argument("--bytes", dest="target", choices=COMPACT_RATES, type=int, default=4000000)
            elif name == "train":
                cmd.add_argument("--profile", choices=PROFILES, required=True)
            else:
                cmd.set_defaults(profile="light")
                group = cmd.add_mutually_exclusive_group()
                group.add_argument("--rates", nargs="+", type=int, choices=RATES,
                                   help="joint fit for nominal curve samples, in bytes")
                group.add_argument(
                    "--bytes",
                    dest="target",
                    default=2000000,
                    type=int,
                    help="maximum file size in bytes, 400000 to 10000000 (default 2000000)",
                )
        elif name in ("evaluate", "render"):
            cmd.add_argument(
                "--model",
                required=True,
                type=Path,
                help="run directory, raw package, Light or Compact stream",
            )
            cmd.add_argument(
                "--profile",
                type=canonical_profile,
                choices=(*TRIAL, *UNPOSED),
                help="required for raw reconstruction packages",
            )
            if name == "evaluate":
                cmd.add_argument("--lpips", action="store_true", help="also compute VGG LPIPS v0.1")
                cmd.add_argument(
                    "--quick", action="store_true", help="run a single sweep instead of three"
                )
                cmd.add_argument("--images", type=Path, help="new directory for the scored PNGs")
                cmd.add_argument(
                    "--out", type=Path, help="JSON metrics file, defaults to RUN/metrics.json"
                )
            else:
                cmd.add_argument("--cameras", type=Path, help="query poses, default RUN/cameras.json")
                cmd.add_argument("--out", type=Path, required=True, help="new PNG directory")
        else:
            cmd.add_argument("--out", type=Path, help="write the held-out camera list as JSON")
    args = parser.parse_args()
    if args.task in ("compress", "train", "compact", "pose-free") and not 0 <= args.seed < 2**32:
        parser.error("Use a seed in [0, 2^32)")
    if args.task == "compress" and args.rates and len(args.rates) != len(set(args.rates)):
        parser.error("Choose distinct rate targets")
    if args.task == "compress" and not RATES[0] <= args.target <= RATES[-1]:
        parser.error("Use an Agentic GS Light target between 400000 and 10000000 bytes")
    if args.scene:
        args.scene = args.scene.absolute()
    try:
        if args.task == "stream":
            args.action(args)
        elif args.task == "pose-free":
            import pose_free

            args.profile = f"pose-free-{args.seconds}s"
            check_build(args.profile, True)
            pose_free.fit(args, POSE_FREE[args.profile], ROOT / "build" / args.profile)
        elif args.task == "compact":
            import compact

            args.profile = f"compact-{args.seconds:g}s"
            check_build(args.profile, True)
            compact.fit(args, COMPACT[args.profile], ROOT / "build" / args.profile)
        elif args.task in ("train", "compress"):
            train(args)
        elif args.task == "inspect":
            inspect_scene(args)
        else:
            render(args)
    except (OSError, EOFError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Agentic GS failed. {exc}\n")


if __name__ == "__main__":
    main()
