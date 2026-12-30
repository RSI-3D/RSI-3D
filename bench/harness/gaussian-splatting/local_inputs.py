"""Install only task inputs, from the external cache and the recipient's files."""

import fcntl
import os
import shutil
import sys
import tempfile
from pathlib import Path

from downloads import EXTERNAL, checked, path_for, selected
from assets import inventory, needed, installed, local_hash, stamp_local
from runtime import HOME, H, STATIC, TORCH, read, save, digest
from track_paths import RESOURCES, TOOLS

BUNDLE = RESOURCES
SOURCES = read(H / "conf/sources.json")
BUNDLED = read(H / "conf/redistributed.json")
SCENES = {"room": 311, "garden": 185, "truck": 251}
VIDEOS = {"coffee": "coffee_martini", "beef": "cut_roasted_beef"}


def carried(key):
    if key in VIDEOS:
        return [p for p in BUNDLED if p.startswith("n3dv/" + key + "/")]
    if key == "perceptual":
        return ["weights/lpips-vgg-v0.1.pth"]
    return []


def verify_bundle(names):
    for n in names:
        f = BUNDLE / n
        record = BUNDLED[n]
        if (
            f.is_symlink()
            or not f.resolve().is_relative_to(BUNDLE)
            or not f.is_file()
            or f.stat().st_size != record["size"]
            or digest(f) != record["sha256"]
        ):
            raise ValueError(
                f"Missing or modified asset {n}. Restore the file from the same code release."
            )
    return len(names)


def plan(tasks):
    for n, r in selected(tasks).items():
        detail = r.get("url", "project checkpoint directory or ZIP")
        print(f"External       {n}  {r['size'] / 1e6:.2f} MB  {detail}")
    print(
        "Use ./rsi download --plan for cache sources. Metric networks are available via --only metrics."
    )
    for k in needed(tasks):
        if k.startswith("env-"):
            print("Local build    ./rsi setup " + k[4:])
        for row in SOURCES.get(k, []):
            print("User input     " + row["path"] + "  " + row["url"])
            if "terms" in row:
                print("               " + row["terms"])
            if "instructions" in row:
                print("               " + row["instructions"])
        files = carried(k)
        if files:
            print(
                f"Bundled        {k}  {len(files)} files, {sum(BUNDLED[n]['size'] for n in files) / 1e6:,.2f} MB"
            )
    print(
        "Review bench/docs/gaussian-splatting/DATA.md and bench/docs/gaussian-splatting/THIRD_PARTY.md before use. No downloads were requested."
    )


def take(src, dst, expected=None):
    if not src.is_file() or src.stat().st_size == 0:
        raise ValueError(
            f"Missing input {src}. Run ./rsi prepare --plan for source links."
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as a, dst.open("xb") as b:
        shutil.copyfileobj(a, b, 4 << 20)
    if expected and digest(dst) != expected:
        raise ValueError(f"Wrong checkpoint digest for {src.name}")


def posed(src, out):
    scenes = read(H / "conf/posed-dev.json")
    save(out / "ids.json", scenes)
    count = 0
    for s in scenes:
        folder = (src / s).resolve()
        j = "opencv_cameras.json"
        camera = read(folder / j)
        ids = camera["fold_8_kmeans_16_input"]
        frames = camera["frames"]
        if (
            len(ids) != 16
            or len(set(ids)) != 16
            or any(
                type(i) != int or i % 8 == 0 or not 0 <= i < len(frames) for i in ids
            )
        ):
            raise ValueError(f"Invalid training fold in {s}")
        take(folder / j, out / s / j)
        for i, frame in enumerate(frames):
            if i not in ids and i % 8:
                continue
            rel = Path(frame["file_path"])
            if (
                rel.is_absolute()
                or ".." in rel.parts
                or not (folder / rel).resolve().is_relative_to(folder)
            ):
                raise ValueError("Invalid image path")
            take(folder / rel, out / s / rel)
            count += int(i % 8 == 0)
    if count != 679:
        raise ValueError(f"Expected 679 target views, received {count}")


def scene_assets(key, inputs, out):
    for s, count in SCENES.items():
        src = inputs / key / s
        dst = out / s
        if key == "fastgs":
            take(src / "model.ply", dst / "model.ply")
        elif key == "scaffold":
            take(src / "cfg_args", dst / "cfg_args")
            base = Path("point_cloud/iteration_30000")
            for n in (
                "color_mlp.pt",
                "cov_mlp.pt",
                "opacity_mlp.pt",
                "point_cloud.ply",
            ):
                take(src / base / n, dst / base / n)
        else:
            # Only registered RGBs. Avoid unrelated files in the source directory.
            from training import names
            from scene_inputs import static_views

            folder = Path("sparse/0")
            for name in ("images.bin", "cameras.bin", "points3D.bin"):
                take(src / folder / name, dst / folder / name)
            ply = folder / "points3D.ply"
            if (src / ply).is_file():
                take(src / ply, dst / ply)
            else:
                from colmap_io import read_points3D_binary
                from plyfile import PlyElement, PlyData
                import numpy as np

                points = read_points3D_binary(dst / folder / "points3D.bin")
                arr = np.zeros(
                    len(points),
                    dtype=[(x, "f4") for x in ("x", "y", "z", "nx", "ny", "nz")]
                    + [(x, "u1") for x in ("red", "green", "blue")],
                )
                for i, p in enumerate(points.values()):
                    arr[i] = (*p.xyz, 0, 0, 0, *p.rgb)
                PlyData([PlyElement.describe(arr, "vertex")]).write(str(dst / ply))
            images = names(dst)
            static_views(images)
            if len(images) != count:
                raise ValueError(f"{s} requires {count} registered images")
            for n in images:
                take(src / "images" / n, dst / "images" / n)


def model_files(key, tasks):
    return [
        n
        for n, r in selected(tasks).items()
        if r["origin"] == "checkpoint" and n.startswith("n3dv/" + key + "/")
    ]


def add_models(key, tasks, dest, check):
    # The two dynamic tasks share RGB tensors. Add the second model without decoding the video twice.
    missing = []
    for n in model_files(key, tasks):
        target = dest / Path(n).name
        if target.is_symlink():
            raise ValueError(f"Unsafe installed model {target}")
        if not target.is_file():
            if check:
                raise ValueError(f"Missing installed model {n}")
            missing.append(n)
        elif target.stat().st_size != EXTERNAL[n]["size"] or (
            check and digest(target) != EXTERNAL[n]["sha256"]
        ):
            raise ValueError(f"Modified installed model {n}")
    if not missing:
        return
    prior = read(dest / ".rsi-artifact.json")
    if prior.get("origin") != "local-v1" or local_hash(dest) != prior["sha256"]:
        raise ValueError(f"Cannot add a model to modified or private data at {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        for n in missing:
            take(checked(n), Path(tmp) / Path(n).name, EXTERNAL[n]["sha256"])
        added = []
        try:
            for n in missing:
                target = dest / Path(n).name
                os.link(Path(tmp) / target.name, target)
                added.append(target)
            stamp_local(key, dest)
        except BaseException:
            for f in added:
                f.unlink(missing_ok=True)
            raise
    print(f"Added    {key}  " + ", ".join(missing))


def materialize(key, inputs, out, tasks):
    files = carried(key)
    verify_bundle(files)
    if key in VIDEOS:
        from n3dv_decode import reconstruct

        archive = checked("n3dv/" + VIDEOS[key] + ".zip")
        for n in files:
            take(
                BUNDLE / n, out / Path(n).relative_to("n3dv", key), BUNDLED[n]["sha256"]
            )
        for n in model_files(key, tasks):
            take(checked(n), out / Path(n).name, EXTERNAL[n]["sha256"])
        return reconstruct(archive, key, out, read(H / "conf/n3dv-rgb.json")[key])
    if key in ("static", "fastgs", "scaffold"):
        return scene_assets(key, inputs, out)
    if key == "posed":
        return posed(inputs / "posed", out)
    if key == "perceptual":
        sub = out / "hub/checkpoints"
        for row in SOURCES[key]:
            f = inputs / row["path"]
            if not f.exists():
                cache = (
                    Path(os.getenv("TORCH_HOME", Path.home() / ".cache/torch"))
                    / "hub/checkpoints"
                    / f.name
                )
                if cache.exists():
                    f = cache
            if not f.exists():
                f = path_for(row["path"])
            take(f, sub / f.name, row["sha256"])
        take(BUNDLE / files[0], sub / "vgg.pth")
    elif key == "ttt-model":
        for src, dest in [
            ("weights/dl3dv_full.pt", "dl3dv_full.pt"),
            ("weights/depth_anything_v2_vits.pth", "depth_anything_vits.pth"),
        ]:
            take(checked(src), out / dest, EXTERNAL[src]["sha256"])
    elif key != "ff-support":
        raise ValueError(key)


def install_local(tasks, inputs, check=False):
    keys = needed(tasks)
    entries = inventory()
    for k in keys:
        if k.startswith("env-") and not installed(k, entries[k]):
            raise ValueError(
                f"Build the runtime first with ./rsi setup {k[4:]}. See bench/docs/gaussian-splatting/ENVIRONMENT.md"
            )
    exe = TORCH / "bin/python"
    if Path(sys.executable).resolve() != exe.resolve():
        os.execv(str(exe), [str(exe), "-IBu", str(H / "cli.py"), *sys.argv[1:]])
    if check:
        for k in keys:
            verify_bundle(carried(k))
    sys.path.extend(
        [
            str(TOOLS),
            str(STATIC / "common"),
            str(TORCH / "extra/venv_packages"),
        ]
    )
    with (HOME / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for k in keys:
            dest = HOME / entries[k]["root"]
            if not dest.resolve().is_relative_to(HOME) or dest.is_symlink():
                raise ValueError("Unsafe install destination")
            if installed(k, entries[k]):
                if k in VIDEOS:
                    add_models(k, tasks, dest, check)
                if check:
                    rec = read(dest / ".rsi-artifact.json")
                    if (
                        rec.get("origin") == "local-v1"
                        and local_hash(dest) != rec["sha256"]
                    ):
                        raise ValueError("Modified local installation " + k)
                    if rec.get("origin") != "local-v1":
                        print("Existing private cache, stamp only  " + k)
                print(("Checked  " if check else "Present  ") + k)
                continue
            if check:
                raise ValueError(f"Missing installation for {k}. Run prepare first.")
            if dest.exists():
                raise ValueError(f"Unmanaged destination {dest}. Use a fresh RSI_HOME.")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".source-") as tmp:
                stage = Path(tmp) / "payload"
                stage.mkdir()
                print(f"Prepare  {k}", flush=True)
                materialize(k, inputs, stage, tasks)
                stamp_local(k, stage)
                stage.rename(dest)
                print(f"Ready    {k}", flush=True)
