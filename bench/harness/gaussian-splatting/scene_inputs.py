"""Prepare task-specific training views outside the candidate process."""

import contextlib
import fcntl
import os
import shutil
import tempfile
from pathlib import Path

from runtime import STATIC, prepared, read


@contextlib.contextmanager
def build_once(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / (dest.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            yield None
            return
        temp = Path(tempfile.mkdtemp(dir=dest.parent))
        try:
            yield temp
            temp.rename(dest)
        finally:
            if temp.exists():
                shutil.rmtree(temp)


def static_views(filenames):
    """The original sorted stride-8 IDs. This is the only training-side split."""
    ordered = sorted(filenames, key=lambda n: Path(n).stem)
    if (
        not ordered
        or any(Path(n).name != n for n in ordered)
        or len({Path(n).stem for n in ordered}) != len(ordered)
    ):
        raise ValueError("Expected unique flat image names")
    return [n for i, n in enumerate(ordered) if i % 8], ordered[::8]


def static_input(raw, names):
    train, held = static_views(names)
    dest = prepared() / "static" / raw.name
    with build_once(dest) as temp:
        if temp:
            _train_only_model(raw, temp, set(train))
    if {x.name for x in (dest / "images").iterdir()} != set(train):
        raise ValueError("Stale or incomplete training data")
    return dest


def _train_only_model(source, dst, training):
    import importlib.util
    from shutil import copyfile as link_file

    import numpy as np
    from plyfile import PlyData, PlyElement

    script = STATIC / "common/colmap_io.py"
    spec = importlib.util.spec_from_file_location("dev_colmap", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cameras, images, points = mod.read_model(str(source / "sparse/0"), ".bin")
    ordered = sorted(images.values(), key=lambda im: Path(im.name).stem)
    keep = {im.id: im for im in ordered if im.name in training}
    if {im.name for im in keep.values()} != training:
        raise ValueError("Training cameras differ from the frozen split")
    selected = set(keep)
    used = {im.camera_id for im in keep.values()}
    filtered = {}
    for pid, p in points.items():
        mask = np.fromiter(
            (i in selected for i in p.image_ids), dtype=bool, count=len(p.image_ids)
        )
        if mask.any():
            filtered[pid] = p._replace(
                image_ids=p.image_ids[mask], point2D_idxs=p.point2D_idxs[mask]
            )
    sparse = dst / "sparse/0"
    sparse.mkdir(parents=True)
    mod.write_model({i: cameras[i] for i in used}, keep, filtered, str(sparse), ".bin")
    vertices = np.zeros(
        len(filtered),
        dtype=[(k, "f4") for k in ("x", "y", "z", "nx", "ny", "nz")]
        + [(k, "u1") for k in ("red", "green", "blue")],
    )
    for k, xyz in zip(("x", "y", "z"), np.array([p.xyz for p in filtered.values()]).T):
        vertices[k] = xyz
    for k, rgb in zip(
        ("red", "green", "blue"), np.array([p.rgb for p in filtered.values()]).T
    ):
        vertices[k] = rgb
    PlyData([PlyElement.describe(vertices, "vertex")]).write(
        str(sparse / "points3D.ply")
    )
    (dst / "images").mkdir()
    for im in keep.values():
        if Path(im.name).name != im.name:
            raise ValueError("Expected flat COLMAP names")
        link_file(source / "images" / im.name, dst / "images" / im.name)


def _masked_rgb(raw, stop=None):
    dest = prepared() / "rgb" / raw.parent.name
    with build_once(dest) as temp:
        if temp:
            shutil.copytree(
                raw,
                temp,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("rgb.memmap"),
            )
            td = Path("_tensordict")
            spec = read(raw / td / "meta.json")["rgb"]
            frames, cameras, height, width, channels = spec["shape"]
            if (
                spec["dtype"] != "torch.uint8"
                or cameras not in (18, 20, 21)
                or frames != 300
                or channels != 3
            ):
                raise ValueError("Unexpected RGB memory-map layout")
            stride = height * width * channels
            with (
                (raw / td / "rgb.memmap").open("rb") as source,
                (temp / td / "rgb.memmap").open("wb") as target,
            ):
                if os.fstat(source.fileno()).st_size != frames * cameras * stride:
                    raise ValueError("Invalid RGB file size")
                for frame in range(frames):
                    source.seek(stride, 1)
                    target.seek(stride, 1)
                    end = stop or cameras
                    remaining = (end - 1) * stride
                    while remaining:
                        block = source.read(min(remaining, 8 << 20))
                        if not block:
                            raise EOFError(raw)
                        target.write(block)
                        remaining -= len(block)
                    skip = (cameras - end) * stride
                    source.seek(skip, 1)
                    target.seek(skip, 1)
                target.truncate(frames * cameras * stride)
    return dest


def dynamic_input(raw, stop=None):
    """Keep camera indexing stable, but expose only training observations and poses."""
    import pickle

    import numpy as np

    source = _masked_rgb(raw, stop)
    folder = prepared() / "dynamic" / raw.parent.name
    td = Path("_tensordict")
    with build_once(folder) as dest:
        if dest:
            spec = read(source / td / "meta.json")
            frames, cameras = spec["rgb"]["shape"][:2]
            end = stop or cameras
            if not 1 < end <= cameras:
                raise ValueError("Invalid training camera range")
            shutil.copytree(
                source,
                dest,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("rgb.memmap", "pickle.pkl"),
            )
            rgb = source / td / "rgb.memmap"
            # Reuse only the immutable RGB file after checking the masked ranges.
            pixels = np.memmap(
                rgb, mode="r", dtype=np.uint8, shape=tuple(spec["rgb"]["shape"])
            )
            if np.any(pixels[:, 0]) or np.any(pixels[:, end:]):
                raise ValueError("Unmasked camera pixels")
            os.link(rgb, dest / td / "rgb.memmap")
            for k in ("intrinsic", "w2c"):
                if spec[k]["dtype"] != "torch.float32":
                    raise ValueError("Unexpected pose dtype")
                a = np.memmap(
                    dest / td / (k + ".memmap"),
                    dtype=np.float32,
                    mode="r+",
                    shape=tuple(spec[k]["shape"]),
                )
                a[:, 0] = 0
                a[:, end:] = 0
                a.flush()
            with (dest / td / "path/pickle.pkl").open("wb") as f:
                pickle.dump(
                    [
                        [Path(f"cam-{c}/frame-{i}") for c in range(cameras)]
                        for i in range(frames)
                    ],
                    f,
                )
    return folder
