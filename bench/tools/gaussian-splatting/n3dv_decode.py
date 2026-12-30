"""Recreate the Dev RGB tensor from the original, CC BY-NC 4.0 N3DV videos."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import pickle
import shutil
import tempfile
import zipfile


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def reconstruct(archive, scene, out, expected=None, workers=3):
    import cv2
    import numpy as np

    name = {"coffee": "coffee_martini", "beef": "cut_roasted_beef"}[scene]
    td = out / "memmap/_tensordict"
    shape = json.loads((td / "meta.json").read_text())["rgb"]["shape"]
    frames, n, h, w, channels = shape
    if (frames, n, h, w, channels) != (
        300,
        18 if scene == "coffee" else 20,
        1014,
        1352,
        3,
    ):
        raise ValueError("Unexpected N3DV tensor layout")
    with zipfile.ZipFile(archive) as z:
        tracks = sorted(
            k
            for k in z.namelist()
            if k.startswith(name + "/cam") and k.endswith(".mp4")
        )
    if len(tracks) != n or Path(tracks[0]).stem != "cam00" or len(set(tracks)) != n:
        raise ValueError("Wrong camera set")
    cv2.setNumThreads(1)
    dst = td / "rgb.memmap"
    rgb = np.memmap(dst, dtype=np.uint8, mode="w+", shape=tuple(shape))

    def camera(idx):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            f = Path(tmp) / "track.mp4"
            with (
                zipfile.ZipFile(archive) as z,
                z.open(tracks[idx]) as r,
                f.open("xb") as wfile,
            ):
                shutil.copyfileobj(r, wfile, 4 << 20)
            cap = cv2.VideoCapture(str(f), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
            try:
                if not cap.isOpened():
                    raise ValueError(f"Cannot open {tracks[idx]}")
                for t in range(frames):
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Incomplete camera {idx} at {t}")
                    small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                    rgb[t, idx] = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                if cap.grab():
                    raise ValueError("Unexpected additional frames")
            finally:
                cap.release()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(camera, range(n))):
            print(f"{name}  {i + 1}/{n} cameras", flush=True)
    rgb.flush()
    del rgb
    target = td / "path/pickle.pkl"
    with target.open("wb") as f:
        pickle.dump(
            [[Path(f"c{j:03}-f{i:06}.png") for j in range(n)] for i in range(frames)],
            f,
            protocol=4,
        )
    h = sha256(dst)
    if expected and h != expected:
        raise ValueError(
            f"Decoded RGB digest differs for {name}. Check the decoder version and original video files. Got {h}"
        )
    return h
