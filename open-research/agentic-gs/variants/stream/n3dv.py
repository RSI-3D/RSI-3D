"""Neural 3D Video camera conventions and frame preparation."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

H, W = 1014, 1352


@dataclass
class Rig:
    files: list[Path]
    w2c: np.ndarray
    K: np.ndarray

    def view(self, index):
        return {"w2c": self.w2c[index].tolist(), "K": self.K[index].tolist()}


def calibration(path, count):
    # LLFF stores camera-to-world columns down, right, back, origin.
    rows = np.load(path, allow_pickle=False)
    if rows.shape != (count, 17) or not np.isfinite(rows).all():
        raise ValueError(f"Expected {count} finite rows of 17 numbers in {path}")
    poses = rows[:, :15].reshape(count, 3, 5)
    height, width, focal = poses[:, :, 4].T
    if np.any(poses[:, :, 4] <= 0) or not np.allclose(height * W, width * H):
        raise ValueError("Expected positive 4:3 N3DV camera parameters")
    c2w = np.tile(np.eye(4), (count, 1, 1))
    c2w[:, :3, :] = poses[:, :, [1, 0, 2, 3]]
    c2w[:, :3, 2] *= -1
    if not np.allclose(np.linalg.det(c2w), 1, atol=1e-3):
        raise ValueError("Invalid camera rotation")
    K = np.tile(np.eye(3, dtype=np.float32), (count, 1, 1))
    K[:, 0, 0] = K[:, 1, 1] = focal * W / width
    K[:, 0, 2], K[:, 1, 2] = W / 2, H / 2
    return np.linalg.inv(c2w).astype(np.float32), K


def load_rig(scene):
    files = sorted(scene.glob("cam*.mp4"))
    if not files or files[0].name != "cam00.mp4":
        raise ValueError(f"Expected cam00.mp4 and the other camera files in {scene}")
    # Row indices follow sorted filenames, including gaps in the camera numbers.
    w2c, K = calibration(scene / "poses_bounds.npy", len(files))
    if scene.name in {"cook_spinach", "spinach"}:
        if [p.stem for p in files[:20]] != [f"cam{i:02d}" for i in range(20)]:
            raise ValueError("Cook Spinach requires cam00 through cam19")
        files, w2c, K = files[:20], w2c[:20], K[:20]
    if not 17 <= len(files) - 1 <= 20:
        raise ValueError("The Stream kernels require 17 to 20 training cameras")
    return Rig(files, w2c, K)


def read_frames(files, count, batch_size, workers):
    """Prepare bounded groups of synchronized RGB8 images in sorted camera order."""
    import cv2

    cv2.setNumThreads(1)
    with ExitStack() as stack:
        readers = []
        for path in files:
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
            stack.callback(cap.release)
            if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 30) > 0.01:
                raise ValueError(f"Expected a readable 30 Hz video at {path}")
            readers.append(cap)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        buf = np.empty((min(batch_size, count), len(files), H, W, 3), dtype=np.uint8)
        for begin in range(0, count, batch_size):
            size = min(batch_size, count - begin)

            def decode(view):
                for i in range(size):
                    ok, bgr = readers[view].read()
                    if not ok:
                        raise ValueError(f"{files[view]} ended before frame {begin + i}")
                    small = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
                    cv2.cvtColor(small, cv2.COLOR_BGR2RGB, dst=buf[i, view])

            list(pool.map(decode, range(len(files))))
            yield buf[:size]
