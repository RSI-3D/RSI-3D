"""Convert an authorized local DL3DV-Benchmark extraction using the tttLRM preprocessing code."""

import argparse
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "harness" / HERE.name))
from runtime import INPUTS, FFPY, read, save
from track_paths import BASELINES, H

sys.path.insert(1, str(BASELINES / "tttlrm/upstream"))


def select(meta):
    import numpy as np
    from data.dataset_scene import kmeans_input

    train = [i for i in range(len(meta["frames"])) if i % 8]
    poses = np.linalg.inv(np.stack([meta["frames"][i]["w2c"] for i in train]))
    return [int(x) for x in kmeans_input(poses, 16, train)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "raw",
        type=Path,
        help="directory with <scene ID>/nerfstudio/{transforms.json,images_4/}",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        default=INPUTS,
    )
    args = parser.parse_args()
    if Path(sys.executable).resolve() != FFPY.resolve():
        os.execv(
            str(FFPY), [str(FFPY), "-IBu", str(Path(__file__).resolve()), *sys.argv[1:]]
        )
    from data.dl3dv_format_convert import process_one_scene

    base = args.inputs.expanduser().resolve() / "posed"
    base.mkdir(parents=True, exist_ok=True)
    for s in read(H / "conf/posed-dev.json"):
        dst = base / s
        folder = args.raw / s
        meta = "opencv_cameras.json"
        if (dst / meta).exists():
            if "fold_8_kmeans_16_input" not in read(dst / meta):
                raise ValueError(f"Unmanaged input {dst}")
            print("Present", s)
            continue
        if dst.exists():
            raise FileExistsError(dst)
        n = len(read(folder / "nerfstudio/transforms.json")["frames"])
        with tempfile.TemporaryDirectory(dir=base) as temp:
            stage = Path(temp) / s
            process_one_scene(folder, stage)
            spec = read(stage / meta)
            if n != len(spec["frames"]):
                raise ValueError(f"Incomplete scene {s}")
            ids = select(spec)
            if len(set(ids)) != 16 or any(i % 8 == 0 for i in ids):
                raise ValueError(f"Invalid input views in {s}")
            spec["fold_8_kmeans_16_input"] = ids
            save(stage / meta, spec)
            stage.rename(dst)
            print("Ready", s)


if __name__ == "__main__":
    main()
