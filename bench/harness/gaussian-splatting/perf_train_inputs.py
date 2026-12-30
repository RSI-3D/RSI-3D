"""Trusted offline packing of only the training targets. Never imports a submission."""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from trainer.data.colmap import load_colmap

scene, originals, dest = map(Path, sys.argv[1:])
full = pickle.loads((originals / "scene.pkl").read_bytes())
ids = [x.image_name for i, x in enumerate(full.images) if i % 8]
images = np.load(originals / "train.npy", mmap_mode="r")
n, h, w, c = images.shape
cloud = load_colmap(scene, width=w, height=h, downsample=1, init_opacity=0.1)
if [x.image_name for x in cloud.images] != ids or n != len(ids) or c != 3:
    raise ValueError("PERF training IDs differ from the approved split")
cloud.image_dir = Path("/training/images")
(dest / "scene.pkl").write_bytes(pickle.dumps(cloud))
rgba = np.lib.format.open_memmap(
    dest / "rgba.npy", mode="w+", dtype=np.uint8, shape=(n, h, w, 4)
)
for i, image in enumerate(images):
    rgba[i, :, :, :3] = np.rint(image * 255).clip(0, 255).astype(np.uint8)
    rgba[i, :, :, 3] = 255
rgba.flush()
(dest / "ready").write_text(json.dumps(dict(names=ids, size=[w, h])))
