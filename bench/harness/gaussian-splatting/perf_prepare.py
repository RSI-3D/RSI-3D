"""Pack standard renderer inputs once. Hold-out RGBs are omitted from the training tensors."""

import pickle
import sys
from pathlib import Path

import numpy as np
from trainer.data.colmap import load_colmap, load_colmap_image
from trainer.data.parallel import map_ordered

dest, scene, width, height = sys.argv[1:]
dest = Path(dest)
dest.mkdir(parents=True, exist_ok=True)
width, height = int(width), int(height)
s = load_colmap(scene, width=width, height=height, downsample=1, init_opacity=0.1)
(dest / "scene.pkl").write_bytes(pickle.dumps(s))
ids = [i for i in range(len(s.images)) if i % 8]


def get_image(i):
    return load_colmap_image(s.images[i], s.image_dir, width, height, load_alpha=False)


target = np.lib.format.open_memmap(
    dest / "train.npy", mode="w+", dtype=np.float32, shape=(len(ids), height, width, 3)
)
for i, image in enumerate(map_ordered(get_image, ids, workers=4)):
    assert image.dtype == np.float32 and image.shape == (height, width, 3)
    target[i] = image
target.flush()
(dest / "ready").write_text(str(len(ids)))
