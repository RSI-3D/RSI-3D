# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Stratified sampling across time and the training views, with asynchronous I/O."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
import random

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


class TrainingImages:
    """Map local view indices back to admitted frames without a large gather."""
    def __init__(self, data, rows, columns):
        self.shape = (len(rows), len(columns), *data.shape[2:])
        self._data = data
        self._rows = rows
        self._columns = columns

    def __getitem__(self, indices):
        frame, camera = indices
        return self._data[self._rows[frame], self._columns[camera]]


class MappedViews:
    """Read the four dense fields of the supplied TensorDict memory map."""
    @classmethod
    def load(cls, path):
        return cls(Path(path) / '_tensordict')

    def __init__(self, directory):
        self.directory = directory
        self.metadata = json.loads((directory / 'meta.json').read_bytes())
        self.num_frames, self.num_cameras = self.metadata['shape']
        self.cameras = json.loads((directory / 'camera/meta.json').read_bytes())['data'][0]
        self.frames = [row[0] for row in json.loads((directory / 'frame/meta.json').read_bytes())['data']]

    def _tensor(self, key):
        field = self.metadata[key]
        dtype = getattr(torch, field['dtype'].removeprefix('torch.'))
        file = str(self.directory / (key + '.memmap'))
        return torch.from_file(file, size=math.prod(field['shape']), dtype=dtype).view(field['shape'])

    @property
    def duration(self):
        times = self._tensor('time')[:, 0, 0]
        return float(times[-1] - times[0] + (times[1] - times[0]))

    def at(self, frame, camera):
        requested = list(range(frame.start, frame.stop)) if frame is not None else self.frames
        if isinstance(camera, slice):
            camera = list(range(camera.start, camera.stop))
        if camera is None:
            camera = self.cameras
        by_id = {key: i for i, key in enumerate(self.frames)}
        rows = [by_id[key] for key in requested]
        columns = [self.cameras.index(key) for key in camera]
        rgb = TrainingImages(self._tensor('rgb').numpy(), rows, columns)
        ri = torch.tensor(rows, dtype=torch.long)[:, None]
        ci = torch.tensor(columns, dtype=torch.long)[None, :]
        fields = {key: self._tensor(key)[ri, ci] for key in ('w2c', 'intrinsic', 'time')}
        return SimpleNamespace(rgb=rgb, camera=camera, height=rgb.shape[2],
                               width=rgb.shape[3], **fields)


def indices(frames, cameras, steps):
    rng = random.Random(int(os.environ['FTGSPP_SEED']))
    stride = max(1, round(cameras * 0.61803398875))
    while math.gcd(stride, cameras) != 1:
        stride -= 1
    bins = min(20, frames)
    for i in range(steps):
        sweep, slot = divmod(i, cameras)
        c = (stride * slot + sweep) % cameras
        b = (sweep + c * 7) % bins
        f = rng.randrange(b * frames // bins, (b + 1) * frames // bins)
        yield f, c


def batches(rgb, steps):
    """Stage memory-mapped frames on workers and issue asynchronous H2D copies."""
    frames, cameras, h, w, _ = rgb.shape
    if isinstance(rgb, torch.Tensor):
        rgb = rgb.numpy()
    samples = iter(indices(frames, cameras, steps))
    n = min(96, steps)
    ring = torch.empty((n, h, w, 3), dtype=torch.uint8, pin_memory=True)
    queue = deque()
    with ThreadPoolExecutor(max_workers=min(16, n)) as pool:
        def fetch(i):
            pair = next(samples, None)
            if pair is not None:
                f, c = pair
                queue.append((i, f, c, pool.submit(np.copyto, ring[i].numpy(), rgb[f, c])))
        for i in range(n):
            fetch(i)
        stream = torch.cuda.Stream()
        pending = deque()
        while queue:
            i, f, c, future = queue.popleft()
            future.result()
            with torch.cuda.stream(stream):
                image = ring[i].cuda(non_blocking=True)
                ready = stream.record_event()
            pending.append((i, f, c, image, ready))
            if len(pending) < 5 and queue:
                continue
            while pending:
                j, f, c, image, ready = pending.popleft()
                ready.synchronize()
                fetch(j)
                image.record_stream(torch.cuda.current_stream())
                yield f, c, image
                if queue:
                    break
