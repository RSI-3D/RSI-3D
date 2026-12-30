# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Read upcoming training views while the current CUDA work is running."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import islice
import math
import os
import random

import torch


def view_schedule(frame_count, camera_count, batch_size, steps, seed, balanced):
    rng = random.Random(seed)
    if balanced:
        if batch_size != 1:
            raise ValueError("Balanced sampling requires one view per step")
        stride = max(1, round(camera_count * 0.61803398875))
        while math.gcd(stride, camera_count) != 1:
            stride -= 1
        bins = min(20, frame_count)
        for step in steps:
            sweep, slot = divmod(step, camera_count)
            camera = (stride * slot + sweep) % camera_count
            stratum = (sweep + camera * 7) % bins
            frame = rng.randrange(
                stratum * frame_count // bins, (stratum + 1) * frame_count // bins
            )
            yield frame, [camera]
    else:
        for _ in steps:
            frame = rng.randrange(frame_count)
            yield frame, rng.choices(range(camera_count), k=batch_size)


def training_views(rgb, samples, lookahead=96, resident=False):
    cache_slots = {}
    cache = None
    queued_reads = {}
    loaded = set()

    def cache_key(frame, cameras):
        return frame, tuple(cameras)

    def enqueue(sample):
        frame, cameras = sample
        index = slice(cameras[0], cameras[0] + 1) if len(cameras) == 1 else cameras
        key = cache_key(frame, cameras)
        if key not in cache_slots:
            future = pool.submit(read, frame, cameras, index)
        else:
            if key not in loaded and key not in queued_reads:
                queued_reads[key] = pool.submit(read, frame, cameras, index)
            future = None
        return frame, cameras, index, key, future

    def read(frame, cameras, index):
        if file is None:
            return rgb[frame, index].pin_memory()
        batch = torch.empty((len(cameras), *image_shape), dtype=torch.uint8, pin_memory=True)
        for camera, image in zip(cameras, batch):
            offset = first + frame * frame_stride + camera * camera_stride
            remaining = memoryview(image.numpy()).cast("B")
            while remaining:
                size = os.preadv(file, [remaining], offset)
                if size == 0:
                    raise EOFError("Incomplete training image in RGB mapping")
                remaining = remaining[size:]
                offset += size
        return batch

    with ExitStack() as stack:
        # Reading the mapped byte range directly lets the kernel issue one
        # contiguous read per view on cold storage.
        file = None
        image_shape = rgb.shape[2:]
        if resident and not rgb.is_cuda and rgb.dtype == torch.uint8:
            samples = list(samples)
            batch_sizes = {len(cameras) for _, cameras in samples}
            if batch_sizes == {1}:
                frequencies = Counter(cache_key(frame, cameras) for frame, cameras in samples)
                free, total = torch.cuda.mem_get_info()
                # Keep room for cuDNN workspaces, optimizer state and the
                # rasterizer's data-dependent tile allocation.
                limit = max(0, min(free * 2 // 5, free - total // 2))
                capacity = limit // math.prod(image_shape)
                selected = [key for key, count in frequencies.most_common(capacity) if count > 1]
                if selected:
                    try:
                        cache = torch.empty((len(selected), *image_shape), dtype=rgb.dtype, device="cuda")
                    except torch.OutOfMemoryError:
                        pass
                    else:
                        cache_slots = {key: index for index, key in enumerate(selected)}
        if rgb.dtype == torch.uint8 and rgb[0, 0].is_contiguous():
            try:
                file = os.open(rgb.filename, os.O_RDONLY)
            except (AttributeError, OSError, RuntimeError):
                pass
        if file is not None:
            stack.callback(os.close, file)
            first = rgb.storage_offset()
            frame_stride, camera_stride = rgb.stride()[:2]
        workers = min(8, max(2, 2 * len(os.sched_getaffinity(0))))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers, thread_name_prefix="training-rgb"))
        pending = deque()
        source = iter(samples)

        def extend(count, first_reads=0):
            batch = list(islice(source, count))
            positions = range(min(first_reads, len(batch)), len(batch))
            dispatch = list(range(min(first_reads, len(batch)))) + sorted(
                positions, key=lambda slot: (batch[slot][0], batch[slot][1][0])
            )
            submitted = [None] * len(batch)
            for position in dispatch:
                submitted[position] = enqueue(batch[position])
            pending.extend(submitted)

        extend(lookahead, first_reads=workers)
        while pending:
            frame, cameras, index, key, future = pending.popleft()
            if len(pending) == lookahead // 2:
                extend(lookahead - len(pending))
            if future is not None:
                gpu = future.result().cuda(non_blocking=True)
            else:
                slot = cache_slots[key]
                gpu = cache[slot:slot + 1]
                if key not in loaded:
                    gpu.copy_(queued_reads.pop(key).result(), non_blocking=True)
                    loaded.add(key)
            yield frame, cameras, index, gpu
