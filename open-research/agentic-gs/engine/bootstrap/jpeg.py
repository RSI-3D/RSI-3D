"""Batched 4:2:0 JPEG decoding for training photographs."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, JpegImagePlugin
import torch

from bootstrap.native import addr, lib, resize


class Planes(ct.Structure):
    _fields_ = [("channel", ct.c_void_p * 4), ("pitch", ct.c_size_t * 4)]


def check(status):
    if status:
        raise RuntimeError(f"nvJPEG error {status}")


def decode_images(paths, target_size):
    # Validate every header before handing a batch of equally sized planar
    # output buffers to nvJPEG. Pillow handles other formats and samplings.
    size = None
    for path in paths:
        with Image.open(path) as im:
            if (
                im.format != "JPEG"
                or JpegImagePlugin.get_sampling(im) != 2
                or (size and im.size != size)
            ):
                return None
            size = im.size

    codec = ct.CDLL("libnvjpeg.so.12")
    handle = ct.c_void_p()
    check(codec.nvjpegCreateEx(2, None, None, 0, ct.byref(handle)))
    try:
        return run_decode(codec, handle, paths, size, target_size)
    finally:
        codec.nvjpegDestroy(handle)


def decode_batch(codec, handle, jobs, w, h):
    state = ct.c_void_p()
    check(codec.nvjpegJpegStateCreate(handle, ct.byref(state)))
    try:
        n = len(jobs)
        check(codec.nvjpegDecodeBatchedInitialize(handle, state, n, 1, 1))
        planes = [
            torch.empty((n, (h + s - 1) // s, (w + s - 1) // s), dtype=torch.uint8, device="cuda")
            for s in (1, 2, 2)
        ]
        images = (Planes * n)()
        for c, plane in enumerate(planes):
            for i, desc in enumerate(images):
                desc.channel[c] = plane.data_ptr() + i * plane.stride(0)
                desc.pitch[c] = plane.shape[2]
        data = [job.result() for job in jobs]
        inputs = (ct.c_char_p * n)(*data)
        sizes = (ct.c_size_t * n)(*map(len, data))
        check(codec.nvjpegDecodeBatched(handle, state, inputs, sizes, images, None))
        torch.cuda.synchronize()
        return planes
    finally:
        # Release entropy decode scratch before resizing or materializing RGB.
        codec.nvjpegJpegStateDestroy(state)


def run_decode(codec, handle, paths, size, target_size):
    w, h = size
    free = torch.cuda.mem_get_info()[0]
    # The GPU entropy decoder processes many images in parallel. Maximize
    # concurrency within available memory, leaving room for prior targets
    # and allowing for the compressed data as well as MCU coefficients.
    budget = free - (1400 << 20)
    groups = 1
    while groups < len(paths):
        n = (len(paths) + groups - 1) // groups
        prior = 12 * target_size[0] * target_size[1] * (len(paths) - n)
        if 7.9 * n * w * h + prior < budget:
            break
        groups += 1
    chunk = max(1, (56 << 20) // (w * h))
    result = []
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(p.read_bytes) for p in paths]
        for i in range(groups):
            start, end = i * len(paths) // groups, (i + 1) * len(paths) // groups
            planes = decode_batch(codec, handle, jobs[start:end], w, h)
            for part in zip(*(plane.split(chunk) for plane in planes)):
                m = part[0].size(0)
                rgb = planes[0].new_empty((m, 3, h, w))
                lib.yuvToRGB(m, w, h, *(addr(p) for p in part), addr(rgb))
                result.extend(resize(rgb, target_size).half().unbind())
            del part, rgb, planes
    return result
