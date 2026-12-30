# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Export trained Gaussians to PLY."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import slangpy as spy

from trainer.backend.render.pipeline import TrainingPipeline
from trainer.data.ply import write_gaussian_ply


def _read_prefix_bytes(device: spy.Device, buf: spy.NDBuffer, nbytes: int, full_bytes: int) -> np.ndarray:
    """Read only the first ``nbytes`` of a GPU buffer to avoid slow slangpy full-buffer readback."""
    if nbytes >= int(full_bytes * 0.92):
        return np.frombuffer(buf.to_numpy(), dtype=np.uint8)[:nbytes]
    tmp = device.create_buffer(
        size=nbytes,
        usage=spy.BufferUsage.copy_destination | spy.BufferUsage.copy_source,
        memory_type=spy.MemoryType.device_local,
    )
    enc = device.create_command_encoder()
    enc.copy_buffer(tmp, 0, buf.storage, 0, nbytes)
    sid = device.submit_command_buffer(enc.finish())
    device.wait_for_submit(sid)
    return np.frombuffer(tmp.to_numpy(), dtype=np.uint8)[:nbytes]


def save_ply(pipeline: TrainingPipeline, path: str | Path) -> None:
    """Export the live gaussians as a 3DGS-format .ply (inverse of ``load_ply``)."""
    n = pipeline.primitives.count()
    if n == 0:
        raise ValueError("pipeline has 0 gaussians; nothing to save")
    dev = pipeline.device
    max_s = pipeline.max_splats
    g_stride = pipeline.primitives.dtype.itemsize
    raw_g = _read_prefix_bytes(dev, pipeline.primitives.storage.values, n * g_stride, max_s * g_stride)
    gaussians = np.frombuffer(raw_g, dtype=pipeline.primitives.dtype)[:n]
    features_rest_packed = None
    rest_floats = 0
    if pipeline.buffers.sh_enabled:
        sh = pipeline.buffers.sh
        rest_floats = sh.rest_floats
        r_bytes = n * sh.feat_uints * 4
        raw_r = _read_prefix_bytes(dev, sh.features_rest, r_bytes, max_s * sh.feat_uints * 4)
        features_rest_packed = np.frombuffer(raw_r, dtype=np.uint32)[:n * sh.feat_uints]
    config = pipeline.rasterizer.config
    footprints = (pipeline.buffers.primitive.filter_3d.to_numpy().view(np.float32)[:n]
                  if config.mip_enabled else None)
    write_gaussian_ply(gaussians, path, filter_3d=footprints,
                       mip_kernel_size=config.kernel_size, active_sh_degree=pipeline.active_sh_degree,
                       natural_vignetting=pipeline.rasterizer.natural_vignetting,
                       features_rest_packed=features_rest_packed, rest_floats=rest_floats)
