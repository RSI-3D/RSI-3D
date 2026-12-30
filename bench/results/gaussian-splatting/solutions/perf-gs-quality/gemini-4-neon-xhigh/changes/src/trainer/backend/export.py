# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Export trained Gaussians to PLY."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import slangpy as spy

from trainer.backend.render.pipeline import TrainingPipeline
from trainer.common.lens import parse_strength
from trainer.data.ply import _MIP_COMMENT, _STRENGTH_COMMENT, _VIGNETTING_COMMENT

_CHUNK_SPLATS = 262_144


def save_ply(pipeline: TrainingPipeline, path: str | Path) -> None:
    """Export the live gaussians as a 3DGS-format .ply (inverse of ``load_ply``)."""
    n = pipeline.primitives.count()
    if n == 0:
        raise ValueError("pipeline has 0 gaussians; nothing to save")

    sh = pipeline.buffers.sh
    rest_floats = sh.rest_floats if sh is not None else 0
    config = pipeline.rasterizer.config
    has_filter_3d = bool(config.mip_enabled)

    field_names = [
        "x", "y", "z", "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2",
        *(f"f_rest_{i}" for i in range(rest_floats)),
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    ]
    if has_filter_3d:
        field_names.append("filter_3D")
    ply_stride = len(field_names)

    base_words = 15 if has_filter_3d else 14
    rest_words = (rest_floats + 1) // 2
    stride_words = base_words + rest_words

    strength = parse_strength(pipeline.rasterizer.natural_vignetting)
    comments = []
    if has_filter_3d:
        comments.append(f"{_MIP_COMMENT}{config.kernel_size!r} {pipeline.active_sh_degree}")
    if strength == 1:
        comments.append(_VIGNETTING_COMMENT)
    elif strength:
        comments.append(_STRENGTH_COMMENT + repr(strength))

    header_lines = ["ply", "format binary_little_endian 1.0"]
    header_lines.extend(f"comment {c}" for c in comments)
    header_lines.append(f"element vertex {n}")
    header_lines.extend(f"property float {name}" for name in field_names)
    header_lines.append("end_header")
    header = ("\n".join(header_lines) + "\n").encode("ascii")

    kernel = pipeline.kernels.kernel("export/pack_ply.slang", "packPlyVertices")
    chunk_cap = min(n, _CHUNK_SPLATS)
    chunk_bytes = chunk_cap * stride_words * 4
    staging = pipeline.device.create_buffer(
        size=chunk_bytes,
        usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source,
        memory_type=spy.MemoryType.device_local,
    )
    readback = pipeline.device.create_buffer(
        size=chunk_bytes,
        usage=spy.BufferUsage.copy_destination,
        memory_type=spy.MemoryType.read_back,
    )
    features_buf = (sh.features_rest.storage if sh is not None
                    else pipeline.buffers.primitive.active_count.storage)
    filter_buf = pipeline.buffers.primitive.filter_3d.storage

    def _unpack_and_write(f, raw_bytes: np.ndarray, count: int) -> None:
        u32 = raw_bytes.view(np.uint32)[:count * stride_words].reshape(count, stride_words)
        f32 = u32[:, :base_words].view(np.float32)
        out = np.empty((count, ply_stride), dtype=np.float32)
        out[:, 0:3] = f32[:, 0:3]
        out[:, 3:6] = 0.0
        out[:, 6:9] = f32[:, 3:6]
        if rest_floats:
            out[:, 9:9 + rest_floats] = u32[:, base_words:].view(np.float16)[:, :rest_floats]
        op = 9 + rest_floats
        out[:, op:op + 8] = f32[:, 6:14]
        if has_filter_3d:
            out[:, op + 8] = f32[:, 14]
        f.write(memoryview(out))

    with open(path, "wb") as f, ThreadPoolExecutor(max_workers=1) as writer:
        f.write(header)
        pending = None
        for start in range(0, n, chunk_cap):
            count = min(chunk_cap, n - start)
            with pipeline.commands.recording("pack_ply"):
                pipeline.commands.dispatch(
                    kernel, "pack_ply",
                    thread_count=[count, 1, 1],
                    gaussians=pipeline.buffers.primitive.values.storage,
                    features_rest=features_buf,
                    filter_3d=filter_buf,
                    out_words=staging,
                    start=start,
                    chunk_count=count,
                    rest_floats=rest_floats,
                    max_splats=pipeline.max_splats,
                    has_filter_3d=1 if has_filter_3d else 0,
                    stride_words=stride_words,
                )
            with pipeline.gpu_lock:
                enc = pipeline.device.create_command_encoder()
                enc.copy_buffer(readback, 0, staging, 0, count * stride_words * 4)
                pipeline.device.submit_command_buffer(enc.finish())
            pipeline.runtime.wait_for_idle()
            with pipeline.gpu_lock:
                raw = readback.to_numpy()
            if pending is not None:
                pending.result()
            pending = writer.submit(_unpack_and_write, f, raw, count)
        if pending is not None:
            pending.result()
