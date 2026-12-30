# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Export trained Gaussians to PLY via double-buffered direct-float32 GPU packing."""

from __future__ import annotations

from pathlib import Path

import slangpy as spy

from trainer.backend.render.pipeline import TrainingPipeline
from trainer.common.lens import parse_strength
from trainer.data.ply import _MIP_COMMENT, _STRENGTH_COMMENT, _VIGNETTING_COMMENT

_EXPORT_SHADER = "primitives/gaussian/export_ply.slang"
_CHUNK_SPLATS = 131_072


def save_ply(pipeline: TrainingPipeline, path: str | Path) -> None:
    """Export the live gaussians as a 3DGS-format .ply (inverse of ``load_ply``)."""
    n = pipeline.primitives.count()
    if n == 0:
        raise ValueError("pipeline has 0 gaussians; nothing to save")

    b = pipeline.buffers
    config = pipeline.rasterizer.config
    rest_floats = b.sh.rest_floats if b.sh_enabled else 0
    has_filter_3d = 1 if config.mip_enabled else 0
    tail_floats = 8 + has_filter_3d
    out_cols = 6 + rest_floats + tail_floats

    col_names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    col_names += [f"f_rest_{i}" for i in range(rest_floats)]
    col_names += ["opacity", "scale_0", "scale_1", "scale_2",
                  "rot_0", "rot_1", "rot_2", "rot_3"]
    if has_filter_3d:
        col_names.append("filter_3D")

    strength = parse_strength(pipeline.rasterizer.natural_vignetting)
    comments = []
    if has_filter_3d:
        comments.append(f"{_MIP_COMMENT}{config.kernel_size!r} {pipeline.active_sh_degree}")
    if strength == 1:
        comments.append(_VIGNETTING_COMMENT)
    elif strength:
        comments.append(_STRENGTH_COMMENT + repr(strength))

    header_lines = ["ply", "format binary_little_endian 1.0"]
    for c in comments:
        header_lines.append(f"comment {c}")
    header_lines.append(f"element vertex {n}")
    for col_name in col_names:
        header_lines.append(f"property float {col_name}")
    header_lines.append("end_header\n")
    header_bytes = "\n".join(header_lines).encode("ascii")

    chunk_cap = min(n, _CHUNK_SPLATS)
    staging_bytes = chunk_cap * out_cols * 4
    gpu_staging = pipeline.device.create_buffer(
        size=staging_bytes,
        usage=(spy.BufferUsage.shader_resource
               | spy.BufferUsage.unordered_access
               | spy.BufferUsage.copy_source),
        label="export_ply_gpu_0",
    )
    rb_staging = pipeline.device.create_buffer(
        size=staging_bytes,
        usage=spy.BufferUsage.copy_destination,
        memory_type=spy.MemoryType.read_back,
        label="export_ply_rb_0",
    )
    features_buf = (b.sh.features_rest.storage if b.sh_enabled
                    else b.primitive.active_count.storage)
    kernel = pipeline.kernels.kernel(_EXPORT_SHADER, "packPlyCompactChunk")

    pipeline.runtime.wait_for_idle()
    with open(path, "wb", buffering=16 * 1024 * 1024) as f:
        f.write(header_bytes)
        for base in range(0, n, chunk_cap):
            cnt = min(chunk_cap, n - base)
            nbytes = cnt * out_cols * 4
            enc = pipeline.device.create_command_encoder()
            kernel.dispatch(
                command_encoder=enc,
                thread_count=[((cnt + 255) // 256) * 256, 1, 1],
                gaussians=b.primitive.values.storage,
                features_rest=features_buf,
                filter_3D=b.primitive.filter_3d.storage,
                out_floats=gpu_staging,
                base_idx=base,
                chunk_count=cnt,
                rest_floats=rest_floats,
                has_filter_3d=has_filter_3d,
                out_cols=out_cols,
            )
            enc.copy_buffer(rb_staging, 0, gpu_staging, 0, nbytes)
            with pipeline.gpu_lock:
                sid = pipeline.device.submit_command_buffer(enc.finish())
            pipeline.device.wait_for_submit(sid)
            f.write(memoryview(rb_staging.to_numpy())[:nbytes])
