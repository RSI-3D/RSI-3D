# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Export trained Gaussians to PLY."""

from __future__ import annotations

from pathlib import Path


from trainer.backend.render.pipeline import TrainingPipeline
from trainer.data.ply import gaussian_ply_header


def save_ply(pipeline: TrainingPipeline, path: str | Path) -> None:
    """Export the live gaussians as a 3DGS-format .ply (inverse of ``load_ply``)."""
    primitives = pipeline.primitives
    count = primitives.count()
    if count == 0:
        raise ValueError("pipeline has 0 gaussians; nothing to save")
    rest_floats = primitives.sh.rest_floats if primitives.sh is not None else 0
    config = pipeline.rasterizer.config
    header, columns = gaussian_ply_header(count, rest_floats, config.mip_enabled,
        pipeline.rasterizer.natural_vignetting, config.kernel_size, pipeline.active_sh_degree)
    with Path(path).open("wb") as output:
        output.write(header)
        for block in primitives.ply_blocks(count, columns, config.mip_enabled):
            output.write(block)
