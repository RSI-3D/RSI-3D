# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from __future__ import annotations

from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from trainer.common.lens import parse_strength

_VIGNETTING_COMMENT = "trainer natural_vignetting_v1 cos4_srgb_2.2"
_STRENGTH_COMMENT = "trainer natural_vignetting_strength_v2 "


def _lens_metadata(comments):
    values = [parse_strength(c[len(_STRENGTH_COMMENT):]) for c in comments if c.startswith(_STRENGTH_COMMENT)]
    if _VIGNETTING_COMMENT in comments:
        values.append(True)
    if len(values) > 1:
        raise ValueError("Ambiguous Gaussian PLY lens metadata")
    return {"natural_vignetting": values[0]} if values else {}


_MIP_COMMENT = "trainer mip_kernel_size_v1 "


def _mip_metadata(comments, verts, opacity_logits, rest_floats):
    headers = [c[len(_MIP_COMMENT):].split() for c in comments if c.startswith(_MIP_COMMENT)]
    if not headers:
        return {}
    if len(headers) != 1 or len(headers[0]) != 2 or "filter_3D" not in verts.dtype.names:
        raise ValueError("Invalid Gaussian PLY Mip metadata")
    kernel, degree = float(headers[0][0]), int(headers[0][1])
    footprint = np.asarray(verts["filter_3D"], dtype=np.float32)
    if (not np.isfinite(kernel) or kernel < 0 or degree < 0 or degree > 3
            or ((degree + 1)**2 - 1) * 3 > rest_floats or not np.all(np.isfinite(footprint))
            or np.any(footprint < 0)):
        raise ValueError("Invalid Gaussian PLY Mip filter, kernel size, or active SH degree")
    return dict(filter_3d=footprint, mip_kernel_size=kernel, active_sh_degree=degree,
                opacity_logits=opacity_logits)


_PLY_REQUIRED_FIELDS = (
    "x", "y", "z",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
    "opacity",
    "f_dc_0", "f_dc_1", "f_dc_2",
)


def load_ply(path: str | Path) -> dict[str, np.ndarray | float | None]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"ply not found: {path}")

    ply = PlyData.read(str(path))
    if "vertex" not in [el.name for el in ply.elements]:
        raise ValueError(f"ply {path} has no 'vertex' element")
    verts = ply["vertex"].data

    available = set(verts.dtype.names)
    missing = [f for f in _PLY_REQUIRED_FIELDS if f not in available]
    if missing:
        raise ValueError(f"ply {path} missing required fields: {missing}")

    means = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1).astype(np.float32)
    log_scales = np.stack(
        [verts["scale_0"], verts["scale_1"], verts["scale_2"]], axis=-1
    ).astype(np.float32)
    rot_quats = np.stack(
        [verts["rot_0"], verts["rot_1"], verts["rot_2"], verts["rot_3"]], axis=-1
    ).astype(np.float32)

    if not np.all(np.isfinite(means)):
        raise ValueError(f"ply {path}: non-finite means")
    if not np.all(np.isfinite(log_scales)):
        raise ValueError(f"ply {path}: non-finite log_scales")
    if not np.all(np.isfinite(rot_quats)):
        raise ValueError(f"ply {path}: non-finite rot_quats")

    quat_norms = np.linalg.norm(rot_quats, axis=-1)
    if np.any(quat_norms < 1e-8):
        raise ValueError(f"ply {path}: {(quat_norms < 1e-8).sum()} zero quaternions")

    opacity_logit = np.asarray(verts["opacity"], dtype=np.float32)
    opacity = 1.0 / (1.0 + np.exp(-opacity_logit))

    f_dc = np.stack(
        [verts["f_dc_0"], verts["f_dc_1"], verts["f_dc_2"]], axis=-1
    ).astype(np.float32)

    # INRIA's f_rest is channel-major; ours is coeff-major [coeff*3 + channel].
    rest_names = sorted(
        (nm for nm in available if nm.startswith("f_rest_")),
        key=lambda s: int(s.rsplit("_", 1)[-1]))
    features_rest = None
    if rest_names:
        fr = np.stack([verts[nm] for nm in rest_names], axis=-1).astype(np.float32)
        n, rest_floats = fr.shape
        features_rest = (fr.reshape(n, 3, rest_floats // 3)
                         .transpose(0, 2, 1).reshape(n, rest_floats))

    return {
        **_lens_metadata(ply.comments),
        **_mip_metadata(ply.comments, verts, opacity_logit, len(rest_names)),
        "means": means,
        "log_scales": log_scales,
        "rot_quats": rot_quats,
        "opacities": opacity.astype(np.float32),
        "color_logits": f_dc.astype(np.float32),
        "features_rest": features_rest,
    }


def write_gaussian_ply(gaussians: np.ndarray, path: str | Path,
                       features_rest: np.ndarray | None = None, *, natural_vignetting: float = 0.0,
                       filter_3d: np.ndarray | None = None, mip_kernel_size: float = 0.1,
                       active_sh_degree: int = 0) -> None:
    n = len(gaussians)
    rest_floats = features_rest.shape[1] if features_rest is not None and features_rest.size else 0
    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
    ]
    dtype += [(f"f_rest_{i}", "f4") for i in range(rest_floats)]
    dtype += [
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
    ]
    if filter_3d is not None:
        dtype.append(("filter_3D", "f4"))
    # Generate the exact plyfile header without materializing a full vertex
    # array.  Rows are converted and streamed in bounded chunks, which keeps
    # the transposed SH write in cache and avoids a multi-hundred-MB temporary.
    header_element = PlyElement.describe(np.empty(0, dtype=dtype), "vertex")
    strength = parse_strength(natural_vignetting)
    comments = []
    if filter_3d is not None:
        comments.append(f"{_MIP_COMMENT}{mip_kernel_size!r} {active_sh_degree}")
    if strength == 1:
        comments.append(_VIGNETTING_COMMENT)
    elif strength:
        comments.append(_STRENGTH_COMMENT + repr(strength))
    header = PlyData([header_element], text=False, comments=comments).header
    header = header.replace("element vertex 0", f"element vertex {n}", 1)

    fields_per_row = len(dtype)
    opacity = 9 + rest_floats
    coefficients = rest_floats // 3
    chunk_rows = 131_072
    with Path(path).open("wb", buffering=1024 * 1024) as stream:
        stream.write(header.encode("ascii"))
        stream.write(b"\n")
        if n == 0:
            return
        records = np.empty(min(chunk_rows, n), dtype=dtype)
        for start in range(0, n, chunk_rows):
            stop = min(start + chunk_rows, n)
            rows = records[:stop - start]
            fields = rows.view(np.float32).reshape(len(rows), fields_per_row)
            fields[:, :3] = gaussians["mean"][start:stop]
            fields[:, 3:6] = 0.0  # unused normals
            fields[:, 6:9] = gaussians["sh0"][start:stop]
            if rest_floats:
                # Trainer SH coefficients are coefficient-major. PLY stores
                # each channel contiguously; assignment performs fp16 -> fp32.
                fields[:, 9:opacity].reshape(len(rows), 3, coefficients)[:] = (
                    features_rest[start:stop]
                    .reshape(len(rows), coefficients, 3)
                    .transpose(0, 2, 1))
            rows["opacity"] = gaussians["opacity"][start:stop]
            fields[:, opacity + 1:opacity + 4] = gaussians["log_scale"][start:stop]
            fields[:, opacity + 4:opacity + 8] = gaussians["rot_quat"][start:stop]
            if filter_3d is not None:
                rows["filter_3D"] = filter_3d[start:stop]
            rows.tofile(stream)
