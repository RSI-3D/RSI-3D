"""Validate registered cameras and give the fitter only training observations."""

import struct

import numpy as np


def decode(calibration, images, keys, train_names=None):
    """Validate all poses. Serialize only training observations and their used intrinsics."""
    if train_names is None:
        train_names = set(keys)
    if not train_names or not set(train_names) <= set(keys):
        raise ValueError("Invalid training subset")
    used = set()
    selected = []
    records = {}
    data = calibration
    (total,) = struct.unpack_from("<Q", data)
    if not 0 < total <= len(keys):
        raise ValueError("Bad intrinsic count")
    offset, intrinsics = 8, {}
    for _ in range(total):
        begin = offset
        id_, model, w, h = struct.unpack_from("<iiQQ", data, offset)
        offset += 24
        if id_ in intrinsics or not w or not h or model not in (0, 1):
            raise ValueError("Expected unique PINHOLE or SIMPLE_PINHOLE intrinsics")
        p = struct.unpack_from("<3d" if model == 0 else "<4d", data, offset)
        offset += 8 * len(p)
        fx, fy = p[0], p[0] if model == 0 else p[1]
        if not np.isfinite(p).all() or min(fx, fy) <= 0:
            raise ValueError("Invalid intrinsics")
        cx, cy = p[-2:]
        intrinsics[id_] = (np.array([fx / w, fy / h, cx / w, cy / h]), np.array([w, h]))
        records[id_] = data[begin:offset]
    if offset != len(data):
        raise ValueError("Invalid calibration payload")
    data = images
    (total,) = struct.unpack_from("<Q", data)
    if total != len(keys):
        raise ValueError(f"Expected {len(keys)} cameras, got {total}")
    offset, ids, result = 8, set(), {}
    for _ in range(total):
        begin = offset
        i, w, x, y, z, tx, ty, tz, k = struct.unpack_from("<i7di", data, offset)
        offset += 64
        end = data.index(b"\0", offset)
        name = data[offset:end].decode()
        if i in ids or name in result or name not in keys or k not in intrinsics:
            raise ValueError("Missing, unexpected or duplicate camera")
        ids.add(i)
        (count,) = struct.unpack_from("<Q", data, end + 1)
        offset = end + 9 + 24 * count
        if offset > len(data):
            raise ValueError("Truncated tracks")
        if name in train_names:
            selected.append(data[begin:offset])
            used.add(k)
        if (
            not np.isfinite([tx, ty, tz, w, x, y, z]).all()
            or abs(w * w + x * x + y * y + z * z - 1) > 1e-5
        ):
            raise ValueError("Expected finite translation and unit rotation")
        R = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )
        result[name] = (R, -R.T @ [tx, ty, tz], *intrinsics[k])
    if offset != len(data) or set(result) != set(keys):
        raise ValueError("Incomplete camera output")
    return (
        result,
        struct.pack("<Q", len(used)) + b"".join(records[i] for i in sorted(used)),
        struct.pack("<Q", len(selected)) + b"".join(selected),
    )


def world_to_camera(prediction):
    """Camera predicted by the all-view solver. No reference pose or alignment."""
    R, C, k, _ = prediction
    fx, fy, cx, cy = k
    return (
        R.T,
        -R @ C,
        float(2 * np.arctan(0.5 / fx)),
        float(2 * np.arctan(0.5 / fy)),
        float(2 * cx - 1),
        float(2 * cy - 1),
    )
