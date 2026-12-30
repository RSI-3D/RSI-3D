"""Read the undistorted binary COLMAP model. Keep image and point order deterministic."""

from pathlib import Path
import hashlib
import math
import struct

import numpy as np

POINT = struct.Struct("<QdddBBBdQ")
IMAGE = struct.Struct("<idddddddi")
CAMERA = struct.Struct("<iiQQ")
U64 = struct.Struct("<Q")


def read_cameras(root):
    intrinsics = {}
    with (root / "cameras.bin").open("rb") as f:
        for _ in range(U64.unpack(f.read(8))[0]):
            uid, kind, w, h = CAMERA.unpack(f.read(CAMERA.size))
            if kind == 0:
                fx, cx, cy = struct.unpack("<3d", f.read(24))
                fy = fx
            elif kind == 1:
                fx, fy, cx, cy = struct.unpack("<4d", f.read(32))
            else:
                raise ValueError(
                    f"Undistort the images first. Camera {uid} has unsupported COLMAP model {kind}"
                )
            if not min(fx, fy) > 0 or not min(w, h) > 0:
                raise ValueError(f"Invalid calibration for camera {uid}")
            intrinsics[uid] = dict(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy)
    images = []
    with (root / "images.bin").open("rb") as f:
        for _ in range(U64.unpack(f.read(8))[0]):
            uid, *pose, cam_id = IMAGE.unpack(f.read(IMAGE.size))
            raw = bytearray()
            while True:
                c = f.read(1)
                if c == b"\0":
                    break
                if not c or len(raw) > 4096:
                    raise ValueError("Invalid COLMAP image name")
                raw.extend(c)
            name = raw.decode()
            if not name or Path(name).name != name or name in (".", ".."):
                raise ValueError("Expected flat, unique image filenames")
            f.seek(24 * U64.unpack(f.read(8))[0], 1)
            images.append(
                dict(id=uid, name=name, qvec=list(pose[:4]), tvec=list(pose[4:]), **intrinsics[cam_id])
            )
    if len({Path(v["name"]).stem for v in images}) != len(images):
        raise ValueError("Image stems must be unique")
    return sorted(images, key=lambda v: Path(v["name"]).stem)


def split(images, all_views=False):
    if all_views:
        return list(images), []
    return [r for i, r in enumerate(images) if i % 8], images[::8]


def cloud(root, train_ids):
    """Keep a point only when its track has at least one training observation."""
    data = (root / "points3D.bin").read_bytes()
    total = U64.unpack_from(data)[0]
    if total > len(data) // POINT.size:
        raise ValueError("Invalid points3D.bin")
    xyz = np.empty((total, 3), dtype=np.float32)
    rgb = np.empty((total, 3), dtype=np.uint8)
    used, pos = 0, 8
    for _ in range(total):
        _, x, y, z, r, g, b, _, n = POINT.unpack_from(data, pos)
        pos += POINT.size
        end = pos + 8 * n
        if end > len(data):
            raise ValueError("Truncated COLMAP point track")
        if any(idx in train_ids for idx, _ in struct.iter_unpack("<ii", memoryview(data)[pos:end])):
            xyz[used] = x, y, z
            rgb[used] = r, g, b
            used += 1
        pos = end
    if used < 4 or not np.isfinite(xyz[:used]).all():
        raise ValueError(f"Need at least four finite points with training tracks, found {used}")
    return xyz[:used], rgb[:used]


def cloud_hash(xyz, rgb):
    """Checksum of the binary PLY representation used for the released experiments."""
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
        + "".join(f"property float {k}\n" for k in ("x", "y", "z", "nx", "ny", "nz"))
        + "".join(f"property uchar {k}\n" for k in ("red", "green", "blue"))
        + "end_header\n"
    )
    buf = np.zeros(len(xyz), dtype=[("xyz", "<f4", 3), ("normal", "<f4", 3), ("rgb", "u1", 3)])
    buf["xyz"], buf["rgb"] = xyz, rgb
    h = hashlib.sha256(header.encode("ascii"))
    h.update(buf.tobytes())
    return h.hexdigest()


def matrix(cam):
    w, x, y, z = cam["qvec"]
    view = np.eye(4)
    view[:3, :3] = [
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ]
    view[:3, 3] = cam["tvec"]
    return view


def size(w, h):
    scale = w / min(w, 1600)
    return int(w / scale), int(h / scale)


def scene_split(scene, all_views=False):
    """Use calibrated field of view and the resolution of the supplied photographs."""
    from PIL import Image

    train, held = split(read_cameras(scene / "sparse/0"), all_views)
    if len(train) < 2:
        raise ValueError("Need at least two training cameras")
    # T&T supplies downscaled photos with original calibration. Do not read
    # held-out pixels in the fit process. The release scenes have one size each.
    with Image.open(scene / "images" / train[0]["name"]) as image:
        w, h = size(*image.size)
    for cam in held:
        cam.update(render_width=w, render_height=h)
    return train, held


def rendered_camera(cam, index):
    """Match the FastGS centered pinhole convention and float32 render matrices."""
    from types import SimpleNamespace
    import torch

    w, h = size(cam["width"], cam["height"])
    w, h = cam.get("render_width", w), cam.get("render_height", h)
    tx, ty = cam["width"] / (2 * cam["fx"]), cam["height"] / (2 * cam["fy"])
    near, far = 0.01, 100.0
    view = torch.as_tensor(
        np.linalg.inv(np.linalg.inv(matrix(cam))).astype(np.float32), device="cuda"
    ).T
    p = torch.tensor(
        [
            [1 / tx, 0, 0, 0],
            [0, 1 / ty, 0, 0],
            [0, 0, far / (far - near), -far * near / (far - near)],
            [0, 0, 1, 0],
        ],
        dtype=torch.float32,
        device="cuda",
    ).T
    return SimpleNamespace(
        image_width=w,
        image_height=h,
        uid=index,
        colmap_id=index,
        image_name=Path(cam["name"]).stem,
        FoVx=2 * math.atan(tx),
        FoVy=2 * math.atan(ty),
        znear=near,
        zfar=far,
        world_view_transform=view.contiguous(),
        projection_matrix=p.contiguous(),
        full_proj_transform=(view[None].bmm(p[None]))[0].contiguous(),
        camera_center=view.inverse()[3, :3].contiguous(),
    )
