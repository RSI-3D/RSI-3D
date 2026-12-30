"""Render one shuffled sweep into the judge's dedicated GPU buffers."""

import json
import socket
import struct
from types import SimpleNamespace

from cuda_ipc import DeviceMemory

MATRICES = (
    "world_view_transform",
    "full_proj_transform",
    "projection_matrix",
    "camera_center",
)
POSE_FLOATS = 51
META = struct.Struct("<4dqqH")
PACKET_LIMIT = 128 * 1024
GPU_PROTOCOL = "judge-cuda-rgb-sweep-v1"


def pack_metadata(rows):
    parts = []
    for r in rows:
        name = r["image_name"].encode()
        parts.extend(
            (
                META.pack(
                    r["FoVx"],
                    r["FoVy"],
                    r["znear"],
                    r["zfar"],
                    r["uid"],
                    r["colmap_id"],
                    len(name),
                ),
                name,
            )
        )
    data = b"G" + b"".join(parts)
    if len(data) > PACKET_LIMIT:
        raise ValueError("Oversized camera manifest")
    return data


def cameras(poses, dimensions):
    return [
        SimpleNamespace(
            image_width=w,
            image_height=h,
            world_view_transform=p[:16].view(4, 4),
            full_proj_transform=p[16:32].view(4, 4),
            projection_matrix=p[32:48].view(4, 4),
            camera_center=p[48:],
        )
        for p, (w, h) in zip(poses, dimensions)
    ]


def decode_metadata(data, cams):
    if data[:1] != b"G":
        raise ValueError("Missing camera release")
    pos = 1
    for cam in cams:
        cam.FoVx, cam.FoVy, cam.znear, cam.zfar, cam.uid, cam.colmap_id, n = (
            META.unpack_from(data, pos)
        )
        pos += META.size
        cam.image_name = data[pos : pos + n].decode()
        pos += n
    if pos != len(data):
        raise ValueError("Bad camera manifest length")


def render(draw, quantize):
    import torch

    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as link:
        link.connect("/channel/frames")
        init = json.loads(link.recv(PACKET_LIMIT))
        dummy = init["warm"]
        for k in MATRICES:
            dummy[k] = torch.tensor(dummy[k], device="cuda", dtype=torch.float32)
        draw(SimpleNamespace(**dummy))
        shapes = init["dimensions"]
        poses = torch.empty(
            (len(shapes), POSE_FLOATS), device="cuda", dtype=torch.float32
        )
        cams = cameras(poses, shapes)
        mem = DeviceMemory()
        with (
            mem.open(bytes.fromhex(init["poses"])) as shared_poses,
            mem.open(bytes.fromhex(init["frames"])) as output,
        ):
            torch.cuda.synchronize()
            link.sendall(b"R")
            decode_metadata(link.recv(PACKET_LIMIT), cams)
            stream = torch.cuda.current_stream().cuda_stream
            mem.copy(poses.data_ptr(), shared_poses, poses.numel() * 4, stream)
            offset = 0
            for cam in cams:
                x = draw(cam)
                if (
                    x.shape != (3, cam.image_height, cam.image_width)
                    or not x.is_cuda
                    or not x.is_floating_point()
                ):
                    raise ValueError("Unexpected RGB frame")
                rgb = x.detach().float().clamp(0, 1)
                if quantize:
                    rgb = rgb.mul_(255).add_(0.5).to(torch.uint8)
                rgb = rgb.contiguous()
                n = rgb.numel() * rgb.element_size()
                mem.copy(
                    output + offset,
                    rgb.data_ptr(),
                    n,
                    torch.cuda.current_stream().cuda_stream,
                )
                offset += n
            torch.cuda.synchronize()
            link.sendall(b"F")
            if link.recv(1) != b"K":
                raise RuntimeError("Judge did not commit the sweep")
