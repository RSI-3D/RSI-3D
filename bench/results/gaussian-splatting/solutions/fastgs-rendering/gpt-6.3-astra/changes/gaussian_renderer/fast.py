"""Inference for fixed Gaussian models. Scratch is reused in stream order."""
import ctypes as ct
import math
from pathlib import Path

import torch

_lib = None


def library():
    global _lib
    if _lib is None:
        _lib = ct.CDLL(str(Path(__file__).with_name('inference.so')))
        ptr = ct.c_void_p
        i, f = ct.c_int, ct.c_float
        _lib.prepare.argtypes = [ptr, i] + [ptr]*10
        _lib.draw.argtypes = [ptr, i, i, i, f, f, f] + [ptr]*12
    return _lib


def ptr(t):
    return t.data_ptr()


def spatial_order(xyz):
    # Morton code in a bounded space, with finer spacing near the model center.
    p = xyz - xyz.median(0).values
    p = p / p.abs().median(0).values.clamp_min(1e-6)
    p = ((p / (1 + p.abs()) + 1) * 511.99).int()
    p = (p | (p << 16)) & 0x030000FF
    p = (p | (p << 8)) & 0x0300F00F
    p = (p | (p << 4)) & 0x030C30C3
    p = (p | (p << 2)) & 0x09249249
    code = p[:, 0] | (p[:, 1] << 1) | (p[:, 2] << 2)
    return torch.argsort(code, stable=True).int()


class Renderer:
    def __init__(self, pc, stream):
        xyz = pc.get_xyz
        self.lib = library()
        self.device = xyz.device
        self.stream = stream
        self.n = n = xyz.shape[0]
        self.positions = self.alloc(n, 4)
        self.cov = self.alloc(n, 8)
        self.sh = self.alloc((n + 31) // 32 * 32, 48, dtype=torch.int8)
        self.projected = self.alloc(n, 8)
        self.large = self.alloc(2*n, 4, dtype=torch.int32)
        opacity, scales, rotation = pc.get_opacity, pc.get_scaling, pc.get_rotation
        order = spatial_order(xyz)
        dc = pc.get_features_dc.contiguous()
        sh = pc.get_features_rest.contiguous()
        err = self.lib.prepare(
            stream, n, ptr(order), ptr(xyz), ptr(opacity), ptr(scales),
            ptr(rotation), ptr(dc), ptr(sh),
            ptr(self.positions), ptr(self.cov), ptr(self.sh),
        )
        if err:
            raise RuntimeError(f'CUDA prepare failed ({err})')
        self.tile_capacity = 0

    def alloc(self, *shape, dtype=torch.float32):
        return torch.empty(shape, device=self.device, dtype=dtype)

    def __call__(self, view, bg, mult):
        w, h = int(view.image_width), int(view.image_height)
        nt = ((w + 15) // 16) * ((h + 15) // 16)
        if nt > self.tile_capacity:
            # Tile counts, dense job list, overflow sizes and a visibility mask.
            # Allocate once for typical views. Larger images grow the buffers.
            self.tile_capacity = max(8192, nt)
            self.counts = self.alloc(3*self.tile_capacity + 8 + (self.n+31)//32, dtype=torch.int32)
            self.bins = self.alloc(self.tile_capacity, 4096, dtype=torch.int64)
            self.workspace = (
                ptr(self.positions), ptr(self.cov), ptr(self.sh),
                ptr(self.projected), ptr(self.large),
                ptr(self.counts), ptr(self.bins),
            )
        out = self.alloc(3, h, w)
        matrix = view.world_view_transform.contiguous()
        projection = view.full_proj_transform.contiguous()
        center = view.camera_center.contiguous()
        err = self.lib.draw(
            self.stream, self.n, w, h, math.tan(view.FoVx * 0.5),
            math.tan(view.FoVy * 0.5), mult,
            ptr(matrix), ptr(projection), ptr(center), ptr(bg),
            *self.workspace, ptr(out),
        )
        if err:
            raise RuntimeError(f'CUDA render failed ({err})')
        return {'render': out}


def inference(view, pc, bg, mult):
    stream = torch.cuda.current_stream().cuda_stream
    renderer = getattr(pc, '_inference_renderer', None)
    if renderer is None or renderer.stream != stream:
        renderer = pc._inference_renderer = Renderer(pc, stream)
    return renderer(view, bg, mult)
