"""Inference for fixed Gaussian models. Scratch is reused in stream order."""

import ctypes as ct
import math
from pathlib import Path

import torch
import projected
from optics import linear, quartic, pedestal, curve, learn_lens, lens_strength


class Tune(ct.Structure):
    _fields_ = [
        (key, ct.c_float)
        for key in (
            "variance",
            "alpha",
            "stop",
            "threshold",
            "boost",
            "contrast",
            "linear",
            "quartic",
            "pedestal",
            "curve",
            "bias",
            "leak",
            "gamma",
            "chroma",
            "slope",
            "soft",
            "expose",
            "compensation",
            "shared",
            "translate",
            "zoom",
            "roll",
            "amount",
            "falloff",
            "prior",
            "axis",
            "biasdist",
            "distance",
            "agree",
            "balance",
            "band",
            "noise",
            "affine",
            "perspective",
            "rx",
            "ry",
            "rz",
            "rw",
            "bx",
            "by",
            "bz",
            "bw",
        )
    ]


from optics import filter_var, alpha_filter, alpha_bias

tune = Tune(
    filter_var, alpha_bias, 0.005, 7.98, 0.0, 8.0, linear, quartic, pedestal, curve, 0.0, 0.0, 0.0, 0.85
)
tune.compensation = alpha_filter
# Approximate faint tails and retain some light in translucent patches.
tune.stop = 0.0105
tune.threshold = 7.06
tune.leak = 0.275
# Recover weak luminance detail while softening high-contrast edges.
tune.boost = 0.027
tune.contrast = 20.0
tune.soft = -0.020
tune.slope = -0.161
support = 0.675
tune.amount = 1.23
tune.falloff = 92.0
tune.prior = 0.043
tune.axis = 0.12
tune.biasdist = 0.0025
tune.distance = 1.65
tune.agree = 0.24
tune.balance = 4.1

_lib = None


def library():
    global _lib
    if _lib is None:
        _lib = ct.CDLL(str(Path(__file__).with_name("inference.so")))
        ptr = ct.c_void_p
        i, f = ct.c_int, ct.c_float
        _lib.prepare.argtypes = [ptr, i] + [ptr] * 10 + [i]
        _lib.draw.argtypes = [ptr, i, i, i, f, f, f, Tune] + [ptr] * 13 + [projected.Field]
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
        gain = lens_strength(pc) if learn_lens else 1.0
        self.tune = Tune.from_buffer_copy(tune)
        self.tune.linear *= gain
        self.tune.quartic *= gain
        # A low fraction of observations per point indicates sparse
        # angular support. Reduce contrast and registration sensitivity.
        visibility = pc.visibility
        sparse = min(1.0, max(0.0, (0.415 - visibility) * 3.5))
        dense = min(1.0, max(0.0, (visibility - 0.48) * 4.0))
        self.tune.variance = 0.274 + 0.091 * sparse - 0.006 * dense - 0.056 * pc.bandwidth
        self.tune.alpha = -0.032 - 0.015 * sparse + 0.036 * dense
        self.tune.boost = -0.046 + 0.078 * dense - 0.036 * pc.bandwidth
        self.tune.slope -= 0.015
        self.tune.chroma = 0.51
        self.tune.balance *= 1.0 - 0.42 * sparse
        self.tune.falloff *= 1.0 + sparse
        self.tune.axis = 0.235 - 0.19 * sparse
        self.tune.band = 0.22 + 0.215 * dense + 0.055 * sparse
        self.tune.noise = 17250.0
        self.tune.translate = 1.0
        self.tune.zoom = 1.0
        self.tune.affine = 1.0
        self.tune.perspective = 1.0
        self.tune.roll = 1.0
        # Lateral color displacement is measured in native pixels.
        if hasattr(pc, "color_shift"):
            for key, value in zip(("rx", "ry", "rz", "rw", "bx", "by", "bz", "bw"), pc.color_shift):
                setattr(self.tune, key, 0.000072 * value)
        self.device = xyz.device
        self.stream = stream
        self.n = n = xyz.shape[0]
        self.positions = self.alloc(n, 4)
        self.cov = self.alloc(n, 8)

        self.projected = self.alloc(n, 8)
        self.large = self.alloc(2 * n, 4, dtype=torch.int32)
        opacity, scales, rotation = pc.get_opacity, pc.get_scaling, pc.get_rotation
        order = spatial_order(xyz)
        dc = pc.get_features_dc.contiguous()
        packed = hasattr(pc, "packed")
        if packed:
            sh = pc.packed
            shared = False
        else:
            sh = pc.get_features_rest.contiguous()
            shared = torch.equal(sh, sh[:, :, :1].expand_as(sh))
        self.tune.shared = float(shared)
        self.sh = self.alloc((n + 31) // 32 * 32, 32 if shared else 48, dtype=torch.int8)
        err = self.lib.prepare(
            stream,
            n,
            ptr(order),
            ptr(xyz),
            ptr(opacity),
            ptr(scales),
            ptr(rotation),
            ptr(dc),
            ptr(sh),
            ptr(self.positions),
            ptr(self.cov),
            ptr(self.sh),
            (-1 if packed else int(shared)),
        )
        if err:
            raise RuntimeError(f"CUDA prepare failed ({err})")
        self.field = projected.Field()
        if hasattr(pc, "field"):
            projected.bind(self, *pc.field)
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
            self.counts = self.alloc(
                3 * self.tile_capacity + 8 + (self.n + 31) // 32, dtype=torch.int32
            )
            self.bins = self.alloc(self.tile_capacity + 384, 16384, dtype=torch.int64)
            self.workspace = (
                ptr(self.positions),
                ptr(self.cov),
                ptr(self.sh),
                ptr(self.projected),
                ptr(self.large),
                ptr(self.counts),
                ptr(self.bins),
            )
        out = self.alloc(3, h, w)
        temp = torch.empty_like(out)
        matrix = view.world_view_transform.contiguous()
        projection = view.full_proj_transform.contiguous()
        center = view.camera_center.contiguous()
        err = self.lib.draw(
            self.stream,
            self.n,
            w,
            h,
            math.tan(view.FoVx * 0.5),
            math.tan(view.FoVy * 0.5),
            support,
            self.tune,
            ptr(matrix),
            ptr(projection),
            ptr(center),
            ptr(bg),
            *self.workspace,
            ptr(out),
            ptr(temp),
            self.field,
        )
        if err:
            raise RuntimeError(f"CUDA render failed ({err})")
        return out


def prepare(model, pipe, bg, mult):
    renderer = Renderer(model, torch.cuda.current_stream().cuda_stream)

    def draw(camera):
        return renderer(camera, bg, mult)

    return draw
