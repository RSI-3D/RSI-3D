"""Inference for fixed Gaussian models. Scratch is reused in stream order."""

import ctypes as ct
import math
from pathlib import Path

import torch
from response import Field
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
            "grain",
            "grain_limit",
            "grain_color",
        )
    ]


from optics import filter_var, alpha_filter, alpha_bias

tune = Tune(
    filter_var, alpha_bias, 0.014, 6.45, 0.0, 8.0, linear, quartic, pedestal, curve, 0.0, 0.0, 0.0, 0.85
)
tune.compensation = alpha_filter
tune.alpha = 0.685 * alpha_bias
tune.chroma = 0.636
# Attenuate overshoot from the fine directional field.
tune.boost = -0.135
tune.contrast = 15.0
tune.soft = -0.098
tune.slope = -0.07
tune.grain = 0.89
tune.grain_limit = 1420.0
tune.grain_color = 0.57
support = 0.542

_lib = None


def library():
    global _lib
    if _lib is None:
        _lib = ct.CDLL(str(Path(__file__).with_name("inference.so")))
        ptr = ct.c_void_p
        i, f = ct.c_int, ct.c_float
        _lib.prepare.argtypes = [ptr, i] + [ptr] * 10 + [i]
        _lib.draw.argtypes = [ptr, i, i, i, f, f, f, Tune] + [ptr] * 13 + [Field]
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
    def __init__(self, pc, stream, pkg=None):
        xyz = pc.get_xyz
        self.lib = library()
        self.field = Field()
        gain = lens_strength(pc) if learn_lens else 1.0
        self.tune = Tune.from_buffer_copy(tune)
        if pkg is not None and "roughness" in pkg.metadata:
            # Preserve weak grain in smooth regions. Favor finer grain
            # as the measured amount of high-frequency detail rises.
            t = pkg.metadata["roughness"]
            self.tune.grain_color = 0.502 * (1.0 - 0.95 * t)
            self.tune.grain_limit = 1910.0 + 5250.0 * min(1.0, 4.0 * t)
            self.tune.grain = 0.884 - 0.198 * t
        self.tune.linear *= gain
        self.tune.quartic *= gain
        self.device = xyz.device
        self.stream = stream
        self.n = n = xyz.shape[0]
        self.positions = self.alloc(n, 4)
        self.cov = self.alloc(n, 8)

        self.projected = self.alloc(n, 10)
        self.large = self.alloc(2 * n, 4, dtype=torch.int32)
        opacity, scales, rotation = pc.get_opacity, pc.get_scaling, pc.get_rotation
        order = spatial_order(xyz)
        dc = pc.get_features_dc.contiguous()
        sh = pc.get_features_rest.contiguous()
        # The two higher bands share a scalar brightness component.
        # Detect exact channel equality in the loaded model, once.
        shared = torch.equal(sh[:, 3:], sh[:, 3:, :1].expand_as(sh[:, 3:]))
        self.tune.shared = float(shared)
        self.sh = self.alloc((n + 31) // 32 * 32, 48, dtype=torch.int8)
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
            int(shared),
        )
        if err:
            raise RuntimeError(f"CUDA prepare failed ({err})")
        self.tile_capacity = 0
        if pkg is not None and "response" in pkg.buffers:
            guide = None
            if pkg.metadata["variant"] in (13, 15, 16, 17, 19, 20, 22):
                if pkg.metadata["variant"] in (19, 20, 22):
                    h, w = pkg.metadata["height"], pkg.metadata["width"]
                else:
                    h, w = pkg.buffers["response"].shape[-2:]
                guide = base_projection(
                    self, pkg.buffers["poses"], 2 * w, 2 * h, pkg.metadata["radius"]
                )
            self.field.configure(self.lib, pkg, guide, self)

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
            self.bins = self.alloc(self.tile_capacity, 8192, dtype=torch.int64)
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


def prepare(model, pipe, bg, mult, pkg=None):
    renderer = Renderer(model, torch.cuda.current_stream().cuda_stream, pkg)

    def draw(camera):
        return renderer(camera, bg, mult)

    return draw


def base_projection(renderer, poses, w, h, radius, fine=False):
    """Evaluate frozen Gaussian brightness and distance on reference grids."""
    from types import SimpleNamespace

    n = poses.shape[0]
    if fine:
        # Center the even pixels of the new grid on the original sites.
        poses = poses.clone()
        poses[:, 9:11].mul_(2.0).sub_(0.5)
        poses[:, 15:17].mul_(2.0)
        w, h = 2 * w, 2 * h
    r = poses[:, :9].reshape(-1, 3, 3)
    center = poses[:, 12:15].contiguous()
    trans = -(r * center[:, None]).sum(2)
    v = torch.eye(4, device="cuda").repeat(n, 1, 1)
    v[:, :3, :3] = r
    v[:, :3, 3] = trans
    p = v.clone()
    p[:, 3] = p[:, 2]
    p[:, 0] = p[:, 0] * (poses[:, 15:16] / w) + p[:, 2] * (poses[:, 9:10] * 2 / w)
    p[:, 1] = p[:, 1] * (poses[:, 16:17] / h) + p[:, 2] * (poses[:, 10:11] * 2 / h)
    v = v.transpose(1, 2).contiguous()
    p = p.transpose(1, 2).contiguous()
    focal = poses[:, 15:17].tolist()
    blank = torch.zeros(3, device="cuda")
    out = torch.empty(n, 3, h, w, dtype=torch.float16, device="cuda")
    prev = renderer.field, renderer.tune
    renderer.field = Field()
    renderer.field.pixel = 2
    renderer.field.depthMix = 1.0
    renderer.field.depthFocus = 1.45
    renderer.field.plane = 0.72
    renderer.field.inv_radius = 1.0 / radius
    renderer.tune = Tune(0.28, -0.012, 0.007, 6.45) if fine else Tune(0.07, 0.0, 0.007, 6.45)
    renderer.tune.compensation = 0.95
    renderer.tune.shared = 1.0
    for j, (fx, fy) in enumerate(focal):
        cam = SimpleNamespace(
            image_width=w,
            image_height=h,
            FoVx=2 * math.atan(w / fx),
            FoVy=2 * math.atan(h / fy),
            world_view_transform=v[j],
            full_proj_transform=p[j],
            camera_center=center[j],
        )
        out[j].copy_(renderer(cam, blank, 0.5))
    renderer.field, renderer.tune = prev
    return out
