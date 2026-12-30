"""Online radiance fit in projective coordinates. Hyperparameters use scene radius units."""

import ctypes as ct
import torch

START = 0.59
HISTORY = 0.17
PRECISION = 142.0
DETAIL = 0.865
MEDIUM = 0.666
HIGH = 1.0


def texture_level(cameras):
    # Robust high-frequency energy in full-resolution training samples.
    # Staggering one in 64 pixels keeps the reduction cheap.
    def sample(dx, dy):
        return torch.stack(
            [c.target[1, 2 + dy : -2 + dy : 8, 2 + dx : -2 + dx : 8] for c in cameras[:16]]
        )

    center = sample(0, 0).float()
    adjacent = sample(1, 0).float() + sample(-1, 0)
    adjacent += sample(0, -1)
    adjacent += sample(0, 1)
    high = (center - 0.25 * adjacent).abs().clamp_max_(0.12).mean().item()
    return max(0.0, min(1.0, (high - 0.007) / 0.012))


class Fit:
    def __init__(self, engine, radius):
        from native import lib

        self.radius = radius
        cams = engine.cameras
        self.texture = texture_level(cams)
        w, h = (max(c.width for c in cams) + 3) // 4, (max(c.height for c in cams) + 3) // 4
        self.poses = torch.tensor([c.pose[:] for c in cams], device="cuda", dtype=torch.float32)
        self.data = torch.full((len(cams), 15, h, w), -128, dtype=torch.int8, device="cuda")
        self.update = lib.learnBands
        self.extra = (ct.c_float(DETAIL),)
        self.raw = [ct.byref(c) for c in cams]
        self.bases = [ct.c_void_p(self.poses.data_ptr() + 68 * i) for i in range(len(cams))]
        self.stride = self.data.stride(0)
        self.update.restype = None
        self.w, self.h = w, h
        self.history = ct.c_float(HISTORY)
        self.precision = ct.c_float(PRECISION)
        self.base = self.data.data_ptr()
        self.workspace = ct.byref(engine.work)

    def add(self, index, camera, sched):
        arg = (self.bases[index], self.raw[index]) if self.extra else ()
        self.update(
            ct.byref(camera),
            ct.byref(sched),
            self.workspace,
            ct.c_void_p(self.base + index * self.stride),
            self.w,
            self.h,
            self.history,
            self.precision,
            *self.extra,
            *arg,
        )

    def export(self, pkg):
        from native import lib, addr

        variant = pkg["metadata"]["variant"]
        n, _, h, w = self.data.shape
        if variant in (19, 20, 22):
            if variant == 22:
                pkg["buffers"]["tones"] = self.data[:, 14].contiguous()
            total = n * 14 * h * w
            lengths = torch.empty(((total + 255) // 256,), dtype=torch.int32, device="cuda")
            lib.packPrefix.restype = None
            lib.packPrefix(
                addr(self.data), h * w, total, addr(lengths), ct.c_void_p(), int(variant != 19)
            )
            count = lengths.numel()
            if count <= 2048 * 2048:
                tmp = torch.empty(((count + 2047) // 2048,), dtype=torch.int32, device="cuda")
                lib.scanDirectory.restype = None
                lib.scanDirectory(addr(lengths), count, addr(tmp))
                offsets = lengths
            else:
                offsets = torch.cumsum(lengths, 0, dtype=torch.int32)
            words = int(offsets[-1].item())
            data = torch.empty((words + 1,), dtype=torch.int32, device="cuda")
            data[-1:].zero_()
            lib.packPrefix(addr(self.data), h * w, total, addr(offsets), addr(data), int(variant != 19))
            pkg["buffers"]["directory"] = offsets
            pkg["metadata"].update(height=h, width=w)
        pkg["buffers"].update(poses=self.poses, response=data)
        pkg["metadata"].update(radius=self.radius, roughness=self.texture)


class Field(ct.Structure):
    _fields_ = [
        ("poses", ct.c_void_p),
        ("neighbors", ct.c_void_p),
        ("texture", ct.c_uint64),
        ("count", ct.c_int),
        ("width", ct.c_int),
        ("height", ct.c_int),
    ]
    _fields_ += [
        (name, ct.c_float)
        for name in (
            "inv_radius",
            "orient",
            "exponent",
            "weight",
            "direction",
            "normalize",
            "regularizer",
        )
    ]

    _fields_ += [
        ("pixel", ct.c_int),
        ("balance", ct.c_float),
        ("coherence", ct.c_float),
        ("phase", ct.c_float),
    ]

    _fields_ += [
        (key, ct.c_float)
        for key in (
            "depthMix",
            "depthFocus",
            "edgeFade",
            "matching",
            "transfer",
            "alignBase",
            "occlusion",
            "tol",
            "fineWidth",
            "fineGain",
            "fineBalance",
            "fineCorr",
            "rangeGate",
            "spread",
            "bump",
            "tangent",
            "fade",
            "plane",
            "curvature",
            "power",
            "warp",
            "reach",
            "guard",
            "zBias",
            "scatter",
            "alignWarp",
            "alignEpi",
            "contrastFloor",
            "window",
            "angleClamp",
            "lightMix",
            "exponentGain",
            "exponentBase",
            "darkLimit",
            "nudge",
        )
    ]
    _fields_ += [("gainGrid", ct.c_uint64)]

    def configure(self, lib, pkg, guide=None, renderer=None):
        import weakref

        radius = pkg.metadata["radius"]
        self.frames = pkg.buffers["poses"]
        data = pkg.buffers["response"]
        variant = pkg.metadata["variant"]
        curvature = None
        if variant in (19, 20, 22):
            data = decode_prefix(pkg)
            variant = 15
        curvature = data[:, 10:]
        assert data.size(1) == 14
        self.phase = 1.0
        self.matching = 425.0
        self.transfer = 0.145
        self.occlusion = 500.0
        self.tol = 0.006
        t = pkg.metadata.get("roughness", 0.5)
        self.fineWidth = 0.76 + 0.32 * t
        self.fineGain = 1.1 + 0.15 * t
        self.fineBalance = 0.17 + 0.18 * t
        self.fineCorr = 0.181
        self.rangeGate = 900.0
        self.spread = 0.10
        self.bump = 2.25
        self.tangent = 0.968
        self.fade = 1.0
        self.plane = 0.85
        self.power = 3.16
        self.warp = 0.24
        self.reach = 0.52
        self.guard = 1300.0
        self.scatter = 0.174
        self.alignWarp = 0.59
        self.alignEpi = 0.9
        self.contrastFloor = 0.0018
        self.window = 3.2
        self.angleClamp = 0.0
        self.lightMix = 0.0
        self.darkLimit = 1.0
        self.exponentGain = 0.64
        self.exponentBase = -0.115
        self.nudge = 0.0
        self.curvature = 0.44 if curvature is not None else 0.0
        self.frames = self.frames.clone()
        self.frames[:, 15:].mul_(2.0)
        self.query = torch.empty(1024, dtype=torch.uint8, device="cuda")
        self.poses, self.neighbors = self.frames.data_ptr(), self.query.data_ptr()
        n, _, h, w = data.shape
        h, w = 2 * h, 2 * w
        self.count, self.height, self.width = n, h, w
        self.inv_radius = 1.0 / radius
        self.orient = 0.33
        self.exponent = 1.19 + 0.036 * t
        self.weight = 1.103 - 0.053 * t
        self.direction = 43.0
        self.normalize = 0.897
        self.regularizer = 1.64
        self.pixel = 1
        self.depthMix = 1.0
        self.depthFocus = 1.98
        self.edgeFade = 1.6
        self.balance = 1.27
        self.coherence = 0.175
        layers = (n + 15) // 16
        # Expand one texture slab at a time. The color and auxiliary
        # tensors never need a second, full-scene intermediate allocation.
        planes = 2 if curvature is None else 3
        gw, gh = (w + 3) // 4, (h + 3) // 4
        self.precision = torch.zeros((layers, gh, 16, gw, 4), dtype=torch.float16, device="cuda")
        self.atlas = torch.zeros((layers, planes * h, 16, w, 4), dtype=torch.float16, device="cuda")
        tones = pkg.buffers.get("tones")
        if tones is not None:
            axes = [(0, 0)]
            for r in (4, 16):
                axes.extend([(r, 0), (-r, 0), (0, r), (0, -r)])
            axes.extend([(7, 7), (-7, 7), (7, -7), (-7, -7), (0, 0), (0, 0), (0, 0)])
            table = torch.tensor(
                [[-x - y, x - y, -x + y, x + y] for x, y in axes], dtype=torch.float16, device="cuda"
            )
        for slab, chunk in enumerate(data.split(16)):
            color, aux = decode_bands(chunk)
            size = chunk.size(0)
            if guide is not None:
                # Projected, model-only guide in the lattice coordinates.
                # Preserve support flags for missing field estimates.
                signal = guide[slab * 16 : (slab + 1) * 16]
                color[..., 3].copy_(signal[:, 0] * (color[..., 3] > 0))
                aux[..., 0].copy_(signal[:, 2].clamp_(0.001, 50000.0))
            self.atlas[slab, :h, :size].copy_(color.transpose(0, 1))
            self.atlas[slab, h : 2 * h, :size].copy_(aux.transpose(0, 1))
            if curvature is not None:
                from torch.nn import functional as F

                high = F.pixel_shuffle(curvature[slab * 16 : (slab + 1) * 16], 2)[:, 0]
                bend = torch.stack((slope(high), slope(high >> 4)), dim=-1) * 0.5
                self.atlas[slab, 2 * h :, :size, :, :2].copy_(bend.transpose(0, 1))
                if guide is not None and renderer is not None:
                    # Restore the fine sampling of the model term in the
                    # fitted differences. Only this slab needs a dense guide.
                    from rsi_renderer import base_projection

                    pose = pkg.buffers["poses"][slab * 16 : (slab + 1) * 16]
                    fine = base_projection(renderer, pose, w, h, radius, True)
                    stencil(fine, self.atlas[slab, :, :size], 0.55, 0.55)
                    # Estimate the local energy of the fitted residual
                    # at one quarter of the horizontal and vertical resolution.
                    # The model provides an independent texture estimate.
                    residual = (
                        0.30 * color[..., 0] + 0.55 * color[..., 1] + 0.15 * color[..., 2]
                    ).float()

                    def contrast(image, scale):
                        smooth = F.avg_pool2d(image, 3, 1, 1, count_include_pad=False)
                        d = (image - smooth).abs().clamp_max_(0.12)
                        return F.avg_pool2d(d, 8, 4, 2, ceil_mode=True, count_include_pad=False) / scale

                    signal = contrast(residual, 0.008)
                    model = contrast(fine[:, 0, ::2, ::2].float() * (1.0 / 254.0), 0.015)
                    local = self.precision[slab, :, :size]
                    local[:, :, :, 0].copy_(((signal - 1) / (signal + 1)).transpose(0, 1))
                    local[:, :, :, 1].copy_(((model - 1) / (model + 1)).transpose(0, 1))
                    del fine, signal, residual, model, local
            if tones is not None:
                values = tones[slab * 16 : (slab + 1) * 16].int()

                def reconstruct(keys):
                    a = table[keys & 15].permute(0, 3, 1, 2)
                    return F.pixel_shuffle(a, 2)[:, 0]

                red, blue = reconstruct(values), reconstruct(values >> 4)
                green = -0.30 * red - 0.15 * blue
                delta = torch.stack((red + green, green, blue + green), dim=-1) * (color[..., 3:4] > 0)
                self.atlas[slab, :h, :size, :, :3].add_(delta.transpose(0, 1), alpha=1.3 / 1024)
            del color, aux
        tex = ct.c_uint64()
        lib.openTable.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.POINTER(ct.c_uint64)]
        lib.closeTable.argtypes = [ct.c_uint64]
        status = lib.openTable(self.atlas.data_ptr(), 16 * w, layers * planes * h, ct.byref(tex))
        if status:
            raise RuntimeError(f"Creating appearance table failed ({status})")
        self.texture = tex.value
        weakref.finalize(self, lib.closeTable, tex)
        grid = ct.c_uint64()
        status = lib.openTable(self.precision.data_ptr(), 16 * gw, layers * gh, ct.byref(grid))
        if status:
            raise RuntimeError(f"Creating variance table failed ({status})")
        self.gainGrid = grid.value
        weakref.finalize(self, lib.closeTable, grid)


def decode_prefix(pkg):
    from pathlib import Path

    n = pkg.buffers["poses"].shape[0]
    h, w = pkg.metadata["height"], pkg.metadata["width"]
    data = torch.empty((n, 14, h, w), device="cuda", dtype=torch.int8)
    decoder = ct.CDLL(str(Path(__file__).with_name("fit.so")))
    decoder.unpackPrefix.restype = None
    ptr = ct.c_void_p
    decoder.unpackPrefix(
        ptr(torch.cuda.current_stream().cuda_stream),
        ptr(pkg.buffers["response"].data_ptr()),
        ptr(pkg.buffers["directory"].data_ptr()),
        ptr(data.data_ptr()),
        n * 14 * h * w,
        h * w,
        int(pkg.metadata["variant"] != 19),
    )
    return data


def stencil(fine, atlas, first, fourth):
    """Use just the frozen Gaussian model to correct the derivative stencil.

    The online gradient used a model stencil twice as wide as the
    observation stencil. Add half the wide difference and subtract
    the narrow one on each axis. The fourth difference previously
    omitted the model contribution, so subtract that contribution too.
    Both corrections use shrinkage to limit sensitivity to aliasing.
    """
    from torch.nn import functional as F

    ref = fine[:, 0].float() * (1.0 / 254.0)
    h, w = ref.shape[1] // 2, ref.shape[2] // 2
    gray = F.pad(ref, (2, 2, 2, 2), mode="replicate")
    center = ref[:, ::2, ::2]
    for axis in (0, 1):

        def shifted(t):
            y = t if axis else 0
            x = 0 if axis else t
            return gray[:, 2 + y : 2 + y + 2 * h : 2, 2 + x : 2 + x + 2 * w : 2]

        direct = shifted(1) - shifted(-1)
        atlas[2 * h :, :, :, axis + 2].copy_(direct.transpose(0, 1))
        diff = 0.5 * (shifted(2) - shifted(-2)) - (shifted(1) - shifted(-1))
        quad = 1.5 * center + 0.25 * (shifted(2) + shifted(-2)) - shifted(1) - shifted(-1)
        atlas[h : 2 * h, :, :, 2 + axis].add_(diff.half().transpose(0, 1), alpha=first)
        atlas[2 * h :, :, :, axis].add_(quad.half().transpose(0, 1), alpha=fourth)


def slope(x):
    y = ((x & 15) - 7).half()
    return y.sign() * ((y.abs() * (1.0 / 1.36)).exp2() - 1.0) * 0.01


def decode_bands(data):
    from torch.nn import functional as F

    mask = data[:, 0:1] != -128
    z = data.half()
    y = F.pixel_shuffle(z[:, :4], 2) * (1.0 / 512)
    if MEDIUM != 1 or HIGH != 1:
        # Keep low frequency illumination, mid frequency and fine detail
        # in distinct bands so aliased observations can be attenuated.
        small = F.avg_pool2d(y, 2)
        broad = F.avg_pool2d(small, 3, 1, 1, count_include_pad=False)
        inner = small * (MEDIUM - HIGH) + broad * (1.0 - MEDIUM)
        y = y * HIGH + F.interpolate(inner, scale_factor=2, mode="bilinear", align_corners=False)
    cbcr = F.interpolate(z[:, 4:6], scale_factor=2, mode="bilinear", align_corners=False) * (1.0 / 1024)
    red, blue = cbcr.unbind(1)
    valid = F.interpolate(mask.half(), scale_factor=2, mode="nearest")[:, 0]
    g = y[:, 0] - 0.30 * red - 0.15 * blue
    guide = valid
    depth = torch.ones_like(guide)
    smooth = F.avg_pool2d(F.avg_pool2d(y, 2), 3, 1, 1, count_include_pad=False)[:, 0]
    smooth = F.interpolate(smooth[:, None], scale_factor=2, mode="bilinear", align_corners=False)[:, 0]
    grad = F.pixel_shuffle(data[:, 6:10], 2)[:, 0]
    extra = torch.stack((depth, smooth, slope(grad), slope(grad >> 4)), dim=-1)
    return torch.stack(((g + red) * valid, g * valid, (g + blue) * valid, guide * valid), -1), extra
