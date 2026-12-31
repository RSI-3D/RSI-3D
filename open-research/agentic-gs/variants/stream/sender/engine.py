# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Python interface for the linear-motion rasterizer and optimizer."""

import ctypes as C
from pathlib import Path

import torch

from . import settings as cfg

FIELDS = (
    "means",
    "velocity_model",
    "scales",
    "quats",
    "opacities",
    "times",
    "durations",
    "marginal_gates",
    "sh_0",
    "sh_n",
)
SIZES = (3, 3, 3, 4, 1, 1, 1, 1, 3, 45)
RATES = FIELDS + ("color_correctors",)
POINTERS = (
    "p",
    "m",
    "v",
    "shgrad",
    "cc",
    "ccm",
    "ccv",
    "fixed",
    "grad_sum",
    "observations",
    "blobs",
    "boxes",
    "depth",
    "offset",
    "tile_start",
    "tile_end",
    "keys",
    "order",
    "ids",
    "sorted_keys",
    "sorted_order",
    "bucket_tile",
    "prefix",
    "partial_color",
    "partial_shape",
    "partial_alpha",
    "image",
    "target",
    "image_grad",
    "color_grad",
    "scratch",
    "large",
    "appearance",
    "calibration",
    "selection",
    "activity",
    "surface",
    "lens",
    "support",
    "impact",
    "ray_stats",
    "angular",
    "visible",
)


def library():
    lib = Path(__file__).with_name("fit_ops.so")
    if not lib.is_file():
        raise RuntimeError("Compile Agentic GS Stream with python build.py --only stream")
    return C.CDLL(str(lib))


def pack(gs, degree):
    bands = (degree + 1) ** 2 - 1
    return torch.cat(
        [getattr(gs, k).flatten(1).T for k in FIELDS[:-1]] + [gs.sh_n[:, :bands].flatten(1).T],
        dim=0,
    ).contiguous()


def camera(view, intrinsic, depth_ref, duration):
    v = view.tolist()
    center = -(view[:3, :3].T @ view[:3, 3])
    k = intrinsic.tolist()
    return [
        *v[0],
        *v[1],
        *v[2],
        *center.tolist(),
        k[0][0],
        k[1][1],
        k[0][2],
        k[1][2],
        0.0,
        duration / 6.0,
        depth_ref,
    ]


class Engine:
    def __init__(self, n, h, w, cams, degree=0):
        assert torch.cuda.current_stream() == torch.cuda.default_stream()
        self.lib = library()
        self.n = n
        self.h, self.w = h, w
        self.degree = degree
        device = "cuda"
        self.p = torch.zeros((20, n), device=device)
        self.m = torch.zeros_like(self.p)
        self.v = torch.zeros_like(self.p)
        # This implementation uses only DC color coefficients.
        self.appearance = torch.zeros(8, dtype=torch.float16, device=device)
        self.shgrad = torch.empty((n, 2), device=device)
        self.cc = torch.zeros((cams, 4, 3), device=device)
        self.ccm = torch.zeros_like(self.cc)
        self.ccv = torch.zeros_like(self.cc)
        self.fixed = torch.ones(n, dtype=torch.bool, device=device)
        self.grad_sum = torch.zeros(n, device=device)
        self.observations = torch.zeros_like(self.grad_sum)
        self.blobs = torch.empty((n, 8), device=device)
        self.boxes = torch.empty((n, 4), dtype=torch.int32, device=device)
        self.large = torch.empty(2 * n + 2, device=device, dtype=torch.int32)
        self.depth = torch.empty(n, device=device)
        self.offset = torch.empty(n, device=device, dtype=torch.int32)
        self.tiles = ((h + 7) // 8) * ((w + 7) // 8)
        self.selection = torch.ones((cams, self.tiles), device=device, dtype=torch.uint8)
        self.calibration = torch.zeros((3, cams, 4), device=device)
        self.activity = torch.zeros(n, device=device)
        self.support = torch.zeros((cams, h // 2, w // 2), device=device)
        self.angular = torch.zeros(28, device=device)
        self.visible = torch.zeros((cams, n), device=device)
        self.impact = torch.zeros((n, 2), device=device)
        self.surface = torch.empty((h, w, 4), device=device)
        self.tile_start = torch.empty(self.tiles, dtype=torch.int32, device=device)
        self.tile_end = torch.empty_like(self.tile_start)
        self.image = torch.empty((1, 3, h, w), device=device)
        self.target = torch.empty_like(self.image)
        self.image_grad = torch.empty((h, w, 4), device=device)
        self.lens = torch.zeros(3, device=device)
        self.color_grad = torch.empty((13, 4096), device=device)
        self.options = (C.c_int * 17)(n, w, h, 0, 0, 0, 0, 0, cams, 1, 0, 1, w, 0, 0, 1)
        self.full_image = self.image
        self.full_target = self.target
        self.stats = torch.empty(9 * h * w, device=device)
        self.ssim = torch.empty_like(self.image)
        self.derivative = torch.empty_like(self.image)
        self.bands = (C.c_float * 8)(*cfg.ORIENT)
        self.moments = (C.c_float * 4)(*cfg.MOMENTS)
        self.settled = False
        self.set_stride(1)
        self.sh_updates = self.sh_window = 0
        self.allocate(6 * n)

    def allocate(self, capacity):
        self.options[5] = capacity
        self.keys, self.order, self.ids, self.sorted_keys, self.sorted_order = [
            torch.empty(capacity, dtype=torch.int32, device="cuda") for _ in range(5)
        ]
        buckets = self.tiles + (capacity + 31) // 32
        self.bucket_tile = torch.empty(buckets, dtype=torch.int32, device="cuda")
        self.prefix = torch.empty((buckets, 64, 4), device="cuda")
        self.partial_color = torch.empty((capacity, 4), device="cuda")
        self.partial_shape = torch.empty_like(self.partial_color)
        self.ray_stats = torch.empty((capacity, 2), device="cuda")
        self.partial_alpha = torch.empty(capacity, device="cuda")
        self.scratch = torch.empty(16 * capacity + 8 * 1024**2, dtype=torch.uint8, device="cuda")
        self.pointers = (C.c_void_p * len(POINTERS))(
            *[getattr(self, name).data_ptr() for name in POINTERS]
        )

    def set_stride(self, stride):
        # Keep buffers at their full capacity. The rasterizer and SSIM see
        # only the contiguous prefix needed for the current sampling grid.
        h, w = self.h // stride, self.w // stride
        self.options[1], self.options[2] = w, h
        self.options[15] = stride
        self.image = self.full_image.view(-1)[: 3 * h * w].view(1, 3, h, w)
        self.target = self.full_target.view(-1)[: 3 * h * w].view(1, 3, h, w)
        # After the switch, the dense lattice supports full-resolution
        # contrast estimates with lower sampling noise.
        weight = cfg.SSIM_WEIGHT if stride > 1 else cfg.DENSE_SSIM
        if self.settled:
            weight = cfg.SETTLED[int(stride == 1)]
        self.reconstruction_weight = (1.0 - weight) / (3 * h * w)
        self.factor = -weight / (3 * (h - 10) * (w - 10))
        self.score = self.ssim.view(-1)[: 3 * h * w].view(1, 3, h, w)
        self.grad = self.derivative.view(-1)[: 3 * h * w].view(1, 3, h, w)

    def configure(
        self,
        cam,
        c,
        t,
        step,
        degree,
        rates,
        sh_step,
        stride=1,
        offset=(0, 0),
        local=False,
        native=0,
        side=0,
    ):
        self.options[16] = int(local)
        assert degree <= self.degree
        self.options[3] = (degree + 1) ** 2 - 1
        self.options[4] = degree
        self.options[7] = c
        self.options[9] = step
        self.options[10] = int(sh_step)
        self.sh_window += 1
        assert self.sh_window <= cfg.SH_INTERVAL
        self.options[11] = self.sh_window
        if sh_step:
            self.sh_updates += 1
            self.sh_window = 0
        view = list(cam)
        if native == 2:
            stride, offset = 1, (0, 0)
        if self.image.shape[-1] != self.w // stride or (t > 0.0) != self.settled:
            self.settled = t > 0.0
            self.set_stride(stride)
        dx, dy = offset
        # Keep the number of supervised rays for a crop exactly equal
        # to a strided view. Rotate crops independently of the stride phase.
        if native == 1:
            stride = 1
            dx = (side % 2) * (self.w // 2)
            dy = (side // 2 % 2) * (self.h // 2)
        self.options[15] = stride
        self.options[13], self.options[14] = dx, dy
        view[15] /= stride
        view[16] /= stride
        view[17] = (view[17] - 0.5 - dx) / stride + 0.5
        view[18] = (view[18] - 0.5 - dy) / stride + 0.5
        view[19] = t
        n = self.n
        count = max(self.sh_updates, 1)
        self.view = (C.c_float * 44)(
            *view,
            *[rates[k] for k in RATES],
            1 / (1 - 0.9**step),
            1 / (1 - 0.999**step),
            1 / (1 - 0.9**count),
            1 / (1 - 0.999**count),
            self.reconstruction_weight,
            cfg.ROBUST_EPS,
            cfg.OPACITY_PENALTY / n,
            cfg.SCALE_PENALTY / (3 * n),
            cfg.GATE_REWARD / n,
            2 * cfg.COLOR_PENALTY,
            cfg.SQUARED_WEIGHT,
        )

    def render(self, rgb):
        while True:
            status = self.lib.forward(
                self.options,
                self.view,
                self.pointers,
                C.c_void_p(rgb.data_ptr()),
                C.c_size_t(self.scratch.numel()),
            )
            if status == 0:
                return self.image
            if status < 0:
                raise RuntimeError(f"CUDA forward failed with error {-status}")
            self.allocate(int(status * 1.2) + 1024)

    def gradient(self):
        log_step = self.options[9] % 100 == 0 or self.options[9] == 1
        status = self.lib.ssimGrad(
            C.c_void_p(self.image.data_ptr()),
            C.c_void_p(self.target.data_ptr()),
            C.c_void_p(self.stats.data_ptr()),
            C.c_void_p(self.score.data_ptr()) if log_step else None,
            C.c_void_p(self.grad.data_ptr()),
            self.options[2],
            self.options[1],
            C.c_float(self.factor),
            C.c_float(self.reconstruction_weight),
            C.c_float(cfg.SQUARED_WEIGHT),
            C.c_float(cfg.ROBUST_EPS),
            self.moments if self.settled else None,
        )
        if status:
            raise RuntimeError(f"SSIM failed with CUDA error {-status}")
        if self.view[19] > 0.0 and (self.bands[0] or self.bands[1]):
            # Reuse SSIM temporary storage after its backward reduction.
            status = self.lib.orient(
                self.options,
                self.view,
                self.pointers,
                C.c_void_p(self.stats.data_ptr()),
                C.c_void_p(self.grad.data_ptr()),
                self.bands,
            )
            if status:
                raise RuntimeError(("orient", status))
        return self.score, self.grad

    def backward(self, derivative=None, extra=None):
        status = self.lib.backward(
            self.options,
            self.view,
            self.pointers,
            C.c_void_p(derivative.data_ptr()) if derivative is not None else None,
            C.c_void_p(extra.data_ptr()) if extra is not None else None,
        )
        if status:
            raise RuntimeError(f"CUDA backward failed with error {-status}")

    @torch.no_grad()
    def export(self, gs, cc, cameras):
        begin = 0
        for name, width in zip(FIELDS, SIZES):
            param = getattr(gs, name).flatten(1)
            value = self.p[begin : begin + width].T
            if value.size(1) < param.size(1):
                param.zero_()
            param[:, : value.size(1)].copy_(value)
            begin += width
        for j, cid in enumerate(cameras):
            layer = cc._correctors[cid]
            layer.mat.copy_(self.cc[j, :3])
            layer.vec.copy_(self.cc[j, 3])
