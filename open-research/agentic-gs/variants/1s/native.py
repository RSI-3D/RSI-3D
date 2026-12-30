"""Persistent GPU training buffers and the ABI shared with the CUDA kernels."""

import ctypes as ct
from pathlib import Path
import torch

lib = ct.CDLL(str(Path(__file__).with_name("fit.so")))
lib.resizeImages.restype = None
lib.yuvToRGB.restype = None


def addr(tensor):
    return ct.c_void_p(tensor.data_ptr())


def resize(batch, size):
    n, c, h, w = batch.shape
    if size == (w, h):
        return batch.float().mul_(1 / 255)
    ow, oh = size
    tmp = batch.new_empty((n, c, h, ow))
    output = torch.empty((n, c, oh, ow), dtype=torch.float32, device="cuda")
    lib.resizeImages(n, w, h, ow, oh, addr(batch), addr(tmp), addr(output))
    return output


class Camera(ct.Structure):
    _fields_ = [
        ("pose", ct.c_float * 17),
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("image", ct.c_void_p),
        ("dx", ct.c_float),
        ("dy", ct.c_float),
        ("filter", ct.c_float),
        ("offset", ct.c_void_p),
    ]


class Schedule(ct.Structure):
    _fields_ = [
        (name, ct.c_float)
        for name in ("position", "scale", "rotation", "opacity", "dc", "sh", "dssim", "mult")
    ]
    _fields_ += [("degree", ct.c_int), ("iteration", ct.c_int), ("inv_radius", ct.c_float)]
    _fields_ += [
        ("stride", ct.c_int),
        ("phase", ct.c_int),
        ("mono", ct.c_int),
        ("filter_var", ct.c_float),
        ("sharpness", ct.c_float),
        ("beta", ct.c_float),
    ]
    _fields_ += [
        ("travel", ct.c_float),
        ("local_lr", ct.c_float),
        ("penalty", ct.c_float),
        ("importance", ct.c_int),
        ("sparse", ct.c_int),
    ]
    _fields_ += [("bins", ct.c_void_p)]
    _fields_ += [
        ("linear", ct.c_float),
        ("quartic", ct.c_float),
        ("pedestal", ct.c_float),
        ("failed", ct.c_void_p),
        ("curve", ct.c_float),
        ("relative_scale", ct.c_float),
        ("transparency", ct.c_float),
        ("axis_power", ct.c_float),
        ("axis_norm", ct.c_float),
        ("depth_move", ct.c_float),
        ("look_pos", ct.c_float),
        ("look_alpha", ct.c_float),
        ("look_shape", ct.c_float),
        ("look_dc", ct.c_float),
        ("epsilon", ct.c_float),
        ("color_rate", ct.c_float),
        ("radius_limit", ct.c_float),
        ("area_limit", ct.c_float),
        ("radius_decay", ct.c_float),
        ("max_stretch", ct.c_float),
        ("relative_radius", ct.c_float),
        ("cull_alpha", ct.c_float),
        ("skip_grad", ct.c_float),
        ("cull_size", ct.c_float),
        ("tstop", ct.c_float),
        ("astop", ct.c_float),
        ("unpremultiply", ct.c_int),
        ("zbuf", ct.c_void_p),
        ("pitch", ct.c_int),
        ("depth_grid", ct.c_int),
        ("occlude", ct.c_float),
        ("guard", ct.c_float),
        ("depth_radius", ct.c_float),
        ("depth_max", ct.c_float),
        ("chroma_sh", ct.c_float),
        ("upper", ct.c_float),
        ("regularize", ct.c_float),
        ("luma", ct.c_float),
        ("beta1", ct.c_float),
        ("pos_momentum", ct.c_float),
        ("wide_rate", ct.c_float),
        ("size_rate", ct.c_float),
        ("near_rate", ct.c_float),
        ("rot_power", ct.c_float),
        ("compensation", ct.c_float),
    ]
    _fields_ += [
        (key, ct.c_float) for key in ("smooth", "sscontrast", "sslevel", "chroma", "focus", "exprate")
    ]
    _fields_ += [("expstart", ct.c_int)]
    _fields_ += [(key, ct.c_float) for key in ("edges", "edge_l2", "ss_power")]
    _fields_ += [("contract", ct.c_float), ("grad_gate", ct.c_float), ("logit_bias", ct.c_float)]

    _fields_ += [("backup", ct.c_void_p)] + [
        (key, ct.c_int) for key in ("cols", "rows", "channels", "basis")
    ]


class Workspace(ct.Structure):
    _fields_ = [
        (name, ct.c_void_p)
        for name in (
            "splat",
            "grad",
            "keys",
            "ids",
            "keys_out",
            "ids_out",
            "count",
            "ranges",
            "buckets",
            "checkpoints",
            "colors",
            "image_grads",
            "large",
            "visible",
        )
    ]
    _fields_ += [("capacity", ct.c_int)]


def make_cameras(views):
    cameras = []
    poses = torch.stack([v.matrix.T for v in views]).cpu().numpy()
    centers = torch.stack([v.center for v in views]).cpu().numpy()
    for view, pose, center in zip(views, poses, centers):
        h, w = view.image.shape[1:]
        args = [*pose[:3, :3].ravel(), *pose[:3, 3], *center, w / (2 * view.tanx), h / (2 * view.tany)]
        camera = Camera((ct.c_float * 17)(*args), w, h, addr(view.image), 0.0, 0.0, 0.3)
        camera.target = view.image
        cameras.append(camera)
    return cameras


def subsample(cameras, offset_x, offset_y):
    """Pixel lattice with camera center and filter variance in sample units."""
    result = []
    for c in cameras:
        img = c.target[:, offset_y::2, offset_x::2].contiguous()
        h, w = img.shape[1:]
        v = Camera.from_buffer_copy(c)
        v.image = addr(img)
        v.target = img
        v.width, v.height = w, h
        v.pose[15] *= 0.5
        v.pose[16] *= 0.5
        v.dx = 0.25 * (c.width - 1) - 0.5 * (offset_x + w - 1)
        v.dy = 0.25 * (c.height - 1) - 0.5 * (offset_y + h - 1)
        v.filter = 0.075
        result.append(v)
    return result


def block(x):
    return torch.cat((x.reshape(x.shape[0], 3), torch.zeros_like(x[:, :1])), dim=1)


def pack_sh(model):
    """Pad the 15 non-DC terms to two aligned groups of eight for each channel."""
    n, terms, _ = model._features_rest.shape
    sh = torch.nn.functional.pad(model._features_rest, (0, 0, 0, 16 - terms))
    return sh.half().reshape(n, 2, 8, 3).permute(1, 3, 0, 2).contiguous().reshape(6, n, 8)


class Renderer:
    def __init__(self, model, views, background):
        self.cameras = make_cameras(views)
        self.background = ct.c_float(float(background))
        self.params = [
            torch.cat((model._xyz, model._opacity), dim=1),
            block(model._scaling),
            model._rotation.contiguous(),
            block(model._features_dc[:, 0]),
            pack_sh(model),
        ]
        self.state = [[torch.zeros_like(p, dtype=torch.int16) for p in self.params] for _ in range(2)]
        self.memory = {}
        self.work = Workspace()
        self.work.capacity = 0
        self.n_storage = 0
        self.allocate()
        self.set_data()

    def align(self, ids):
        lib.alignInitial.restype = None
        lib.alignInitial(self.n, self.ptrs, addr(ids))

    def alloc(self, name, *shape, dtype=torch.float32):
        a = torch.empty(shape, device="cuda", dtype=dtype)
        self.memory[name] = a
        setattr(self.work, name, addr(a))

    def allocate(self):
        self.tiles = max(((c.width + 7) // 8) * ((c.height + 7) // 8) for c in self.cameras)
        size = max(c.width * c.height for c in self.cameras)
        self.alloc("count", 3, dtype=torch.int)
        self.alloc("ranges", self.tiles, 2, dtype=torch.int)
        self.alloc("colors", size, 4)
        self.alloc("image_grads", size, 4)
        self.reserve(max(500000, self.params[0].shape[0] * 8))

    def reserve(self, capacity):
        self.work.capacity = capacity
        groups = self.tiles + (capacity + 31) // 32
        for name in ("keys", "ids", "keys_out", "ids_out"):
            self.alloc(name, capacity, dtype=torch.int)
        self.alloc("buckets", groups, 2, dtype=torch.int)
        self.alloc("checkpoints", groups, 128, 4, dtype=torch.float16)

    def set_data(self, clear=True):
        self.n = self.params[0].shape[0]
        if self.n > self.n_storage:
            self.n_storage = int(self.n * 1.5)
            self.alloc("visible", self.n_storage, dtype=torch.uint8)
            self.alloc("splat", self.n_storage, 8)
            self.alloc("grad", self.n_storage, 6)
            self.alloc("large", self.n_storage, 4, dtype=torch.int)
        # copyModel initializes statistics and the two active harmonic
        # gradient bands. Avoid clearing those arrays twice.
        self.stats = torch.empty((self.n, 4), device="cuda")
        self.sh_grad = torch.empty_like(self.params[4])
        if clear:
            self.stats.zero_()
            self.sh_grad.zero_()
        arrays = self.params + self.state[0] + self.state[1] + [self.stats, self.sh_grad]
        assert all(t.is_contiguous() for t in arrays)
        self.ptrs = (ct.c_void_p * len(arrays))(*(t.data_ptr() for t in arrays))

    def step(self, camera, schedule, l2=0.0, threshold=0.20):
        while True:
            count = lib.trainStep(
                self.n,
                ct.byref(camera),
                self.ptrs,
                ct.byref(schedule),
                ct.byref(self.work),
                self.background,
                ct.c_float(l2),
                ct.c_float(threshold),
            )
            if count < 0:
                raise RuntimeError(f"CUDA renderer failed ({count})")
            if count <= self.work.capacity:
                return count
            self.reserve((count * 3) // 2)

    def export(self, model, path):
        pos, scale, quat, dc, sh = self.params
        model._xyz, model._opacity = pos[:, :3], pos[:, 3:]
        model._scaling, model._rotation = scale[:, :3], quat
        model._features_dc = dc[:, None, :3]
        terms = (model.max_sh_degree + 1) ** 2 - 1
        if getattr(self, "radiance", None) is not None:
            model._features_rest = self.radiance.transpose(1, 2)
        else:
            coeffs = sh.reshape(2, 3, self.n, 8).permute(2, 0, 3, 1).reshape(self.n, 16, 3)
            model._features_rest = coeffs[:, :terms].float()
        model.save_ply(str(path))


def add_stereo(
    engine,
    cameras,
    radius,
    budget,
    step,
    size,
    logit,
    rounds,
    texture,
    support,
    bias,
    thin,
    distant=None,
    lens=None,
    config=None,
):
    n = len(cameras)
    width = max(c.width for c in cameras)
    height = max(c.height for c in cameras)
    pitch = width
    count = (width // step) * (height // step) * n

    def buf(b):
        return torch.empty(b, dtype=torch.uint8, device="cuda")

    # Cameras originate in the fixed preparation module.
    array = (type(cameras[0]) * n)(*cameras)
    cam_buf = buf((ct.sizeof(Camera) + 16) * n)
    aux = buf(count * 16)
    atlas = buf(((n + 15) // 16) * 16 * height * pitch * 4)
    depth = buf(32 * count)
    raw = torch.empty((3, count, 4), dtype=torch.float32, device="cuda")
    scratch = result = None
    if lens is not None:
        scratch = buf(16 * 12288 * (n + 2) + 8 * n)
        result = torch.empty(n + 1, device="cuda")
    else:
        lens = (0.0, 0.0, 0.0)
    design = (ct.c_float * len(config))(*config)
    slots = buf(8 * (1 << 22)) if config[0] else None
    err = lib.matchDepth(
        array,
        n,
        engine.ptrs,
        engine.n,
        ct.c_float(radius),
        step,
        width,
        height,
        addr(cam_buf),
        addr(aux),
        addr(atlas),
        addr(depth),
        addr(raw),
        ct.c_float(size),
        ct.c_float(logit),
        rounds,
        ct.c_float(texture),
        ct.c_float(support),
        ct.c_float(bias),
        None if scratch is None else addr(scratch),
        None if result is None else addr(result),
        *(ct.c_float(x) for x in lens),
        design,
        addr(slots) if slots is not None else None,
    )
    if err:
        raise RuntimeError(f"Stereo failure {err}")
    engine.calibration = result
    ids = select_seeds(raw, count, budget)
    k = ids.numel()
    extra = 0
    points = distant[0]
    if points:
        sky = torch.empty((3, points, 4), device="cuda", dtype=torch.float)
        lib.distantSeeds(
            addr(cam_buf),
            n,
            addr(depth),
            addr(aux),
            width // step,
            height // step,
            step,
            addr(sky),
            points,
            ct.c_float(radius),
            *(ct.c_float(x) for x in distant[1:]),
        )
        best = select_seeds(sky, points, points)
        extra = best.numel()
    if k:
        n0 = engine.n
        # All SH entries and moments are zero at initialization.
        arrays = [torch.empty((n0 + k + extra, 4), device="cuda") for _ in range(4)]
        for dst, old in zip(arrays, engine.params):
            dst[:n0].copy_(old)
        engine.params = arrays + [
            torch.zeros((4, n0 + k + extra, 8), dtype=torch.float16, device="cuda")
        ]
        engine.state = [
            [torch.zeros_like(t, dtype=torch.int16) for t in engine.params] for _ in range(2)
        ]
        engine.set_data()
        lib.gatherSeeds(addr(raw), count, addr(ids), k, n0, engine.ptrs, ct.c_float(thin))
        if extra:
            lib.gatherSeeds(addr(sky), points, addr(best), extra, n0 + k, engine.ptrs, ct.c_float(1.7))
    return k + extra


def copy_model(
    engine,
    indices,
    parents=0,
    reset=0,
    bands=6,
    sep=0.66,
    shrink=0.57,
    other=0.17,
    ceiling=2.5,
    alpha_factor=0.0,
    shape_factor=0.0,
    split_rms=0.0,
):
    n = indices.numel()
    old_n = engine.n
    before = engine.params, engine.state, engine.stats, engine.sh_grad
    src = engine.ptrs
    engine.params = [torch.empty((n, 4), device="cuda") for _ in range(4)]
    # Only groups 0, 1 and 3 are live with shared high-order brightness.
    engine.params.append(torch.empty((4, n, 8), device="cuda", dtype=torch.float16))
    engine.state = [[torch.empty_like(x, dtype=torch.int16) for x in engine.params] for _ in range(2)]
    engine.set_data(clear=False)
    order = indices.int()
    lib.copyModel(
        src,
        engine.ptrs,
        addr(order),
        old_n,
        n,
        parents,
        reset,
        bands,
        ct.c_float(sep),
        ct.c_float(shrink),
        ct.c_float(other),
        ct.c_float(ceiling),
        ct.c_float(alpha_factor),
        ct.c_float(shape_factor),
        ct.c_float(split_rms),
    )
    del before


def fit_geometry(engine, order, anchors, adapt, align, thin, adjust):
    copy_model(engine, order, bands=0)
    lib.geometry(
        engine.n,
        engine.ptrs,
        addr(order),
        anchors,
        ct.c_float(adapt),
        ct.c_float(align),
        ct.c_float(thin),
        ct.c_float(adjust),
    )


def finish_model(engine, strength, mono, chroma=False, direct=True):
    dst = None
    if direct and mono:
        if getattr(engine, "radiance", None) is None:
            engine.radiance = torch.empty((engine.n, 3, 15), device="cuda", dtype=torch.float32)
        dst = addr(engine.radiance)
    lib.finishModel.restype = None
    lib.finishModel(engine.ptrs, engine.n, ct.c_float(1.0 + strength), int(mono), int(chroma), dst)


def selection_storage(n):
    return torch.empty(n + 8192 + 2 * ((n + 255) // 256) + 3, device="cuda")


def select_seeds(raw, n, k):
    scratch = selection_storage(n)
    ids = torch.empty(n, dtype=torch.int, device="cuda")
    sizes = (ct.c_int * 2)()
    err = lib.selectSeeds(n, addr(raw), k, addr(scratch), addr(ids), sizes)
    if err:
        raise RuntimeError(f"CUDA seed selection failed ({err})")
    return ids[: sizes[0]]


def select_points(engine, k, settings):
    n = engine.n
    scratch = selection_storage(n)
    ids = torch.empty(2 * n, dtype=torch.int, device="cuda")
    args = (ct.c_float * len(settings))(*settings)
    sizes = (ct.c_int * 2)()
    err = lib.selectPoints(n, engine.ptrs, args, k, addr(scratch), addr(ids), sizes)
    if err:
        raise RuntimeError(f"CUDA selection failed ({err})")
    keep, split = sizes
    return ids[: keep + 2 * split], keep, split


def sample_tail(fit, last, old, geo, color, sh):
    lib.sampleTail(
        fit.n,
        fit.ptrs,
        addr(fit.radiance),
        int(last),
        ct.c_float(old),
        ct.c_float(geo),
        ct.c_float(color),
        ct.c_float(sh),
    )


def trim_points(engine, keep, alpha, grad, eps):
    n = engine.n
    scratch = selection_storage(n)
    ids = torch.empty(n, dtype=torch.int, device="cuda")
    sizes = (ct.c_int * 2)()
    err = lib.trimPoints(
        n,
        engine.ptrs,
        ct.c_float(alpha),
        ct.c_float(grad),
        ct.c_float(eps),
        keep,
        addr(scratch),
        addr(ids),
        sizes,
    )
    if err:
        raise RuntimeError(f"CUDA trimming failed ({err})")
    if 0 < sizes[0] < n:
        copy_model(engine, ids[: sizes[0]], bands=7)
        engine.radiance = engine.radiance[: engine.n]


def diversify(poses, order, radius, trials, history):
    ids = (ct.c_int * len(order))(*order)
    lib.diversify.restype = None
    lib.diversify(poses, ids, len(order), ct.c_float(0.62 / (radius * radius)), trials, history)
    return ids[:]
