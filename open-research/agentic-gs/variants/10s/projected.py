"""A fitted camera-plane residual basis. This stores no input images."""

import ctypes as ct
import math
import weakref
import torch


def allocate(fit, views, radius, zbuf, pitch):
    count = len(views)
    # Spend the balance after quantizing the SH on actual coefficients.
    # Keep a rectangular texture. Less than one row of alignment per plane.
    h, w = views[0].image.shape[-2:]
    # Preserve the conservative visibility estimate within the field
    # budget. Depth is one byte per 8 by 8 block of native pixels.
    fit.surface = zbuf.view(count, -1, pitch)
    fit.sensor = (h, w)
    fit.radius = radius
    cells = (42 * fit.n - (176 + 384) * count - 32 - zbuf.numel()) // (4 * count)
    width = int(math.sqrt(cells * w / h))
    height = cells // width
    fit.grid = torch.zeros((count, height, width, 4), device="cuda", dtype=torch.float32)
    frames = torch.stack([v.matrix.T.contiguous() for v in views])
    frames[:, 3, :3] = torch.stack([v.center for v in views])
    frames[:, :, 3] = torch.tensor(
        [(0.5 / v.tanx, 0.5 / v.tany, 1.0 / (radius * radius), 1.0) for v in views], device="cuda"
    )
    fit.poses = torch.cat((frames, frames.new_zeros(count, 7, 4)), dim=1)
    fit.kernel = neighbor_weights(fit.poses)


def accumulate(fit, camera, sched, index):
    from native import lib

    count, h, w, _ = fit.grid.shape
    err = lib.recordError(
        ct.byref(camera),
        ct.byref(sched),
        ct.byref(fit.work),
        ct.c_void_p(fit.grid.data_ptr() + 16 * index * w * h),
        w,
        h,
        ct.c_float(0.38),
        ct.c_float(0.85),
        ct.c_float(105.0),
    )
    if err:
        raise RuntimeError(f"Residual update failed ({err})")


def solve_positive(a, rhs):
    """Batched elimination for the small damped positive definite systems."""
    # Operate on GPU tensors directly to avoid initializing a second library
    # during the delivery window. Scale the pivot rows to unit diagonal.
    x = torch.cat((a, rhs), dim=-1)
    n = a.shape[-1]
    for i in range(n):
        row = x[..., i : i + 1, :] / x[..., i : i + 1, i : i + 1].clamp_min(1.0e-10)
        col = x[..., :, i : i + 1].clone()
        x.addcmul_(col, row, value=-1.0)
        x[..., i : i + 1, :].copy_(row)
    return x[..., n:]


def neighbor_weights(frames):
    # Leave the camera being predicted out of the support. Use the same
    # signed weights that the renderer evaluates at a new pose.
    p = frames[:, 3, :3] * frames[0, 2, 3].sqrt()
    x = torch.cat((p, frames[:, 2, :3] * math.sqrt(0.18), frames[:, 0, :3] * 0.30), 1)
    d = (x[:, None] - x[None, :]).square().sum(-1)
    d.fill_diagonal_(float("inf"))
    ds, j = d.topk(min(12, d.shape[0] - 1), largest=False)
    g = ds.pow(0.70)
    # Pairwise distance between neighbors including the zero diagonal.
    d.fill_diagonal_(0.0)
    h = g[:, :, None] + g[:, None, :] - d[j[:, :, None], j[:, None, :]].pow(0.70)
    h.diagonal(dim1=-2, dim2=-1).add_(g[:, :1] * 0.32 + 1.0e-6)
    w = solve_positive(h, torch.ones_like(g[..., None])).squeeze(-1)
    w /= w.sum(1, keepdim=True).clamp_min(1.0e-10)
    return j, w


def predict_motion(model, motion):
    # Fit a regularized linear correction to the leave-one-out predictions.
    # Displacements with similar spatial support can compensate each other
    # so allow correlations between different modes in this fit.
    j, w = model.kernel
    center = motion.mean(0, keepdim=True)
    delta = motion - center
    pred = (w[..., None] * delta[j]).sum(1)
    xx = (pred[:, :, None] * pred[:, None, :]).sum(0)
    xy = (pred[:, :, None] * delta[:, None, :]).sum(0)
    reg = 0.60 * xx.diagonal().mean() + 1.0e-7
    xx.diagonal().add_(reg)
    xy.diagonal().add_(0.65 * reg)
    correction = solve_positive(xx, xy)
    corrected = (delta[:, :, None] * correction[None]).sum(1)
    # Bake the linear transform into the per-pose values. Query-time
    # interpolation commutes with the transform and preserves the mean.
    return center + 0.70 * corrected + 0.30 * delta


def record_motion(model, registration):
    model.flow = (0.94 * predict_motion(model, registration[:, 32:])).contiguous()
    registration = registration[:, :32]
    registration = registration * registration.new_tensor(
        (
            1.08,
            1.08,
            1.15,
            1.0,
            1.08,
            1.08,
            0.94,
            0.94,
            0.94,
            0.94,
            0.94,
            0.94,
            0.90,
            0.90,
            0.90,
            0.90,
            0.88,
            0.88,
            0.88,
            0.88,
            0.84,
            0.84,
            0.84,
            0.77,
            0.77,
            0.77,
            0.77,
            0.77,
            0.73,
            0.73,
            0.73,
            0.0,
        )
    )
    registration = predict_motion(model, registration)
    # Offset the stronger regularization of depth-dependent motion.
    # Store the calibration directly in the coordinates used at query time.
    registration[:, 20:31].mul_(1.22)
    model.poses[:, 4:] = registration[:, 4:].reshape(-1, 7, 4)
    # Store the four primary displacements in two reserved pose words,
    # two signed 13-bit values per word. Keep the high bits fixed to
    # ensure these payloads remain finite normal floats.
    q = (registration[:, :4] * 1024.0).round().clamp_(-4096.0, 4095.0).int() + 4096
    primary = 0x30000000 | q[:, 0] | (q[:, 1] << 13)
    secondary = 0x30000000 | q[:, 2] | (q[:, 3] << 13)
    model.poses[:, 3, 3] = primary.view(torch.float32)
    model.poses[:, -1, 3] = secondary.view(torch.float32)


def encode(model):
    from native import lib, addr

    data = torch.empty(76 * model.n, dtype=torch.uint8, device="cuda")
    err = lib.encodeGrid(model.n, addr(model.params[-1]), addr(data))
    if err:
        raise RuntimeError(f"Quantization failed ({err})")

    def write(offset, x):
        src = x.contiguous().view(torch.uint8).flatten()
        data.narrow(0, offset, src.numel()).copy_(src)
        return offset + src.numel()

    shape = list(model.grid.shape)
    shape[-1] = 2  # Number of sixteen-bit words per coefficient
    shape.extend(model.surface.shape[-2:])
    shape.extend(model.sensor)
    # Quantized degree 3 is achromatic. Store it once, retaining the
    # two extra scale bytes at the tail so the grid starts aligned.
    p = write(32 * model.n, torch.tensor(shape, dtype=torch.int32, device="cuda"))
    p = write(p, model.poses)
    p = write(p, model.flow)
    words = model.grid.numel() // 4
    err = lib.packGrid(words, addr(model.grid), ct.c_void_p(data.data_ptr() + p))
    if err:
        raise RuntimeError(f"Grid encoding failed ({err})")
    p += 4 * words
    # Affine coding of 2(1-z/r)/(1+z/r). A missing surface is far.
    codes = (255.0 / (1.0 + model.surface / model.radius)).round_().clamp_(0.0, 255.0)
    p = write(p, codes.to(torch.uint8))
    data[p : 74 * model.n].zero_()
    return data.view(76, model.n)


def decode(pkg):
    data = pkg.buffers["angular"].flatten()
    p = 32 * pkg.count
    n, h, w, c, dy, dx, sy, sx = data[p : p + 32].view(torch.int32).tolist()
    p += 32
    poses = data[p : p + 176 * n].view(torch.float32).view(n, 11, 4)
    p += 176 * n
    motion = data[p : p + 384 * n].view(torch.float32).view(n, 48, 2)
    p += 384 * n
    # Keep the companded basis in its delivered layout until binding.
    assert c == 2
    grid = data[p : p + 4 * n * h * w].view(n, h, w, 4)
    p += 4 * n * h * w
    surface = data[p : p + dx * dy * n].view(n, dy, dx)
    return poses, grid, motion, surface, sy, sx


class Field(ct.Structure):
    _fields_ = [
        ("frames", ct.c_void_p),
        ("neighbors", ct.c_void_p),
        ("texture", ct.c_uint64),
        ("n", ct.c_int),
        ("w", ct.c_int),
        ("h", ct.c_int),
        ("motion", ct.c_void_p),
        ("depth", ct.c_uint64),
        ("dx", ct.c_int),
        ("dy", ct.c_int),
        ("sx", ct.c_float),
        ("sy", ct.c_float),
    ]


def bind(renderer, poses, grid, motion, surface, sy, sx):
    lib = renderer.lib
    lib.bindGrid.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.POINTER(ct.c_uint64)]
    lib.unbindGrid.argtypes = [ct.c_uint64]
    n, h, w, c = grid.shape
    renderer.frames = poses.contiguous()
    renderer.neighbors = poses.new_empty((7, 11, 4))
    banks = (n + 15) // 16
    # Fused expansion and transposition into the texture pitch. Texture
    # coordinates are clamped to occupied cells at sample time.
    renderer.texels = torch.empty((banks, h, 16, w, c), device=grid.device, dtype=torch.float16)
    expand = lib.unpackGrid
    expand.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
    err = expand(renderer.stream, n, h, w, grid.data_ptr(), renderer.texels.data_ptr())
    if err:
        raise RuntimeError(f"Grid decode failed ({err})")
    handle = ct.c_uint64()
    err = lib.bindGrid(renderer.texels.data_ptr(), 16 * w, banks * h, ct.byref(handle))
    if err:
        raise RuntimeError(f"Field texture failed ({err})")
    weakref.finalize(renderer, lib.unbindGrid, handle)
    renderer.motion = motion.new_empty((n + 1, 48, 2))
    renderer.motion[:n].copy_(motion)
    dy, dx = surface.shape[-2:]
    planes = surface.new_zeros((16 * banks, dy, dx))
    planes[:n].copy_(surface)
    pitch = (16 * dx + 255) // 256 * 256
    renderer.visibility = surface.new_empty((banks, dy, pitch))
    dest = renderer.visibility[:, :, : 16 * dx].view(banks, dy, 16, dx)
    dest.copy_(planes.view(banks, 16, dy, dx).transpose(1, 2))
    lib.bindDepth.argtypes = lib.bindGrid.argtypes
    depth = ct.c_uint64()
    err = lib.bindDepth(renderer.visibility.data_ptr(), pitch, banks * dy, ct.byref(depth))
    if err:
        raise RuntimeError(f"Visibility texture failed ({err})")
    weakref.finalize(renderer, lib.unbindGrid, depth)
    renderer.field = Field(
        renderer.frames.data_ptr(),
        renderer.neighbors.data_ptr(),
        handle,
        n,
        w,
        h,
        renderer.motion.data_ptr(),
        depth,
        dx,
        dy,
        sx * 0.125,
        sy * 0.125,
    )
