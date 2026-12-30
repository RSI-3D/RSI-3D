"""Forward-only rasterization for a fixed FastGS model."""

import ctypes
import math
from pathlib import Path

import torch

from scene.gaussian_model import GaussianModel


def _load_library(path):
    native = ctypes.PyDLL(str(path))
    ptr, integer, real = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    native.fastgs_create.argtypes = [
        ctypes.POINTER(ptr), integer, ptr, ptr, ptr, ptr, ptr, real, ptr, ptr, integer, ptr,
    ]
    native.fastgs_create.restype = integer
    native.fastgs_destroy.argtypes = [ptr]
    native.fastgs_destroy.restype = None
    native.fastgs_error.argtypes = [integer]
    native.fastgs_error.restype = ctypes.c_char_p
    native.fastgs_render.argtypes = [
        ptr, integer, integer, real, real, integer, integer, real,
        ptr, ptr, ptr, ptr, ptr, ptr, ptr, integer, integer, integer, integer, integer,
    ]
    native.fastgs_render.restype = integer
    return native


_path = Path(__file__).with_name("_fastgs_cuda.so")
_library = _load_library(_path) if _path.is_file() else None


def _check(native, status):
    if status:
        raise RuntimeError("FastGS CUDA inference failed with " + native.fastgs_error(status).decode())


def _model_key(model, weights, modifier):
    versions = tuple((id(t), 0 if t.is_inference() else t._version) for t in weights)
    return (versions, model.opacity_activation, model.scaling_activation,
            model.rotation_activation, modifier)


def _spatial_order(xyz):
    """Compand each world coordinate and interleave the bits into a Morton key."""
    if xyz.shape[0] == 0:
        return torch.empty((0,), dtype=torch.int64, device=xyz.device)
    sample = xyz[::max(1, xyz.shape[0] // 8192)]
    quantiles = torch.tensor((0.05, 0.5, 0.95), device=xyz.device)
    lower, center, upper = torch.quantile(sample, quantiles, dim=0).unbind()
    relative = (xyz - center) / (upper - lower).clamp_min(1e-6)
    unit = relative * torch.rsqrt(1 + relative.square())
    code = ((unit + 1) * 511.5).to(torch.int32).clamp_(0, 1023)
    code = (code | (code << 16)) & 0x030000FF
    code = (code | (code << 8)) & 0x0300F00F
    code = (code | (code << 4)) & 0x030C30C3
    code = (code | (code << 2)) & 0x09249249
    x, y, z = code.unbind(dim=1)
    return torch.argsort(x | (y << 1) | (z << 2), stable=True)


class _Workspace:
    def __init__(self, native, model, weights, key, modifier, stream):
        self.native = native
        self.handle = ctypes.c_void_p()
        self.key = key
        # Retain the parameters so their Python identities cannot be reused
        # while they are part of the cache key.
        self.weights = weights
        xyz = model.get_xyz.contiguous()
        dc = model.get_features_dc.contiguous()
        sh = model.get_features_rest.contiguous()
        scales = model.get_scaling.contiguous()
        rotations = model.get_rotation.contiguous()
        opacity = model.get_opacity.contiguous()
        self.order = _spatial_order(xyz)
        self.count, self.coefficients = xyz.shape[0], sh.shape[1]
        _check(native, native.fastgs_create(
            ctypes.byref(self.handle), self.count, xyz.data_ptr(), dc.data_ptr(),
            sh.data_ptr(), scales.data_ptr(), rotations.data_ptr(), modifier, stream.cuda_stream,
            opacity.data_ptr(), self.coefficients, self.order.data_ptr(),
        ))

    def __del__(self):
        if self.handle:
            self.native.fastgs_destroy(self.handle)


class _RenderResult(dict):
    # Finding the shape of visibility_filter forces a device synchronization.
    # Materialize auxiliary outputs only when callers read them.
    _deferred = ("viewspace_points", "visibility_filter", "accum_metric_counts")

    def __init__(self, image, radii, order):
        super().__init__(render=image, radii=radii)
        self._order = order
        self.update(dict.fromkeys(self._deferred))

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if key == "radii" and self._order is not None:
            value = torch.empty_like(value).scatter_(0, self._order, value)
            self["radii"] = value
            self._order = None
        if value is None and key in self._deferred:
            radii = super().__getitem__("radii")
            if key == "visibility_filter":
                value = (self["radii"] > 0).nonzero()
            elif key == "viewspace_points":
                value = torch.zeros((radii.numel(), 4), dtype=torch.float32, device=radii.device)
            else:
                value = radii.new_empty((0,))
            self[key] = value
        return value

    def get(self, key, default=None):
        return self[key] if key in self else default

    def __iter__(self):
        return super().__iter__()

    def _materialize(self):
        for key in ("radii", *self._deferred):
            if key in self:
                self[key]

    def items(self):
        self._materialize()
        return super().items()

    def values(self):
        self._materialize()
        return super().values()

    def copy(self):
        self._materialize()
        return super().copy()

    def pop(self, key, *default):
        if key in self:
            self[key]
        return super().pop(key, *default)


def try_render(camera, model, pipeline, background, mult, modifier):
    native = _library
    if (
        native is None or torch.is_grad_enabled() or pipeline.debug
        or pipeline.compute_cov3D_python or pipeline.convert_SHs_python
        or not isinstance(model, GaussianModel)
    ):
        return None

    xyz = model.get_xyz
    if not xyz.is_cuda or xyz.dtype != torch.float32 or not 0 < xyz.shape[0] < 1 << 30:
        return None

    device = xyz.device
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream()
        weights = (model._xyz, model._features_dc, model._features_rest,
                   model._scaling, model._rotation, model._opacity)
        key = _model_key(model, weights, modifier)
        workspace = getattr(model, "_inference_workspace", None)
        if workspace is None or workspace.key != key or workspace.native is not native:
            if torch.cuda.get_device_capability(device) != (8, 9):
                return None
            if any(t.dtype != torch.float32 or t.device != device for t in weights):
                return None
            workspace = _Workspace(native, model, weights, key, modifier, stream)
            model._inference_workspace = workspace

        width, height = int(camera.image_width), int(camera.image_height)
        output = torch.empty((3, height, width), device=device, dtype=torch.float32)
        radii = torch.empty((workspace.count,), device=device, dtype=torch.int32)
        view = camera.world_view_transform
        projection = camera.full_proj_transform
        center = camera.camera_center
        background = background.contiguous()
        _check(native, native.fastgs_render(
            workspace.handle, width, height, math.tan(camera.FoVx * 0.5),
            math.tan(camera.FoVy * 0.5), model.active_sh_degree, workspace.coefficients, mult,
            view.data_ptr(), projection.data_ptr(), center.data_ptr(), background.data_ptr(),
            output.data_ptr(), radii.data_ptr(), stream.cuda_stream,
            *view.stride(), *projection.stride(), center.stride(0),
        ))
    return _RenderResult(output, radii, workspace.order)
