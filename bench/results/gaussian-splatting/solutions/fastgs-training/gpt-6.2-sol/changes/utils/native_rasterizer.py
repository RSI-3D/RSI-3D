import ctypes
import math
from pathlib import Path
from typing import NamedTuple
import weakref

import torch


_Pointer = ctypes.c_void_p
_Int = ctypes.c_int
_Float = ctypes.c_float
_Allocator = ctypes.CFUNCTYPE(_Pointer, _Int, ctypes.c_size_t)


class _Settings(NamedTuple):
    camera: object
    background: torch.Tensor
    degree: int
    mult: float
    sample_stride: int = 1
    ray_phase: int = 0
    compact: bool = False
    compact_axis: int = 0

    @property
    def tangents(self):
        return math.tan(self.camera.FoVx * 0.5), math.tan(self.camera.FoVy * 0.5)

    @property
    def transform_pointers(self):
        return (
            self.camera.world_view_transform.data_ptr(),
            self.camera.full_proj_transform.data_ptr(),
            self.camera.camera_center.data_ptr(),
        )


class _Covariance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, backend, scale, rotation):
        covariance = scale.new_empty((scale.shape[0], 6))
        backend._check(backend.library.fastgs_covariance(
            scale.shape[0], scale.data_ptr(), rotation.data_ptr(), covariance.data_ptr(),
        ))
        ctx.backend = backend
        ctx.save_for_backward(scale, rotation)
        return covariance

    @staticmethod
    def backward(ctx, gradient):
        scale, rotation = ctx.saved_tensors
        gradient = gradient.contiguous()
        scale_gradient = torch.empty_like(scale)
        rotation_gradient = torch.empty_like(rotation)
        ctx.backend._check(ctx.backend.library.fastgs_covariance_backward(
            scale.shape[0], scale.data_ptr(), rotation.data_ptr(), gradient.data_ptr(),
            scale_gradient.data_ptr(), rotation_gradient.data_ptr(),
        ))
        return None, scale_gradient, rotation_gradient


class _GeometryBatch:
    def __init__(self, backend, model):
        self.parameters = model._opacity, model._scaling, model._rotation
        self.opacity, scale, rotation = model.render_activations()
        self.covariance = _Covariance.apply(backend, scale, rotation)
        self.opacity_leaf = self.opacity.detach().requires_grad_(True)
        self.covariance_leaf = self.covariance.detach().requires_grad_(True)
        self.scale = scale.detach()
        self.rotation = rotation.detach()

    def matches(self, model):
        return all(a is b for a, b in zip(self.parameters, (model._opacity, model._scaling, model._rotation)))

    def backward(self):
        torch.autograd.backward(
            (self.opacity, self.covariance), (self.opacity_leaf.grad, self.covariance_leaf.grad),
        )


class _Rasterize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, backend, settings, sh_buffer, xyz, screen, dc, sh, opacity, scale, rotation, covariance):
        image, radii = backend._forward(settings, xyz, dc, sh, opacity, scale, rotation, True, covariance)
        ctx.save_for_backward(xyz, dc, sh, scale, rotation, radii, covariance)
        ctx.backend = backend
        ctx.settings = settings
        ctx.sh_buffer = sh_buffer
        ctx.generation = backend.generation
        ctx.mark_non_differentiable(radii)
        return image, radii

    @staticmethod
    def backward(ctx, image_gradient, _):
        if ctx.generation != ctx.backend.generation:
            raise RuntimeError("Training rasterizer workspace was reused before backward")
        xyz, dc, sh, scale, rotation, radii, covariance = ctx.saved_tensors
        gradients = ctx.backend._backward(
            ctx.settings, xyz, dc, sh, scale, rotation, radii, image_gradient, ctx.sh_buffer, covariance,
        )
        return None, None, None, *gradients


class NativeRasterizer:
    """Rasterize one training camera at a time with a reusable CUDA workspace."""

    def __init__(self, library, device):
        self.library = ctypes.CDLL(str(library))
        self.library.fastgs_create_rasterizer.argtypes = []
        self.library.fastgs_create_rasterizer.restype = _Pointer
        self.library.fastgs_destroy_rasterizer.argtypes = [_Pointer]
        self.library.fastgs_destroy_rasterizer.restype = None
        self.library.fastgs_rasterize.argtypes = (
            [_Pointer, _Allocator] + [_Int] * 5 + [_Float] * 3
            + [ctypes.c_bool, _Int, _Int, _Int] + [_Pointer] * 13
        )
        self.library.fastgs_raster_backward.argtypes = (
            [_Pointer, _Allocator, _Int, _Int, _Float, _Float, ctypes.c_bool, _Int, _Int] + [_Pointer] * 20
        )
        self.library.fastgs_covariance.argtypes = [_Int] + [_Pointer] * 3
        self.library.fastgs_covariance.restype = _Int
        self.library.fastgs_covariance_backward.argtypes = [_Int] + [_Pointer] * 5
        self.library.fastgs_covariance_backward.restype = _Int
        self.library.fastgs_count_metric.argtypes = [_Pointer] * 3
        self.library.fastgs_rasterize.restype = _Int
        self.library.fastgs_raster_backward.restype = _Int
        self.library.fastgs_count_metric.restype = _Int
        self.state = self.library.fastgs_create_rasterizer()
        self.device = device
        self.storage = {}
        self.generation = 0
        self.geometry_batch = None
        self.allocation_error = None
        instance = weakref.ref(self)

        @_Allocator
        def allocate(slot, size):
            rasterizer = instance()
            try:
                buffer = torch.empty(size, dtype=torch.uint8, device=rasterizer.device)
                rasterizer.storage[slot] = buffer
                return buffer.data_ptr()
            except (RuntimeError, MemoryError) as error:
                rasterizer.allocation_error = error
                return None

        self.allocate = allocate

    def __del__(self):
        if getattr(self, "state", None):
            self.library.fastgs_destroy_rasterizer(self.state)

    def _check(self, status):
        if self.allocation_error is not None:
            error = self.allocation_error
            self.allocation_error = None
            raise error
        if status:
            raise RuntimeError(f"Training rasterizer failed with CUDA error {status}")

    def _forward(self, settings, xyz, dc, sh, opacity, scale, rotation, training, covariance=None):
        width, height = settings.camera.image_width, settings.camera.image_height
        if settings.compact:
            split_x = settings.sample_stride == 4 or settings.compact_axis == 0
            split_y = settings.sample_stride == 4 or settings.compact_axis == 1
            row_phase = settings.ray_phase >> 1 if settings.sample_stride == 4 else settings.ray_phase & 1
            output_width = (width + 1 - (settings.ray_phase & 1)) // 2 if split_x else width
            output_height = (height + 1 - row_phase) // 2 if split_y else height
        else:
            output_width, output_height = width, height
        image = xyz.new_empty((3, output_height, output_width))
        radii = torch.empty(xyz.shape[0], dtype=torch.int32, device=xyz.device)
        self.generation += 1
        self.points = xyz.shape[0]
        self._check(self.library.fastgs_rasterize(
            self.state, self.allocate, self.points, settings.degree, sh.shape[1], width, height,
            *settings.tangents, settings.mult, training, settings.ray_phase if settings.compact else -1, settings.sample_stride, settings.compact_axis,
            settings.background.data_ptr(), xyz.data_ptr(), dc.data_ptr(), sh.data_ptr(),
            opacity.data_ptr(), scale.data_ptr(), rotation.data_ptr(),
            covariance.data_ptr() if covariance is not None else None, *settings.transform_pointers,
            image.data_ptr(), radii.data_ptr(),
        ))
        return image, radii

    def _backward(self, settings, xyz, dc, sh, scale, rotation, radii, image_gradient, sh_buffer, covariance):
        image_gradient = image_gradient.contiguous()
        scale_gradient = torch.empty_like(scale) if covariance is None else None
        rotation_gradient = torch.empty_like(rotation) if covariance is None else None
        covariance_gradient = torch.empty_like(covariance) if covariance is not None else None
        gradients = (
            torch.empty_like(xyz), xyz.new_empty((xyz.shape[0], 4)),
            torch.empty_like(dc), torch.empty_like(sh) if sh_buffer is None else sh_buffer,
            xyz.new_empty((xyz.shape[0], 1)),
            scale_gradient, rotation_gradient, covariance_gradient,
        )
        self._check(self.library.fastgs_raster_backward(
            self.state, self.allocate, settings.degree, sh.shape[1], *settings.tangents, sh_buffer is not None, settings.sample_stride, settings.ray_phase,
            settings.background.data_ptr(), xyz.data_ptr(), dc.data_ptr(), sh.data_ptr(),
            scale.data_ptr(), rotation.data_ptr(), covariance.data_ptr() if covariance is not None else None,
            *settings.transform_pointers, radii.data_ptr(), image_gradient.data_ptr(),
            *(buffer.data_ptr() if buffer is not None else None for buffer in gradients),
        ))
        if sh_buffer is not None:
            return *gradients[:3], None, *gradients[4:]
        return gradients

    def render(self, camera, model, background, mult, screen_gradient=True, accumulate_sh=False,
               sample_stride=1, ray_phase=0, compact=False, batch_geometry=False, compact_axis=0):
        xyz = model.get_xyz.contiguous()
        screen = xyz.new_empty((xyz.shape[0], 4), requires_grad=screen_gradient)
        settings = _Settings(camera, background, model.active_sh_degree, mult, sample_stride, ray_phase, compact, compact_axis)
        sh = model.get_features_rest
        if accumulate_sh and sh.grad is None:
            sh.grad = torch.zeros_like(sh)
        covariance = None
        if batch_geometry:
            if self.geometry_batch is None or not self.geometry_batch.matches(model):
                self.geometry_batch = _GeometryBatch(self, model)
            batch = self.geometry_batch
            opacity, scale, rotation = batch.opacity_leaf, batch.scale, batch.rotation
            covariance = batch.covariance_leaf
        else:
            opacity, scale, rotation = model.render_activations()
        image, radii = _Rasterize.apply(
            self, settings, sh.grad if accumulate_sh else None, xyz, screen,
            model.get_features_dc.contiguous(), sh.contiguous(), opacity.contiguous(),
            scale.contiguous(), rotation.contiguous(), covariance,
        )
        return image, screen, radii

    def commit_geometry_gradients(self, model):
        batch = self.geometry_batch
        if batch is not None and batch.matches(model):
            batch.backward()
        self.geometry_batch = None

    @staticmethod
    def scoring_attributes(model):
        return (
            model.get_xyz.contiguous(), model.get_features_dc.contiguous(),
            model.get_features_rest.contiguous(), model.get_opacity.contiguous(),
            model.get_scaling.contiguous(), model.get_rotation.contiguous(),
        )

    def render_for_scoring(self, camera, model, background, mult, attributes=None):
        settings = _Settings(camera, background, model.active_sh_degree, mult)
        if attributes is None:
            attributes = self.scoring_attributes(model)
        image, _ = self._forward(settings, *attributes, False)
        return image

    def count_metric(self, mask):
        mask = mask.contiguous()
        counts = torch.zeros(self.points, dtype=torch.int32, device=self.device)
        self._check(self.library.fastgs_count_metric(self.state, mask.data_ptr(), counts.data_ptr()))
        return counts


def load_native_rasterizer(device):
    library = Path(__file__).resolve().parent.parent / "fastgs_kernels.so"
    if library.is_file() and torch.cuda.current_stream(device) == torch.cuda.default_stream(device):
        return NativeRasterizer(library, device)
    return None
