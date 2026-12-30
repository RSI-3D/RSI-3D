import ctypes
from functools import lru_cache
import math
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _convert_rgb8(source, output, count, block_size: tl.constexpr):
    index = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = index < count
    pixel = tl.load(source + index, mask, other=0).to(tl.float32)
    tl.store(output + index, tl.div_rn(pixel, 255.0), mask)


def convert_rgb8(image, device):
    if device.type != "cuda":
        return image.to(device=device, dtype=torch.float32).div_(255.0)
    image = image.to(device, memory_format=torch.contiguous_format)
    output = torch.empty_like(image, dtype=torch.float32)
    count = image.numel()
    if count:
        block_size = 1024
        _convert_rgb8[(triton.cdiv(count, block_size),)](image, output, count, block_size)
    return output


@triton.jit
def _adam_update(parameter, gradient, first_moment, second_moment, count,
                 step_size, correction, eps, block_size: tl.constexpr):
    index = tl.program_id(0) * block_size + tl.arange(0, block_size)
    active = index < count
    value = tl.load(parameter + index, active, other=0)
    grad = tl.load(gradient + index, active, other=0)
    first = tl.load(first_moment + index, active, other=0)
    second = tl.load(second_moment + index, active, other=0)

    first = tl.fma(0.1, grad - first, first)
    second = tl.fma(grad * grad, 0.001, second * 0.999)
    denominator = tl.div_rn(tl.sqrt_rn(second), correction) + eps
    value = tl.fma(step_size, tl.div_rn(first, denominator), value)

    tl.store(parameter + index, value, active)
    tl.store(first_moment + index, first, active)
    tl.store(second_moment + index, second, active)


class _AdamTensor(ctypes.Structure):
    _fields_ = [
        ("parameter", ctypes.c_void_p), ("gradient", ctypes.c_void_p),
        ("first_moment", ctypes.c_void_p), ("second_moment", ctypes.c_void_p),
        ("elements", ctypes.c_int), ("step_size", ctypes.c_float),
        ("correction", ctypes.c_float), ("epsilon", ctypes.c_float),
    ]


@lru_cache(maxsize=1)
def _native_adam():
    library = Path(__file__).resolve().parent.parent / "fastgs_kernels.so"
    if not library.is_file():
        return None
    kernel = ctypes.CDLL(str(library)).fastgs_adam
    kernel.argtypes = [ctypes.POINTER(_AdamTensor), ctypes.c_int, ctypes.c_void_p]
    kernel.restype = ctypes.c_int
    return kernel


@torch.no_grad()
def step_adam(optimizer):
    """Fuse the FP32 Adam update while retaining PyTorch's optimizer state."""
    for group in optimizer.param_groups:
        if (group["betas"] != (0.9, 0.999) or group["weight_decay"] or group["amsgrad"]
                or group["maximize"] or group["capturable"] or group["differentiable"]):
            optimizer.step()
            return
        for parameter in group["params"]:
            if parameter.grad is not None and (
                parameter.dtype != torch.float32 or not parameter.is_cuda
                or not parameter.is_contiguous() or not parameter.grad.is_contiguous()
            ):
                optimizer.step()
                return

    updates = []
    devices = set()
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            gradient = parameter.grad
            if gradient is None:
                continue
            state = optimizer.state[parameter]
            if not state:
                state["step"] = torch.zeros((), dtype=torch.float32, device="cpu")
                state["exp_avg"] = torch.zeros_like(parameter)
                state["exp_avg_sq"] = torch.zeros_like(parameter)

            state["step"].add_(1)
            step = state["step"].item()
            count = parameter.numel()
            if count:
                updates.append((parameter, gradient, state["exp_avg"], state["exp_avg_sq"], count,
                                -group["lr"] / (1 - 0.9 ** step), math.sqrt(1 - 0.999 ** step), group["eps"]))
                devices.add(parameter.device)
    native = _native_adam()
    if native is not None and 0 < len(updates) <= 8 and len(devices) == 1:
        tensors = (_AdamTensor * len(updates))(*(
            _AdamTensor(p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), count, step, correction, eps)
            for p, g, m, v, count, step, correction, eps in updates
        ))
        status = native(tensors, len(tensors), torch.cuda.current_stream(next(iter(devices))).cuda_stream)
        if status:
            raise RuntimeError(f"Adam CUDA kernel failed with error {status}")
    else:
        for p, g, m, v, count, step, correction, eps in updates:
            block = 256
            _adam_update[(triton.cdiv(count, block),)](
                p, g, m, v, count, step, correction, eps, block, enable_fp_fusion=False,
            )
    for parameter, *_ in updates:
        torch.autograd.graph.increment_version(parameter)


@triton.jit
def _accumulate_densification(radii, gradients, max_radii, signed_grad, abs_grad, denom,
                              count, block_size: tl.constexpr):
    index = tl.program_id(0) * block_size + tl.arange(0, block_size)
    radius = tl.load(radii + index, index < count, other=0)
    visible = (index < count) & (radius > 0)
    x = tl.load(gradients + 4 * index, visible, other=0)
    y = tl.load(gradients + 4 * index + 1, visible, other=0)
    x_abs = tl.load(gradients + 4 * index + 2, visible, other=0)
    y_abs = tl.load(gradients + 4 * index + 3, visible, other=0)

    old_radius = tl.load(max_radii + index, visible, other=0)
    old_signed = tl.load(signed_grad + index, visible, other=0)
    old_abs = tl.load(abs_grad + index, visible, other=0)
    observations = tl.load(denom + index, visible, other=0)

    tl.store(max_radii + index, tl.maximum(old_radius, radius.to(tl.float32)), visible)
    tl.store(signed_grad + index, old_signed + tl.sqrt_rn(x * x + y * y), visible)
    tl.store(abs_grad + index, old_abs + tl.sqrt_rn(x_abs * x_abs + y_abs * y_abs), visible)
    tl.store(denom + index, observations + 1.0, visible)


def accumulate_densification(model, radii, gradients):
    count = radii.numel()
    if count:
        block_size = 256
        _accumulate_densification[(triton.cdiv(count, block_size),)](
            radii, gradients, model.max_radii2D, model.xyz_gradient_accum,
            model.xyz_gradient_accum_abs, model.denom, count, block_size, enable_fp_fusion=False,
        )


class PhotometricGradient:
    def __init__(self, library_path):
        library = ctypes.CDLL(str(library_path))
        self.kernel = library.fastgs_photo_gradient
        self.kernel.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        self.kernel.restype = ctypes.c_int
        self.scratch = None
        self.loss_scales = {}

    def __call__(self, image, target, ssim_weight, squared_error_weight=0.0, sample_stride=1, compact_axis=0, edge_weight=0.0):
        channels, height, width = image.shape
        elements = image.numel()
        if self.scratch is None or self.scratch.numel() < 3 * elements:
            self.scratch = image.new_empty(3 * elements)
        gradient = torch.empty_like(image, memory_format=torch.contiguous_format)
        scale_key = (elements, ssim_weight)
        if scale_key not in self.loss_scales:
            # Match the scalar division used by the reference mean backward.
            self.loss_scales[scale_key] = (image.new_tensor([1.0 - ssim_weight, -ssim_weight]) / elements).tolist()
        l1_scale, ssim_scale = self.loss_scales[scale_key]
        status = self.kernel(
            image.data_ptr(), target.data_ptr(), self.scratch.data_ptr(), gradient.data_ptr(),
            width, height, channels, l1_scale, ssim_scale, 2.0 * squared_error_weight / elements, sample_stride, compact_axis, edge_weight,
            torch.cuda.current_stream(image.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Photometric CUDA kernel failed with error {status}")
        return gradient


def load_photometric_gradient():
    library = Path(__file__).resolve().parent.parent / "fastgs_kernels.so"
    return PhotometricGradient(library) if library.is_file() else None
