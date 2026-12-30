import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _activate(
    opacity_input, scale_input, rotation_input, opacity_output, scale_output,
    rotation_output, norm_output, points, block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    mask = index < points
    opacity = tl.load(opacity_input + index, mask, other=0.0)
    opacity = tl.div_rn(1.0, 1.0 + libdevice.exp(-opacity))
    tl.store(opacity_output + index, opacity, mask)

    for axis in tl.static_range(3):
        offset = 3 * index + axis
        scale = tl.load(scale_input + offset, mask, other=0.0)
        tl.store(scale_output + offset, libdevice.exp(scale), mask)

    rotation = 4 * index
    x = tl.load(rotation_input + rotation, mask, other=0.0)
    y = tl.load(rotation_input + rotation + 1, mask, other=0.0)
    z = tl.load(rotation_input + rotation + 2, mask, other=0.0)
    w = tl.load(rotation_input + rotation + 3, mask, other=0.0)
    norm = tl.sqrt_rn((x * x + y * y) + (z * z + w * w))
    safe_norm = tl.where(norm < 1.0e-12, 1.0e-12, norm)
    tl.store(norm_output + index, norm, mask)
    tl.store(rotation_output + rotation, tl.div_rn(x, safe_norm), mask)
    tl.store(rotation_output + rotation + 1, tl.div_rn(y, safe_norm), mask)
    tl.store(rotation_output + rotation + 2, tl.div_rn(z, safe_norm), mask)
    tl.store(rotation_output + rotation + 3, tl.div_rn(w, safe_norm), mask)


@triton.jit
def _activation_derivative(
    opacity, scale, rotation, norm, opacity_grad, scale_grad, rotation_grad,
    opacity_input_grad, scale_input_grad, rotation_input_grad, points, block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    mask = index < points
    alpha = tl.load(opacity + index, mask, other=0.0)
    d_alpha = tl.load(opacity_grad + index, mask, other=0.0)
    tl.store(opacity_input_grad + index, (d_alpha * (1.0 - alpha)) * alpha, mask)

    for axis in tl.static_range(3):
        offset = 3 * index + axis
        s = tl.load(scale + offset, mask, other=0.0)
        grad = tl.load(scale_grad + offset, mask, other=0.0)
        tl.store(scale_input_grad + offset, grad * s, mask)

    offset = 4 * index
    length = tl.load(norm + index, mask, other=0.0)
    safe_norm = tl.where(length < 1.0e-12, 1.0e-12, length)
    x = tl.load(rotation + offset, mask, other=0.0)
    y = tl.load(rotation + offset + 1, mask, other=0.0)
    z = tl.load(rotation + offset + 2, mask, other=0.0)
    w = tl.load(rotation + offset + 3, mask, other=0.0)
    dx = tl.load(rotation_grad + offset, mask, other=0.0)
    dy = tl.load(rotation_grad + offset + 1, mask, other=0.0)
    dz = tl.load(rotation_grad + offset + 2, mask, other=0.0)
    dw = tl.load(rotation_grad + offset + 3, mask, other=0.0)
    a = -dx * tl.div_rn(x, safe_norm)
    b = -dy * tl.div_rn(y, safe_norm)
    c = -dz * tl.div_rn(z, safe_norm)
    d = -dw * tl.div_rn(w, safe_norm)
    d_norm = tl.where(length >= 1.0e-12, (a + b) + (c + d), 0.0)
    tl.store(rotation_input_grad + offset, tl.div_rn(dx, safe_norm) + d_norm * x, mask)
    tl.store(rotation_input_grad + offset + 1, tl.div_rn(dy, safe_norm) + d_norm * y, mask)
    tl.store(rotation_input_grad + offset + 2, tl.div_rn(dz, safe_norm) + d_norm * z, mask)
    tl.store(rotation_input_grad + offset + 3, tl.div_rn(dw, safe_norm) + d_norm * w, mask)


class GaussianActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, opacity, scaling, rotation):
        points = opacity.shape[0]
        activated = torch.empty_like(opacity), torch.empty_like(scaling), torch.empty_like(rotation)
        norm = rotation.new_empty(points)
        if points:
            block = 256
            _activate[(triton.cdiv(points, block),)](
                opacity, scaling, rotation, *activated, norm, points, block, enable_fp_fusion=False,
            )
        ctx.save_for_backward(*activated, norm)
        return activated

    @staticmethod
    def backward(ctx, *activated_gradients):
        opacity, scaling, rotation, norm = ctx.saved_tensors
        points = opacity.shape[0]
        gradients = torch.empty_like(opacity), torch.empty_like(scaling), torch.empty_like(rotation)
        if points:
            block = 256
            _activation_derivative[(triton.cdiv(points, block),)](
                opacity, scaling, rotation, norm, *(g.contiguous() for g in activated_gradients),
                *gradients, points, block, enable_fp_fusion=False,
            )
        return gradients
