# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Clamp, camera calibration, and uint8 target conversion on the training stream."""

import ctypes as ct

import torch


def configure_image_kernels(lib):
    lib.prepare_training_image.argtypes = [ct.c_int]*4 + [ct.c_void_p]*6
    lib.training_image_backward.argtypes = [ct.c_int] + [ct.c_void_p]*6


class TrainingImage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, affine, rgb, scale, lib, stream):
        _, h, w = raw.shape
        pred = raw.new_empty((1, 3, h, w))
        target = torch.empty_like(pred)
        err = lib.prepare_training_image(
            h, w, rgb.stride(-3)//3, scale, raw.data_ptr(), rgb.data_ptr(),
            affine.data_ptr(), pred.data_ptr(), target.data_ptr(), stream)
        if err:
            raise RuntimeError(f"Image preparation failed ({err})")
        ctx.lib = lib
        ctx.stream = stream
        ctx.save_for_backward(raw, affine)
        ctx.mark_non_differentiable(target)
        return pred, target

    @staticmethod
    def backward(ctx, grad, unused):
        raw, affine = ctx.saved_tensors
        n = raw.shape[1] * raw.shape[2]
        grad_raw = torch.empty_like(raw)
        partials = (raw.new_empty(((n+255)//256, 4, 3)) if ctx.needs_input_grad[1]
                    else raw.new_empty(0))
        grad = grad.contiguous()
        err = ctx.lib.training_image_backward(n, raw.data_ptr(), affine.data_ptr(),
                                              grad.data_ptr(), grad_raw.data_ptr(),
                                              partials.data_ptr(), ctx.stream)
        if err:
            raise RuntimeError(f"Image backpropagation failed ({err})")
        grad_affine = partials.sum(0) if ctx.needs_input_grad[1] else None
        return grad_raw, grad_affine, None, None, None, None
