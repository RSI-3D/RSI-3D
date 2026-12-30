# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Deterministic input gradients for AlexNet's two expensive frozen convolutions."""
import torch
from torch import nn
from torch.nn import functional as F


class _FrozenConvInput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, weight, bias, stride, padding):
        ctx.save_for_backward(weight)
        ctx.image_size = image.shape[-2:]
        ctx.stride = stride
        ctx.padding = padding
        return F.conv2d(image, weight, bias, stride, padding)

    @staticmethod
    def backward(ctx, grad_output):
        (weight,) = ctx.saved_tensors
        # Each output pixel contributes a patch. GEMM computes those patches,
        # and CUDA col2im gathers overlaps in a fixed order for each input pixel.
        patches = weight.flatten(1).T @ grad_output.flatten(2)
        grad_image = F.fold(patches, ctx.image_size, weight.shape[-2:],
                            padding=ctx.padding, stride=ctx.stride)
        return grad_image, None, None, None, None


class _FrozenAlexConv(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, image):
        conv = self.conv
        if (torch.is_grad_enabled() and image.requires_grad and image.is_cuda
                and image.dtype == conv.weight.dtype == torch.float32
                and not torch.is_autocast_enabled() and not conv.weight.requires_grad
                and (conv.bias is None or not conv.bias.requires_grad)):
            return _FrozenConvInput.apply(image, conv.weight, conv.bias, conv.stride, conv.padding)
        return conv(image)


def enable_fast_lpips_backward(metric):
    replacements = []
    for parent in metric.modules():
        for name, layer in parent.named_children():
            if isinstance(layer, nn.Conv2d) and layer.groups == 1 and layer.dilation == (1, 1):
                shape = tuple(layer.weight.shape)
                if shape in ((64, 3, 11, 11), (192, 64, 5, 5)) and layer.padding_mode == "zeros":
                    replacements.append((parent, name, layer))
    for parent, name, layer in replacements:
        setattr(parent, name, _FrozenAlexConv(layer))
