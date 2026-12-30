import ctypes
from pathlib import Path

import torch
from fused_ssim import fused_ssim

_library = Path(__file__).resolve().parents[1] / "kernels" / "photometric.so"
_native = None
if _library.exists():
    _native = ctypes.CDLL(str(_library)).photometric
    _native.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
                        + [ctypes.c_float, ctypes.c_void_p])
    _native.restype = None


def backward_image_loss(image, target, mix, iteration, report, training_frame=None):
    _, height, width = image.shape
    if _native is None or min(height, width) < 4:
        if training_frame is not None:
            image=image.detach().requires_grad_(True)
        ssim = fused_ssim(image[None], target[None])
        loss = (1.0 - mix) * (((image-target).square()+0.000225).sqrt() - 0.015 + 1.5*(image-target).square()).mean() + mix * (1.0 - ssim)
        loss.backward()
        if training_frame is not None:
            training_frame.backward(image.grad)
        return loss.detach() if report else None

    sx, sy = iteration % 4, (iteration // 4) % 4
    nx = (width - sx + 3) // 4
    ny = (height - sy + 3) // 4
    with torch.no_grad():
        target = target.contiguous()
        stats = image.new_empty((3, ny, nx, 4))
        grad = torch.empty_like(image, memory_format=torch.contiguous_format)
        _native(image.data_ptr(), target.data_ptr(), stats.data_ptr(), grad.data_ptr(),
                width, height, sx, sy, mix, torch.cuda.current_stream().cuda_stream)
        loss = ((1.0 - mix) * (((image-target).square()+0.000225).sqrt() - 0.015 + 1.5*(image-target).square()).mean()
                + mix * (1.0 - stats[..., 3].mean())) if report else None
    if training_frame is None:
        image.backward(grad)
    else:
        training_frame.backward(grad)
    return loss
