# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""AlexNet LPIPS with fused single-precision feature normalization and derivatives."""

import ctypes as ct

import torch
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity


class LayerDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, weights, lib, stream):
        a = a.contiguous(memory_format=torch.channels_last)
        b = b.contiguous(memory_format=torch.channels_last)
        pixels = a.shape[0] * a.shape[2] * a.shape[3]
        scores = torch.empty(pixels, dtype=torch.float32, device=a.device)
        grad = torch.empty_like(a)
        err = lib.lpips_distance(pixels, a.shape[1], a.data_ptr(), b.data_ptr(),
                                 weights.data_ptr(), scores.data_ptr(), grad.data_ptr(), stream)
        if err:
            raise RuntimeError(f"Perceptual distance launch failed ({err})")
        ctx.save_for_backward(grad)
        return scores.mean()

    @staticmethod
    def backward(ctx, grad_output):
        grad, = ctx.saved_tensors
        return grad * grad_output, None, None, None, None


class AlexPerceptual:
    def __init__(self, lib, stream):
        self.lib = lib
        self.stream = stream
        self.lib.lpips_distance.argtypes = [ct.c_int,ct.c_int] + [ct.c_void_p]*6
        metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda().net
        self.body = metric.net.to(dtype=torch.bfloat16, memory_format=torch.channels_last).eval()
        self.weights = [layer.model[-1].weight.detach().flatten().contiguous() for layer in metric.lins]
        self.gain = 2/metric.scaling_layer.scale
        self.offset = (-1-metric.scaling_layer.shift)/metric.scaling_layer.scale

    def features(self, image):
        image = torch.addcmul(self.offset, image, self.gain)
        return self.body(image.to(dtype=torch.bfloat16, memory_format=torch.channels_last))

    def __call__(self, prediction, target):
        aa = self.features(prediction.clamp(0,1))
        bb = self.features(target)
        return sum(LayerDistance.apply(a,b,w,self.lib,self.stream)
                   for a,b,w in zip(aa,bb,self.weights))
