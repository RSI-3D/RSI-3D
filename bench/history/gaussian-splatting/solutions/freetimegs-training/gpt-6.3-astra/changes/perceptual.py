# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Backpropagate the frozen AlexNet LPIPS metric into a rendered image."""
import ctypes as C

import torch
from importlib.util import find_spec
from pathlib import Path
import torch.nn.functional as F


def pointers(*tensors):
    return [C.c_void_p(t.data_ptr()) for t in tensors]


class Perceptual:
    def __init__(self, lib):
        # Load just the convolutional feature extractor. The checkpoint
        # also contains a large classifier, which LPIPS never uses.
        hub = Path(torch.hub.get_dir()) / "checkpoints"
        root = Path(find_spec("torchmetrics").origin).parent
        alex = torch.load(hub / "alexnet-owt-7be5be79.pth", map_location="cpu",
                          weights_only=True, mmap=True)
        heads = torch.load(root / "functional/image/lpips_models/alex.pth",
                           map_location="cpu", weights_only=True)
        shift = torch.tensor([-.030, -.088, -.188], device="cuda")
        scale = torch.tensor([.458, .448, .450], device="cuda")
        self.scale = 2 / scale
        self.bias = -(1 + shift) / scale
        self.blocks = []
        self.weights = []
        for j, layer in enumerate((0, 3, 6, 8, 10)):
            key = f"features.{layer}"
            weight = alex[key + ".weight"]
            if j == 0:
                # Space-to-depth maps the 11x11 stride-4 convolution
                # to a dense 3x3 kernel with 16 offsets per channel.
                weight = F.pad(weight, (0, 1, 0, 1))
                weight = weight.reshape(64, 3, 3, 4, 3, 4).permute(0, 1, 3, 5, 2, 4)
                weight = weight.reshape(64, 48, 3, 3)
            weight = weight.to(device="cuda", dtype=torch.float16, memory_format=torch.channels_last)
            bias = alex[key + ".bias"].to(device="cuda", dtype=torch.float16)
            self.blocks.append((weight, bias))
            self.weights.append(heads[f"lin{j}.model.1.weight"].flatten().cuda())
        self.lib = lib
        self.stream = torch.cuda.Stream()
        self.key = None

    def features(self, x):
        for j, (weight, bias) in enumerate(self.blocks):
            if j in (1, 2):
                x = F.max_pool2d(x, 3, stride=2)
            x = F.relu(F.conv2d(x, weight, bias, padding=(0, 2, 1, 1, 1)[j]), inplace=True)
            yield x

    def gradient(self, image, target, coeff):
        # Images occupy fixed buffers. Capture frozen feature extraction and
        # input differentiation once for each working resolution.
        key = (image.data_ptr(), target.data_ptr(), image.shape, coeff)
        if key != self.key:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(3):
                    self.eager(image, target, coeff)
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                self.result = self.eager(image, target, coeff)
                graph.capture_end()
                self.graph = graph
                self.key = key
            torch.cuda.current_stream().wait_stream(self.stream)
        self.graph.replay()
        return self.result

    def eager(self, image, target, coeff):
        with torch.enable_grad():
            h, w = image.shape[2:]
            ph, pw = (h - 7) // 4 + 3, (w - 7) // 4 + 3
            im = torch.empty((1, 48, ph, pw), device=image.device, dtype=torch.float16,
                             memory_format=torch.channels_last)
            gt = torch.empty_like(im)
            stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
            code = self.lib.packFeaturesCUDA(*pointers(image, target, self.scale, self.bias, im, gt),
                                              h, w, ph, pw, stream)
            if code:
                raise RuntimeError(f'perceptual packing failed with CUDA error {-code}')
            pred = list(self.features(im.requires_grad_()))
            derivatives = []
            for a, b, weight in zip(pred, self.features(gt), self.weights):
                assert a.is_contiguous(memory_format=torch.channels_last)
                assert b.is_contiguous(memory_format=torch.channels_last)
                g = torch.empty_like(a)
                code = self.lib.featureGrad(C.c_void_p(a.data_ptr()), C.c_void_p(b.data_ptr()),
                                            C.c_void_p(weight.data_ptr()), C.c_void_p(g.data_ptr()),
                                            a.size(2)*a.size(3), a.size(1), C.c_float(1024.),
                                            C.c_void_p(torch.cuda.current_stream().cuda_stream))
                if code:
                    raise RuntimeError(f'LPIPS gradient failed with CUDA error {-code}')
                derivatives.append(g)
            dx = torch.autograd.grad(pred, im, derivatives)[0].contiguous(memory_format=torch.channels_last)
            out = torch.empty_like(image)
            code = self.lib.unpackFeaturesCUDA(*pointers(image, dx, self.scale, out),
                                                h, w, ph, pw, C.c_float(coeff / 1024.), stream)
            if code:
                raise RuntimeError(f'perceptual unpacking failed with CUDA error {-code}')
            return out
