# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Resident RGB samples and batched camera affine parameters for the fitting loop."""

import math

import torch
from torch import nn


class TrainingImages:
    def __init__(self, rgb, steps, rng):
        rgb = rgb.as_subclass(torch.Tensor)
        frames, cameras = rgb.shape[:2]
        available, _ = torch.cuda.mem_get_info()
        budget = min(12 << 30, max(0, available - (7 << 30)))
        bytes_per_time = rgb[0].numel() * rgb.element_size()
        self.stride = max(1, math.ceil(frames / max(1, budget // bytes_per_time)))
        self.length = (frames + self.stride - 1) // self.stride
        self.offsets = [rng.randrange(self.stride) for _ in range(cameras)]
        self.frames = frames
        self.host = rgb
        self.device_rgb = None
        if steps < self.length * cameras or budget < bytes_per_time:
            return
        self.device_rgb = torch.empty((self.length,) + rgb.shape[1:], dtype=rgb.dtype, device="cuda")
        camera_index = torch.arange(cameras)[None]
        offsets = torch.tensor(self.offsets)[None]
        for begin in range(0, self.length, 2):
            end = min(begin + 2, self.length)
            times = torch.arange(begin, end)[:, None] * self.stride + offsets
            block = rgb[times.clamp_max(frames - 1), camera_index]
            self.device_rgb[begin:end].copy_(block)
        print(f"Cached {self.length} times per training camera with stride {self.stride}", flush=True)

    def select(self, sample, cam):
        frame = min(sample * self.stride + self.offsets[cam], self.frames - 1)
        if self.device_rgb is None:
            return frame, self.host[frame, cam:cam + 1].cuda()
        return frame, self.device_rgb[sample, cam:cam + 1]


class CameraAffines(nn.Module):
    def __init__(self, correctors):
        super().__init__()
        bank = correctors._correctors
        with torch.no_grad():
            self.offset = nn.Parameter(torch.stack([
                torch.cat((c.mat, c.vec[None]), dim=0) for c in bank
            ]))
        self.eye = bank[0].eye
        self.reference = getattr(correctors, "reference_views", None)

    def forward(self, indices, image):
        affine = self.offset[indices[0]]
        if self.reference is not None:
            affine = affine - self.offset[self.reference].mean(0)
        return image @ (self.eye + affine[:3]) + affine[3]

    def regularize(self):
        return self.offset.square().sum()

    @torch.no_grad()
    def export(self, correctors):
        for corrector, value in zip(correctors._correctors, self.offset):
            corrector.mat.copy_(value[:3])
            corrector.vec.copy_(value[3])


def training_time_samples(images, cam, count):
    import torch
    ids = torch.linspace(0, images.length - 1, min(count, images.length)).round().long()
    if images.device_rgb is not None:
        return images.device_rgb[ids.cuda(), cam]
    frames = (ids * images.stride + images.offsets[cam]).clamp_max(images.frames - 1)
    return images.host[frames, cam].cuda()
