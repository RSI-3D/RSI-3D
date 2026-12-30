# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Batch the affine parameters during fitting and export native correctors."""

import torch
from torch import nn


class TrainingColors(nn.Module):
    def __init__(self, correctors):
        super().__init__()
        self.offsets = nn.Parameter(torch.stack([
            torch.cat((corrector.mat.detach(), corrector.vec.detach()[None]))
            for corrector in correctors._correctors
        ]))
        first = correctors._correctors[0]
        self.register_buffer("eye", first.eye)
        reference = correctors.reference_views
        self.register_buffer(
            "reference", None if reference is None else torch.tensor(reference, device=first.eye.device)
        )

    def forward(self, cameras, image):
        reference = 0 if self.reference is None else self.offsets[self.reference].mean(0)
        corrected = []
        for camera, view in zip(cameras, image):
            offsets = self.offsets[camera] - reference
            matrix = self.eye + offsets[:3]
            corrected.append(
                torch.addmm(offsets[3], view.reshape(-1, 3), matrix).reshape_as(view)
            )
        return corrected[0][None] if len(corrected) == 1 else torch.stack(corrected)

    def transform(self, camera):
        offsets = self.offsets[camera]
        if self.reference is not None:
            offsets = offsets - self.offsets[self.reference].mean(0)
        return torch.cat((self.eye + offsets[:3], offsets[3:]))

    def regularize(self):
        return self.offsets.square().sum()

    @torch.no_grad()
    def export(self, correctors):
        for offsets, corrector in zip(self.offsets, correctors._correctors):
            corrector.mat.copy_(offsets[:3])
            corrector.vec.copy_(offsets[3])
