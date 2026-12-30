# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
# FreeTimeGS++
# 2025-2026 Lucas Yunkyu Lee <lucaslee@postech.ac.kr>, SNU VGI Lab

import torch
from torch import Tensor, nn


class ColorCorrector(nn.Module):
    # Affine model
    mat: nn.Parameter
    vec: nn.Parameter
    eye: nn.Buffer

    def __init__(self):
        super().__init__()
        self.mat = nn.Parameter(torch.zeros((3, 3)))
        self.vec = nn.Parameter(torch.zeros(3))
        self.eye = nn.Buffer(torch.eye(3))

    def forward(
        self,
        rgb: Tensor,  # (..., 3)
    ):
        return rgb @ (self.mat + self.eye) + self.vec


class ColorCorrectors(nn.Module):
    _correctors: nn.ModuleList

    def __init__(self, num_views: int, reference_views: list[int] | None = None):
        super().__init__()
        self._correctors = nn.ModuleList(ColorCorrector() for _ in range(num_views))
        self.reference_views = reference_views

    def _mean_offsets(self, view_idxs: list[int]) -> tuple[Tensor, Tensor]:
        correctors = [self._correctors[idx] for idx in view_idxs]
        matrix = torch.stack([corrector.mat for corrector in correctors]).mean(0)
        bias = torch.stack([corrector.vec for corrector in correctors]).mean(0)
        return matrix, bias

    def mean_transform(self, view_idxs: list[int]) -> tuple[Tensor, Tensor]:
        """Average the effective affine mappings of the given training cameras."""
        matrix, bias = self._mean_offsets(view_idxs)
        reference = getattr(self, "reference_views", None)
        if reference is not None:
            reference_matrix, reference_bias = self._mean_offsets(reference)
            matrix = matrix - reference_matrix
            bias = bias - reference_bias
        return self._correctors[view_idxs[0]].eye + matrix, bias

    def forward(
        self,
        view_idxs: list[int],
        rgb: Tensor,  # (..., 3)
    ) -> Tensor:
        rgb_corrected = torch.empty_like(rgb)
        reference = getattr(self, "reference_views", None)
        if reference is None:
            for i, idx in enumerate(view_idxs):
                rgb_corrected[i] = self._correctors[idx](rgb[i])
        else:
            reference_matrix, reference_bias = self._mean_offsets(reference)
            for i, idx in enumerate(view_idxs):
                corrector = self._correctors[idx]
                matrix = corrector.eye + (corrector.mat - reference_matrix)
                bias = corrector.vec - reference_bias
                rgb_corrected[i] = rgb[i] @ matrix + bias

        return rgb_corrected

    def regularize(self) -> Tensor:
        sum = torch.zeros((), device="cuda")
        for corrector in self._correctors:
            sum += corrector.mat.square().sum() + corrector.vec.square().sum()  # type: ignore

        return sum

    def __len__(self) -> int:
        return len(self._correctors)
