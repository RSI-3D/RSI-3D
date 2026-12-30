"""Load only the model classes fixed by the published tensor export format."""

import os
import runpy
import sys

import torch
import gsplat
import gsplat_cuda

gsplat.csrc = gsplat_cuda
from ftgspp.models.colorcorrect import ColorCorrector, ColorCorrectors
from ftgspp.models.gaussians import Gaussians

torch.serialization.add_safe_globals(
    [Gaussians, ColorCorrector, ColorCorrectors, torch.nn.ModuleList]
)
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
