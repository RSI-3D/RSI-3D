"""Attach the same pinned CUDA implementation before loading either 4D worker."""

import runpy
import sys
from pathlib import Path

import torch  # noqa: F401  Load libtorch before the extension.
import gsplat
import gsplat_cuda

gsplat.csrc = gsplat_cuda
from gsplat.cuda._backend import _C

if _C is not gsplat_cuda:
    raise RuntimeError("The pinned gsplat extension was not loaded")
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0], run_name="__main__")
