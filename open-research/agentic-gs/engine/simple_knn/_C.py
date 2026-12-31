"""Keep the upstream distCUDA2 interface without requiring a second Torch extension."""

import ctypes as ct
import os
from pathlib import Path

import torch


def distCUDA2(points):
    if not points.is_cuda or points.dtype != torch.float32 or points.ndim != 2 or points.size(1) != 3:
        raise ValueError("Expected an N by 3 CUDA float32 point cloud")
    xyz = points.contiguous()
    distances = torch.zeros(len(xyz), dtype=torch.float32, device=xyz.device)
    lib = ct.CDLL(str(Path(os.environ["LOCAL_SFM_BUILD"]) / "knn.so"))
    lib.initialDistances.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
    error = lib.initialDistances(len(xyz), xyz.data_ptr(), distances.data_ptr())
    if error:
        raise RuntimeError(f"simple-knn failed with CUDA status {error}")
    return distances
