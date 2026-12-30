# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Dispatch only the CUDA arithmetic needed for Gaussian relocation."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _load():
    local = os.environ.get("FTGS_RELOCATION_EXTENSION")
    paths = [
        Path("/source/relocation_cuda.so"),
        Path(__file__).with_name("relocation_cuda.so"),
    ]
    if local:
        paths.insert(0, Path(local))
    for path in paths:
        if path.is_file():
            library = ctypes.CDLL(str(path))
            launch = library.ftgs_relocate
            pointer = ctypes.c_void_p
            launch.argtypes = [pointer, pointer, pointer, pointer, ctypes.c_int, ctypes.c_int,
                               pointer, pointer, pointer]
            launch.restype = ctypes.c_int
            return launch
    return None


def compute_relocation(opacities, scales, ratios, binoms):
    launch = _load()
    if launch is None:
        from gsplat.relocation import compute_relocation as reference
        return reference(opacities, scales, ratios, binoms)

    opacities = opacities.contiguous()
    scales = scales.contiguous()
    width = binoms.size(0)
    ratios = ratios.clamp(1, width).to(torch.int32).contiguous()
    new_opacities = torch.empty_like(opacities)
    new_scales = torch.empty_like(scales)
    error = launch(
        opacities.data_ptr(), scales.data_ptr(), ratios.data_ptr(), binoms.data_ptr(),
        len(opacities), width, new_opacities.data_ptr(), new_scales.data_ptr(),
        torch.cuda.current_stream(opacities.device).cuda_stream,
    )
    if error:
        raise RuntimeError(f"Gaussian relocation CUDA launch failed with error {error}")
    return new_opacities, new_scales
