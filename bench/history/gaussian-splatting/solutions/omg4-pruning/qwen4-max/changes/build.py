"""Prebuild the gsplat CUDA extension into the source tree.

The official build phase is timed once and amortized across scenes; loading the
same extension during fitting avoids a cold JIT compile inside a scene budget.
"""
import os
from pathlib import Path

source = Path(__file__).resolve().parent
ext = source / '.ext'
ext.mkdir(parents=True, exist_ok=True)
os.environ['TORCH_EXTENSIONS_DIR'] = str(ext)
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.9')
os.environ.setdefault('MAX_JOBS', '10')

import gsplat.cuda._backend as backend

if backend._C is None:
    raise RuntimeError('gsplat CUDA backend unavailable')
print('prebuilt gsplat extension in', ext, flush=True)
