"""Build the local CUDA rasterizer in place during official replay."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(ROOT, "submodules", "diff-gaussian-rasterization_fastgs")
os.environ.setdefault("MAX_JOBS", "4")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
subprocess.check_call([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=EXT)
