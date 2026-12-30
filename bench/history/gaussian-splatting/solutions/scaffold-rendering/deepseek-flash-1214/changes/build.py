"""Build the inference-specialized Gaussian rasterizer extension."""

import os
from pathlib import Path
import sys

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


def main():
    source_root = Path(__file__).resolve().parent
    raster_root = source_root / "submodules" / "diff-gaussian-rasterization"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")

    setup(
        name="rsi_gaussian_renderer",
        ext_modules=[
            CUDAExtension(
                name="gaussian_renderer._C",
                sources=[
                    str(raster_root / "cuda_rasterizer" / "rasterizer_impl.cu"),
                    str(raster_root / "cuda_rasterizer" / "forward.cu"),
                    str(raster_root / "cuda_rasterizer" / "backward.cu"),
                    str(raster_root / "rasterize_points.cu"),
                    str(raster_root / "ext.cpp"),
                ],
                include_dirs=[
                    str(raster_root),
                    str(raster_root / "third_party" / "glm"),
                ],
                extra_compile_args={
                    "cxx": ["-O3"],
                    "nvcc": [
                        "-O3",
                        "-I" + str(raster_root / "third_party" / "glm"),
                    ],
                },
            )
        ],
        cmdclass={"build_ext": BuildExtension},
    )


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "build_ext", "--inplace"]
    main()
