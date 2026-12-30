import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

here = os.path.dirname(os.path.abspath(__file__))
rasterizer_root = os.path.join(here, "..", "submodules", "diff-gaussian-rasterization_fastgs")

setup(
    name="fastgs_mini",
    packages=["fastgs_mini"],
    package_dir={"fastgs_mini": "."},
    ext_modules=[
        CUDAExtension(
            name="fastgs_mini._C",
            sources=["mini_forward.cu", "ext.cpp"],
            extra_compile_args={
                "nvcc": [
                    "-I" + rasterizer_root,
                    "-I" + os.path.join(rasterizer_root, "third_party", "glm"),
                    "-O3",
                ],
                "cxx": ["-O3"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
