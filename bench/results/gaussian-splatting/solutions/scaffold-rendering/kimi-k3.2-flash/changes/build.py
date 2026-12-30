import os
import shutil
from pathlib import Path
import torch
from torch.utils.cpp_extension import load


def main():
    os.environ["MAX_JOBS"] = "4"
    here = Path(__file__).resolve().parent
    root = Path("/source") if Path("/source/gaussian_renderer/scaffold_fast_ext.cu").is_file() else here
    src = root / "gaussian_renderer" / "scaffold_fast_ext.cu"
    build_dir = root / "_scaffold_build"
    build_dir.mkdir(parents=True, exist_ok=True)

    glm_candidates = [
        root / "submodules" / "diff-gaussian-rasterization" / "third_party" / "glm",
        Path("/tools/frozen/submodules/diff-gaussian-rasterization/third_party/glm"),
        here / "submodules" / "diff-gaussian-rasterization" / "third_party" / "glm",
    ]
    incs = [str(p) for p in glm_candidates if p.is_dir()]
    if not incs:
        incs = [str(glm_candidates[0])]

    load(
        name="scaffold_fast_ext",
        sources=[str(src)],
        extra_include_paths=incs,
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        build_directory=str(build_dir),
        verbose=False,
    )
    so_path = build_dir / "scaffold_fast_ext.so"
    for dst in (root / "scaffold_fast_ext.so", root / "gaussian_renderer" / "scaffold_fast_ext.so"):
        try:
            shutil.copyfile(so_path, dst)
        except Exception as exc:
            print("copy warning:", dst, exc, flush=True)
    print("scaffold_fast_ext built at", so_path, flush=True)


if __name__ == "__main__":
    main()
