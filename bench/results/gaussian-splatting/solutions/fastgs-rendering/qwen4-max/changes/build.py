"""Offline build of the FastGS rasterizer extension (inference fast path).

Compiles the CUDA rasterizer and places an importable package (``__init__.py`` +
compiled ``_C.so``) under the checkout so the official replay can import it without
network access. site-packages is read-only in the replay image, so everything is
kept under the source tree and loaded via an explicit path in gaussian_renderer.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
SUB = SOURCE / "submodules" / "diff-gaussian-rasterization_fastgs"
PKG = "diff_gaussian_rasterization_fastgs"


def main():
    build_lib = SOURCE / "_ext_lib"
    build_tmp = SOURCE / "_ext_tmp"
    env = dict(os.environ)
    env["TORCH_CUDA_ARCH_LIST"] = "8.9"  # RTX 4090; single arch keeps build < 180 s
    env.setdefault("MAX_JOBS", str(max(1, os.cpu_count() or 4)))

    subprocess.check_call(
        [sys.executable, "setup.py", "build_ext",
         "--build-lib", str(build_lib), "--build-temp", str(build_tmp)],
        cwd=str(SUB), env=env,
    )

    so_name = "_C.cpython-310-x86_64-linux-gnu.so"
    built_so = build_lib / PKG / so_name
    if not built_so.is_file():
        # Fall back to whatever extension file was produced.
        cand = list((build_lib / PKG).glob("_C*.so"))
        if not cand:
            raise RuntimeError("build did not produce a _C extension")
        built_so = cand[0]
        so_name = built_so.name

    init_src = SUB / PKG / "__init__.py"

    def _copy(src, dst):
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    for dst in (SOURCE / PKG, SUB / PKG):
        dst.mkdir(parents=True, exist_ok=True)
        _copy(built_so, dst / so_name)
        _copy(init_src, dst / "__init__.py")

    # Sanity check against the freshly built local package.
    sys.path.insert(0, str(SUB))
    import importlib
    mod = importlib.import_module(PKG)
    assert hasattr(mod._C, "rasterize_gaussians_inference"), "inference symbol missing"
    print("[build] ok:", mod.__file__)


if __name__ == "__main__":
    main()
