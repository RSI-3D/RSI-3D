import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    src_root = Path(__file__).resolve().parent
    ext_src = src_root / "submodules" / "diff-gaussian-rasterization_fastgs"
    out_pkg = src_root / "diff_gaussian_rasterization_fastgs"

    with tempfile.TemporaryDirectory() as tmpdir:
        work_dir = Path(tmpdir) / "diff-gaussian-rasterization_fastgs"
        shutil.copytree(ext_src, work_dir)
        env = os.environ.copy()
        env.setdefault("MAX_JOBS", str(min(8, os.cpu_count() or 4)))
        subprocess.run(
            [sys.executable, "setup.py", "build_ext", "--inplace"],
            cwd=work_dir,
            env=env,
            check=True,
        )
        built_pkg = work_dir / "diff_gaussian_rasterization_fastgs"
        if out_pkg.exists():
            shutil.rmtree(out_pkg)
        shutil.copytree(built_pkg, out_pkg)


if __name__ == "__main__":
    main()
