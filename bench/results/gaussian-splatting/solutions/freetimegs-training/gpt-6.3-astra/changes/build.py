# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Build the training kernels without instantiating the PyTorch C++ API."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess


def build(directory):
    src = Path(__file__).resolve().parent
    output = Path(directory) / 'fit_ops.so'
    nvcc = str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc")
    def compile_unit(unit):
        obj = Path(directory) / (unit + '.o')
        subprocess.run([nvcc, '-O0', '-std=c++17', '--use_fast_math', '-arch=sm_89',
                        '--split-compile=8', '-Xcompiler=-fPIC', '-DBUILD_' + unit,
                        '-c', str(src / 'fit_ops.cu'), '-o', str(obj)], check=True)
        return str(obj)
    with ThreadPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(compile_unit, ('SORT','SCAN','MAIN')))
    subprocess.run([nvcc, '-arch=sm_89', '-Xcompiler=-fPIC', '--shared', *parts,
                    '-o', str(output)], check=True)
    for part in parts:
        os.unlink(part)
    return output


if __name__ == '__main__':
    build(Path(__file__).resolve().parent)
