"""Build CUDA training kernels for the benchmark's Ada GPU."""
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
import subprocess


def compile_all():
    torch = Path(find_spec("torch").origin).parent
    cwd = Path(__file__).resolve().parent
    commands = [
        ['nvcc', '-arch=sm_89', '-O3', '--use_fast_math', '--split-compile=4', '-c', '-Xcompiler=-fPIC',
         'kernels.cu', '-o', 'kernels.o'],
        ['g++', '-std=c++17', '-O1', '-c', '-fPIC', '-I', str(torch / 'include'),
         'sort.cpp', '-o', 'sort.o'],
    ]
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(subprocess.run, cmd, cwd=cwd, check=True) for cmd in commands]
        for job in jobs:
            job.result()
    subprocess.run(['nvcc', '--shared', 'kernels.o', 'sort.o', '-L', str(torch / 'lib'),
                    '-ltorch_cuda', '-o', 'fit.so'], cwd=cwd, check=True)


if __name__ == '__main__':
    compile_all()
