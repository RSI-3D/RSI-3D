"""Build CUDA training kernels for the benchmark's Ada GPU."""
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
import subprocess


def compile_all():
    torch = Path(find_spec("torch").origin).parent
    cwd = Path(__file__).resolve().parent
    commands = [
        ['g++', '-std=c++17', '-O3', '-march=native', '-fPIC', '--shared', 'entropy.cpp', '-o', 'libentropy.so'],
        ['nvcc', '-arch=sm_89', '-O3', '--use_fast_math', '-std=c++17', '-Xcompiler=-fPIC', '--shared',
         'inference.cu', '-o', 'inference.so'],
        ['nvcc', '-arch=sm_89', '-O3', '--use_fast_math', '--split-compile=4', '-c', '-Xcompiler=-fPIC',
         'kernels.cu', '-o', 'kernels.o'],
        ['g++', '-std=c++17', '-O1', '-c', '-fPIC', '-I', str(torch / 'include'),
         'sort.cpp', '-o', 'sort.o'],
    ]
    # Build the Apache-2.0 FlashSfM core and the GPU preparation kernels.
    files = ['sift', 'match', 'twoview', 'ba', 'prepare']
    commands += [['nvcc','-arch=sm_89','-std=c++17','-O3','--use_fast_math','-diag-suppress','177',
                  '-Xcompiler=-fPIC','-c','flash/'+name+'.cu','-o',name+'.o'] for name in files]
    commands.append(['g++','-std=c++17','-O3','-ffast-math','-fopenmp-simd','-march=native',
                     '-fPIC','-c','flash/ra.cpp','-o','ra.o'])
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(subprocess.run, cmd, cwd=cwd, check=True) for cmd in commands]
        for job in jobs:
            job.result()
    subprocess.run(['nvcc','--shared','ra.o',*[name+'.o' for name in files],'-o','libflashsfm.so'],cwd=cwd,check=True)
    subprocess.run(['nvcc', '--shared', 'kernels.o', 'sort.o', '-L', str(torch / 'lib'),
                    '-ltorch_cuda', '-o', 'fit.so'], cwd=cwd, check=True)


if __name__ == '__main__':
    compile_all()
