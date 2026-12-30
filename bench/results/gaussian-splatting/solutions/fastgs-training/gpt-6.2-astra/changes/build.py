"""Compile independent fitting kernels concurrently and link one CUDA library."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import importlib.util
import shutil
import subprocess
import tempfile

root=Path(__file__).resolve().parent
kernels=root/"kernels"
raster=root/"submodules"/"diff-gaussian-rasterization_fastgs"/"cuda_rasterizer"
nvcc=Path(shutil.which("nvcc") or "nvcc").resolve()
library_dir=nvcc.parent.parent/"lib64"
compiler=shutil.which("g++") or "g++"
cuda_flags=[str(nvcc),"-O1","-std=c++17","-gencode=arch=compute_89,code=sm_89","--use_fast_math",
            "--split-compile=3","-DFIT_RAW_PARAMETERS","-Xcompiler=-fPIC","-I"+str(raster)]
units=[kernels/"sort.cu",kernels/"scan.cu",raster/"backward.cu",raster/"forward.cu",
       raster/"rasterizer_impl.cu",kernels/"refit.cu",kernels/"photometric.cu",kernels/"raster_bridge.cu"]
torch_spec=importlib.util.find_spec("torch")
torch_root=Path(torch_spec.origin).parent if torch_spec and torch_spec.origin else None
has_primitives=torch_root is not None and (torch_root/"include/ATen/cuda/cub.h").is_file()
torch_link=[]
if has_primitives:
    units=[kernels/"torch_primitives.cpp",*units[2:]]
    torch_lib=torch_root/"lib"
    torch_link=["-L"+str(torch_lib),"-Wl,-rpath,"+str(torch_lib),"-ltorch_cuda"]
with tempfile.TemporaryDirectory(dir=root) as scratch:
    def compile_unit(src):
        obj=Path(scratch)/(src.stem+".o")
        flags=([compiler,"-x","c++","-std=c++17","-O1","-fPIC","-I"+str(raster)]
               if src.stem=="raster_bridge" else cuda_flags)
        if src.stem=="torch_primitives":
            flags=[compiler,"-x","c++","-O1","-std=c++17","-fPIC","-I"+str(raster),
                   "-I"+str(torch_root/"include"),"-I"+str(nvcc.parent.parent/"include")]
        subprocess.run([*flags,"-c",str(src),"-o",str(obj)],check=True)
        return str(obj)
    with ThreadPoolExecutor(max_workers=len(units)) as pool:
        objects=list(pool.map(compile_unit,units))
    library=Path(scratch)/"fitting.so"
    subprocess.run([compiler,"-shared","-Wl,-Bsymbolic",*objects,*torch_link,"-L"+str(library_dir),
                    "-Wl,-rpath,"+str(library_dir),"-lcudart","-o",str(library)],check=True)
    os.replace(library,kernels/"raster.so")
    alias=Path(scratch)/"photometric.so"
    os.symlink("raster.so",alias)
    os.replace(alias,kernels/"photometric.so")
