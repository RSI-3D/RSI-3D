import os, sys, shutil, subprocess, time

def main():
    root = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(root, "_build")
    os.makedirs(out_dir, exist_ok=True)
    src = os.path.join(root, "submodules", "fastgs-capi", "fastgs_capi.cu")
    out_so = os.path.join(out_dir, "libfastgs_capi.so")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        for cand in ("/usr/local/cuda-12.6/bin/nvcc", "/usr/local/cuda-12.1/bin/nvcc", "/usr/local/cuda/bin/nvcc"):
            if os.path.exists(cand):
                nvcc = cand
                break
    if not nvcc:
        raise RuntimeError("nvcc not found")
    t0 = time.time()
    cmd = [nvcc, "-O3", "-std=c++17", "-arch=sm_89", "-shared", "-Xcompiler", "-fPIC", src, "-o", out_so]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=150)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + "\n" + r.stderr)
        raise RuntimeError("nvcc build failed")
    import ctypes
    ctypes.CDLL(out_so)
    print(f"fastgs_capi built in {time.time()-t0:.2f}s -> {out_so}", flush=True)

if __name__ == "__main__":
    main()
