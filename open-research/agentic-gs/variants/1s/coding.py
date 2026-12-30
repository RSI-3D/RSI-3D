"""Word-aligned lossless coding of the fitted spatial appearance bases."""

import ctypes as ct
import torch
from rsi_renderer import library


def encode(result):
    x = result["buffers"]
    if x["grid"].size(-1) != 13:
        return result
    grid = x.pop("grid")
    result["metadata"]["grid_shape"] = list(grid.shape)
    n = grid.numel() // 13
    chunks = (n + 31) // 32

    def alloc(size):
        return torch.empty(size, device="cuda", dtype=torch.int32)

    codes = alloc(3072)
    index = alloc(chunks)
    bits = alloc(104 * chunks + 1)
    scratch = alloc(3073)
    fn = library().compressCUDA
    fn.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 5
    stream = torch.cuda.current_stream().cuda_stream
    count = fn(
        stream,
        n,
        grid.data_ptr(),
        codes.data_ptr(),
        index.data_ptr(),
        bits.data_ptr(),
        scratch.data_ptr(),
    )
    if count <= 0 or count > bits.numel():
        raise RuntimeError(f"Field encoding failed ({count})")
    x.update(dictionary=codes, blocks=index, bits=bits[:count])
    return result


def decode(pkg):
    if "grid" in pkg.buffers:
        return pkg.buffers["grid"]
    grid = torch.empty(pkg.metadata["grid_shape"], device="cuda", dtype=torch.int8)
    lut = torch.empty(4096 * 12, device="cuda", dtype=torch.int32)
    fn = library().decompressCUDA
    fn.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 5
    stream = torch.cuda.current_stream().cuda_stream
    err = fn(
        stream,
        grid.numel() // 13,
        *(pkg.buffers[k].data_ptr() for k in ("dictionary", "blocks", "bits")),
        lut.data_ptr(),
        grid.data_ptr(),
    )
    if err:
        raise RuntimeError(f"Field decoding failed ({err})")
    return grid
