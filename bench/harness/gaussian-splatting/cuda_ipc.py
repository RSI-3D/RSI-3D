"""Dedicated CUDA allocations for a trusted exporter and an isolated renderer."""

import contextlib
import ctypes as C

PTR = C.c_uint64
SIZE = C.c_size_t


class Handle(C.Structure):
    _fields_ = [("data", C.c_ubyte * 64)]


class DeviceMemory:
    def __init__(self):
        self.lib = C.CDLL("libcuda.so.1")
        signatures = {
            "cuMemAlloc_v2": [C.POINTER(PTR), SIZE],
            "cuMemFree_v2": [PTR],
            "cuMemsetD8_v2": [PTR, C.c_ubyte, SIZE],
            "cuIpcGetMemHandle": [C.POINTER(Handle), PTR],
            "cuIpcOpenMemHandle_v2": [C.POINTER(PTR), Handle, C.c_uint],
            "cuIpcCloseMemHandle": [PTR],
            "cuMemcpyDtoDAsync_v2": [PTR, PTR, SIZE, C.c_void_p],
        }
        for name, types in signatures.items():
            getattr(self.lib, name).argtypes = types
        self.lib.cuGetErrorString.argtypes = [C.c_int, C.POINTER(C.c_char_p)]

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            message = C.c_char_p()
            self.lib.cuGetErrorString(rc, C.byref(message))
            raise RuntimeError(f"{name}: {rc} {message.value!r}")

    @contextlib.contextmanager
    def export(self, size):
        ptr, handle = PTR(), Handle()
        self.call("cuMemAlloc_v2", C.byref(ptr), size)
        try:
            self.call("cuMemsetD8_v2", ptr, 0, size)
            self.call("cuIpcGetMemHandle", C.byref(handle), ptr)
            yield ptr.value, bytes(handle)
        finally:
            self.call("cuMemFree_v2", ptr)

    @contextlib.contextmanager
    def open(self, raw):
        ptr = PTR()
        self.call(
            "cuIpcOpenMemHandle_v2", C.byref(ptr), Handle.from_buffer_copy(raw), 1
        )
        try:
            yield ptr.value
        finally:
            self.call("cuIpcCloseMemHandle", ptr)

    def copy(self, destination, source, size, stream):
        self.call("cuMemcpyDtoDAsync_v2", destination, source, size, stream)
