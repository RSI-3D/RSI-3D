"""PGS1 envelope. Every offset is absolute and includes this 60-byte header.

The first sixteen bytes describe a centered pinhole camera. Next come five
little-endian offsets followed by a CRC32 per layer and a header CRC32.
The first layer starts at SIZE. All later layers begin at the previous cut.
"""

import math
import struct
from typing import NamedTuple
import sys
from zlib import crc32 as _zlib_crc32

# Optional system libdeflate, using exactly the same IEEE CRC32 as zlib.
# The file inspector can run with only the standard library. Avoid starting
# NumPy solely to get zero-copy access to a read-only buffer in that case.
try:
    import ctypes as _ct
    _crc = _ct.CDLL("libdeflate.so.0").libdeflate_crc32
    _crc.argtypes = [_ct.c_uint32, _ct.c_void_p, _ct.c_size_t]
    _crc.restype = _ct.c_uint32
except (ImportError, OSError, AttributeError):
    _crc = None


def crc32(data, value=0):
    np = sys.modules.get("numpy")
    if _crc is None or np is None or len(data) < 4096:
        return _zlib_crc32(data, value)
    view = np.frombuffer(data, dtype=np.uint8)
    return _crc(value, view.ctypes.data, view.nbytes)


MAGIC = b"PGS1"
CAPS = (500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000)
_HEADER = struct.Struct("<4sHHff5I5I")
SIZE = _HEADER.size + 4


class Manifest(NamedTuple):
    width: int
    height: int
    fx: float
    fy: float
    cuts: tuple
    checks: tuple

    def bounds(self, index):
        if not 0 <= index < len(CAPS):
            raise ValueError("Unknown layer")
        return (self.cuts[index - 1] if index else SIZE, self.cuts[index])

    def check(self, index, layer):
        lo, hi = self.bounds(index)
        if len(layer) != hi - lo:
            raise ValueError(f"Incomplete layer {index + 1}, expected {hi - lo} bytes")
        if crc32(layer) != self.checks[index]:
            raise ValueError(f"Corrupt layer {index + 1}")


def manifest(data):
    if len(data) < SIZE or data[:4] != MAGIC:
        raise ValueError("Expected a PGS1 header")
    if crc32(data[:_HEADER.size]) != struct.unpack_from("<I", data, _HEADER.size)[0]:
        raise ValueError("Corrupt PGS1 header")
    _, width, height, fx, fy, *blocks = _HEADER.unpack_from(data)
    if not (width and height and 0 < fx < math.inf and 0 < fy < math.inf):
        raise ValueError("Invalid camera intrinsics")
    cuts = tuple(blocks[:5])
    for lo, hi, cap in zip((SIZE,) + cuts[:-1], cuts, CAPS):
        if not lo < hi <= cap:
            raise ValueError("Invalid layer offsets")
    return Manifest(width, height, fx, fy, cuts, tuple(blocks[5:]))


def _finish_header(blob,cuts,checks,camera):
    _HEADER.pack_into(blob, 0, MAGIC, camera.width, camera.height,
                      camera.pose[15], camera.pose[16], *cuts, *checks)
    struct.pack_into("<I", blob, _HEADER.size, crc32(blob[:_HEADER.size]))
    manifest(blob)


def assemble(groups, cuts, camera):
    """Validate and concatenate disjoint layer pieces in one allocation."""
    if len(groups) != len(CAPS) or len(cuts) != len(CAPS):
        raise ValueError("Expected five layers")
    header = bytearray(SIZE)
    checks, pieces = [], [header]
    end = SIZE
    for layer, cut in zip(groups, cuts):
        value = 0
        for part in layer:
            end += len(part)
            value = crc32(part, value)
            pieces.append(part)
        if end != cut:
            raise ValueError("Incorrect layer length")
        checks.append(value)
    _finish_header(header,cuts,checks,camera)
    return b"".join(pieces)


def finish(blob, cuts, camera):
    """Finalize a bytearray whose first SIZE bytes were reserved before coding."""
    if len(cuts) != len(CAPS) or len(blob) != cuts[-1]:
        raise ValueError("Expected five layers with absolute cut offsets")
    view = memoryview(blob)
    checks = [crc32(view[lo:hi]) for lo, hi in zip((SIZE, *cuts[:-1]), cuts)]
    _finish_header(blob,cuts,checks,camera)
    return bytes(blob)


def payload(data):
    """Validate a full scene or one exact cut. Pass through older raw codecs."""
    if data[:4] != MAGIC:
        return data
    meta = manifest(data)
    if len(data) not in meta.cuts:
        raise ValueError("File does not end at a PGS1 cut")
    view = memoryview(data)
    for i in range(meta.cuts.index(len(data)) + 1):
        lo, hi = meta.bounds(i)
        meta.check(i, view[lo:hi])
    return data[SIZE:]
