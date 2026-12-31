# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Pack a strictly numeric LGS1 update. The fixed player handles decoding."""

import struct
import zlib

HEADER = struct.Struct("<4s8I20f")


def packet(
    t,
    slots,
    lo,
    step,
    cc,
    *,
    absolute=b"",
    delta=b"",
    indices=b"",
    features=b"",
    book=b"",
    unit=0.001,
    scale=1.0,
    blur=0.0,
    network=None,
    compression=0,
):
    chunks = (absolute, delta, indices, features, book)
    lengths = (20, 10, 4, 7, 7)
    counts = [len(x) // k for x, k in zip(chunks, lengths)]
    if any(len(x) % k for x, k in zip(chunks, lengths)):
        raise ValueError("Misaligned section")
    body = book + absolute + delta + indices + features
    flags = round(255 * min(1.0, max(0.0, blur))) << 8
    if compression:
        compressed = zlib.compress(body, compression)
        if len(compressed) < len(body):
            flags |= 1
            body = compressed
    if network is not None:
        flags |= 2
        body = struct.pack("<91f", *network) + body
    return HEADER.pack(b"LGS1", t, slots, flags, *counts, *lo, *step, unit, scale, *cc) + body
