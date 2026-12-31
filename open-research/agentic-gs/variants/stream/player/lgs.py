"""LGS1, fixed numeric records only. Playback does not import the sender."""

import ctypes as C
import math
import struct
import zlib
from pathlib import Path

HEADER = struct.Struct("<4s8I20f")
NET = struct.Struct("<91f")
MAX_SLOTS = 400_000
MAX_BODY = 12 << 20
MAX_PACKET = MAX_BODY + HEADER.size + NET.size
ARENA = 96 << 20


def parse(blob, t):
    if not (HEADER.size <= len(blob) <= MAX_PACKET):
        raise ValueError("LGS1 packet size")
    magic, frame, n, flags, a, d, v, f, c, *p = HEADER.unpack_from(blob)
    if magic != b"LGS1" or frame != t or flags & ~0xFF03:
        raise ValueError("LGS1 tag, sequence or flags")
    if not 0 < n <= MAX_SLOTS or a + d + v > n or f > n or c > 256 or (v and not c):
        raise ValueError("LGS1 counts")
    if t == 0 and (not a or d or v):
        raise ValueError("An initial packet must seed absolute Gaussians")
    if not all(math.isfinite(x) and abs(x) <= 1e5 for x in p) or min(p[3:6]) <= 0:
        raise ValueError("Invalid quantizer or color")
    if not 0 <= p[6] <= 10 or not 0.1 <= p[7] <= 6:
        raise ValueError("Invalid delta unit or scale")
    end = HEADER.size
    net = bytes(NET.size)
    if flags & 2:
        net = blob[end : end + NET.size]
        if len(net) != NET.size or not all(abs(x) <= 16 for x in NET.unpack(net)):
            raise ValueError("Invalid feed-forward weights")
        end += NET.size
    size = 7 * c + 20 * a + 10 * d + 4 * v + 7 * f
    if size > MAX_BODY:
        raise ValueError("Output exceeds scratch space")
    body = blob[end:]
    if flags & 1:
        stream = zlib.decompressobj()
        try:
            body = stream.decompress(body, size + 1)
        except zlib.error as exc:
            raise ValueError("Invalid zlib stream") from exc
        if not stream.eof or stream.unused_data or stream.unconsumed_tail:
            raise ValueError("Invalid or excessive zlib stream")
    if len(body) != size:
        raise ValueError("Unexpected LGS1 section length")
    return blob[8 : HEADER.size] + net, body


class Player:
    def __init__(self):
        so = C.CDLL(str(Path(__file__).resolve().with_name("player.so")))
        so.init_player.argtypes = []
        so.push.argtypes = [C.c_int, C.c_char_p, C.c_char_p, C.c_int]
        so.render.argtypes = [C.c_char_p, C.c_void_p]
        self.lib = so
        size = so.init_player()
        if size != ARENA:
            raise RuntimeError(f"Cannot reserve fixed client arena ({size})")

    def push(self, t, payload):
        meta, data = parse(payload, t)
        err = self.lib.push(t, meta, data, len(data))
        if err:
            raise ValueError(f"LGS1 rejected update {t}, code {err}")

    def render(self, w2c, K, dst):
        view = [x for row in w2c[:3] for x in row]
        pose = struct.pack("<16f", *view, K[0][0], K[1][1], K[0][2], K[1][2])
        err = self.lib.render(pose, dst)
        if err:
            raise RuntimeError(f"LGS1 draw failed, code {err}")
