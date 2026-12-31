"""Local recording of an ordered sequence of LGS1 packets."""

import struct

from .player.lgs import HEADER, MAX_PACKET

LENGTH = struct.Struct("<I")
FRAMES = 300
HZ = 30
RATES = (10, 16, 25, 30, 45, 70, 100)
STEADY = 60


def mbps(payload_bytes, frames):
    return payload_bytes * 8 * HZ / (frames * 1_000_000)


def packets(source):
    """Read at most one clip and bound allocations before reading any packet."""
    count = 0
    while prefix := source.read(LENGTH.size):
        if len(prefix) != LENGTH.size or count == FRAMES:
            raise ValueError("Truncated length or too many frames")
        (size,) = LENGTH.unpack(prefix)
        if not HEADER.size <= size <= MAX_PACKET:
            raise ValueError(f"Invalid LGS1 packet size at frame {count}")
        data = source.read(size)
        if len(data) != size:
            raise ValueError(f"Truncated LGS1 packet at frame {count}")
        yield count, data
        count += 1
    if not count:
        raise ValueError("Empty recording")
