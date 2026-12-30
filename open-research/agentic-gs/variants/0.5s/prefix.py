"""Analytic prefix codes for Gaussian residuals, created at build time."""

from pathlib import Path
from heapq import heappush, heappop
import math

BITS = 11


def distribution(group):
    def laplace(x, scales):
        return sum(a * math.exp(-abs(x) / b) / b for a, b in scales)

    def log_axis(x, scale):
        lo = 2 ** (max(0, abs(x) - 0.5) / 1.36) - 1
        hi = 2 ** ((abs(x) + 0.5) / 1.36) - 1
        return (math.exp(-lo / scale) - (math.exp(-hi / scale) if abs(x) < 7 else 0.0)) * (
            0.5 if x else 1.0
        )

    def probability(c):
        v = c if c < 128 else c - 256
        if group == 0:
            return laplace(v, [(0.66, 6.0), (0.34, 19.0)])
        if group == 1:
            return laplace(v, [(0.80, 8.0), (0.20, 18.0)])
        x, y = (c & 15) - 7, (c >> 4) - 7
        if max(x, y) > 7:
            return 0.0
        factor = 1.0 if group == 2 else 0.62
        return sum(
            a * log_axis(x, s * factor) * log_axis(y, s * factor)
            for a, s in [(0.22, 0.40), (0.48, 1.9), (0.30, 8.5)]
        )

    p = [probability(i) for i in range(256)]
    total = sum(p)
    return [x / total for x in p]


# Small differences in the weaker axis of a tangent pair are
# unreliable. Removing them creates a more concentrated distribution.
# Apply the same threshold to either axis and preserve sign symmetry.
ALLOCATION = "85NN"


def map_value(group, c):
    key = ALLOCATION[group]
    if group < 2:
        if key == "8" or c == 128:
            return c
        signed = c if c < 128 else c - 256
        scale = {"5": 5.0, "6": 14.0, "7": 34.0}[key]
        levels = (1 << (int(key) - 1)) - 1
        end = math.log1p(127.0 / scale) / levels
        index = round(math.log1p(abs(signed) / scale) / end)
        value = round(scale * math.expm1(index * end))
        return (-value if signed < 0 else value) % 256
    x, y = (c & 15) - 7, (c >> 4) - 7

    def drop(a, b):
        return abs(a) == 1 and (key == "N" or abs(b) > 1 or (key == "M" and b == 0))

    x, y = (0 if drop(x, y) else x), (0 if drop(y, x) else y)
    return 119 + x + 16 * y


def tables(p):
    # Smooth the prior until every leaf fits in a single decode.
    floor = 1.0 / 4096
    while True:
        q = []
        for i, v in enumerate(p):
            heappush(q, (max(floor, v), i, [i]))
        length = [0] * len(p)
        while len(q) > 1:
            a, _, u = heappop(q)
            b, _, v = heappop(q)
            ids = u + v
            for j in ids:
                length[j] += 1
            heappush(q, (a + b, min(ids), ids))
        if max(length) <= BITS:
            break
        floor *= 1.08
    # Canonical codes with low-bit-first packets.
    encode = [0] * 256
    decode = [0] * (1 << BITS)
    key = 0
    for i in sorted(range(256), key=lambda t: (length[t], t)):
        bits = length[i]
        lo = int(format(key, "011b")[::-1], 2)
        encode[i] = lo + (bits << BITS)
        for j in range(lo, len(decode), 1 << bits):
            assert decode[j] == 0
            decode[j] = i + (bits << 8)
        key += 1 << (BITS - bits)
    assert key == 1 << BITS and all(decode)
    return encode, decode


def write():
    forward, inverse, remap = [], [], []
    for group in range(4):
        p = distribution(group)
        enc, dec = tables(p)
        forward += enc
        inverse += dec
        remap.extend(map_value(group, k) for k in range(256))
    for group in range(4):
        p = [0.0] * 256
        for k, a in enumerate(distribution(group)):
            p[map_value(group, k)] += a
        enc, dec = tables(p)
        forward += enc
        inverse += dec
    with Path(__file__).with_name("prefix_tables.cuh").open("w") as out:
        print("namespace prefix {", file=out)
        for dtype, key, vals in [
            ("short", "forward", forward),
            ("short", "inverse", inverse),
            ("char", "remap", remap),
        ]:
            print("__device__ const unsigned", dtype, key + "[] = {", file=out)
            for i in range(0, len(vals), 16):
                print(",".join(str(a) for a in vals[i : i + 16]) + ",", file=out)
            print("};", file=out)
        print("}", file=out)


if __name__ == "__main__":
    write()
