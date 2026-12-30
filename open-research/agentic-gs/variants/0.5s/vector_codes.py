"""Codebooks for log-companded directional residual derivatives.
The polar shells are fixed a priori. Map both source nibbles to
the nearest point in linear gradient space, once, during compilation.
"""

from pathlib import Path


def tables(size):
    axes, diagonals, mixed = {
        32: ((2, 3, 4, 6), (2, 4, 5), ()),
        64: ((1, 2, 3, 4, 5, 6), (2, 4, 6), ((3, 1), (5, 3), (7, 5))),
    }[size]
    pairs = [(0, 0)]
    for x, y in [(a, 0) for a in axes] + [(d, d) for d in diagonals] + list(mixed):
        for a, b in [(x, y), (y, x)]:
            for sx, sy in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
                v = (sx * a, sy * b)
                if v not in pairs:
                    pairs.append(v)
    assert len(pairs) <= size

    def value(x):
        return (1.0 if x >= 0 else -1.0) * (2 ** (abs(x) / 1.36) - 1.0)

    linear = [(value(x), value(y)) for x, y in pairs]

    def index(t):
        x, y = value((t & 15) - 7), value((t >> 4) - 7)
        return min(range(len(linear)), key=lambda j: (linear[j][0] - x) ** 2 + (linear[j][1] - y) ** 2)

    return [index(t) for t in range(256)], [0x77 + x + 16 * y for x, y in pairs]


def write():
    output = []
    for n in (32, 64):
        f, g = tables(n)
        for name, seq, num in [("encode", f, 256), ("decode", g, n)]:
            output.append(
                f"__device__ __constant__ unsigned char {name}{n}[{num}]={{"
                + ",".join(map(str, seq))
                + "};"
            )
    Path(__file__).with_name("vector_codes.cuh").write_text("\n".join(output) + "\n")
