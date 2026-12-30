"""Native Gaussian packages with a canonical JSON descriptor and packed tensor bytes.

The host uses parse() and inspect_package() only. No tensor library or model
code is needed to validate sizes, field layout and the count expression.
"""

from pathlib import Path
from types import SimpleNamespace
import json
import math
import mmap

PACKET = 120 * 1024
VERSION = "rsi-open-gs/1"
WIDTH = {
    name: n
    for n, names in [
        (
            1,
            "uint8 int8 bool float8_e4m3fn float8_e5m2 float8_e4m3fnuz float8_e5m2fnuz",
        ),
        (2, "int16 uint16 float16 bfloat16"),
        (4, "int32 uint32 float32 complex32"),
        (8, "int64 uint64 float64 complex64"),
        (16, "complex128"),
    ]
    for name in names.split()
}


def package(buffers, *, counts, metadata=None):
    """Counts can be 'field', {'field': axis, ...} or a documented decoded count."""
    return dict(buffers=buffers, counts=counts, metadata={} if metadata is None else metadata)


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _json(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()


def parse(raw):
    if not 0 < len(raw) <= PACKET:
        raise ValueError("Descriptor exceeds IPC packet. Put large metadata in a buffer.")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if (
        not isinstance(doc, dict)
        or set(doc) != {"format", "fields", "counts", "metadata"}
        or doc["format"] != VERSION
        or not isinstance(doc["metadata"], dict)
        or not isinstance(doc["fields"], dict)
        or not doc["fields"]
        or raw != _json(doc)
    ):
        raise ValueError("Invalid package descriptor")
    fields = {}
    total = 0
    for name, spec in doc["fields"].items():
        if not name or not isinstance(spec, list) or len(spec) != 2:
            raise ValueError("Invalid buffer name or spec")
        dtype, shape = spec
        if (
            not isinstance(dtype, str)
            or dtype not in WIDTH
            or not isinstance(shape, list)
            or len(shape) > 64
            or any(type(v) != int or not 0 <= v < 2**48 for v in shape)
        ):
            raise ValueError("Invalid dtype or size")
        length = math.prod(shape) * WIDTH[dtype]
        fields[name] = dict(offset=total, nbytes=length, dtype=dtype, shape=shape)
        total += length
    if total < 1 or 2 * total > 24 * 2**30:
        raise ValueError("Empty package or too large for shared and private copies")
    c = doc["counts"]
    kind = "axes"
    if isinstance(c, str):
        c = {c: 0}
    if type(c) == int:
        if (
            not isinstance(doc["metadata"].get("count_rule"), str)
            or not doc["metadata"]["count_rule"].strip()
        ):
            raise ValueError("Document the decoded count in metadata.count_rule")
        n = c
        kind = "declared"
    elif isinstance(c, dict) and c:
        n = 0
        for name, axis in c.items():
            if (
                name not in fields
                or type(axis) != int
                or fields[name]["nbytes"] == 0
                or not 0 <= axis < len(fields[name]["shape"])
            ):
                raise ValueError("Missing or invalid Gaussian count axis")
            n += fields[name]["shape"][axis]
    else:
        raise ValueError("Missing count expression")
    if not 0 < n < 2**63:
        raise ValueError("Invalid logical Gaussian count")
    return SimpleNamespace(
        fields=fields,
        counts=doc["counts"],
        count_kind=kind,
        count=n,
        metadata=doc["metadata"],
        size=total,
        model_bytes=total + len(raw),
    )


def encode(obj, device="cuda"):
    """Worker-side. Each field becomes a direct IPC copy, with no dtype coercion."""
    import torch

    if not isinstance(obj, dict) or set(obj) != {"buffers", "counts", "metadata"}:
        raise TypeError("fit(ctx) must return rsi_package.package(...)")
    fields = {}
    tensors = []
    for name, value in obj["buffers"].items():
        if not isinstance(name, str):
            raise TypeError("Use string buffer names")
        if isinstance(value, (bytes, memoryview, bytearray)):
            value = (
                torch.frombuffer(bytearray(value), dtype=torch.uint8)
                if len(value)
                else torch.empty(0, dtype=torch.uint8)
            )
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise TypeError("Use a dense tensor or raw bytes for " + name)
        x = value.detach().resolve_conj().resolve_neg().contiguous().to(device)
        fields[name] = [str(x.dtype).removeprefix("torch."), list(x.shape)]
        tensors.append(x)
    desc = _json(
        dict(
            format=VERSION,
            fields=fields,
            counts=obj["counts"],
            metadata=obj["metadata"],
        )
    )
    parse(desc)
    return desc, tensors


def inspect_package(root):
    root = Path(root)
    info = parse((root / "manifest.json").read_bytes())
    if (root / "data.bin").stat().st_size != info.size:
        raise ValueError("Truncated package or trailing unaccounted data")
    return info


def load(root, device="cuda"):
    """Inside a fresh render worker. No arbitrary object deserialization."""
    import torch

    root = Path(root)
    pkg = inspect_package(root)
    pkg.buffers = {}
    with (
        (root / "data.bin").open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mm,
    ):
        for k, spec in pkg.fields.items():
            dt = getattr(torch, spec["dtype"])
            if spec["nbytes"]:
                # Copy from the packed byte offset before reinterpreting on the device.
                raw = torch.frombuffer(
                    mm, dtype=torch.uint8, count=spec["nbytes"], offset=spec["offset"]
                )
                x = raw.to(device, copy=True).view(dt).reshape(spec["shape"])
                del raw
            else:
                x = torch.empty(spec["shape"], device=device, dtype=dt)
            pkg.buffers[k] = x
    return pkg


def legacy_model(rows):
    """Optional compatibility helper for the three previous renderers."""
    import torch

    model = SimpleNamespace()
    if rows.ndim != 2 or rows.shape[1] != 62:
        raise ValueError("legacy_model expects [N,62] PLY rows")
    model._xyz = rows[:, :3].contiguous()
    model._features_dc = rows[:, 6:9].reshape(-1, 1, 3).contiguous()
    model._features_rest = rows[:, 9:54].reshape(-1, 3, 15).transpose(1, 2).contiguous()
    model._opacity = rows[:, 54:55].contiguous()
    model._scaling = rows[:, 55:58].contiguous()
    model._rotation = rows[:, 58:62].contiguous()
    model.active_sh_degree = 3
    model.get_xyz = model._xyz
    model.get_features_dc = model._features_dc
    model.get_features_rest = model._features_rest
    model.get_opacity = torch.sigmoid(model._opacity)
    model.get_rotation = torch.nn.functional.normalize(model._rotation)
    model.get_scaling = torch.exp(model._scaling)
    return model
