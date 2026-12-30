"""Start with the common scene representation, then load one implementation."""

from pathlib import Path
import struct
import sys
import time
import random
import json
import socket
import os

import numpy as np
import torch

from cuda_ipc import DeviceMemory
import rsi_package
from prepare import prepare


@torch.no_grad()
def main(profile, fd, scene, work, seed, target, all_views):
    source = Path(__file__).resolve().parents[1] / "variants" / profile
    t0 = time.perf_counter()
    torch.cuda.set_device(0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ctx, report = prepare(Path(scene), bool(int(all_views)))
    ctx.seed = seed
    if profile == "light":
        levels = json.loads(target)
        levels = levels if isinstance(levels, list) else [levels]
        os.environ["RD_LEVELS"] = json.dumps(levels)
        ctx.target_bytes = min(levels)
    else:
        ctx.target_bytes = int(target)
    mem = DeviceMemory()
    torch.cuda.synchronize()
    report["input_setup_s"] = time.perf_counter() - t0
    with socket.socket(fileno=int(fd)) as channel:
        channel.sendall(b"R")
        (ctx.start,) = struct.unpack("<d", channel.recv(8))
        sys.path.insert(0, str(source))
        import rsi_model

        desc, fields = rsi_package.encode(rsi_model.fit(ctx))
        channel.sendall(desc)
        handle = channel.recv(65)
        if len(handle) != 64:
            raise RuntimeError("CUDA IPC allocation failed")
        with mem.open(handle) as ptr:
            stream = torch.cuda.current_stream().cuda_stream
            for x in fields:
                if x.nbytes:
                    mem.copy(ptr, x.data_ptr(), x.nbytes, stream)
                    ptr += x.nbytes
            torch.cuda.synchronize()
        channel.sendall(b"F")
        if channel.recv(1) != b"K":
            raise RuntimeError("No delivery acknowledgement")
    report.update(
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu_peak_allocated=torch.cuda.max_memory_allocated(),
    )
    (Path(work) / "inputs.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:5], int(sys.argv[5]), *sys.argv[6:])
