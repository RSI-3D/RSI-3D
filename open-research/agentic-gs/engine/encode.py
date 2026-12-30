"""Extract one standalone stream from the shared Solo 17 fit."""

from pathlib import Path
import sys
import torch
import rsi_package


@torch.inference_mode()
def encode(folder, target, dest):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "variants/light"))
    import rd_codec

    data = rd_codec.encode(rsi_package.load(folder / "state"), target)
    torch.cuda.synchronize()
    if len(data) < rd_codec.HEADER.size:
        raise RuntimeError(f"Requested {target} bytes, got {len(data)}")
    (dest / "model").mkdir()
    (dest / "model/scene.bin").write_bytes(data)


if __name__ == "__main__":
    encode(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
