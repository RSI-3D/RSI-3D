"""Render in a fresh process with the selected model and camera metadata."""

from pathlib import Path
import sys

import torch
from frame_wire import render


def load(profile, package):
    root = Path(__file__).resolve().parents[1]
    if profile.startswith("compact-"):
        sys.path.insert(0, str(root / "build" / profile / "gs"))
        import independent

        return independent.prepare(package.read_bytes())[1]
    if profile.startswith("pose-free-"):
        sys.path.insert(0, str(root / "build" / profile / "gs"))
    else:
        sys.path.insert(0, str(root / "variants" / profile))
    if profile == "light":
        import rd_codec

        return rd_codec.prepare(package.read_bytes())
    import rsi_model
    import rsi_package

    return rsi_model.prepare(rsi_package.load(package))


@torch.inference_mode()
def main(profile, path, fd):
    torch.manual_seed(0)
    torch.cuda.set_device(0)
    draw = load(profile, Path(path))

    def checked(camera):
        image = draw(camera)
        torch._assert_async(torch.isfinite(image).all(), "Non-finite RGB")
        return image

    render(checked, int(fd))


if __name__ == "__main__":
    main(*sys.argv[1:])
