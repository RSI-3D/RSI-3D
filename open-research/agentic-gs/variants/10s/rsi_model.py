"""Full training schedule with the projected angular residual field."""

from rsi_package import package

PROJECTED = 2


def fit(ctx):
    from train import training

    model = training(ctx, collect=True)
    from projected import encode

    pos, scale, quat, dc, _ = model.params
    return package(
        {"pos": pos, "scale": scale[:, :3], "quat": quat, "dc": dc[:, :3], "angular": encode(model)},
        counts="pos",
        metadata={
            "format": PROJECTED,
            "visibility": model.visibility,
            "bandwidth": model.bandwidth,
            "color_shift": model.color_shift,
        },
    )


def prepare(pkg):
    from types import SimpleNamespace
    import torch
    import rsi_renderer
    from projected import decode

    if pkg.metadata["format"] != PROJECTED:
        raise ValueError("Expected projected angular coefficients")
    b = pkg.buffers
    model = SimpleNamespace(
        _rotation=b["quat"],
        get_xyz=b["pos"][:, :3].contiguous(),
        get_rotation=torch.nn.functional.normalize(b["quat"]),
        get_opacity=b["pos"][:, 3:].contiguous().sigmoid(),
        get_scaling=b["scale"].exp(),
        get_features_dc=b["dc"],
    )
    model.field = decode(pkg)
    model.packed = b["angular"]
    model.color_shift = pkg.metadata["color_shift"]
    model.bandwidth = 0.0001 * pkg.metadata["bandwidth"]
    model.visibility = 0.0001 * pkg.metadata["visibility"]
    return rsi_renderer.prepare(model, None, torch.zeros(3, device="cuda"), 0.5)
