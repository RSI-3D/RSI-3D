"""Pose-Free. Measure from GPU-resident photographs to a private native model."""

import contextlib
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from compact import CLOCK, compact_camera, digest, photo_split, photos, query, receive, worker
from compact_geometry import decode
from compact_wire import expect, message, recv, send
from cuda_ipc import DeviceMemory, PTR, SIZE
import rsi_package


def reconstruct(args, trial, directory, split, cpu):
    import torch

    aliases, names, train, held = split
    index = {name: i for i, name in enumerate(names)}
    torch.cuda.set_device(0)
    torch.zeros(1, device="cuda")
    mem = DeviceMemory()
    with contextlib.ExitStack() as stack:
        def upload(batch):
            ptr, handle = stack.enter_context(mem.export(batch.nbytes))
            mem.call("cuMemcpyHtoD_v2", PTR(ptr), PTR(batch.ctypes.data), SIZE(batch.nbytes))
            return handle.hex()

        solver, fitter = [
            stack.enter_context(worker(role, directory, args.seed, args.seconds, None))
            for role in ("pose", "fit")
        ]
        for link in (solver, fitter):
            expect(link, b"R")
        # Only the pose solver has access to the full batch. The fitter gets a
        # separate allocation, training cameras and uncolored sparse geometry.
        decoded = CLOCK()
        all_handle = upload(cpu)
        training = cpu[[index[n] for n in train]]
        train_handle = upload(training)
        mem.call("cuCtxSynchronize")
        start = CLOCK()
        gate = round(start * 1e9)
        message(solver, dict(start_ns=gate, names=names, shape=cpu.shape, handle=all_handle))
        cal = bytes(recv(solver, 1 << 20))
        ext = bytes(recv(solver, 256 << 20))
        registered = CLOCK()
        cloud = recv(solver, 256 << 20)
        if (cloud[:1] != b"X" or (len(cloud) - 1) % 12
                or not np.isfinite(np.frombuffer(cloud, dtype="<f4", offset=1)).all()):
            raise ValueError("Invalid sparse geometry")
        solver.sendall(b"K")
        pred, ci, ce = decode(cal, ext, aliases, train)
        message(fitter, dict(start_ns=gate, names=train, shape=training.shape, handle=train_handle))
        for data in (ci, ce, cloud):
            send(fitter, data)
        descriptor, info, private = receive(fitter, mem, stack, None)
        elapsed = CLOCK() - start
        fitter.sendall(b"K")
    cameras = [query(aliases[n], pred[n], cpu.shape) for n in (held or sorted(train, key=aliases.get))]
    record = dict(profile=args.profile, trial=trial, seed=args.seed, all_views=args.all_views,
                  input_sha256=digest(names, cpu), registered=len(names), train_views=len(train),
                  held_views=len(held), gaussians=info.count, model_bytes=info.model_bytes,
                  upload_s=start - decoded, camera_s=registered - start, seconds=elapsed,
                  on_time=elapsed <= args.seconds, budget_s=args.seconds)
    return descriptor, private, cameras, record


def fit(args, trial, directory):
    from evaluate import capture

    if args.out.exists():
        raise FileExistsError(f"Choose a new directory for --out: {args.out}")
    split = photo_split(args.scene, args.seed, args.all_views)
    batch = photos(args.scene, split[0], split[1])
    descriptor, private, cameras, record = reconstruct(args, trial, directory, split, batch)
    del batch
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".agentic-") as tmp:
        dest = Path(tmp) / "run"
        model = dest / "model"
        model.mkdir(parents=True)
        data = private.cpu().numpy().data
        (model / "manifest.json").write_bytes(descriptor)
        (model / "data.bin").write_bytes(data)
        if rsi_package.inspect_package(model).model_bytes != record["model_bytes"]:
            raise ValueError("Native model size mismatch")
        record["hashes"] = {"manifest.json": hashlib.sha256(descriptor).hexdigest(),
                            "data.bin": hashlib.sha256(data).hexdigest()}
        _, frames = capture(args.profile, model, [compact_camera(cameras[0])], [0])
        record["first_rgb_sha256"] = hashlib.sha256(frames[0].numpy().tobytes()).hexdigest()
        for name, obj in [("cameras", cameras), ("fit", record)]:
            (dest / (name + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
        dest.rename(args.out)
    print(json.dumps(record, indent=2))
