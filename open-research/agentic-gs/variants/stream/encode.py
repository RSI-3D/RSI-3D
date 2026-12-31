"""Fit a causal sender and record its application packets."""

import csv
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from statistics import fmean
from types import SimpleNamespace

import numpy as np
import torch

from .clip import FRAMES, HZ, LENGTH, STEADY, mbps
from .n3dv import H, W, load_rig, read_frames
from .player.lgs import Player
from .sender import stream_model


def stage(files, args):
    """Overlap CPU copies with fitting and recycle a slot only after its upload."""
    batch = args.frames if args.paced else args.buffer_frames
    slots = min(4, args.frames, batch)
    ring = torch.empty((slots, len(files), H, W, 3), dtype=torch.uint8, pin_memory=True)
    buffers = ring.numpy()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for frames in read_frames(files, args.frames, batch, args.workers):
            ready = [
                pool.submit(np.copyto, buffers[i], frames[i])
                for i in range(min(slots, len(frames)))
            ]
            for task in ready:
                task.result()
            for i in range(len(frames)):
                k = i % slots
                ready[k].result()
                yield ring[k]
                if i + slots < len(frames):
                    ready[k] = pool.submit(np.copyto, buffers[k], frames[i + slots])


def record(rig, args):
    files = rig.files[1:]
    # Only the sender sees training views. The query goes to the player.
    ctx = SimpleNamespace(
        w2c=torch.from_numpy(rig.w2c[1:]), K=torch.from_numpy(rig.K[1:]), height=H, width=W, seed=0
    )
    if args.paced:
        player = Player()
        display = torch.empty((3, H, W), device="cuda")
        view = rig.view(0)
    rows, payloads = [], []
    total = 0
    clock = time.monotonic_ns
    for t, pinned in enumerate(stage(files, args)):
        if args.paced:
            if t == 0:
                origin = clock()
            due = origin + t * 1_000_000_000 // HZ
            while (remaining := due - clock()) > 0:
                time.sleep(remaining / 1e9)
        start = clock()
        rgb = pinned.cuda()
        if t == 0:
            sender = stream_model.Sender(ctx, args.mbps)
        state = sender.update(t, rgb)
        torch.cuda.synchronize()
        fit = clock()
        blob = sender.encode(t, state)
        torch.cuda.synchronize()
        end = clock()
        total += len(blob)
        if total * 8 * HZ > args.mbps * 1_000_000 * FRAMES:
            raise ValueError("Exceeded the full clip budget")
        payloads.append(blob)
        row = dict(
            frame=t,
            payload_bytes=len(blob),
            fit_ns=fit - start,
            encode_ns=end - fit,
            sender_ns=end - start,
        )
        if args.paced:
            begin_decode = clock()
            player.push(t, blob)
            decoded = clock()
            player.render(view["w2c"], view["K"], display.data_ptr())
            drawn = clock()
            row.update(
                decode_ns=decoded - begin_decode,
                render_ns=drawn - decoded,
                release_to_display_ns=drawn - due,
            )
        rows.append(row)
        del state, rgb
    return rows, payloads


def encode(args):
    rig = load_rig(args.scene)
    if args.out.exists():
        raise FileExistsError(f"Choose a new output directory. {args.out} already exists")
    torch.set_num_threads(1)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(0)
    stream_model.prepare("fit")
    rows, payloads = record(rig, args)

    args.out.mkdir(parents=True)
    stream = args.out / "stream.lgs1"
    with stream.open("xb") as out:
        for blob in payloads:
            out.write(LENGTH.pack(len(blob)))
            out.write(blob)
    with (args.out / "sender.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "camera.json").write_text(json.dumps([rig.view(0)], indent=2) + "\n")
    total = sum(map(len, payloads))
    complete = len(rows) == FRAMES
    summary = dict(
        format="LGS1",
        frames=len(rows),
        fps=HZ,
        seed=0,
        target_mbps=args.mbps,
        paced=args.paced,
        training_views=[p.stem for p in rig.files[1:]],
        held_out="cam00",
        gpu=torch.cuda.get_device_name(),
        payload_bytes=total,
        file_bytes=stream.stat().st_size,
        actual_mbps=mbps(total, len(rows)) if complete else None,
        complete_clip=complete,
        first_sender_ms=rows[0]["sender_ns"] / 1e6,
        missed_after_first=[r["frame"] for r in rows[1:] if r["sender_ns"] * HZ > 1_000_000_000],
    )
    if len(rows) > STEADY:
        stages = ("sender", "decode", "render", "release_to_display") if args.paced else ("sender",)
        for stage in stages:
            summary["steady_" + stage + "_ms"] = (
                fmean(r[stage + "_ns"] for r in rows[STEADY:]) / 1e6
            )
        if args.paced:
            local = sorted(r["release_to_display_ns"] for r in rows[STEADY:])
            summary["steady_release_to_display_p95_ms"] = local[ceil(0.95 * len(local)) - 1] / 1e6
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
