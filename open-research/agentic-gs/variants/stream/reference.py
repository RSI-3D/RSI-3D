"""Reconstruct six-scene averages from the published per-frame measurements."""

import csv
from collections import defaultdict
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import fmean

from .clip import FRAMES, HZ, RATES, STEADY, mbps

REFERENCE = Path(__file__).resolve().parents[2] / "reference"
SCENES = ("beef", "coffee", "flame_salmon_1", "flame_steak", "sear", "spinach")


def summarize(frames, target):
    if [int(f["frame"]) for f in frames] != list(range(FRAMES)):
        raise ValueError("Expected the complete 300-frame sequence")
    sizes = [int(f["payload_bytes"]) for f in frames]
    total = sum(sizes)
    if min(sizes) < 116 or max(sizes) > (12 << 20) + 480 or mbps(total, FRAMES) > target:
        raise ValueError("Invalid packet length or clip budget")
    times = {k: [int(f[k + "_ns"]) for f in frames] for k in ("fit", "encode", "decode", "render")}
    if any(min(v) <= 0 for v in times.values()):
        raise ValueError("Invalid stage time")
    sender = times["sender"] = [a + b for a, b in zip(times["fit"], times["encode"])]
    if sender[0] > 200_000_000 or max(sender[1:]) * HZ > 1_000_000_000:
        raise ValueError("Sender missed a deadline")
    decode = times["decode"]
    playback = [a + b for a, b in zip(decode, times["render"])]

    def p95(values):
        tail = sorted(values[STEADY:])
        return tail[ceil(0.95 * len(tail)) - 1] / 1e6

    if (
        decode[0] >= 20_000_000
        or playback[0] >= 30_000_000
        or max(decode[1:]) >= 6_000_000
        or max(playback[1:]) >= 12_000_000
        or fmean(decode[STEADY:]) > 1_000_000
        or p95(decode) >= 2
        or p95(playback) >= 5
    ):
        raise ValueError("Player exceeded a time limit")
    return dict(
        payload_bytes=total,
        actual_mbps=mbps(total, FRAMES),
        first_sender_ms=sender[0] / 1e6,
        max_later_sender_ms=max(sender[1:]) / 1e6,
        playback_p95_ms=p95(playback),
        **{key: fmean(float(f[key]) for f in frames) for key in ("psnr", "ssim", "lpips")},
        **{key + "_ms": fmean(values[STEADY:]) / 1e6 for key, values in times.items()},
    )


def verify(root=REFERENCE):
    streams = defaultdict(list)
    with (root / "stream-frames.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            streams[row["scene"], int(row["target_mbps"])].append(row)
    expected = {(scene, rate) for scene in SCENES for rate in RATES}
    if set(streams) != expected:
        raise ValueError("Unexpected scene or rate coverage")
    by_rate = defaultdict(list)
    with (root / "stream.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["scene"], int(row["target_mbps"])
            if key not in streams:
                raise ValueError(f"Duplicate or unexpected recording {key}")
            values = summarize(streams.pop(key), key[1])
            for field, value in values.items():
                if not isfinite(value) or not isclose(value, float(row[field]), rel_tol=1e-10):
                    raise ValueError(f"Inconsistent {key} {field}")
            if (
                not 0 < float(row["client_peak_mib"]) <= 512
                or row["exact_replay"] != "1"
                or row["passed"] != "1"
            ):
                raise ValueError(f"Recorded client or replay check failed for {key}")
            by_rate[key[1]].append(values)
    if streams:
        raise ValueError("Missing stream summaries")
    return {
        str(rate): dict(
            scenes=len(rows),
            frames=len(rows) * FRAMES,
            **{
                k: fmean(row[k] for row in rows)
                for k in (
                    "actual_mbps",
                    "psnr",
                    "ssim",
                    "lpips",
                    "fit_ms",
                    "encode_ms",
                    "sender_ms",
                    "decode_ms",
                    "render_ms",
                )
            },
            worst_after_first_ms=max(row["max_later_sender_ms"] for row in rows),
        )
        for rate, rows in sorted(by_rate.items(), reverse=True)
    }
