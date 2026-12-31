"""Subcommands for the dynamic variant. Keep offline checks free of GPU dependencies."""

import argparse
import json
from pathlib import Path

from .clip import FRAMES, RATES


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def add_stream_commands(tasks):
    parser = tasks.add_parser("stream", help="Stream dynamic Gaussians from N3DV videos")
    parser.add_argument(
        "--reference", action="store_true", help="verify the archived measurements offline"
    )
    parser.set_defaults(action=run, command=None, scene=None, stream_parser=parser)
    commands = parser.add_subparsers(dest="command")
    for name, help_text in [
        ("inspect", "Check the N3DV camera split and calibration"),
        ("encode", "Reconstruct and encode a clip at a fixed budget"),
        ("evaluate", "Measure held-out cam00 PSNR and SSIM, with optional LPIPS-Alex"),
        ("render", "Replay a recording to PNGs from a fixed or moving camera"),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        if name != "render":
            cmd.add_argument(
                "--scene",
                type=Path,
                required=True,
                help="N3DV scene with cam*.mp4 and poses_bounds.npy",
            )
        if name == "encode":
            cmd.add_argument(
                "--mbps",
                type=int,
                choices=RATES,
                default=100,
                help="10-second clip budget (default 100)",
            )
            cmd.add_argument(
                "--frames",
                type=positive,
                default=FRAMES,
                help="1–300, short prefixes are diagnostics",
            )
            cmd.add_argument("--workers", type=positive, default=4, help="parallel camera readers")
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument(
                "--paced",
                action="store_true",
                help="preload the clip, then run sender and player on a 30 Hz input clock",
            )
            mode.add_argument(
                "--buffer-frames",
                type=positive,
                default=12,
                help="frames to decode at a time (default 12)",
            )
        if name in ("encode", "render"):
            cmd.add_argument("--out", type=Path, required=True, help="new output directory")
        if name in ("evaluate", "render"):
            cmd.add_argument("--input", type=Path, required=True, help="recorded stream.lgs1 file")
        if name == "render":
            cmd.add_argument(
                "--cameras",
                type=Path,
                required=True,
                help="JSON list with one pose or one per frame",
            )
        if name == "evaluate":
            cmd.add_argument("--lpips", action="store_true", help="also measure LPIPS-Alex")
            cmd.add_argument(
                "--out", type=Path, help="save summary and per-frame metrics to a new JSON file"
            )


def run(args):
    if args.reference and args.command:
        args.stream_parser.error("Use --reference on its own")
    if args.reference:
        from .reference import verify

        result = verify()
    elif args.command == "inspect":
        from .n3dv import H, W, load_rig

        rig = load_rig(args.scene)
        result = dict(
            width=W,
            height=H,
            held_out=rig.files[0].stem,
            training_views=[p.stem for p in rig.files[1:]],
        )
    elif args.command == "encode":
        if args.frames > FRAMES:
            args.stream_parser.error("Use 1 to 300 frames per clip")
        from .encode import encode

        result = encode(args)
    elif args.command == "render":
        from .playback import render

        result = render(args)
    elif args.command == "evaluate":
        from .evaluate import evaluate

        result = evaluate(args)
    else:
        args.stream_parser.print_help()
        return
    print(json.dumps(result, indent=2, allow_nan=False))
