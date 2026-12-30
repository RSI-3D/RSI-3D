"""Resolve the Gaussian Splatting track independently of the working directory."""

from pathlib import Path

H = Path(__file__).resolve().parent
BENCH = H.parents[1]
ROOT = BENCH.parent
TRACK = H.name
BASELINES = BENCH / "baselines" / TRACK
CARDS_DIR = BENCH / "tasks" / TRACK
DOCS = BENCH / "docs" / TRACK
PUBLISHED = BENCH / "results" / TRACK
RESOURCES = BENCH / "assets" / TRACK
TOOLS = BENCH / "tools" / TRACK
LAUNCHER = BENCH / "tracks" / TRACK / "rsi"
