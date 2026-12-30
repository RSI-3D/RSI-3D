"""RSI-3D Bench. Gaussian Splatting Track, 2026-12-28 results edition."""

from pathlib import Path

# Use the same final scorer for the published records and new GPU runs.
__path__.append(str(Path(__file__).resolve().parents[3] / "harness" / "gaussian-splatting" / "rsi3d"))
