<picture>
  <source media="(max-width: 620px)" srcset="docs/figures/cover-en-mobile.png">
  <img alt="Agentic GS · Fast 3D reconstruction and compression. The cover shows Gaussian centers from the Garden scene." src="docs/figures/cover-en.png" width="100%">
</picture>

<p align="center">
  <strong>English</strong>&nbsp;·&nbsp;<a href="README.zh-CN.md">中文</a>
  &emsp;<a href="../../README.md">RSI-3D</a> &nbsp;·&nbsp; <a href="study/README.md">Study</a> &nbsp;·&nbsp;
  <a href="#agentic-gs-fast">Fast</a>&nbsp;·&nbsp;<a href="#agentic-gs-light">Light</a>&nbsp;·&nbsp;<a href="#agentic-gs-pose-free">Pose-Free</a>&nbsp;·&nbsp;<a href="#agentic-gs-compact">Compact</a>&nbsp;·&nbsp;<a href="#agentic-gs-stream">Stream</a>&nbsp;·&nbsp;<a href="#quickstart">Run</a>&nbsp;·&nbsp;<a href="docs/VALIDATION.md">Validation</a>
</p>

**Agentic GS** covers static reconstruction, compression and dynamic streaming. **Agentic GS Fast** reconstructs a scene from posed photos and a sparse point cloud with a **0.5, 1 or 10 second** training budget. **Agentic GS Light** starts from the 1 s Fast code. One fit per scene produces standalone files at **11 size targets from 0.4 to 10 MB**. **Pose-Free** estimates cameras and fits a native scene from unposed photos. **Compact** takes the same input and produces a standalone file under a size limit.

<a id="reconstruction-speed"></a>

## Agentic GS Fast

<picture>
  <source media="(max-width: 620px) and (prefers-color-scheme: dark)" srcset="docs/figures/training-en-mobile-dark.png">
  <source media="(max-width: 620px)" srcset="docs/figures/training-en-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/training-en-dark.png">
  <img alt="PSNR versus training time across 13 scenes. The three budgets yield 28.576, 29.125 and 29.466 dB." src="docs/figures/training-en.png" width="100%">
</picture>

The 1-second model reached **29.125 dB in 0.876 s** on one RTX 4090. We average 13 development scenes equally, using seed 0. Timing starts with the common GPU inputs ready and ends when the model has been copied to private GPU memory.

[SSIM](docs/figures/training-ssim-en.png) · [LPIPS](docs/figures/training-lpips-en.png) · [Mip-NeRF 360](docs/figures/training-mip360-en.png) · [Chart data](reference/training-comparison.csv)

<details>
<summary>Full results for all three training budgets</summary>

| Profile | Mean fit | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Render FPS ↑ |
|---|---:|---:|---:|---:|---:|
| [0.5s](variants/0.5s/rsi_model.py) | 0.453 s | 28.576 | 0.8467 | 0.1633 | 1,952 |
| [1s](variants/1s/rsi_model.py) | 0.876 s | 29.125 | 0.8614 | 0.1468 | 2,341 |
| [10s](variants/10s/rsi_model.py) | 9.734 s | 29.466 | 0.8757 | 0.1535 | 1,598 |

[Per-scene measurements](reference/reconstruction.csv) · [Training clock](docs/PROTOCOL.md#data-flow-and-clocks)

</details>

## Agentic GS Light

<picture>
  <source media="(max-width: 620px) and (prefers-color-scheme: dark)" srcset="docs/figures/light-en-mobile-dark.png">
  <source media="(max-width: 620px)" srcset="docs/figures/light-en-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/light-en-dark.png">
  <img alt="Compressed size and PSNR for Agentic GS Light and six published methods. The blue curve connects eleven measured rates." src="docs/figures/light-en.png" width="100%">
</picture>

This release uses [Solo17](reference/versions.json), the selected compression trial. Light progressively prunes and refines a shared model, then encodes a standalone file at each target. Across 13 scenes, mean PSNR reached **28.700 dB at 1.951 MB** and **29.263 dB at 7.814 MB** for the 2 and 8 MB targets. The chart uses actual file sizes. External methods use their published protocols.

[SSIM](docs/figures/light-ssim-en.png) · [LPIPS](docs/figures/light-lpips-en.png) · [Mip-NeRF 360](docs/figures/light-mip360-en.png) · [Chart data](reference/size-comparison.csv)

<details>
<summary>Full results for all 11 compression targets</summary>

| Target (MB) | Mean size (MB) | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---:|---:|---:|---:|---:|
| 0.4 | 0.391263 | 27.012 | 0.7568 | 0.3406 |
| 0.5 | 0.488142 | 27.293 | 0.7689 | 0.3259 |
| 0.707107 | 0.690440 | 27.720 | 0.7870 | 0.3029 |
| 1 | 0.974968 | 28.080 | 0.8039 | 0.2806 |
| 1.41421 | 1.386822 | 28.417 | 0.8202 | 0.2585 |
| 2 | 1.950920 | 28.700 | 0.8334 | 0.2385 |
| 2.82843 | 2.759866 | 28.924 | 0.8450 | 0.2193 |
| 4 | 3.842334 | 29.104 | 0.8544 | 0.2017 |
| 5.65685 | 5.499609 | 29.208 | 0.8608 | 0.1877 |
| 8 | 7.814319 | 29.263 | 0.8645 | 0.1778 |
| 10 | 9.546158 | 29.248 | 0.8648 | 0.1763 |

One MB equals 1,000,000 bytes. [Per-scene measurements](reference/compression.csv) · [Rate–distortion scoring](docs/PROTOCOL.md#agentic-gs-light)

</details>

## Agentic GS Pose-Free

Pose-Free estimates cameras and reconstructs a native Gaussian model from overlapping RGB photos. It needs no input poses or point cloud. The table averages 13 development scenes. Timing starts with RGB on the GPU and includes camera estimation.

| Budget | Pose estimation | Total time | Model size | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FPS ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 s | 0.257 s | 0.911 s | 276.91 MB | 29.090 dB | 0.8619 | 0.1487 | 1,269 |
| 10 s | 0.585 s | 9.666 s | 299.32 MB | 29.699 dB | 0.8784 | 0.1249 | 1,570 |

[Source](variants/pose-free) · [Scene measurements](reference/pose-free.csv) · [Usage and timing](docs/POSE_FREE.md) · [Release checks](docs/VALIDATION.md#pose-free)

Install the [standard dependencies](#quickstart) first. The scene directory only needs an `images/` folder of JPEG or PNG photos.

```bash
python benchmark.py --reference --profiles pose-free
python -m pip install -r requirements-compact.txt
python build.py --only pose-free -j 4
python agentic_gs.py pose-free --scene data/mip_nerf360/garden --seconds 1 --out runs/pose-free
python agentic_gs.py evaluate --model runs/pose-free --scene data/mip_nerf360/garden --lpips
python agentic_gs.py render --model runs/pose-free --out runs/pose-free-views
```

## Agentic GS Compact

Compact turns unposed photos into a standalone compressed scene. Each file size gets an independent fit. Timing includes RGB upload, camera estimation, fitting and encoding. Results below average 13 development scenes at the **8 MB cap**.

| Budget | Delivery | File size | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FPS ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 s | 0.461 s | 7.970 MB | 27.260 dB | 0.7941 | 0.2855 | 3,243 |
| 1 s | 0.901 s | 7.722 MB | 28.276 dB | 0.8291 | 0.2431 | 2,925 |
| 10 s | 9.330 s | 7.807 MB | 29.151 dB | 0.8587 | 0.1922 | 2,622 |

The 0.5 s budget applies to the 13-scene mean at each size. The other budgets apply per file. Both unposed pipelines use all photos for camera estimation and only training views for appearance fitting.

[Source](variants/compact) · [All 15 points](reference/compact-summary.csv) · [Scene measurements](reference/compact.csv) · [Usage and timing](docs/COMPACT.md) · [Release checks](docs/VALIDATION.md#compact)

```bash
python benchmark.py --reference --profiles compact
python -m pip install -r requirements-compact.txt
python build.py --only compact -j 4
python agentic_gs.py compact --scene data/mip_nerf360/garden --seconds 1 --bytes 4000000 --out runs/compact
python agentic_gs.py evaluate --model runs/compact --scene data/mip_nerf360/garden --lpips
python agentic_gs.py render --model runs/compact --out runs/compact-views
```

## Agentic GS Stream

The **100 Mbps** demo setting averaged **33.02 dB PSNR** and **0.0937 LPIPS** on six N3DV scenes. One RTX 4090 processes 17–20 synchronized views at 30 Hz. Steady-state reconstruction and encoding averaged **20.28 ms**, with **0.665 ms** for decoding. Local times exclude network transport. The client applies Gaussian updates without refitting.

[Source and reproduction guide](variants/stream/README.md) · [Seven budgets from 10 to 100 Mbps](reference/stream.csv) · [Packet format](variants/stream/LGS1.md) · [Terms](variants/stream/NOTICE.md)

From the repository root, run `./rsi open-research agentic-gs stream --reference` to verify the 42 recordings offline. The 13-scene results and static scene commands below cover Fast and Light.

## Reproduction

The Fast and Light plots show the original seed-0 measurements on 13 development scenes. New Fast fits reproduced the three mean PSNR values within **0.010 dB**. Decoding all 143 Light files reproduced all 4,158 archived RGB frames exactly.

[Fresh fits](docs/reproduction.csv) · [Archived renders](docs/replay.csv) · [Validation report](docs/VALIDATION.md) · [Data and timing](docs/PROTOCOL.md)

Recompute the published results on CPU without downloading the datasets.

```bash
./rsi open-research agentic-gs --reference
```

## Quickstart

Run the commands below from `open-research/agentic-gs/` in the repository.

Tested on Linux x86-64 with Python 3.10, GCC/G++ 11, the full CUDA 12.6 toolkit, PyTorch 2.4.0+cu121 and one 24 GB RTX 4090. Put `nvcc` and `g++` on `PATH`. The PyTorch wheel provides its own CUDA runtime. The compiler and development headers come from the system toolkit.

First run `python3 benchmark.py --reference` from this directory to check the archived numbers with the standard library. For GPU reproduction, use Python 3.10 with venv support. On Ubuntu, install `python3.10-venv` and `python3.10-dev` if missing. With uv available, `uv venv --python 3.10 --seed .venv` is an alternative to the first command.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
python -m unittest discover -s tests
python build.py --arch 89 -j 2
```

The [locked dependencies](requirements-lock.txt) are for Linux x86-64. The shorter [requirements.txt](requirements.txt) lets pip choose transitive versions. Verify the unpacked files with `sha256sum -c SHA256SUMS`.

Build all three Fast variants with `python build.py --only fast` or just the 1 s variant with `python build.py --only 1s`. Change `--arch` for another GPU and rebuild after changing the PyTorch environment. Only SM 89 has been validated. The build uses local sources and writes shared libraries next to their Python callers.

### Reproduce one scene

The Fast timer starts after input preparation. A fresh fit can stop at a different step, even with seed 0. Compare a single scene with its own row in the [per-scene table](reference/reconstruction.csv). The headline values average 13 scenes.

Use the original `images/` and `sparse/0/{cameras,images,points3D}.bin` from an undistorted scene. See [data preparation](docs/PROTOCOL.md#data) for download sources and layouts. Each fit needs a new output directory.

For a first run, only Garden is required. `--lpips` uses VGG16. Before working offline, place the authorized `vgg16-397923af.pth` in `$HOME/.cache/torch/hub/checkpoints/` or `$TORCH_HOME/hub/checkpoints/`. Omit `--lpips` if the weights are unavailable. PSNR and SSIM still run. Composite scores require LPIPS.

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SCENE=data/mip_nerf360/garden

python agentic_gs.py inspect --scene "$SCENE"
python agentic_gs.py train --profile 1s --scene "$SCENE" --out runs/garden-1s
python agentic_gs.py evaluate --scene "$SCENE" --model runs/garden-1s --lpips
python agentic_gs.py render --model runs/garden-1s --out runs/views-1s
```

Use `--profile 0.5s` or `--profile 10s` with a new output path for the other versions. `fit.json` records time, budget status, input checksum and payload hashes. `metrics.json` records the held-out metrics, individual sweep timings and per-view RGB hashes. For a first offline check, omit `--lpips`. Full evaluation requires the VGG16 weights in the PyTorch cache or access to the provider on first use.

### Fit and decode Agentic GS Light

Use `python build.py --only light` for a compression-only build. For a single fit, `--bytes` accepts an integer cap between 400,000 and 10,000,000 bytes. It defaults to 2 MB. Single-file export rejects an overshoot. The curve uses measured sizes, including both boundary points.

```bash
python agentic_gs.py compress --scene "$SCENE" --bytes 2000000 --out runs/garden-light
python agentic_gs.py evaluate --scene "$SCENE" --model runs/garden-light --lpips
python agentic_gs.py render --model runs/garden-light/model/scene.bin \
  --cameras runs/garden-light/cameras.json --out runs/views-light
python tests/verify_render.py runs/garden-1s runs/garden-light
```

The complete compressed scene is `model/scene.bin`. The cameras specify query views. No training image, source scene, per-scene side file or requested size is required at decode time. The verification script copies only the payload and query poses to a temporary directory, renders PNGs and checks their raw RGB values.

### Reproduce the tables

Use `fast` for all three time budgets or specify one of `0.5s`, `1s` and `10s`. Both `light` and `solo17` select the same codec. See [release identities](reference/versions.json) and [source file hashes](reference/source-files.csv).

```bash
# CPU only. Check the archived numbers, then verify your local data.
python benchmark.py --reference --profiles fast
python benchmark.py --reference --profiles light
python benchmark.py --check-inputs --data data

# Garden at all 11 rates.
python benchmark.py --data data --out runs/example --profiles light --scenes garden

# Compression only, 13 scenes × 11 rates.
python benchmark.py --data data --out runs/light --profiles light

# All 13 scenes and all 11 Agentic GS Light rates. Resume with the same command.
python benchmark.py --data data --out runs/full
python benchmark.py --out runs/full --summarize-only
```

By default the compression sweep shares one fit across all 11 targets per scene. Add `--rates 500000 2000000 8000000` to select a subset. Each stream is saved at `OUT/SCENE/light-BYTES/model/scene.bin`. Use `python benchmark.py --reference --profiles light` to recompute the archived curve without fitting.

The full run fits 39 reconstructions and 13 compression models, yielding 143 standalone streams. The archived payloads total about 10.2 GB. Allow extra space for working files, data and optional images. To select one task, add `--profiles 1s` or `--profiles light`. Add `--scenes garden room` to restrict the input set. The batch driver checks the archived splits and writes `results.csv` and `summary.json` for the selected subset. See [scoring and timing](docs/PROTOCOL.md) before comparing different machines or evaluation settings.

### Run a new agent study

From the RSI-3D repository root, use the [custom task guide](../../bench/custom/README.md#agentic-gs) to start from a Fast or Light variant. Choose the time budget, scoring rules and prior work the editor can consult. Each study has a separate output directory.

## Source map

| Path | Contents |
|---|---|
| [engine](engine) | Binary COLMAP reader, shared GPU inputs, model handoff, RGB8 evaluation |
| [variants/0.5s](variants/0.5s) | 43-byte Gaussian core plus fitted projective appearance |
| [variants/1s](variants/1s) | Quantized attributes, Walsh detail terms and coded residuals |
| [variants/10s](variants/10s) | Longer optimization with a projected angular residual field |
| [variants/light](variants/light) | Solo17 rate allocation, quantization-aware refinement, range coding and decoding |
| [variants/pose-free](variants/pose-free) | Camera recovery and native Gaussian reconstruction from RGB |
| [variants/compact](variants/compact) | Shared and budget-specific pose estimation, fitting and encoding |
| [variants/stream](variants/stream) | Online reconstruction, rate allocation and the standalone LGS1 player |
| [reference](reference) | Trial digests, input fingerprints and frozen measurements |

The native packages require their matching renderers. A conventional Gaussian PLY does not contain their appearance fields.

## Terms

Read [LICENSE.md](LICENSE.md) and [NOTICE.md](NOTICE.md) before redistribution. This research code retains the upstream non-commercial research and evaluation restrictions. Dataset and weight licenses are separate.
