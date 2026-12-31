# Agentic GS Compact

[Project](../README.md#agentic-gs-compact) · [中文](../README.zh-CN.md#agentic-gs-compact) · [Scene records](../reference/compact.csv) · [Summary](../reference/compact-summary.csv)

Compact turns unposed RGB photos into one standalone scene at a selected time and file budget. Camera estimation runs inside the timed interval. For a different size, rerun from the photos. The decoder uses the delivered bytes and a query camera. No photographs, sparse reconstruction or learned scene state accompany the file.

## Run on photographs

From `open-research/agentic-gs`, use the [standard environment](../README.md#quickstart) with Python 3.10, CUDA 12.6, PyTorch 2.4.0 and a 24 GB RTX 4090. The shared Pose-Free and Compact fitting dependency is pycolmap-cuda12 4.2.1. Compiling just Compact skips Fast's nearest-neighbor initializer. The commands below assume a fresh environment.

```sh
python -m pip install -r requirements-lock.txt -r requirements-compact.txt
python build.py --only compact -j 4

# Only SCENE/images is needed. Use flat, distinct names for JPEG or PNG images.
SCENE=/path/to/mip_nerf360/garden
python agentic_gs.py compact --scene "$SCENE" --out runs/garden --seconds 1 --bytes 4000000 --seed 42
python agentic_gs.py evaluate --model runs/garden --scene "$SCENE" --lpips
python agentic_gs.py render --model runs/garden --out runs/views
```

Use overlapping, undistorted photos at a common resolution. The loader converts to RGB8 and limits width to 1,600 pixels with bicubic resizing. For new photos use `--all-views` to fit all registered cameras. This produces render poses for the supplied views and disables held-out evaluation. In the default protocol every eighth frame is reserved for scoring after registration. Neither mode needs supplied intrinsics, extrinsics or points.

Choose one of `--seconds 0.5`, `1` or `10`. Allowed byte targets are 500000, 1000000, 2000000, 4000000 and 8000000. A fit writes `model/scene.bin`, `fit.json` and `cameras.json`. Evaluate from the run directory so the evaluator can check the split. For a separate renderer, supply the correct profile and a camera list in the same coordinate frame. The examples use the above 1 s model.

```sh
python agentic_gs.py render --profile compact-1s --model runs/garden/model/scene.bin \
  --cameras runs/garden/cameras.json --out runs/decoded
```

A camera list is a JSON array of predicted intrinsics, homogeneous transforms and camera centers. File size counts only scene-dependent decoder data. Camera lists, metrics and the fit receipt are evaluation inputs and records. A stream is specific to its decoder revision. Use files from a trusted source.

## Reproduce the study

```sh
# Standard library only
python benchmark.py --reference --profiles compact --four-seeds
# One fresh measurement, with three shuffled render sweeps
python benchmark.py --profiles compact-1s --data /path/to/data --out runs/check \
  --scenes garden --rates 4000000 --seed 42
# All 780 combinations, one GPU per process
python benchmark.py --profiles compact --four-seeds --data /path/to/data --out runs/replay
```

The [dataset layout](PROTOCOL.md#data) is shared with Fast. Only the image directories are used. The public driver runs serially on the first visible GPU. Set `CUDA_VISIBLE_DEVICES` to choose one. Use an empty output root for a new experiment. Repeating a command resumes existing fits after checking the trial, split, file digest and rendering checks. Use `--summarize-only` with the same selection and output root to recompute completed local results. A subset of fewer than 13 scenes has no 0.5 s timing verdict. The timed fit has no VGG dependency. Use `--no-lpips` for a batch without cached evaluation weights.

## Measurement protocol

- Source snapshots [#131, #89 and #97](../reference/versions.json) are fixed across sizes, scenes and seeds. The four seeds are 42, 0, 1 and 2. Each one permutes anonymous image identifiers, input order and worker RNG state. The 13 development scenes are the nine Mip-NeRF 360 scenes plus two each from Tanks & Temples and Deep Blending.
- All 2,980 views contribute to camera registration. After registration the host passes only 2,602 training images, their cameras and tracks, and uncolored geometry to the fitter. The remaining 378 images are used for scoring at the estimated cameras. This measures synthesis of registered views. All 13 scenes were available during development.
- Time starts before the upload of decoded RGB8 pixels. It covers geometry estimation, handoff, Gaussian fitting, coding and delivery of the synchronized byte buffer to private host memory. Separate workers warm up on synthetic inputs. Compilation, photo loading, image decoding, disk writes and the first decoded view are outside file time. First-frame latency starts at the same upload and includes a separate client. FPS uses the median of three shuffled GPU sweep times. The client and verification sweeps must agree on the first RGB8 frame, and all three sweeps must agree on every frame.
- A file must use 87.5–100% of its cap, where 1 MB is 1,000,000 bytes. Each delivered file must sustain 1,000 FPS. The 0.5 s deadline applies to the mean of 13 scenes at each seed and cap. The other two budgets apply per file. We first average image metrics within a scene, then weight scenes equally within each seed. SD is the sample standard deviation of four seed means. FPS is a harmonic mean. The results retain over-budget observations.
- All 20 short-budget scene means passed, with 65 of 260 individual times above 0.5 s. A separate development rerun of #131 at 8 MB previously averaged 0.511 s. For #89, Treehill at 4 MB and seed 0 took 1.177 s. At 8 MB and seed 2 the initial Room fit produced only 1,695,707 bytes and aborted before delivery. The queue retried this case once. The table includes that completed run and records two attempts. There were 781 attempts and 780 delivered files. Timing and content may vary when stopping by elapsed time.

## Source layout

The [source manifest](../reference/compact-sources.csv) maps the three frozen front ends and GS backends to their build paths. A common directory contains files identical across trials. The three budget directories supply their differing files. The builder stages a complete tree under `build/compact-<budget>s` and compiles it there. Source digests refer to the measured code. The release replaces the private evaluation service with a local launcher and uses the existing Agentic GS renderer interface. The original study used separate offline namespaces. The local worker processes are for trusted code.

See the [release checks](VALIDATION.md#compact) and [component notices](../NOTICE.md). The Gaussian-Splatting license retains its research-use terms.
