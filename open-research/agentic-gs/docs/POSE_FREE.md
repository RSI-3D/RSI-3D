# Agentic GS Pose-Free

[Project](../README.md#agentic-gs-pose-free) · [中文](../README.zh-CN.md#agentic-gs-pose-free) · [Scene measurements](../reference/pose-free.csv) · [Source files](../variants/pose-free)

Start with overlapping RGB photographs, recover cameras, and fit a native Gaussian model. The released 1 s and 10 s profiles correspond to trials #143 and #134. For a size-limited file, use [Compact](COMPACT.md).

## Run on photographs

Use the [standard environment](../README.md#quickstart) and the same PyCOLMAP dependency as Compact. The release was checked on Linux with a 24 GB RTX 4090, CUDA 12.6, PyTorch 2.4.0 and Python 3.10. Build from the Agentic GS directory.

```bash
python -m pip install -r requirements-lock.txt -r requirements-compact.txt
python build.py --only pose-free -j 4
SCENE=/path/to/mip_nerf360/garden
python agentic_gs.py pose-free --scene "$SCENE" --seconds 1 --out runs/native
python agentic_gs.py evaluate --scene "$SCENE" --model runs/native --lpips
python agentic_gs.py render --model runs/native --out runs/views
```

Use `--seconds 10` with a new output directory for the longer profile. Build a single profile with `--only pose-free-1s` or `--only pose-free-10s`. Provide a flat `images/` directory with distinct JPEG or PNG filenames, consistent dimensions and undistorted views. The loader uses RGB8 and caps width at 1,600 pixels. Supplied COLMAP folders are ignored. Use `--all-views` on your own photos to fit every image. This disables held-out scoring.

The native package contains `model/manifest.json` and `model/data.bin`. Keep these files together. The receipt in `fit.json` records input and model digests, registration, upload and timing. The estimated query cameras are in `cameras.json`. Rendering needs only the package, its matching renderer and cameras in the same coordinate frame.

```bash
python agentic_gs.py render --profile pose-free-1s --model runs/native/model \
  --cameras runs/native/cameras.json --out runs/standalone
```

## Reproduce measurements

```bash
# Recompute the release table with the Python standard library
python benchmark.py --reference --profiles pose-free
# Fit one scene from the original image directory
python benchmark.py --profiles pose-free-1s --data /path/to/data --out runs/batch \
  --seed 42 --scenes garden
# Run both profiles on all scenes, then check and aggregate the saved fits
python benchmark.py --profiles pose-free --four-seeds --data /path/to/data --out runs/full-native
python benchmark.py --profiles pose-free --four-seeds --summarize-only --out runs/full-native
```

Use the [dataset layout](PROTOCOL.md#data) with only the image directories. Set `CUDA_VISIBLE_DEVICES` to select a GPU. The driver processes scenes serially and resumes matching runs. Use a new directory after changing the source, images or evaluation settings. Use `--no-lpips` for a local run without VGG weights. The output includes `pose-free.csv` and `pose-free-summary.json`.

## Measurement protocol

- The 13 development scenes comprise nine Mip-NeRF 360, two Tanks & Temples and two Deep Blending scenes. Seeds 42, 0, 1 and 2 change anonymous identifiers, input order and worker random states. The published table weights scenes and runs equally. The reference command uses the complete archive by default. Select one stored run per scene with `--seed`.
- All 2,980 images are available for camera estimation. Every eighth image in filename order is held out of appearance fitting. The fitter receives the 2,602 training images, their camera records and tracks, and uncolored geometry. The 378 remaining images are scored at their estimated cameras. These are registered views of development scenes. The estimates receive no alignment to reference poses for rendering.
- The clock starts once both the full and training-only RGB tensors are on the GPU. Camera time ends when the host receives the estimated intrinsics and extrinsics. Total time includes this step, geometry handoff, fitting and the synchronized copy into a private GPU buffer. Loading, decoding, RGB upload, process setup, synthetic warm-up, file writes and rendering are outside the clock. The limit applies per scene. Elapsed-time stopping can change the iteration count.
- Size counts the native descriptor and packed tensor bytes in decimal MB. PSNR, SSIM and LPIPS are averaged over the held-out views within each scene. Render FPS uses the median time of three shuffled GPU sweeps per scene, then the harmonic mean across measurements. Repeated sweeps and a separate first-frame render must agree in RGB8.

## Source layout

The [manifest](../reference/pose-free-sources.csv) maps the measured camera and Gaussian components to the local build. Shared source lives in `variants/pose-free/common`. The builder adds files from `1s` or `10s` in a private build directory and compiles the CUDA libraries and bundled simple-knn initializer there. The public launcher runs trusted local code in separate processes for camera estimation, fitting and rendering. See [release checks](VALIDATION.md#pose-free), [component notices](../NOTICE.md) and the [research license](../LICENSE.md).
