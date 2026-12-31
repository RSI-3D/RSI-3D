# Reproduction protocol

[English guide](../README.md) · [中文说明](../README.zh-CN.md) · [Validation](VALIDATION.md)

## Data

Download the original images and COLMAP reconstructions from the [Mip-NeRF 360 authors](https://jonbarron.info/mipnerf360/) and the [3DGS Tanks & Temples and Deep Blending bundle](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip). Include Flowers and Treehill from the additional Mip-NeRF 360 scenes. Keep the original JPEG or PNG files. Changing the image encoding, re-running SfM, using a reduced-resolution Mip-NeRF directory, or substituting a point-cloud export changes the experiment.

The batch driver expects the following names under `--data`. Use a symbolic link if an unpacked folder has a different name.

```text
data/
├── mip_nerf360/
│   ├── bicycle/   flowers/   garden/   stump/   treehill/
│   └── room/      counter/   kitchen/  bonsai/
├── tandt/
│   └── train/     truck/
└── db/
    └── drjohnson/ playroom/

garden/
├── images/
│   └── DSC07956.JPG  ...
└── sparse/0/
    ├── cameras.bin
    ├── images.bin
    └── points3D.bin
```

The individual CLI takes a scene root directly. It supports flat unique image stems, a single effective image size per scene and undistorted COLMAP PINHOLE or SIMPLE_PINHOLE cameras. It uses the centered projection convention in FastGS. Preprocess images with significant lens distortion or non-central principal points before use. All four algorithms were tuned for the scene scales and camera counts in the table below.

| Dataset | Scenes | Held-out views |
|---|---:|---:|
| Mip-NeRF 360 | 9 | 246 |
| Tanks & Temples | 2 | 70 |
| Deep Blending | 2 | 62 |
| Total | 13 | 378 |

Sort images by filename stem. Reserve indices 0, 8, 16, … for novel-view evaluation. Room has 272 training and 39 held-out views. Keep a sparse point if its COLMAP track touches at least one training view. Initialize it with the supplied XYZ and RGB. This protocol uses the supplied SfM solution, which may itself have been estimated from all views. Training does not read the held-out photographs.

The target width is capped at 1600 pixels, with integer truncation and the original aspect ratio. The resized photographs in Train and Truck retain the field of view from their original calibration. The training decoder uses nvJPEG for supported 4:2:0 batches and Pillow otherwise. The actual decoder is recorded. The target for scoring is a Pillow RGB resize of the original image.

```bash
python benchmark.py --check-inputs --data data
python benchmark.py --check-inputs --data data --scenes garden room
```

These CPU checks compare view counts, held-out filenames, initial point counts, point-cloud digests and output size against [scenes.json](../reference/scenes.json). They check for missing photographs. They do not hash image pixels. The single-scene commands allow custom data, while the batch driver validates the published split.

## Data flow and clocks

1. The host creates a CUDA context and starts a fitting process on the same visible GPU. The worker reads the training photos and sparse model, initializes point scales with simple-knn, prepares camera transforms, spatial ordering and shared image scales, then synchronizes. `input_setup_s` measures preparation inside the worker.
2. The host starts a monotonic wall clock and releases the worker. The chosen variant is loaded, fitted and packed. The model travels through CUDA IPC into host-owned GPU memory. The host copies it to a private GPU allocation and synchronizes. This interval is `seconds`. The training budget applies independently to each scene. The three schedules are adaptive. A missed budget stays in the results.
3. The host persists the model after delivery. The reconstruction payload comprises the exact bytes of `manifest.json` and `data.bin`. Model size includes appearance coefficients. A Gaussian count alone cannot recover the stored size.
4. Light shares training across the requested targets. The worker returns all encoded streams together. Each export process copies a standalone stream into its own directory. The per-target log repeats the common fit time. For a full curve count that fit once and add the export times. Common input preparation and intermediate state persistence are excluded.
5. Evaluation loads a model in a fresh renderer process, warms on a synthetic camera and renders the held-out views in a seeded random order. CUDA events bracket the transfer of the query poses through the synchronized private copy of all RGB8 frames. Model loading and decompression precede that interval. Image scoring and PNG writes follow it. Three sweeps yield the median time and the delivered frames from that sweep. `identical_rgb` checks whether every sweep produced the same bytes per view. `--quick` uses a single sweep.

Use one idle GPU per process. Avoid competing compute or memory traffic, especially for the two shortest budgets. Keep the same driver, compiler, Torch version, image data, CPU thread settings and seed for comparisons. A fixed seed controls sampling, yet timed stopping and GPU reductions can change the trained result. A 1-second fit can take much longer than one second from a cold process including image decoding, CUDA setup and file I/O.

## Scoring

Clamp RGB to [0, 1], multiply by 255, add 0.5 and cast to uint8. Quality uses the rendered bytes normalized to [0, 1]. PSNR uses RGB mean squared error per view. SSIM uses an 11×11 Gaussian window with σ = 1.5 and zero padding. LPIPS uses the VGG network, version 0.1, with inputs in [0, 1] and `normalize=False` to match the archived evaluator. Switching the input range changes the numbers.

LPIPS needs the `lpips` package and torchvision VGG16 weights. By default PyTorch looks under `~/.cache/torch/hub/checkpoints/vgg16-397923af.pth`, or `$TORCH_HOME/hub/checkpoints/`. The evaluation copy has SHA-256 `397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0`. Use a trusted cached copy when offline. Without it, omit `--lpips` for `evaluate` or use `--no-lpips` for the batch driver. Fitting, entropy coding and rendering need no network or pretrained weights.

Compute the arithmetic mean over views within each scene, then over scenes with equal scene weights. Aggregate FPS is 1000 divided by the mean of scene milliseconds per frame. For reconstruction the composite score uses scene means `P`, `S`, `L`, `F` and `N` for PSNR, SSIM, LPIPS, aggregate FPS and Gaussian count.

```text
10(P − 27) + 250(S − 0.83) + 250(0.23 − L)
+ 0.8 log₂(F / 1000) + 0.2 log₂(1000000 / N)
```

The driver retains individual metrics if a scene exceeds its budget, the sweeps disagree, LPIPS is missing or the user selected a single sweep. In these cases it leaves the reconstruction score unset. The archived numbers reflect seed 0 on the development scenes. No hidden-test or multi-seed claim is implied.

### Agentic GS Light

The `light` profile selects **Solo17** (trial 17, recorded as `S17`). The compression study started from Fast 1 s (trial 20012). The 1 s training deadline applies to Fast. Light optimizes image quality at different file sizes. Rebuild the training and rendering kernels and start in a new directory. Files made with an earlier codec require its matching decoder.

Light begins with a dense Gaussian scene and works down from larger to smaller target sizes. At each step it prunes Gaussians, refines the survivors, adjusts precision and encodes a standalone file. The file contains all geometry, appearance tables and corrections required for decoding. The complete sweep requests these sizes in bytes.

```text
400000 500000 707107 1000000 1414214 2000000
2828427 4000000 5656854 8000000 10000000
```

The 2 MB setting is the default for a single `compress` call. A batch with `--profiles light` and no `--rates` runs the complete sweep. Single-file export enforces the cap. The sweep uses nominal targets and records actual sizes. At the upper interpolation point, the Garden file was 10,063,181 bytes. Every file at a target from 0.5 to 8 MB stayed within its target in this run.

Order the points of each scene by **actual bytes**. Keep the first observation at each distinct size. Interpolate each metric linearly in log₂(bytes) and integrate trapezoids from 500,000 through 8,000,000 bytes. Divide by four octaves. The two outer targets help span the interval even when an encoder undershoots its cap. Require both endpoints and a ratio of at most two between adjacent samples crossing the band. The calculation uses the measured curve directly, with no hull or extrapolation.

Average the three resulting areas equally across the selected scenes. Let each Δ denote an area minus the corresponding mean of the frozen [1s reference](../reference/reconstruction.csv) on those same scenes.

```text
RD score = 100 + 10 ΔPSNR + 125 ΔSSIM − 50 ΔLPIPS
```

The full archived Agentic GS Light curve gives 85.637596. Missing coverage leaves the individual rate results available and the RD score unset. Partial scene selections describe just those scenes.

## Rendering and reuse

A complete run stores `fit.json`, `cameras.json` and `model/`. Evaluation adds `metrics.json`. Reuse the native model independently by giving the matching profile and camera list.

```bash
python agentic_gs.py render --profile 1s --model runs/garden-1s/model \
  --cameras runs/garden-1s/cameras.json --out runs/standalone-1s
```

`inspect --scene SCENE --out poses.json` writes a camera-list example. Each query uses a unique flat `name`, COLMAP world-to-camera `qvec` in scalar-first order, `tvec`, calibration `width`, `height`, `fx` and `fy`. Optional `render_width` and `render_height` override the output dimensions. Use the same world coordinate system as the input scene. `--all-views` on a fitting command uses every input view, so supply a custom query list and omit held-out evaluation.

For a batch, output directories are `OUT/SCENE/PROFILE` and `OUT/SCENE/light-BYTES`. Repeat a command to reuse finished runs. The driver verifies split fingerprints, seed, trial, target, payload integrity and evaluation options. It recomputes incompatible metrics from a matching fit. Summary files describe the selected subset of that invocation. Use a fresh output root for source edits, changed photographs, a new seed or a different machine. When splitting work across GPUs, assign disjoint sets of scenes and separate output roots. Never run two writers on the same output.

## Troubleshooting

- A CPU-only PyTorch build cannot link the CUDA sorter. Use the pinned CUDA wheel, install the developer toolkit and rebuild in the active environment.
- If `libnvjpeg.so.12` is unavailable the reader can fall back to Pillow. Expose the toolkit libraries to the loader for the closest match to the archived JPEG path.
- Containers must support NVIDIA compute, CUDA IPC, Unix sockets and child processes. Memory for model handoff and the full RGB sweep resides on the same GPU.
- For a mismatch in the point-cloud checksum, verify the exact binary COLMAP files and original image filenames. The release reads `points3D.bin` directly. For a shape mismatch, verify the original `images` folder.
- The host checks package sizes and hashes for normal runs. Use trusted local model files and camera inputs, since rendering executes native CUDA and C++ code.

## Agentic GS Pose-Free

See the [native RGB protocol](POSE_FREE.md#measurement-protocol) for the camera split and GPU delivery timer. Pose-Free excludes input upload. Compact includes it.

## Agentic GS Compact

See the [unposed RGB protocol](COMPACT.md#measurement-protocol) for the image split, timing, independent file targets, and unsuccessful attempts.
