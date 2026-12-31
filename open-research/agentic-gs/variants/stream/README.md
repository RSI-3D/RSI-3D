# Agentic GS Stream

[中文](README.zh-CN.md) · [Agentic GS](../../README.md) · [Packet specification](LGS1.md) · [Results by scene](../../reference/stream.csv) · [Terms](NOTICE.md)

Stream reconstructs dynamic 3D Gaussians from synchronized, calibrated videos. The sender processes the current observation and its own past state. A fixed CUDA player applies numeric updates and renders the requested view without optimizing any parameters.

**100 Mbps** is the default and the demo setting. On six N3DV scenes at 30 Hz, the recorded 100 Mbps streams averaged **33.02 dB PSNR**, **0.0937 LPIPS**, **20.28 ms** for upload, reconstruction and encoding, and **0.665 ms** for decoding. All seven budgets cover the same 300 frames per scene. These are local measurements on one RTX 4090 per stream. Network transport is outside the experiment.

## Check the published numbers

Run all commands from the RSI-3D repository root. This command only needs Python 3.10 or later.

~~~bash
./rsi open-research agentic-gs stream --reference
~~~

It reads [12,600 frame records](../../reference/stream-frames.csv), recomputes sizes, metrics, timing and deadline checks, and compares them with [42 stream summaries](../../reference/stream.csv). Each scene has equal weight.

| Target Mbps | Actual Mbps | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | Sender ms | Decode ms |
|---:|---:|---:|---:|---:|---:|---:|
| **100** | **99.9975** | **33.02** | **0.9444** | **0.0937** | **20.28** | **0.665** |
| 70 | 69.9972 | 32.99 | 0.9441 | 0.0943 | 20.12 | 0.543 |
| 45 | 44.9972 | 32.93 | 0.9434 | 0.0954 | 19.86 | 0.391 |
| 30 | 29.9987 | 32.80 | 0.9421 | 0.0975 | 19.95 | 0.361 |
| 25 | 24.9979 | 32.73 | 0.9415 | 0.0990 | 20.16 | 0.336 |
| 16 | 15.9989 | 32.46 | 0.9393 | 0.1038 | 19.49 | 0.289 |
| 10 | 9.9991 | 31.95 | 0.9356 | 0.1115 | 18.68 | 0.287 |

## Build

Tested on Linux x86-64, Python 3.10, PyTorch 2.4.0+cu121, GCC 11, CUDA Toolkit 12.6 and an RTX 4090. The full toolkit provides `nvcc`. Only SM 89 was tested. If you already installed [the Agentic GS environment](../../requirements-lock.txt), the only extra package is `opencv-python-headless==4.11.0.86`.

~~~bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r open-research/agentic-gs/variants/stream/requirements.txt
python -m pip check
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
./rsi open-research agentic-gs build --only stream --arch 89 -j 2
~~~

## Prepare a scene

Obtain the [Neural 3D Video dataset](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0) under its [terms](https://github.com/facebookresearch/Neural_3D_Video/blob/main/LICENSE). Start with Coffee Martini. Point `--scene` at the directory containing `poses_bounds.npy` and the original `cam*.mp4` files. Keep the original filenames and scene directory names.

| Directory | Training cameras | Reference key |
|---|---:|---|
| `coffee_martini` | 17 | coffee |
| `cook_spinach` | 19 | spinach |
| `cut_roasted_beef` | 19 | beef |
| `flame_salmon_1` | 18 | flame_salmon_1 |
| `flame_steak` | 20 | flame_steak |
| `sear_steak` | 20 | sear |

Each row of the pose array corresponds to one video in sorted filename order. Camera IDs can have gaps. Keep cam00 for evaluation. Cook Spinach uses cam01 through cam19 and omits cam20 after matching calibration rows. Frames 0–299 are decoded at 30 Hz and resized by area averaging to 1352 × 1014 RGB8. The held-out camera and RGB never enter the sender.

## Encode, evaluate and replay

Use a fresh output directory. To check the setup first, append `--frames 3` to the encode command and use a separate directory. Short prefixes keep the full 10-second budget and therefore report no average bitrate. Omit `--lpips` to run without AlexNet weights. With LPIPS enabled, torchvision may download `alexnet-owt-7be5be79.pth` on first use. For offline evaluation, place it in `$TORCH_HOME/hub/checkpoints/` or the default `~/.cache/torch/hub/checkpoints/`.

~~~bash
SCENE=data/coffee_martini
OUT=runs/coffee-100
./rsi open-research agentic-gs stream inspect --scene "$SCENE"
./rsi open-research agentic-gs stream encode --scene "$SCENE" --mbps 100 --out "$OUT"
./rsi open-research agentic-gs stream evaluate --scene "$SCENE" \
  --input "$OUT/stream.lgs1" --lpips --out "$OUT/metrics.json"
./rsi open-research agentic-gs stream render --input "$OUT/stream.lgs1" \
  --cameras "$OUT/camera.json" --out "$OUT/views"
~~~

- `stream.lgs1` stores ordered packets. `summary.json` reports both payload and file bytes. The local file adds a four-byte length per frame. The measured application rate counts every header, codebook, weight and record in the packets.
- `camera.json` is an example query. Supply either one camera for the clip or a list of exactly one camera per frame. Each has a 4×4 world-to-camera matrix `w2c` and a 3×3 pinhole matrix `K` in output pixels. Replay needs only this query, the recording and the player. The PNG path uses NumPy, Pillow and the CUDA library. It loads neither PyTorch nor source imagery.
- `sender.csv` reports per-frame times. The default mode buffers 12 synchronized frames at a time. Adjust `--buffer-frames` and `--workers` for host RAM and CPU capacity. Raw MP4 decoding, disk writes, quality evaluation and PNG export are outside the sender clock.
- Choose a different `--mbps` value and a new directory for each rate. A clip uses one fixed byte budget. Its first packet can be larger than the average packet. The sender schedules the remaining bytes across the rest of the clip.

## Check 30 Hz playback

~~~bash
./rsi open-research agentic-gs stream encode --scene "$SCENE" \
  --mbps 100 --paced --out runs/coffee-paced
~~~

`--paced` preloads the clip into host memory (about 21–25 GB of RGB for 300 frames, plus working space). It then runs reconstruction, encoding, packet updates and rendering on one GPU at 30 input ticks per second. The player draws cam00. The summary reports post-startup sender misses and time from scheduled release to a finished CUDA image, including any backlog. Run `evaluate` on the resulting file for image metrics. Use one process per clip.

The original experiment isolated the sender and player in separate processes, timed their handoffs and checked a second replay. The public runner uses one process and a direct packet handoff. Its times will differ. The 96 MiB player arena excludes the output image and CUDA context. The archived client limit of 512 MiB includes those costs. A process shared with the sender or the LPIPS evaluator has a different memory footprint.

The first sender update gets 200 ms. Every subsequent update must finish within 1/30 s. Steady-state times average frames 60–299. Image metrics average all 300 float RGB renders before PNG conversion. PSNR uses unit data range, SSIM uses a reflected 11×11 Gaussian window and LPIPS uses AlexNet. Seed 0 fixes sampling. CUDA scheduling and elapsed-time cutoffs can still change the number of updates. The six scenes were used during development, with cam00 held out within each scene.

## Reproduction checks

Two fresh 300-frame runs on RTX 4090 used `--paced` and the original camera videos. Coffee Martini at 100 Mbps reached 28.86 dB and 0.1235 LPIPS. Cook Spinach at 10 Mbps reached 32.77 dB and 0.1059 LPIPS. Both met the 200 ms startup limit and all 299 subsequent sender deadlines. [Fresh measurements](../../docs/stream-reproduction.csv) are separate from the six-scene table above.

## Implementation

The [sender](sender/stream_model.py) initializes geometry by [multi-view stereo](sender/stereo.py), tracks motion across all training cameras and rotates through real views for [photometric fitting](sender/rsi_model.py). It adds [synthetic-view supervision](sender/synthesis.py) and estimates quantization error on the sender. The [encoder](sender/live_codec.py) and [CUDA packer](sender/codec.cu) choose between absolute Gaussians, deltas and dictionary indices. The [player](player/lgs.py) validates each packet before a [bounded CUDA update and render](player/player.cu). Playback requires packets in order starting at frame zero.

See [release identities](../../reference/versions.json), [source and license notes](NOTICE.md) and [CPU tests](../../tests/test_stream.py).
