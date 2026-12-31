# Release validation

[Setup](../README.md) · [Protocol](PROTOCOL.md) · [Fresh measurements](reproduction.csv) · [Archived replay](replay.csv)

## Project page and source release

[Release identities](../reference/versions.json) link the three Fast budgets to trials 20007, 20012 and 20009, and Light to Solo17. The upstream identifiers refer to complete experimental snapshots. The [source manifest](../reference/source-files.csv) covers the files distributed under `variants/`. All 51 Light source files match the selected Solo17 submission byte for byte. The 71 Fast files match the original three implementations. The release supplies its own build and evaluation tools.

The Fast and Light sections show the original selected models, all evaluated with seed 0. Its 39 reconstruction records and 143 Light records match the released per-scene measurements. We also checked the values in the interactive charts and their CSV downloads against scene means for the full set and each of the three datasets. Differences were below 10⁻¹² in the plotted values.

| Chart | Measurements checked | Result |
|---|---|---|
| [Training time and quality](../reference/training-comparison.csv) | 3 budgets × 4 dataset selections | All 12 points agree |
| [File size and quality](../reference/size-comparison.csv) | 11 budgets × 4 dataset selections | All 44 points agree |
| Light rate–distortion score | 0.5–8 MB, 13 scenes | 85.637596 |

Run `python -m unittest discover -s tests` to recheck the chart data offline. The training comparisons include reproduced baselines. The compression comparisons include data reported by other authors under their own protocols. The source columns in the linked CSV files identify the references. This release checks Agentic GS and Light against their archived measurements. It does not retrain the third-party baselines.

## Fresh fits from the released source

This check started from the original photographs and binary COLMAP reconstructions. The source was copied outside the development harness, compiled from scratch and run in a Linux namespace with networking disabled. The host provided the CUDA toolkit and driver, a Python environment, local input data and cached VGG weights. Training and scoring ran on 24 GB RTX 4090 GPUs with one process group per device, seed 0.

| Version | Fits | Mean fit (s) | Slowest fit (s) | PSNR (dB) | Archived PSNR | Difference (dB) | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5s | 13 | 0.454 | 0.475 | 28.5718 | 28.5756 | −0.0038 | 0.8466 | 0.1633 |
| 1s | 13 | 0.881 | 0.911 | 29.1150 | 29.1249 | −0.0099 | 0.8612 | 0.1470 |
| 10s | 13 | 9.737 | 9.794 | 29.4663 | 29.4663 | +0.00004 | 0.8756 | 0.1535 |

All 39 Fast fits met their respective time budgets. The three configurations used the same 13 scenes as the archived measurements.

The Light check uses one fresh shared fit on Garden. It exports 11 streams and evaluates each at 24 held-out views. See [the per-rate measurements](reproduction.csv) for the differences from the archived files. The 13-scene curve always uses the original archived results.

## Replaying archived models

The released kernels rendered all **182 frozen models** from the original development runs, comprising 39 native reconstructions and 143 Agentic GS Light streams. The file lengths agreed with the archived results. All **5,292 of 5,292** held-out frames matched the archived SHA-256 digests of the channel-first RGB8 buffers. This covers 378 views for each of three reconstruction profiles and eleven Agentic GS Light rates. The [per-scene ledger](replay.csv) reports matched and expected counts.

This tests the released loader, camera projection and rendering code against archived frames. Fresh optimization can choose different stopping points. Replaying a fixed model and repeating its training therefore answer separate questions. The archived full-scene curve remains in [reference/compression.csv](../reference/compression.csv). The additional ten Agentic GS Light rates were freshly fitted only on Garden.

The new Light decoder was compiled from the supplied source and checked across all 143 archived files. Their 4,158 RGB8 digests match the measurements. The remaining 1,134 frames come from the unchanged Fast replay checks.

## Compatibility

The codec uses a shared fit and writes a self-contained stream for each target. Use a fresh output directory and rebuild with `python build.py --only light`. Archived streams from the previous codec need the corresponding archived reader.

## Verification

Run `python -m unittest discover -s tests` for the data, scoring and file checks. The SHA256SUMS manifest covers the source distribution. No photographs, binary models, compiled libraries or pretrained weights are included.

## Pose-Free

For [1 s and 10 s](POSE_FREE.md) the reference table contains 104 fits. We checked the upstream revisions, scene inputs, camera counts, serialized sizes, per-view quality averages and consistency flags. All fits met their respective time budgets. The [source manifest](../reference/pose-free-sources.csv) identifies the components for each build.

On Garden the public CLI reproduced the input digest at seed 42. The 1 s and 10 s smoke tests took 0.899 s and 9.612 s and reached 28.399 dB and 29.085 dB. All 24 views in each fresh fit were byte-identical across three shuffled render sweeps. The first view also matched a separate process. Replaying the two archived native packages with the public renderer reproduced all 48 original RGB8 hashes. These checks use one scene and do not replace the reported 13-scene measurements.

## Compact

The [Compact study](COMPACT.md) includes 780 files from 13 development scenes, 15 operating points and four seeds. The host verified 22,680 view scores. All delivered files and a separate aborted attempt are accounted for in the [per-scene table](../reference/compact.csv). The 1 s profile has one late file at 4 MB and one retry at 8 MB. The [summary](../reference/compact-summary.csv) keeps the late file and reports the number of seeds meeting every measured limit after delivery.

The public launcher was tested separately on Garden at seed 42. All three [fresh fits](compact-reproduction.csv) matched the original input digest. Their first decoded frames agreed with independent rendering. Three shuffled sweeps agreed on all 24 views of each new file. The compiled release also [rendered 15 archived Garden files](compact-replay.csv), covering all budgets and targets at seed 42. All 360 RGB8 frame digests matched. These release checks are separate from the four-seed performance measurements.
