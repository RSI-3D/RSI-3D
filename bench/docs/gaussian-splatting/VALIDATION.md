# Local validation of v1

## First run from an extracted archive

The packaged CLI was exercised with a clean home directory on Linux and a 24 GiB RTX 4090. The offline route checks the eight baseline identities, the 88 submitted revisions, the static setup plan, task initialization for tttLRM and Agentic GS, and the Fast and Light reference tables. It does not access a model provider.

The source build used the CUDA 12.6 toolkit and a managed CPython 3.10. The installer built both FastGS rasterizers, the Scaffold-GS renderer, fused SSIM and the shared nearest-neighbor extension. The task data and checkpoints came from authorized local inputs. The optional tttLRM replay reused an existing feedforward runtime. The first-run check did not rebuild the 4D and feedforward environments.

The [case study](../../../open-research/agentic-gs/README.md#quickstart) was installed separately from the dependency lock. The checks covered the input split of all 13 scenes, a new Garden reconstruction at 1 s, a new 2 MB compression run, and independent rendering of both outputs. The results of a timed fit can vary even at the same seed. The public tables keep the original measurements.

## Research package checks

Run `./rsi verify` without a GPU or network. This checks the source tree, 21 in-tree files, the archived results and CPU tests. After downloading the eight external resources, run `./rsi verify --assets` to verify the cache as well. Run the examples in the track documentation from the repository root.

### Source-only packaging

- The root launcher and track-local launcher list the same eight tasks. The downloader accepts local folders and the separate four-file checkpoint ZIP. It supports selective acquisition and verifies the source manifest independently of the archive.
- Both public model weights and both videos were checked in full from local copies. Remote connectivity was sampled with byte ranges. Model ranges used a public mirror. HTTP resume and invalid-response handling are covered by offline tests.
- The shared scene preparation was exercised with the two tasks in opposite orders. Metadata and model file digests are checked against the original local installation.

### Earlier GPU and data checks

- The two decoded video tensors match the original inputs byte for byte. The SHA-256 digests are recorded in [the RGB manifest](../../harness/gaussian-splatting/conf/n3dv-rgb.json). Both storage variants of the Small depth model have identical values in all 239 tensors. The packaged weights match the official Full and Small model file digests.
- The importer was exercised with authorized local scenes, static checkpoints and user-provided metric weights. K-means selection from existing poses reproduced all 15 registered 16-view sets. The full conversion from raw DL3DV images has not been repeated.
- All eight task preflights passed with existing runtimes. Fresh GPU diagnostics completed for FastGS rendering on Truck (32 views, 25.819 dB) and tttLRM inference on Dev scene 01 (40 views, 26.339 dB) with the new imported inputs. The test used locally installed runtime libraries, with the previous verified video installation for preflight.
- All 88 restored work trees were accepted. The additional FreeTimeGS++ notices change current file hashes. The [mapping](../../history/gaussian-splatting/notice-map.json) binds exact marked bytes to their archived forms. Historical tables, seed measurements and verdicts have been preserved.
- Clean-machine environment builds and new full training runs were outside this packaging check. No model provider was called.

## Earlier internal v1 validation

The following checks used one Linux host with 24 GiB RTX 4090 GPUs. Each baseline completed a single Dev scene at seed 0, including independent quality evaluation. The numbers are diagnostic observations. Cache state and concurrent workloads varied. Never use these times as calibration references.

| Task | Scene | Target views or frames | PSNR (dB) | SSIM | LPIPS |
| --- | --- | ---: | ---: | ---: | ---: |
| FastGS training | Truck | 32 | 25.785 | 0.8765 | 0.1767 |
| FreeTimeGS training | Coffee Martini | 300 | 29.757 | 0.9235 | 0.0900 |
| PERF-GS quality | Truck | 32 | 26.214 | 0.8897 | 0.1248 |
| Scaffold rendering | Truck | 32 | 25.838 | 0.8861 | 0.1740 |
| FastGS rendering | Truck | 32 | 25.819 | 0.8771 | 0.1762 |
| OMG4 pruning | Coffee Martini | 300 | 30.222 | 0.9249 | 0.1107 |
| tttLRM inference | DL3DV Dev 01 | 40 | 26.339 | 0.8067 | 0.1873 |
| tttLRM memory | DL3DV Dev 01 | 40 | 26.341 | 0.8066 | 0.1874 |

[Machine-readable smoke receipts](smoke.json) include the effective baseline source hashes and an additional compiled FastGS rendering submission.

## Checks completed

- Compared all eight editable baselines with their historical source digests. Restored all 88 effective candidate trees through the v1 overlay loader. Recalculated the 264 paired seed records under both leaderboard policies. This checked 11 agents and 1,763 Dev requests, with 84 of 88 submissions passing hidden constraints.
- Built 12 pinned archives. Installed the FastGS rendering subset into a fresh data root, ran GPU preflight and regenerated all three filtered COLMAP splits. The original training and target counts were preserved. Verified the other task groups against the locally staged runtime and inputs.
- Ran the offline editor adapter through the real queue, freeze, sandbox, GPU worker and response path. Built and ran GPT-6.3 Astra’s archived FastGS rendering revision from source on Truck. Its build and output are recorded separately from the baseline.
- Verified the installed Codex and Antigravity executables and required help flags inside an offline sandbox. Exercised full nomination and final handoff with a deterministic test double. Ran the CPU tests for calibration resume, distinct GPU caches, split separation, paired scoring, constrained selection and archive integrity.

## Scope

No paid model calls, full eight-task research run, full GPU recalibration or new private Test were performed for this packaging check. A second physical host remains an independent validation step. The archive retains its original measurements. Local repetitions may differ.
