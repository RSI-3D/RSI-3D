# Attribution and scope

The Fast, Light, Pose-Free and Compact variants are derived from [FastGS](https://github.com/fastgs/FastGS/tree/44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). This distribution retains the [Gaussian-Splatting License](LICENSE.md) and the [FastGS MIT notice](third_party/LICENSE-FastGS). The Gaussian-Splatting terms restrict use to non-commercial research and evaluation. The FastGS MIT notice applies to the portions released by FastGS under that license.

The bundled nearest-neighbor initialization in [third_party/simple-knn](third_party/simple-knn) comes from Inria's [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn). Its original [license](third_party/simple-knn/LICENSE.md) and notices are included. The source has a guard around an existing CUDA macro definition. A small C interface in the bootstrap module replaces the extension binding.

The variant directories include modified training schedules, representations, renderers and coding kernels. The standalone tools replace the experiment controller, split preparation, result transport, build and measurement entry points. The original trial identifiers and source-tree digests are recorded in [reference/versions.json](reference/versions.json). They identify the experimental inputs to this distribution. Use SHA256SUMS for the files distributed here.

The datasets, VGG weights, development logs and scene models are excluded. Obtain third-party data and evaluation weights from their providers under the applicable terms. The code does not require access to an agent service.

## Agentic GS Stream

[Stream](variants/stream/NOTICE.md) builds on the FreeTimeGS training submission and has separate [FreeTimeGS++ terms](../../bench/docs/gaussian-splatting/notices/freetimegs-training/LICENSE). Its release includes a causal sender, fixed player, N3DV input reader, local recording and evaluation tools. Its development scenes, rate budgets and timing protocol are independent of the Fast and Light study.

## Figures

The cover visualizes Gaussian centers from the Garden reconstruction in the 10-second reproduction run. Colors and camera glyphs are illustrative. The plots use the project page’s measured points. Sources for the other methods are listed in the [training comparison](reference/training-comparison.csv) and [compression comparison](reference/size-comparison.csv).

## Pose-Free and Compact

Pose-Free combines the camera solver and a FastGS-derived native model. The release builds the bundled simple-knn sources with a local Python adapter. Its modified FlashSfM front end and CUDA kernels carry the [camera license](variants/pose-free/common/front/flashsfm/LICENSE), [camera notice](variants/pose-free/common/front/flashsfm/NOTICE), [kernel license](variants/pose-free/common/gs/flash/LICENSE) and [kernel notice](variants/pose-free/common/gs/flash/NOTICE).

Compact uses the FastGS-derived training and rendering code and the Agentic GS independent codec. It builds on the pose-free camera front end and the direct-to-file experiments. The 0.5 s variant starts from independent trial #112. Its training sort adapts the earlier 100 ms study. The trial sources include changes to initialization, time allocation, fitting, quantization, residual fields and decoder kernels.

The bundled camera solver uses [FlashSfM](https://github.com/harryzhangzhx/FlashSfM/tree/112440491041693686327655aee6735034862555) by Hao Xuan Zhang and Zhengbo Zou. It includes modifications to the GPU RGB interface, feature matching, bundle refinement, training handoff and build layout. Preserve the original [camera license](variants/compact/common/front/flashsfm/LICENSE), [camera notice](variants/compact/common/front/flashsfm/NOTICE), [kernel license](variants/compact/common/gs/flash/LICENSE) and [kernel notice](variants/compact/common/gs/flash/NOTICE). Those component terms also apply to their budget-specific changes. PyCOLMAP and CUDA are separate runtime dependencies.
