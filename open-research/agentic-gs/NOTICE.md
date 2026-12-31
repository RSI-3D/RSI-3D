# Attribution and scope

The three Fast profiles and Light are derived from [FastGS](https://github.com/fastgs/FastGS/tree/44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). This distribution retains the [Gaussian-Splatting License](LICENSE.md) and the [FastGS MIT notice](third_party/LICENSE-FastGS). The Gaussian-Splatting terms restrict use to non-commercial research and evaluation. The FastGS MIT notice applies to the portions released by FastGS under that license.

The bundled nearest-neighbor initialization in [third_party/simple-knn](third_party/simple-knn) comes from Inria's [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn). Its original [license](third_party/simple-knn/LICENSE.md) and notices are included. The source has a guard around an existing CUDA macro definition. A small C interface in the bootstrap module replaces the extension binding.

The variant directories include modified training schedules, representations, renderers and coding kernels. The standalone tools replace the experiment controller, split preparation, result transport, build and measurement entry points. The original trial identifiers and source-tree digests are recorded in [reference/versions.json](reference/versions.json). They identify the experimental inputs to this distribution. Use SHA256SUMS for the files distributed here.

The datasets, VGG weights, development logs and scene models are excluded. Obtain third-party data and evaluation weights from their providers under the applicable terms. The code does not require access to an agent service.

## Agentic GS Stream

[Stream](variants/stream/NOTICE.md) builds on the FreeTimeGS training submission and has separate [FreeTimeGS++ terms](../../bench/docs/gaussian-splatting/notices/freetimegs-training/LICENSE). Its release includes a causal sender, fixed player, N3DV input reader, local recording and evaluation tools. Its development scenes, rate budgets and timing protocol are independent of the Fast and Light study.

## Figures

The cover visualizes Gaussian centers from the Garden reconstruction in the 10-second reproduction run. Colors and camera glyphs are illustrative. The plots use the project page’s measured points. Sources for the other methods are listed in the [training comparison](reference/training-comparison.csv) and [compression comparison](reference/size-comparison.csv).
