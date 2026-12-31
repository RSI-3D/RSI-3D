# Agentic GS Stream attribution and terms

The RSI-3D Team distributes the Stream research implementation under the [FreeTimeGS++ Research and Educational Use License](../../../../bench/docs/gaussian-splatting/notices/freetimegs-training/LICENSE). Use is limited to non-commercial research and education. Retain that license, the notices in modified files, and the [third-party notices](../../../../bench/docs/gaussian-splatting/notices/freetimegs-training/) when redistributing. Inherited Gaussian Splatting code remains subject to the [Gaussian-Splatting License](../../LICENSE.md) and the applicable [rasterizer terms](../../../../bench/docs/gaussian-splatting/notices/freetimegs-training/rasterizer-LICENSE.md). The [FastGS MIT notice](../../third_party/LICENSE-FastGS) covers corresponding FastGS additions.

## Research lineage

Stream developed from the [FreeTimeGS training submission](../../../../bench/results/gaussian-splatting/solutions/freetimegs-training/gpt-6.3-astra/README.md) in RSI-3D Bench, which builds on [FreeTimeGS++](https://github.com/zhixiongzuo/FreeTimeGSPlusPlus). RSI-3D adapted the training kernels, optimizer and loss to causal reconstruction from calibrated video. The sender adds online stereo initialization, tracking, auxiliary view supervision, quantization-aware correction and packet selection. The fixed player applies numeric updates and rasterizes new views.

The [version record](../../reference/versions.json) identifies the experimental sender tree and the original player bundle. The latter included the benchmark process adapter and compiled binary. The public distribution uses package imports, a configurable build, a local recording format and standalone execution and evaluation. It omits the private process adapters and an unused experimental rate outside the seven published budgets. The [distribution checksums](../../SHA256SUMS) identify the released files.

## External materials

Obtain [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video), [LPIPS](https://github.com/richzhang/PerceptualSimilarity), AlexNet weights, CUDA and other dependencies under their respective terms. No source videos, model weights, generated streams or precompiled libraries are distributed here. See the [repository notices](../../../../NOTICE.md) for component attribution.
