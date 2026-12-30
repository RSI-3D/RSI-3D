# Third-party scope

[中文逐题清单](RELEASE.zh-CN.md) · [Asset credits](../../assets/gaussian-splatting/README.md) · [User downloads](DATA.md) · [Notices](notices)

The source tree and separately obtained inputs contain independently licensed works. The [download guide](DATA.md) distinguishes upstream downloads, project checkpoints and recipient-managed data. Retain the full notices with their corresponding sources, derivatives and model files. For a complete installation, plan for noncommercial academic research and teaching. A commercial user must resolve the applicable restrictions with the respective rights holders.

## Baselines

| Task | Source and permissions | Packaged scope |
| --- | --- | --- |
| FastGS training | [MIT](https://github.com/fastgs/FastGS/blob/main/LICENSE) for the corresponding additions, [Gaussian Splatting sections 3–4](https://github.com/fastgs/FastGS/blob/main/LICENSE_ORIGINAL.md) for inherited work | [Adapted training](../../baselines/gaussian-splatting/fastgs-train), KNN, rasterizer, SSIM and helper code with [original notices](notices/fastgs-training). Inria and MPII restrictions apply to relevant components. |
| FastGS rendering | Same upstream conditions | [Rendering](../../baselines/gaussian-splatting/fastgs-render), [notices](notices/fastgs-rendering) and independent timing. No trained static PLYs. |
| FreeTimeGS training | [FreeTimeGS++ sections 2–3](https://github.com/zhixiongzuo/FreeTimeGSPlusPlus/blob/main/LICENSE) permit research and educational redistribution with notices on modified files | [Training](../../baselines/gaussian-splatting/dynamic/freetimegs), [local kernels](../../harness/gaussian-splatting/native/dynamic) and [notices](notices/freetimegs-training). Upstream third-party exclusions apply. Videos are obtained upstream. Initial scene outputs are separate project files. |
| PERF-GS quality | [EA license](https://github.com/electronicarts/perf-gs/blob/master/LICENSE) and [NOTICE](https://github.com/electronicarts/perf-gs/blob/master/NOTICE.md), including GPUSorting and inherited work | [Training and native rendering](../../baselines/gaussian-splatting/perf-balanced). Both copies of the STBN scalar array are supplied under the [NVIDIA STBN license sections 2–3](https://github.com/NVIDIA-RTX/STBN/blob/main/License.txt), for noncommercial research and evaluation. [Credits and full conditions](notices/perf-gs-quality). The original cache warning has been retained. |
| Scaffold-GS rendering | [Gaussian Splatting research license](https://github.com/city-super/Scaffold-GS/blob/main/LICENSE.md) | [Adapted source](../../baselines/gaussian-splatting/Scaffold-GS) with [notices](notices/scaffold-rendering). Users supply their own anchors and MLP weights. |
| OMG4 pruning | No general redistribution grant was located at [the upstream project](https://github.com/MinShirley/OMG4). See the [paper](https://arxiv.org/abs/2510.03857) for the method. | Only the benchmark's [ranking and recovery implementations](../../baselines/gaussian-splatting/dynamic/omg4/source), small color correctors and permitted FreeTimeGS dependencies. Frozen Gaussian checkpoints are separate. No original OMG4 codec or author checkpoint is necessary. |
| tttLRM inference | [Adobe code license](https://github.com/cwchenwang/tttLRM/blob/main/LICENSE.md) and [weight license](https://huggingface.co/chenwang/tttLRM) sections 1–2 | [Full implementation](../../baselines/gaussian-splatting/tttlrm), [notices](notices/tttlrm) and a pinned source link for the Full model. Preserve both notices. Noncommercial academic research and teaching only. |
| tttLRM memory | Same conditions as inference | Shared model downloads. The resource monitor is maintained in this project. |

## Dependencies and attribution

- Original headers and [additional notices](notices/dependencies) cover COLMAP, GLM, fused SSIM, PyTorch-SSIM, LPIPS, DINO, DINOv2, timm, Depth Anything V2 Small, LaCT, Long-LRM, Moonlight, NeRF, MultiNeRF, Nerfstudio and Crowdsampling where applicable. The licenses of camera helpers do not grant rights to the corresponding datasets.
- The training code, scene adapters, timing boundaries, compiled-extension loaders and evaluation workers contain local changes. Modified FreeTimeGS++ files have prominent declarations. The optional optical-flow evaluation now imports MEMFOF only when requested. The registered RGB tasks use precomputed initializations. The upstream [dependency list](notices/freetimegs-training/THIRD_PARTY.md) identifies additional models for researchers rebuilding initializations, including [UFM](https://huggingface.co/infinity1096/UFM-Base) and [RoMa](https://github.com/Parskatt/RoMa). Those original checkpoints are excluded.
- [Historical digest mapping](../../results/gaussian-splatting/notice-map.json) records the original and distributed hashes for FreeTimeGS++ modification banners and the six [restored Inria notices](../../../NOTICE.md#historical-attribution). Verification checks the distributed bytes and the exact submitted body. Live evaluation hashes the complete files including comments.
- The private runtime bundles, third-party wheels and compiled libraries are excluded. The build helper obtains dependencies under their own terms from the user's installation. The original hidden split, external image sets, privately generated static checkpoints, account data and local caches are excluded as well.

## Scope of this review

See [project licensing](../../../LICENSE.md) for the original framework and documentation. The component list covers the eight baseline paths, their datasets and weights. Check any additional agent code, third-party binaries and permissions for the intended use separately. No upstream endorsement is implied.
