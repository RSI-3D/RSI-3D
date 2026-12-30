# Research assets and attribution

Use these files for noncommercial academic research and teaching under the applicable component terms. The [in-tree list](../../harness/gaussian-splatting/conf/redistributed.json) covers 21 small files. The [external manifest](../../harness/gaussian-splatting/conf/downloads.json) pins four upstream resources and four separately staged project checkpoints. See the [download instructions](../../docs/gaussian-splatting/DATA.md). All eight large files stay outside the source checkout.

## Neural 3D Video

[Neural 3D Video Synthesis from Multi-view Video](https://neural-3d-video.github.io/), CVPR 2022. Tianye Li, Mira Slavcheva, Michael Zollhoefer, Simon Green, Christoph Lassner, Changil Kim, Tanner Schmidt, Steven Lovegrove, Michael Goesele, Richard Newcombe and Zhaoyang Lv. Dataset distributed by [facebookresearch/Neural_3D_Video](https://github.com/facebookresearch/Neural_3D_Video) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [complete terms](../../docs/gaussian-splatting/notices/dependencies/Neural_3D_Video/LICENSE) include the disclaimer and limitations of liability. Keep this attribution, the source links and the description of changes.

| Release v1.0 source | Download cache path | Dev ID | Cameras |
| --- | --- | --- | ---: |
| [Coffee Martini](https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/coffee_martini.zip) | `n3dv/coffee_martini.zip` | coffee | 18 |
| [Cut Roasted Beef](https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/cut_roasted_beef.zip) | `n3dv/cut_roasted_beef.zip` | beef | 20 |

The downloader retrieves the original source ZIPs unmodified. The RSI-3D Bench team prepared camera tensors, paths, timings and configurations for the registered camera order. The [decoder](../../tools/gaussian-splatting/n3dv_decode.py) reads 300 frames per camera, downsamples them to 1352 × 1014 with area interpolation and stores RGB in frame-major order. Each decoded tensor must match [its reference hash](../../harness/gaussian-splatting/conf/n3dv-rgb.json). Training mounts hide camera 0. Full views stay with the judge.

The two `init.pt` initializations and two `gaussians.pt` models are supplied in the separate checkpoint package. Only the small `color_correctors.pt` files accompany the camera metadata here. `gaussians.pt` and `color_correctors.pt` are our frozen seed-0 outputs from the two Dev scenes for the pruning task. They contain scene-dependent data. Retain the above credit, noncommercial conditions and all [FreeTimeGS++ notices](../../docs/gaussian-splatting/notices/freetimegs-training). The upstream OMG4 checkpoint, full codec, matching network weights and independent Test scenes are excluded. The [preprocessing dependencies](../../docs/gaussian-splatting/notices/freetimegs-training/THIRD_PARTY.md) and each upstream model have separate terms.

## Weights

The Full and Small model files are upstream downloads. Only the small LPIPS coefficients are included here.

| File | Credit and terms |
| --- | --- |
| `weights/dl3dv_full.pt` | [chenwang/tttLRM Full](https://huggingface.co/chenwang/tttLRM). Adobe and its licensors. See [Adobe Research License](../../docs/gaussian-splatting/notices/tttlrm/LICENSE.md) and [model card](../../docs/gaussian-splatting/notices/tttlrm/checkpoint-card.md). Only noncommercial academic research and teaching. No commercial distribution, product development or commercial gain. |
| `weights/depth_anything_v2_vits.pth` | [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) by Lihe Yang and collaborators. [Apache-2.0](../../docs/gaussian-splatting/notices/dependencies/Depth-Anything-V2-Small/LICENSE). This statement is specific to Small. The evaluation worker mounts that file at the older ViT-S filename. |
| `weights/lpips-vgg-v0.1.pth` | [LPIPS](https://github.com/richzhang/PerceptualSimilarity/tree/master/lpips/weights/v0.1) calibration coefficients by Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shechtman and Oliver Wang. [BSD terms](../../docs/gaussian-splatting/notices/dependencies/PerceptualSimilarity/LICENSE). Download the feature networks separately as described in [data preparation](../../docs/gaussian-splatting/DATA.md). |

All upstream weights are verified by digest. Access to the Full model gives no permission to redistribute the DL3DV images or camera files. Use the [access request](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark).
