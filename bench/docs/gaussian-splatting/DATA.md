# Preparing Dev data locally

[Track overview](../../tracks/gaussian-splatting/README.md) · [中文下载指南](DOWNLOAD.zh-CN.md) · [Component terms](THIRD_PARTY.md) · [Asset credits](../../assets/gaussian-splatting/README.md)

Run these examples from the repository root. The `./rsi` launcher selects the Gaussian Splatting track by default. Python 3.10+ on Linux is enough for acquisition and CPU verification. Install the [GPU runtimes](ENVIRONMENT.md) before `prepare`. Keep all caches and user inputs outside the repository.

```bash
export RSI_HOME="$HOME/rsi-data/v1"
export RSI_INPUTS="$HOME/rsi-inputs"
mkdir -p "$RSI_INPUTS"
./rsi download --tasks freetimegs-training --plan
./rsi prepare --tasks freetimegs-training --plan
```

## Download and verify

The [download manifest](../../harness/gaussian-splatting/conf/downloads.json) pins eight external files. The [in-tree manifest](../../harness/gaussian-splatting/conf/redistributed.json) covers 21 small files. The [other sources](../../harness/gaussian-splatting/conf/sources.json) include access instructions for static scenes, rendering checkpoints and DL3DV. Review their conditions before use. No login or network is needed for `./rsi verify`.

| Selection | External files | Additional inputs |
| --- | --- | --- |
| `--only upstream` | Two public video archives and two public model files, 4.21 GB | None for this download |
| `--only checkpoints` | Four project checkpoints, 520 MB | A local ZIP, directory or project source |
| `--tasks freetimegs-training` | Two N3DV archives and the two initializations | Project source for `init.pt` |
| `--tasks omg4-pruning` | The same two archives and two frozen scene models | Project source for `gaussians.pt` |
| `--tasks tttlrm-inference,tttlrm-memory` | tttLRM Full and Depth Anything V2 Small | Obtain DL3DV separately |
| Static tasks | No files from the eight above | Obtain scenes and rendering checkpoints separately |
| `--only metrics` | Optional AlexNet and VGG16 feature networks | Check their terms before opting in |

```bash
./rsi download --only upstream
export RSI_CHECKPOINTS=/path/to/RSI-3D-Bench-v1-checkpoints.zip
./rsi download --only checkpoints --offline
./rsi download --verify-only
./rsi verify --assets
```

Once `RSI_CHECKPOINTS` is set, `./rsi download` covers all eight files. Select only the needed tasks to save space. The shared metric networks are always opt-in. `./rsi download --verify-only` checks the selected cache offline. `./rsi verify --assets` checks all eight files plus source integrity and the archived results. The standalone equivalent of `./rsi download` is `python3 -B bench/tools/gaussian-splatting/download_assets.py`.

The project checkpoints have no public host configured. Use `--checkpoints` or `RSI_CHECKPOINTS` with an extracted directory or the provided ZIP. Both keep `n3dv/{coffee,beef}/{init.pt,gaussians.pt}` at their root. A future HTTPS base ending in `/resolve/<revision>` is also supported. The loader appends the pinned relative filenames. Missing files are reported individually. Other tracks and non-dynamic tasks do not depend on these checkpoints.

To import existing downloads without network access, use the next command. The upstream directory accepts the relative paths in the manifest or the original filenames in one folder.

```bash
./rsi download --offline --source /path/to/upstream --checkpoints "$RSI_CHECKPOINTS"
```

The cache is `$RSI_HOME/downloads/gaussian-splatting-v1/`. Completed files are rechecked and reused. Partial HTTPS transfers can resume when the server supports ranges. The importer stages new data and only replaces an existing file after checking its size and SHA-256. A mirror for public Hugging Face weights can be selected with `--hf-endpoint` or `HF_ENDPOINT`. This preserves pinned revisions and hashes. The video sources stay on the original project's GitHub release.

## Shared metrics

Review the [Torchvision pretrained model notice](https://docs.pytorch.org/vision/stable/models.html). Obtain [AlexNet](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) and [VGG16](https://download.pytorch.org/models/vgg16-397923af.pth) if allowed for your use. Put both under `$RSI_INPUTS/metrics/` with the original filenames. An existing `$TORCH_HOME/hub/checkpoints/` or default `~/.cache/torch/hub/checkpoints/` also works. Their independent conditions are the reason the feature network weights are excluded. The small VGG LPIPS coefficients ship in `bench/assets/gaussian-splatting/weights`. As an alternative to manual staging of the feature networks, authorized users may run `./rsi download --only metrics` and `./rsi download --only metrics --verify-only`. The preparer checks explicit inputs first, then the Torch cache and then the download cache.

## Static training, quality and rendering

1. Obtain Room and Garden from [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) ([part 1](https://storage.googleapis.com/gresearch/refraw360/360_v2.zip)). We could not confirm redistribution permission for these images. Check the dataset terms with its authors.
2. Review the [Tanks and Temples license](https://www.tanksandtemples.org/license/) before obtaining Truck via [the publisher](https://www.tanksandtemples.org/download/) or [the Inria SfM archive](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip). The page lists CC BY 4.0 and separately requires written permission to share the data. This package omits the data pending clarification.
3. Extract original-resolution `images` and the binary sparse reconstruction of each scene as shown below. The importer can generate `points3D.ply` from `points3D.bin` if missing.

```text
$RSI_INPUTS/
  metrics/alexnet-owt-7be5be79.pth
  metrics/vgg16-397923af.pth
  static/<room|garden|truck>/images/
  static/<room|garden|truck>/sparse/0/{cameras.bin,images.bin,points3D.bin}
  fastgs/<scene>/model.ply
  scaffold/<scene>/cfg_args
  scaffold/<scene>/point_cloud/iteration_30000/{point_cloud.ply,color_mlp.pt,cov_mlp.pt,opacity_mlp.pt}
```

The last three lines only apply to their respective rendering tasks. Frozen website checkpoints derive from the source scenes and are omitted conservatively. For FastGS rendering, supply an authorized PLY for each scene or generate compatible seed-0 outputs locally.

```bash
./rsi prepare --tasks fastgs-training
python3 -B bench/tools/gaussian-splatting/train_fastgs.py --gpu 0
./rsi prepare --tasks fastgs-rendering
```

The helper runs the fixed training baseline with held-out views removed. It checks the exported PLY against the judge receipt and keeps any existing checkpoint. [FastGS upstream weights](https://huggingface.co/Goodsleepeverday/fastgs) have separate provenance. They were not the source of the website checkpoints.

For Scaffold-GS, use the [upstream training instructions](https://github.com/city-super/Scaffold-GS#training) with `train_mip360.sh` for Room and Garden and `train_tnt.sh` for Truck in a separate checkout. Select the corresponding single-scene settings with `--eval` and 30,000 iterations. Copy only the indicated checkpoint files from each resulting model directory or supply compatible authorized weights. These archives require the original three MLP files and the anchor cloud. Recalibrate on local checkpoints. Regeneration need not be bit-identical to the historical checkpoint.

## Dynamic tasks

Both tasks reuse the same videos. Each needs two of the four separate project checkpoints. With `RSI_CHECKPOINTS` set, prepare both at once or select either task individually.

```bash
./rsi download --tasks freetimegs-training,omg4-pruning
./rsi prepare --tasks freetimegs-training,omg4-pruning
```

Adding the other task later imports the missing model into the verified scene folder without decoding the videos again. The reference identity changes when the installed group changes. For best results, prepare both before calibration. The importer validates their hashes, reconstructs both RGB memory maps from the source videos, checks their decoded digests and regenerates local path metadata. Allow 47 GB just for the raw RGB tensors and additional working space. No separate OMG4 repository, generic optical flow checkpoint or matcher download is needed.

## Feedforward tasks

Request access to [DL3DV-Benchmark](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark) and follow the [terms, especially clause 4](https://github.com/DL3DV-10K/Dataset/blob/main/License.md). Approval and signed recipient terms apply alongside CC BY-NC 4.0. Only the [15 scene identifiers](../../harness/gaussian-splatting/conf/posed-dev.json) and local processing code are provided.

Extract the selected scenes to `$HOME/dl3dv/<id>/nerfstudio/{transforms.json,images_4/}`. The converter uses the supplied tttLRM routines, undistorts images and selects 16 training cameras by K-means after excluding every eighth frame. The importer checks the 679 targets across the 15 scenes. Existing processed scenes under `$RSI_INPUTS/posed/<id>/` with `opencv_cameras.json`, `fold_8_kmeans_16_input` and corresponding images can skip conversion.

```bash
./rsi download --tasks tttlrm-inference,tttlrm-memory
python3 -B bench/tools/gaussian-splatting/convert_dl3dv.py "$HOME/dl3dv"
./rsi prepare --tasks tttlrm-inference,tttlrm-memory
```

## Local verification

```bash
./rsi prepare --tasks fastgs-rendering --verify-only
python3 -B bench/tools/gaussian-splatting/prepare_data.py --tasks fastgs-rendering
./rsi doctor --tasks fastgs-rendering --gpu 0
```

Use a comma-separated task list or `--tasks all`. Imports are staged and renamed atomically per group. Local installations use their own hashes in the calibration key. Verify-only recomputes those hashes. Each input directory is a trusted dependency. Use a fresh RSI_HOME after replacing the inputs. The optional `--packs` path is for existing, authorized private caches only. It has separate checks against the historical pack hashes. No such download is provided.

### Visibility

The static split sorts image names and reserves every eighth camera. Room uses 272 training views and 39 targets, Garden 161 and 24, Truck 219 and 32. The preparer filters COLMAP camera observations and point tracks and copies only training RGBs. Dynamic training retains camera indices but zeros camera 0 pixels, intrinsics and poses. The judge has all 300 frames. Posed development inputs include 16 selected views per scene. The evaluator releases the model input after warm-up and keeps targets separate.

## Running a private Test

The organizer owns an independent split. No original hidden data, private scene paths or credentials are included. Use replay for three-seed retesting on Dev. To run an independent evaluation, stage a trusted directory at RSI_HOME/test. Copy [test.example.json](../../harness/gaussian-splatting/conf/test.example.json) to test/split.json and replace the placeholders. Only the entries required by the selected tasks are needed. Scene IDs must use letters, digits, underscores or hyphens, and be distinct from Dev IDs. The organizer is responsible for checking that data have not been duplicated or renamed across splits.

```text
test/
  split.json
  static/<id>/images/
  static/<id>/sparse/0/{cameras.bin,images.bin,points3D.bin,points3D.ply}
  fastgs/<id>/seed-<0..4>/model.ply
  scaffold/<id>/cfg_args
  scaffold/<id>/point_cloud/iteration_30000/{point_cloud.ply,*.pt}
  <dynamic-id>/config.toml
  <dynamic-id>/memmap/_tensordict/
  <dynamic-id>/{init.pt,gaussians.pt,color_correctors.pt}
  posed/<id>/opencv_cameras.json
  posed/<id>/<relative image paths from camera metadata>
```

- Supply two static scenes for static tasks. PERF-GS requires output dimensions in the sizes map. Limit width to 1600 pixels while preserving aspect ratio and round down. The renderer expects a trained FastGS PLY per seed. Supply those PLYs only for FastGS rendering and the Scaffold files only for Scaffold rendering.
- Supply two 300-frame dynamic scenes. Use the same tensor layout as the Dev installation, camera 0 for evaluation, and 18, 20 or 21 cameras. In the config set `memmap_path = "/inputs/memmap"`. FreeTimeGS needs init.pt. OMG4 needs the frozen Gaussians and correctors.
- Supply ten posed scenes for tttLRM. Each camera JSON needs frames and fold_8_kmeans_16_input. The latter must be 16 distinct, valid training indices. Every eighth frame is a target. Preserve the relative filenames from the JSON.
- Use trusted model inputs. Treat weights, tensors, checkpoints and memory-map metadata as executable dependencies. Keep the data immutable throughout the run. The reference cache records the split manifest, file sizes and modification times. Use a new RSI_HOME when rebuilding input files.

```bash
python3 -B bench/tools/gaussian-splatting/prepare_data.py --tasks fastgs-training --validate-test
./rsi evaluate fastgs-training --repo ./my-method --split test --gpu 0
```

A local Test verifies transfer to the chosen scenes. It cannot reproduce the original hidden benchmark ranking without the original data, checkpoints and measurement conditions.
