# Define a custom 3D task

**English** · [简体中文](README.zh-CN.md) · [RSI-3D](../../README.md) · [Agent setup](../docs/gaussian-splatting/AGENTS.md)

You can use the RSI-3D agent environment for any 3D problem with editable code and a measurable goal. You define the experiment. The agent changes the code and gets feedback after each submission. The runner selects the best qualifying revision and replays it with the seeds you choose.

| Starting point | Example | Template |
| --- | --- | --- |
| [Your own algorithm](#bring-your-own-algorithm) | Reduce 3D detection latency at a fixed recall, or generate a smaller mesh while preserving its shape. | `python` |
| [Optimization-based reconstruction](#agentic-gs) | Improve scene quality within a training budget or compress the result. | `agentic-gs` |
| [Feedforward reconstruction](#tttlrm) | Speed up inference from 16 images while preserving novel-view quality. | `tttlrm` |

Each task has an editable `baseline/`, an `instruction.md` task card, a `task.json` experiment definition and an `evaluate.py` evaluator. You can create and validate the task before setting up the runtime. Local results stay separate from the official leaderboard.

<a id="another-network"></a>

## Bring your own algorithm

The `python` template lets you define the evaluation interface. Set `SOURCE_DIR` to the editable code directory and `EVALUATOR` to a Python script that runs the algorithm and reports metrics. The implementation can use other languages, including C++ and CUDA.

Run from the repository root. The example below uses a GPU, a data directory (`DEV_DATA`) and a Python environment (`TASK_ENV`). For a CPU task, omit `--cuda` and `--gpu 0`.

```bash
LAB="$HOME/rsi-lab/my-task"
./rsi custom init "$LAB/task" --template python --cuda \
  --baseline "$SOURCE_DIR" --evaluator "$EVALUATOR"
```

Describe the goal and permitted changes in `instruction.md`. Set the scenes, seeds, budget and metrics in `task.json`. The template maximizes `score` by default. For example, to minimize 3D detection time while keeping recall at or above 90% in every scene, update these three fields.

```json
{
  "objective": "seconds",
  "direction": "min",
  "constraints": {"recall": {"min": 0.90}}
}
```

The runner invokes `python3 -B /evaluate.py /request.json /out/metrics.json` once per seed. Read the JSON request with `seed`, `scenes` and `parameters` from `sys.argv[1]`. Load the candidate from `/src` and the development inputs from `/dev-data` (also available via `RSI_DATA`). The task’s optional `support/` directory is mounted read-only at `/support`. Write temporary files to `/out`.

Write the result to `sys.argv[2]`. A single-scene result for this detection example might look like this.

```json
{"metrics":{"seconds":1.52},"scenes":{"dev":{"seconds":1.52,"recall":0.93}}}
```

Save the configuration, validate the task and measure the starting code.

```bash
./rsi custom validate "$LAB/task"
./rsi custom evaluate "$LAB/task" --gpu 0 --out "$LAB/base" \
  --data "$DEV_DATA" --venv "$TASK_ENV"
```

Return finite numbers, one row per requested scene and all constrained metrics per row. The host computes margins and selection. The Python evaluator defines the aggregate and any reference comparison. To start optimization, use `custom run` with the same data and environment flags, a [configured client](../docs/gaussian-splatting/AGENTS.md#live-clients) specified via `--agent` and a fresh `--out` directory.

Keep source trees free of links, weights, credentials and build products. The [snapshot rules](source.py) allow at most 4,096 files and 32 MiB per tree. Both the Python editor and evaluator can read all of `--data`. Only supply data suitable for development. The candidate and measurement code share an offline sandbox in this mode. Use a separate, trusted evaluator for independent testing. Keep experiment logs private.

## Agentic GS

**One scene, no model account.** Use the [Garden scene](../../open-research/agentic-gs/docs/PROTOCOL.md#data) at `$GS_DATA/mip_nerf360/garden`. Set the three paths below to your data, Python environment and local VGG16 weights. You can reuse the static environment from `./rsi setup static`. A separate [Agentic GS environment](../../open-research/agentic-gs/README.md#quickstart) also works when its Python executable and libraries live within the environment or under `/usr`.

```bash
LAB="$HOME/rsi-lab/gs-fast"
export RSI_CUDA=/usr/local/cuda-12.6
GS_DATA="$HOME/gs-data"
GS_ENV="${RSI_HOME:-$HOME/.local/share/rsi-3d/v1}/runtime/static"
VGG16="$HOME/.cache/torch/hub/checkpoints/vgg16-397923af.pth"
./rsi custom init "$LAB/garden" --template agentic-gs --profile 1s --scene garden
./rsi custom validate "$LAB/garden"
./rsi custom run "$LAB/garden" --agent baseline --offline --gpu 0 \
  --data "$GS_DATA" --venv "$GS_ENV" --vgg "$VGG16" --out "$LAB/check"
```

For a prepared benchmark, the weights are also available at `$RSI_HOME/shared/perceptual/hub/checkpoints/vgg16-397923af.pth`. To let an agent edit the code, replace `--agent baseline --offline` with `--agent codex --model "$MODEL" --effort high --pass-env CODEX_API_KEY` and choose a new output directory. Omit `--scene garden` at initialization to use all 13 scenes. Repeat `--scene` to select a subset. Add `--references DIR` to share curated research records with the editor.

The agent edits the selected variant, including CUDA and rendering code. The harness copies the shared engine and [scoring code](templates/agentic-gs/evaluate.py) into a fresh build per evaluation. Fast (`0.5s`, `1s`, `10s`) scores quality, rendering speed and Gaussian count under the per-scene deadline. Light uses Solo17. Choose `--profile light` or `--profile solo17` at initialization for a shared fit at 11 sizes per scene. The score integrates quality over 0.5–8 MB using actual file sizes. The default is six hours, 13 development scenes and a second run with seed 0, matching the case's single-seed setup. Change `replay_seeds` for new seeds. Add `--scene-count 1` at initialization for a pilot. A new run starts from released source and includes only the reference material you supply.

## tttLRM

Prepare the feedforward runtime only when you run this example on a GPU.

**Can a feedforward network reconstruct a scene faster from 16 posed images while preserving novel-view quality?** In this experiment the agent edits the tttLRM Full inference code. The weights, input cameras and output format stay fixed. The evaluator renders the resulting Gaussians from held-out views.

### 1. Create the experiment

From the repository root on Linux with Python 3.10+, create a one-scene pilot. You can inspect and validate the task before installing CUDA or connecting a model.

```bash
LAB="$HOME/rsi-lab/ttt-speed"
./rsi custom init "$LAB/task" --template tttlrm --scene-count 1
./rsi custom validate "$LAB/task"
```

| File in `$LAB/task` | What you specify |
| --- | --- |
| [instruction.md](templates/tttlrm/instruction.md) | The research question, permitted changes and fixed interface |
| [task.json](templates/tttlrm/task.json) | Scenes, seeds, time budget, objective, direction and constraints |
| [baseline/model.py](../baselines/gaussian-splatting/tttlrm/model.py) | Starting code and reference implementation |
| [evaluate.py](templates/tttlrm/evaluate.py) | A function that converts paired measurements into metrics |

Omit `--scene-count` for all 15 DL3DV development scenes. Pass `--baseline DIR` to start from another compatible `model.py`. Keep the original baseline fixed when comparing candidates.

**Change the research question.** To favor consistent speedups on the slowest-improving scene, use several scenes and insert the following line just before the return in `evaluate()`. Update `instruction.md` to explain the new objective, then validate again.

```python
metrics["speedup"] = min(row["speedup"] for row in scenes.values())
```

For an absolute latency objective, set `"objective": "seconds"` and `"direction": "min"` in `task.json`. Use `minutes` for the editor budget and `timeout_seconds` for each seed evaluation. Put additional settings in `parameters`.

### 2. Prepare the GPU and inputs

Follow the [host prerequisites](../docs/gaussian-splatting/ENVIRONMENT.md#host) and [DL3DV access and layout instructions](../docs/gaussian-splatting/DATA.md#feedforward-tasks). The shared tttLRM runtime requires a 24 GiB RTX 4090, Bubblewrap and the complete prepared Dev assets even when the pilot evaluates one scene. If the runtime and data already exist, reuse their paths and run the last check.

```bash
export RSI_HOME="$HOME/rsi-data/v1" RSI_INPUTS="$HOME/rsi-inputs"
export RSI_CUDA=/usr/local/cuda-12.6
mkdir -p "$RSI_INPUTS"
./rsi setup --tasks tttlrm-inference --check
./rsi download --tasks tttlrm-inference
# Review the shared metric weights' terms before downloading them.
./rsi download --only metrics
./rsi setup --tasks tttlrm-inference
python3 -B bench/tools/gaussian-splatting/convert_dl3dv.py "$HOME/dl3dv"
./rsi prepare --tasks tttlrm-inference
./rsi doctor --tasks tttlrm-inference --gpu 0
```

### 3. Try a recorded solution without an API key

This optional check copies a [published inference implementation](../results/gaussian-splatting/solutions/tttlrm-inference/gemini-4-carbon-high/README.md) into the editor workspace. The [offline script](templates/tttlrm/replay_submission.sh) submits it, reads the receipt and resubmits the initial code if the first attempt misses a local constraint. Check the selected hash to see which version ran. No model is called.

```bash
./rsi checkout tttlrm-inference --from-agent gemini-4-carbon-high --out "$LAB/prior"
./rsi custom run "$LAB/task" --gpu 0 --agent script --offline \
  --script bench/custom/templates/tttlrm/replay_submission.sh \
  --references "$LAB/prior" --out "$LAB/replay"
cat "$LAB/replay/summary.json"
```

For a baseline measurement alone, run `./rsi custom evaluate "$LAB/task" --gpu 0 --out "$LAB/base"`. Add `--repo DIR` to measure a different source tree, or `--scene ID` for one diagnostic.

### 4. Let an agent optimize the code

Configure a [standalone client](../docs/gaussian-splatting/AGENTS.md#live-clients) and set `MODEL` and `CODEX_API_KEY` in the launching shell. The following command makes live model requests. Use a fresh `--out` for every experiment.

```bash
./rsi custom run "$LAB/task" --gpu 0 --out "$LAB/search" \
  --agent codex --model "$MODEL" --effort high --pass-env CODEX_API_KEY
```

The default development budget is 120 minutes. Use `--minutes 30` for a shorter run. Alternatives include `--agent agy --model "$MODEL" --profile "$AGENT_HOME"` with a dedicated login, `--agent script --script FILE` and `--agent baseline --offline`. The optional `--references DIR` exposes selected prior work read-only at `/references` to the editor. Keep credentials, private data and unrelated files out of this directory. Scripts and live clients have network access unless you set `--offline`. The evaluator runs offline.

**Inside the editor** the agent reads the [session rules](AGENT.md), edits `/work/src/model.py`, checks the source with `python /tools/check_submission.py` and requests feedback with `python /tools/request.py SCENE_ID` or a full run with `python /tools/request.py`. Diagnostics, compilation and evaluation count toward the development budget. The host freezes each submitted revision, then selects the best passing full evaluation. Ties favor the earlier attempt. With no qualifying revision the run stops before replay and retains the receipts.

### 5. Read the evidence

| Under `$LAB/search/` | Evidence |
| --- | --- |
| `definition/` and `experiment.json` | Frozen task, starting source, evaluator and hashes |
| `reference/seed-*/measurement/result.json` | Fresh baseline for each tttLRM seed, outside the editor budget |
| `dev/TASK.md` and `dev/run.json` | Actual instructions, time, selection and usage when reported by the client |
| `dev/responses/*.json` and `dev/trials/*/frozen/` | Per-trial feedback and the code that produced it |
| `dev/nomination/` and `frozen/` | Selected code and the hash-checked replay input |
| `summary.json` and `final/result.json` | Dev winner, replay result and per-seed measurements |

The host times input delivery through receipt of a sealed FP32 Gaussian buffer. Weight loading, warm-up, serialization, process exit and image scoring are outside that interval. The default objective is the arithmetic mean of the scene speedups, each measured as baseline seconds divided by candidate seconds on the same scene and seed.

For each scene and seed the local example permits up to **0.10 dB** PSNR loss, **0.002** SSIM loss, **0.002** LPIPS increase and **23 GiB** peak GPU memory. In `runs[].margins` a negative value identifies the failed check and the size of the miss. The winner on seed 0 is frozen and measured on the same scenes with seeds 1, 2 and 3. The reported objective averages seed objectives. All scene checks must pass on every seed.

These are local constraints. Replay measures repeatability on the chosen scenes. The [official hidden-scene protocol](../docs/gaussian-splatting/PROTOCOL.md) and leaderboard are separate.

To inspect the winner before replay, substitute `custom develop` for `custom run`. The development files then sit directly under `--out`. Run `./rsi custom evaluate "$LAB/search/definition" --repo "$LAB/search/nomination" --split replay --gpu 0 --out "$LAB/check"` to retest it.
