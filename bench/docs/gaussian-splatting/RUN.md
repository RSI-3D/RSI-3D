# Run your first experiment

[Project overview](../../tracks/gaussian-splatting/README.md) · [中文](RUN.zh-CN.md) · [Protocol](PROTOCOL.md)

Start with the FastGS renderer. Run all commands on this page from the repository root. The first three steps require no model account. For CPU-only verification, see the [quickstart](../../tracks/gaussian-splatting/README.md#quickstart).

### Preview the official task

Run `./rsi card fastgs-rendering` offline to read the v1 instructions, common rules and previously recorded Dev results. Before the development clock starts, the broker calibrates the original implementation on the assigned GPU with seeds 0–4. The agent's `TASK.md` includes paired seed-0 measurements, five-seed quality means and sample SDs, and per-scene time caps for PERF-GS.

`./rsi leaderboard` recomputes the [published results](../../results/gaussian-splatting/README.md) from recorded measurements. Original prompts in the archive are for auditing those runs.

## 1. Check the host and inputs

Follow [GPU setup](ENVIRONMENT.md) on x86-64 Linux with an idle RTX 4090 (24 GiB), CUDA Toolkit 12.6, Bubblewrap, GNU tar and zstd. Review [component terms](THIRD_PARTY.md). This task needs authorized static inputs and metric networks. The eight external video and model files are used by other tasks.

```bash
export RSI_HOME="$HOME/rsi-data/v1"
export RSI_INPUTS="$HOME/rsi-inputs"
export RSI_CUDA=/usr/local/cuda-12.6
./rsi --version
./rsi verify
./rsi setup --tasks fastgs-rendering --check
./rsi doctor --host-only --tasks fastgs-rendering --gpu 0
./rsi prepare --tasks fastgs-rendering --plan
```

Review [source links and file locations](DATA.md). Stage Room, Garden and Truck under `$RSI_INPUTS/static` and the two feature networks under `$RSI_INPUTS/metrics`. Authorized users may also fetch the two networks using `./rsi download --only metrics`. If you have compatible, authorized FastGS PLYs, stage them under `$RSI_INPUTS/fastgs` and skip the training helper below. Otherwise it trains a model on each scene locally.

Set up only the static tasks for this walkthrough. If Python lacks `ensurepip` or `Python.h`, see the [system and user-local installation options](ENVIRONMENT.md#build-the-runtimes). Skip the next training command when you already have all three FastGS models.

## 2. Run a GPU diagnostic

```bash
./rsi setup --tasks fastgs-rendering
./rsi prepare --tasks fastgs-training
python3 -B bench/tools/gaussian-splatting/train_fastgs.py --gpu 0
./rsi prepare --tasks fastgs-rendering
./rsi doctor --tasks fastgs-rendering --gpu 0
./rsi smoke fastgs-rendering --scene truck --gpu 0
./rsi develop fastgs-rendering --agent baseline --probe --gpu 0
```

The smoke test measures one scene. The offline baseline adapter then checks the request queue, source freeze, evaluation and response. Neither result is eligible for selection.

## 3. Reproduce a submission

Choose a fresh output directory. Omit `--from-agent` for an editable copy of the starting code. Each calibration covers five baseline seeds and resumes completed work. Rendering uses five timing measurements per seed and scene.

```bash
./rsi checkout fastgs-rendering --from-agent gpt-6.3-astra --out ./my-renderer
./rsi check fastgs-rendering --repo ./my-renderer
./rsi smoke fastgs-rendering --repo ./my-renderer --scene truck --gpu 0
./rsi calibrate --tasks fastgs-rendering --gpu 0
./rsi card fastgs-rendering --gpu 0
./rsi evaluate fastgs-rendering --repo ./my-renderer --split dev --gpu 0
./rsi evaluate fastgs-rendering --repo ./my-renderer --split replay --gpu 0
```

Dev uses seed 0. Replay runs seeds 1–3 on the development scenes. Test requires [independent local inputs](DATA.md#running-a-private-test). Recalibrate when checkpoints or devices change. The original hidden scenes stay private. Use the [archived measurements](../../results/gaussian-splatting/README.md) to verify historical results.

## 4. Run a coding agent

The runner creates or reuses the calibration automatically. The default `--split replay` checks the frozen submission on Dev scenes. To measure generalization, [prepare independent inputs](DATA.md#running-a-private-test) and use `--split test`.

This step invokes a real model and may incur charges. Configure the model ID and credentials using the [agent guide](AGENTS.md). Keep secrets outside the repository.

```bash
./rsi run --tasks fastgs-rendering --agent codex --model "$MODEL" \
  --pass-env CODEX_API_KEY --gpu 0 --split replay --out ./run-render
```

## Run the full track

Build the remaining runtime profiles and prepare the [additional inputs](DATA.md) for Scaffold-GS and DL3DV before importing all groups. Set `RSI_CHECKPOINTS` to the separate project checkpoint ZIP or its extracted directory. Review the [download plan](DATA.md#download-and-verify) before network access.

```bash
./rsi download --plan
./rsi download
./rsi download --verify-only
./rsi setup --tasks all
./rsi prepare --tasks all --plan
./rsi prepare --tasks all
./rsi doctor --tasks all --gpu 0
python3 -B bench/tools/gaussian-splatting/prepare_data.py --tasks all
./rsi run --tasks all --agent codex --model "$MODEL" \
  --pass-env CODEX_API_KEY --gpu 0 --split replay --out ./my-run
```

You can pass comma-separated task IDs instead of `all`. On one GPU the eight tasks run sequentially. The development budgets add up to 19 hours per agent, plus calibration and evaluation. The runner stores workspaces, receipts, nominations and final results separately. Missing nominations appear in `summary.json`. See [validation scope](VALIDATION.md).
