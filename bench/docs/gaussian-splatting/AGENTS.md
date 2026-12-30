# Agent adapters

Run these examples from the repository root. See [resource acquisition](DATA.md) before launching a client.

The broker is independent of model choice. It mounts a training-only workspace, starts a CLI or script and evaluates source snapshots on request. The instructions seen by a live client combine the task card, [shared rules](AGENT.md), the actual time budget and the available Dev scene IDs.

For [custom 3D tasks](../../custom/README.md), use the same clients and submission loop with [your own code and evaluator](../../custom/README.md#bring-your-own-algorithm). The [Agentic GS](../../custom/README.md#agentic-gs) and [tttLRM](../../custom/README.md#tttlrm) examples cover optimization-based and feedforward reconstruction. Local results stay separate from the official track.

## Offline checks

```bash
./rsi develop fastgs-rendering --agent baseline --gpu 0 --probe
./rsi develop fastgs-rendering --agent baseline --gpu 0
```

The first checks one diagnostic. The second submits the unmodified baseline for a full Dev evaluation and may trigger reference calibration. Neither invokes a language model. A diagnostic never nominates a revision.

## Live clients

Check a standalone executable without credentials, network access or a model request.

```bash
python3 -B bench/tools/gaussian-splatting/check_agent.py codex
python3 -B bench/tools/gaussian-splatting/check_agent.py agy
```

Install a standalone Linux executable on the host or select it with `--binary /path/to/executable`. The adapter mounts only the resolved executable. A package-manager wrapper that depends on adjacent files may require a custom script or a standalone build. Choose a model ID and effort level supported by the installed client and account.

```bash
# An API key must already be present in the launching shell.
./rsi develop fastgs-training --agent codex --model "$MODEL" \
    --effort high --pass-env CODEX_API_KEY --gpu 0 --out codex-dev

# Use a separate HOME directory provisioned for the CLI, with a dedicated login.
./rsi run --tasks fastgs-rendering,scaffold-rendering --agent agy \
    --model "$MODEL" --effort high --profile "$AGENT_HOME" \
    --gpu 0 --split replay --out agy-local
```

The broker runs Codex in noninteractive JSON mode inside the outer Bubblewrap sandbox. Its inner execution policy allows commands in that workspace. The Antigravity adapter uses print mode and stream JSON. Client authentication, account quota and CLI compatibility remain local responsibilities. Pass environment variable **names** with repeated `--pass-env` options. The parent home is never mounted automatically. Use a separate empty or pre-authenticated CLI home for each run. A writable profile is shared with the editor. Keep unrelated credentials and prior research traces out of it. The agent can read the credentials you provide.

Model and script adapters share the host network by default. Use `--offline` for a local script that needs no network. The judge starts offline evaluation workers and excludes the editor's credential variables. Keep agent logs, profiles and work directories private.

## Bring another agent

```bash
./rsi develop fastgs-rendering --agent script --script bench/agents/gaussian-splatting/example.sh --offline --gpu 0
```

The entry point is a single shell script run by Bash inside /work. The script can read RSI_PROMPT, RSI_DEV_TASK, RSI_BUDGET_SECONDS, RSI_MODEL and RSI_EFFORT. Its stdout and stderr are recorded in agent.jsonl. It can run the source checker or submit code as many times as the remaining budget permits.

| Path in editor | Access | Contents |
| --- | --- | --- |
| /work/src | Read and write | Editable source overlay |
| /baseline | Read | Supplied method and protected files |
| /dev-data | Read | Training images, filtered COLMAP tracks, masked video or posed input views |
| /checkpoints | Read when present | Fixed scene or model checkpoints |
| /tools/TASK.md | Read | Task, rules and local Dev baseline tables |
| /work/DEV_BUDGET.json | Read | Start, deadline and budget in seconds |
| /tools/check_submission.py | Run | Fast file and syntax validation |
| /tools/request.py | Run | One synchronous diagnostic or full Dev request |
| /responses | Read | JSON receipts, indexed by request ID |
| /cache | Read and write | Local scratch and extension cache |

The broker freezes each accepted request. Wait for the source hash and `snapshot_ready` or a terminal reply before editing again. Wait for completion before using the GPU. Each scored reply includes `paired_baseline`, `measurements`, `scene_objectives`, `margins` and structured `failed_constraints`. The `performance` summary and `three_seed_preview` are diagnostic only. See [the protocol](PROTOCOL.md#what-the-agent-sees).

## Outputs

An experiment records run.json, agent.jsonl, TASK.md, trials/, responses/ and, when eligible, best.json and nomination/. The highest qualifying full Dev score wins, with the earlier revision winning ties. A task that never qualifies returns an error. The batch command continues with other tasks.

The `run` command evaluates the frozen nomination on Dev scenes by default. Pass `--split test` with independent inputs for an unseen-scene evaluation. Read TASK/dev, TASK/final/result.json and the batch summary.json. A batch score requires a result for every requested task. A failed quality gate may still have a measured objective. Execution failures have none. Usage is summed from supported structured events when supplied by the client. Missing usage is recorded as unreported.

To resume evaluation after a technical failure, run `./rsi evaluate TASK --repo PATH/TO/nomination --split replay --gpu 0` with a fresh output directory. Completed calibration measurements are reused. A new development invocation creates a fresh experiment.
