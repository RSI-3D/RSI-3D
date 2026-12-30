# From a FastGS submission to Agentic GS

[RSI-3D](../../../README.md) · [中文](README.zh-CN.md) · [Run the code](../README.md#quickstart) · [Methods and clocks](../docs/PROTOCOL.md)

**Can agents use earlier experiments to make a better trainer?** The [benchmark](../../../bench/README.md) asks whether a frozen change transfers to new scenes. This follow-up asks what happens when agents can read other runs and revise the algorithm under new constraints.

## 1. Start with a measured change

All five conditions started from GPT-6.3 Astra’s [selected FastGS submission](../../../bench/history/gaussian-splatting/solutions/fastgs-training/gpt-6.3-astra/README.md). That submission averaged 15.182× training speedup on the benchmark’s unseen scenes. [Its 101 development requests](benchmark-dev.csv) and [hidden result](benchmark.csv) match the original benchmark records. From the top of the repository, restore the starting code with

```bash
./rsi checkout fastgs-training --from-agent gpt-6.3-astra --out ./candidate
```

## 2. Vary the available research history

We held the initial code, model and one-second target fixed. Each research condition ran once with GPT-6.3 Astra at maximum reasoning effort, public search, one RTX 4090 and a six-hour budget. Selection used the composite score. Values below are mean PSNR for the selected revision.

| Group | Earlier work available | PSNR |
| --- | --- | ---: |
| A | No archive | 27.451 dB |
| B | One model, 524 records | 27.227 dB |
| C | Five models, 76 selected submissions | **27.835 dB** |
| D | Five models, 2,041 records | 27.429 dB |
| E | One model, 12 selected submissions, follow-up control | 27.302 dB |

Group C gained 0.384 dB over A. D trailed A by 0.022 dB. This single run per condition motivates testing how agents select useful evidence. It cannot establish a general advantage for curated archives. [The archive index](archive-C.csv) covers earlier research tasks beyond the current eight. It records identifiers only. [Experiment log](experiments.csv) · [Per-scene results](scenes.csv) · [Calibration](calibration.csv)

## 3. Agentic GS Fast under three time limits

Three branches started from the selected group C implementation. They shared code and records after two and four hours. The [filter handoffs](filter-handoffs.csv) show how later branches retested an earlier change. Repeated fits with fixed code measure training variability. Each research run still has one observation.

| Budget | Selected code | Mean fitting time | PSNR |
| ---: | --- | ---: | ---: |
| 0.5 s | [Code](../variants/0.5s/rsi_model.py) | 0.453 s | 28.576 dB |
| 1 s | [Code](../variants/1s/rsi_model.py) | 0.876 s | 29.125 dB |
| 10 s | [Code](../variants/10s/rsi_model.py) | 9.734 s | 29.466 dB |

The same 13 scenes were available throughout development. Evaluation used seed 0 and 378 held-out views. The fitting clock starts with GPU inputs ready and ends with synchronized delivery. Loading, camera estimation and shared initialization are excluded.

[Start and finish](final-rsi.csv) · [By scene](final-rsi-scenes.csv) · [Time control](time-control.csv) · [Storage allocation](allocation-control.csv) · [Reconstruction replay](training-scenes.csv) · [Comparison data](performance.csv)

## 4. Agentic GS Light under a file size limit

[Agentic GS Light](../variants/light/) uses **Solo17** (`S17`), the winning submission from a 24-hour solo run on one RTX 4090. Development began with the [Fast 1 s code](../variants/1s/) from trial 20012. Each scene is fitted once. Staged pruning and refinement reduce the model size, with separate precision settings for geometry and appearance. Each of the 11 files decodes independently. The 13-scene means were 1.951 MB and 28.700 dB at the 2 MB target, and 7.814 MB and 29.263 dB at the 8 MB target. Earlier approaches are retained for comparison.

[Development](compression-development.csv) · [Research arms](compression-arms.csv) · [By scene](compression-scenes.csv) · [Final measurements](../reference/compression.csv) · [Fresh runs and replay](../docs/VALIDATION.md)
