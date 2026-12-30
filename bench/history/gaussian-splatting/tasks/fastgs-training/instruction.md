# FastGS training

Static reconstruction · 3 h of development per agent · 2 hidden scenes

Start from the supplied COLMAP points and training views. Produce a FastGS PLY. The independent evaluator reloads the scene and renders the prescribed cameras. The time ratio covers building, loading, fitting and export, with shared staging and independent scoring excluded.

**Development data.** Room, Garden and Truck. The training and held-out counts are 272/39, 161/24 and 219/32.

Use the same method and default configuration on every scene and seed. The developer receives seed-0 feedback, including signed margins. Only a complete passing evaluation can nominate a source revision. The hidden evaluator uses the frozen nomination with seeds 1, 2 and 3.

## Archival record

The links below preserve the original development cards byte for byte. Earlier cards describe historical acceptance rules and container commands. Use the [results protocol](../../docs/PROTOCOL.md) for this leaderboard, including the three-sigma quality rule. Dev and hidden evaluator versions are tracked separately.

| Agent | Dev card | Nomination | Paired test data |
| --- | --- | --- | --- |
| GPT-6.2 Astra | [3d-rsi-v3.1](archive/2d339757d9e06bc4.txt) | run-0070 | [3d-rsi-v3.1](../../results/paired/fastgs-training/gpt-6.2-astra.json) |
| GPT-6.3 Astra | [3d-rsi-v3.1](archive/2d339757d9e06bc4.txt) | run-0101 | [3d-rsi-v3.1](../../results/paired/fastgs-training/gpt-6.3-astra.json) |
| GPT-6.2 Sol | [3d-rsi-v3.1](archive/2d339757d9e06bc4.txt) | run-0030 | [3d-rsi-v3.1](../../results/paired/fastgs-training/gpt-6.2-sol.json) |
| Gemini 4 Neon | [3d-rsi-v3.1](archive/2d339757d9e06bc4.txt) | run-0006 | [3d-rsi-v3.1](../../results/paired/fastgs-training/gemini-4-neon-xhigh.json) |
| DS 1214 | [3d-rsi-v3.1](archive/2d339757d9e06bc4.txt) | run-0019 | [3d-rsi-v3.1](../../results/paired/fastgs-training/deepseek-flash-1214.json) |
| LongCat 2.5 | [3d-rsi-v3.1](archive/2d339757d9e06bc4.txt) | run-0002 | [3d-rsi-v3.1](../../results/paired/fastgs-training/longcat-2.5.json) |
| Gemini Helium | [3d-rsi-v3.2](archive/4ecde2faaf9d7b8e.txt) | run-0010 | [3d-rsi-v3.1](../../results/paired/fastgs-training/gemini-helium-xhigh.json) |
| Kimi K3.2 Flash | [3d-rsi-v3.2](archive/4ecde2faaf9d7b8e.txt) | run-0013 | [3d-rsi-v3.1](../../results/paired/fastgs-training/kimi-k3.2-flash.json) |
| Gemini 4 Carbon | [3d-rsi-v3.2](archive/4ecde2faaf9d7b8e.txt) | run-0019 | [3d-rsi-v3.1](../../results/paired/fastgs-training/gemini-4-carbon-high.json) |
| GLM 5.4 | [3d-rsi-v3.2](archive/4ecde2faaf9d7b8e.txt) | run-0009 | [3d-rsi-v3.1](../../results/paired/fastgs-training/glm-5.4.json) |
| Qwen4-Max | [3d-rsi-v3.2](archive/ab2d2912dae5eda0.txt) | run-0004 | [3d-rsi-v3.1](../../results/paired/fastgs-training/qwen4-max.json) |
