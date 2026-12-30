# FreeTimeGS training

Dynamic reconstruction · 6 h of development per agent · 2 hidden scenes

Reconstruct the dynamic scene from the supplied initialization and training cameras. Export Gaussians and camera color parameters. The timed path includes export. For this release the hidden quality values use the mean training-camera correction on both sides. This overrides earlier color conventions in the archived cards.

**Development data.** Coffee Martini and Cut Roasted Beef. Evaluation uses 300 held-out frames per scene.

Use the same method and default configuration on every scene and seed. The developer receives seed-0 feedback, including signed margins. Only a complete passing evaluation can nominate a source revision. The hidden evaluator uses the frozen nomination with seeds 1, 2 and 3.

## Archival record

The links below preserve the original development cards byte for byte. Earlier cards describe historical acceptance rules and container commands. Use the [results protocol](../../docs/PROTOCOL.md) for this leaderboard, including the three-sigma quality rule. Dev and hidden evaluator versions are tracked separately.

| Agent | Dev card | Nomination | Paired test data |
| --- | --- | --- | --- |
| GPT-6.2 Astra | [3d-rsi-v3.1](archive/ae7ef931e89eb860.txt) | run-0033 | [3d-rsi-v3.2](../../results/paired/freetimegs-training/gpt-6.2-astra.json) |
| GPT-6.3 Astra | [3d-rsi-v3.1](archive/ae7ef931e89eb860.txt) | run-0090 | [3d-rsi-v3.2](../../results/paired/freetimegs-training/gpt-6.3-astra.json) |
| GPT-6.2 Sol | [3d-rsi-v3.1](archive/ae7ef931e89eb860.txt) | run-0025 | [3d-rsi-v3.2](../../results/paired/freetimegs-training/gpt-6.2-sol.json) |
| Gemini 4 Neon | [3d-rsi-v3.1](archive/ae7ef931e89eb860.txt) | run-0002 | [3d-rsi-v3.2](../../results/paired/freetimegs-training/gemini-4-neon-xhigh.json) |
| DS 1214 | [3d-rsi-v3.1](archive/ae7ef931e89eb860.txt) | run-0009 | [3d-rsi-v3.2](../../results/paired/freetimegs-training/deepseek-flash-1214.json) |
| LongCat 2.5 | [3d-rsi-v3.1](archive/ae7ef931e89eb860.txt) | run-0004 | [3d-rsi-v3.2](../../results/paired/freetimegs-training/longcat-2.5.json) |
| Gemini Helium | [3d-rsi-v3.2](archive/dee51324bf0f4021.txt) | run-0010 | [3d-rsi-v3.2](../../results/paired/freetimegs-training/gemini-helium-xhigh.json) |
| Kimi K3.2 Flash | [3d-rsi-v3.2](archive/dee51324bf0f4021.txt) | run-0005 | [3d-rsi-v3.2](../../results/paired/freetimegs-training/kimi-k3.2-flash.json) |
| Gemini 4 Carbon | [3d-rsi-v3.2](archive/dee51324bf0f4021.txt) | run-0002 | [3d-rsi-v3.2](../../results/paired/freetimegs-training/gemini-4-carbon-high.json) |
| GLM 5.4 | [3d-rsi-v3.2](archive/dee51324bf0f4021.txt) | run-0004 | [3d-rsi-v3.2](../../results/paired/freetimegs-training/glm-5.4.json) |
| Qwen4-Max | [3d-rsi-v3.2](archive/e3300b8ada21511b.txt) | run-0006 | [3d-rsi-v3.2](../../results/paired/freetimegs-training/qwen4-max.json) |
