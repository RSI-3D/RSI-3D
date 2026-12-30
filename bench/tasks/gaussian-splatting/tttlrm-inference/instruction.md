# tttLRM inference

Feedforward reconstruction · 2 h of development per agent · 10 hidden scenes

Use the frozen tttLRM Full checkpoint to reconstruct from 16 posed views. Minimize host time from input delivery through receipt of the sealed FP32 Gaussian buffer. Serialization, process teardown and independent quality checks follow this interval.

**Development data.** 15 DL3DV development scenes with 679 target images.

## Submission contract

Only model.py is editable. Keep the tttLRM constructor and reconstruct interface, with CUDA tensors in the original layout. The judge loads the supplied weights, warms up with synthetic inputs and enforces the sealed FP32 output protocol. Keep reconstruction parameters on the assigned GPU during inference. Worker host memory is capped at 8 GiB with no swap and a 512 MiB locked-memory limit. Use /baseline/upstream and /checkpoints/dl3dv_full.pt to inspect the reference.

Use the common [development rules](../../../docs/gaussian-splatting/AGENT.md). The judge appends them to the prompt before launch.
