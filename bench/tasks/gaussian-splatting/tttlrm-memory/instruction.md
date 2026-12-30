# tttLRM memory

Peak memory · 2 h of development per agent · 10 hidden scenes

Use the frozen tttLRM Full checkpoint and reduce peak device memory while reconstructing from 16 posed views. Each seed compares the highest baseline peak with the highest candidate peak across scenes. Check time on each scene independently.

**Development data.** 15 DL3DV development scenes with 679 target images.

## Submission contract

Only model.py is editable. Return the original CUDA tensor layout from reconstruct. Keep the tttLRM constructor and use /checkpoints/dl3dv_full.pt. The judge samples GPU allocations from launch through exit and also records the framework peak. Host memory is capped at 8 GiB with no swap and a 512 MiB locked-memory limit. Each scene must stay within 1.25 times the paired reference time. Minimize the maximum device peak over the complete scene set.

Use the common [development rules](../../../docs/gaussian-splatting/AGENT.md). The judge appends them to the prompt before launch.
