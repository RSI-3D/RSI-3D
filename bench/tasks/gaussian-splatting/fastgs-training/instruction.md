# FastGS training

Static reconstruction · 3 h of development per agent · 2 hidden scenes

Start from the supplied COLMAP points and training views. Produce a FastGS PLY. The independent evaluator reloads the scene and renders the prescribed cameras. The time ratio covers building, loading, fitting and export, with shared staging and independent scoring excluded.

**Development data.** Room, Garden and Truck. The training and held-out counts are 272/39, 161/24 and 219/32.

## Submission contract

Edit the training pipeline and kernels under /work/src. Run train.py with the supplied flags. The scene mounted for training has already been filtered. The exported PLY must load in the frozen renderer. Do not replace the independent renderer. /compiled includes the baseline CUDA library and /baseline/commands.json lists the original commands. One-time build cost is divided equally across the scenes.

Use the common [development rules](../../../docs/gaussian-splatting/AGENT.md). The judge appends them to the prompt before launch.
