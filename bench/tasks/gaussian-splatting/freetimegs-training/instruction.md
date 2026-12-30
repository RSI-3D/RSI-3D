# FreeTimeGS training

Dynamic reconstruction · 6 h of development per agent · 2 hidden scenes

Reconstruct the dynamic scene from the supplied initialization and training cameras. Export Gaussians and camera color parameters. The timed path includes export. For this release the hidden quality values use the mean training-camera correction on both sides.

**Development data.** Coffee Martini and Cut Roasted Beef. Evaluation uses 300 held-out frames per scene.

## Submission contract

Edit the ftgspp.train package. The evaluator runs it with config.toml and a result directory containing init.pt. Keep the output names gaussians.pt and color_correctors.pt. The judge renders camera 0 over 300 frames with mean training-camera color correction for both baseline and candidate. FTGS_BALANCED_SAMPLER and FTGS_TAIL_AVERAGE are enabled. Build time is included.

Use the common [development rules](../../../docs/gaussian-splatting/AGENT.md). The judge appends them to the prompt before launch.
