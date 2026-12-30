# FastGS rendering

Static rendering · 1 h of development per agent · 2 hidden scenes

Render frozen FastGS checkpoints. Reduce milliseconds per frame while preserving held-out RGB quality. Pose delivery, output checks and setup resource limits remain under evaluator control. Per-device reference timing uses five runs.

**Development data.** Room, Garden and Truck. Use the same FastGS training output on both sides.

## Submission contract

Render one RGB tensor per camera using the frozen Gaussian model. You may implement rsi_renderer.py with prepare(model, pipe, bg, mult) returning a callable that consumes one camera and returns an RGB tensor. Otherwise the driver calls gaussian_renderer.render_fastgs. /checkpoints/<scene>/model.ply holds the Dev input and /compiled includes the prebuilt renderer. Setup is limited to the smaller of 180 seconds and baseline plus 10 seconds, and the smaller of 20 GiB and baseline plus 2 GiB. Three fresh processes render shuffled views. All three must return identical RGB8 images. The median sweep determines milliseconds per frame.

Use the common [development rules](../../../docs/gaussian-splatting/AGENT.md). The judge appends them to the prompt before launch.
