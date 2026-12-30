# Accelerate feedforward 3D reconstruction

Improve tttLRM Full inference from 16 posed images. Keep the checkpoint and the `tttLRM` constructor and `reconstruct` interface. Edit only `/work/src/model.py`. Use one implementation across scenes. Preserve GPU execution and the sealed FP32 Gaussian output.

Time runs from input delivery through receipt of the output buffer by the host. Loading model weights, warm-up, output serialization, process teardown and independent quality evaluation are outside this interval. Each comparison uses the same scene and seed. A nonnegative margin meets the limit. LPIPS increases indicate degradation.

Inspect `/baseline/upstream`, `/checkpoints/dl3dv_full.pt` and the input views in `/dev-data`. Look for repeated computation, unnecessary materialization or expensive kernels. Test one change at a time. Report both improvements and regressions. Keep target views, scoring, measurement and scene identification outside the model.
