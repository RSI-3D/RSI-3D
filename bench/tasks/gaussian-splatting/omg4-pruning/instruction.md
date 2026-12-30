# OMG4 pruning

Dynamic model pruning · 2 h of development per agent · 2 hidden scenes

Rank and prune the supplied dynamic Gaussians, refine and export the recovered model. The evaluator counts reloaded Gaussians and checks 300 held-out frames per scene. The wall-time cap is 1.20 times the reference per scene.

**Development data.** Coffee Martini and Cut Roasted Beef. Retain a native recovered model.

## Submission contract

Edit gradients.py and native_recovery.py. The first stage computes importance statistics. The second prunes and refines the native model. Export scores.pt and native_recovered.pt in the assigned scene directory under FTGS_RUN_DIR. Preserve the saved tensor layout. The judge reloads the result and measures the number of remaining Gaussians. Both stages and any build count toward the time cap.

Use the common [development rules](../../../docs/gaussian-splatting/AGENT.md). The judge appends them to the prompt before launch.
