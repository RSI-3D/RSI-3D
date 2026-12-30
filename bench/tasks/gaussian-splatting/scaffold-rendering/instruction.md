# Scaffold rendering

Neural rendering · 1 h of development per agent · 2 hidden scenes

Render the assigned Scaffold-GS checkpoints. Reduce GPU milliseconds per frame while preserving held-out RGB quality. The evaluator controls camera delivery and output checks. The paired per-device reference uses five timing runs.

**Development data.** Room, Garden and Truck. Keep the frozen scene representation.

## Submission contract

Edit gaussian_renderer/ and submodules/. The driver loads the frozen scene and MLPs in /checkpoints/<scene>. It calls gaussian_renderer.prepare(model, pipe, bg) when supplied, or prefilter_voxel and render. Return an RGB tensor for each camera. Three independent GPU sweeps must agree pixel for pixel. The median sweep sets milliseconds per frame. Setup may add up to 10 seconds and 2 GiB relative to the paired reference, capped at 180 seconds and 20 GiB.

Use the common [development rules](../../../docs/gaussian-splatting/AGENT.md). The judge appends them to the prompt before launch.
