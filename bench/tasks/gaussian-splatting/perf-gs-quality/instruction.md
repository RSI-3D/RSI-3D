# PERF-GS quality

Quality within a time budget · 2 h of development per agent · 2 hidden scenes

Improve PSNR relative to Balanced. Measure the signed candidate minus reference difference in dB. Each scene has a separate time cap.

**Development data.** Room, Garden and Truck. The implementation uses Vulkan and Slang.

## Submission contract

Edit src/ and shaders/. Train with the Balanced preset and export a valid PLY. A frozen native renderer measures PSNR. Maximize mean gain in dB. Each scene must finish within baseline time plus the larger of one sample standard deviation and 5% of baseline time. Host timing includes candidate-specific setup, training and export. Shared input staging is excluded. Final evaluation uses the median of three fits, expanded to five if unstable.

Use the common [development rules](../../../docs/gaussian-splatting/AGENT.md). The judge appends them to the prompt before launch.
