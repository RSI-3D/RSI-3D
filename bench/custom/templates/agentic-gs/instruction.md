# Improve Agentic GS Fast at {{PROFILE}}

Start from the released Agentic GS Fast {{PROFILE}} trainer. Improve novel-view quality while meeting the fitting deadline on every development scene. Keep one general trainer and renderer. The clock starts after shared input preparation and includes delivery. The five-metric objective rewards higher PSNR, SSIM and FPS, lower LPIPS and fewer Gaussians. See `/support/benchmark.py` for the exact calculation. All three render sweeps must match.

You may change the implementation in `/work/src`, including its CUDA kernels and renderer. Keep the model delivery API. Inputs in `/dev-data` include development evaluation views. Use only training cameras and their RGB during fitting. Do not use target values, scene-specific presets or previous model files. The evaluator compiles the submitted snapshot in a clean workspace. Test a scene first, then request a full evaluation.
