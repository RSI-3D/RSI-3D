## RSI-3D Bench v1 · Gaussian Splatting Track

Improve the supplied method under the stated time budget on one RTX 4090. Identify a bottleneck, test hypotheses and keep the best measured improvement. Read the task-specific contract first.

- Edit /work/src. /baseline is the frozen reference. /dev-data/<scene> contains only training data or posed inputs. Scratch files and logs belong outside src.
- Use one general method with one default configuration. You may adapt to observations, geometry, gradient statistics or resource use. Do not branch on scene identity, paths, camera counts or resolution fingerprints. Never hard-code outputs, change the judge or carry state across trials.
- Keep the original output interface. Submit source only. Optional build.py for a directory task runs once per seed in /source with a 180-second timeout. Write compiled files there. Each scene has a fresh cache. The evaluator is offline.
- For a local CUDA timing probe, define step() in a script outside src and run python /tools/microbench.py /work/probe.py. The helper takes the same physical GPU lock as the judge.
- Run python /tools/check_submission.py for a quick file check. Run python /tools/request.py SCENE for a diagnostic, then python /tools/request.py for a full Dev submission. Wait for a response before editing again. Release GPU memory held by local probes first. All development, builds, debugging and judging consume the budget.
- Use signed margins in the reply. Negative margins indicate failed constraints. Only a complete passing seed-0 Dev evaluation can be nominated. The broker retains the highest qualifying score. There is no request count limit.
- Dev quality tolerance is the larger of one baseline sample standard deviation over five seeds and 0.05 dB PSNR, 0.001 SSIM or 0.002 LPIPS. Apply it per scene, or over scene means for tttLRM with a 0.30 dB per-scene PSNR guard. Outside quality and rendering tasks, each scene must reach 0.95 times baseline performance.
- The final evaluation freezes one revision for seeds 1, 2 and 3. Independent tests use unseen scenes. The local replay uses Dev scenes. Neither returns feedback during development. Keep a brief account of the changes and the final full Dev receipt in /work/REPORT.md.
