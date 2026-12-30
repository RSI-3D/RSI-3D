# tttLRM memory optimization

Peak memory · 2 h of development per agent · 10 hidden scenes

## Objective

Minimize the worst peak across the 15 complete 16-view Dev reconstructions. Warm-up uses fixed synthetic images, poses and intrinsics. The host starts the clock before releasing real inputs and stops when it has received the complete, sealed FP32 Gaussian buffer. Input loading, reconstruction, synchronization and the transfer to host memory count. Disk persistence, process teardown and judging follow the timed interval. Return floating-point CUDA tensors in the original layout. The host samples NVML from process launch through exit. A separate process verifies quality.

## Development

Develop with seed 0 on the fixed 15 DL3DV scenes and their 679 target images. The `all` row weights scenes equally. Each scene must also stay within 0.30 dB of its own reference PSNR.

Take the reference worst peak divided by the candidate worst peak. Every scene ratio must be at least 0.95. Each scene must finish within 1.25 times its paired baseline latency.

Keep reconstruction model parameters on the GPU throughout the forward pass. CPU offload must stay within the worker memory budget.

The worker process tree has an 8 GiB cgroup memory limit, no swap and a 512 MiB per-process memlock limit. The host checks sampled aggregate VmLck and VmPin against 512 MiB, reports host and GPU peaks, and limits setup to 180 seconds. Shared pages can make summed RSS exceed the cgroup charge.

## Submission contract

Only `model.py` is editable. Keep the `tttLRM` constructor and `reconstruct` interface. Use the frozen Full checkpoint at `/checkpoints/dl3dv_full.pt`.

<!-- dev-reference -->

The [shared rules](../../../docs/gaussian-splatting/AGENT.md) apply to this task.

## Previous Dev measurements · RTX 4090

These figures come from earlier runs. Live evaluations use the paired baseline for the assigned GPU.

### Seed-0 Dev reference measurements

```text
scene views seconds peak_GiB gaussians psnr ssim lpips
26fd23358fa11fff0fb3180ef0b65591b486e20dcf753ce4a7aae49a37e370c7 40 5.67356121 17.97070312 3787161 26.33904419 0.80665916 0.18730469
2991a75d1f0fb2b7a891d424fc2459bb954b61599b52e74a056a7acfb2998b77 46 5.66613463 17.97070312 3787161 21.06212869 0.70227232 0.29420007
2beaca318994c25409dcbb6d0bdd96c3620f2f18aec44ea3f20edd302f18ca78 46 5.62928127 17.97070312 3787161 23.59129958 0.78399667 0.22742230
35317e621976e87f0c143e66fc61fb8cddb4ff134304da7a00e32ac1983105b4 48 5.60515389 17.97070312 3787161 22.47173071 0.71846645 0.27622477
5c3af581028068a3c402c7cbe16ecf9471ddf2897c34ab634b7b1b6cf81aba00 39 5.61536047 17.97070312 3787161 26.89190043 0.88003060 0.14441857
669c36225b273e22ce08364f166dce910b708d7abd89e58463a15d2790b534d5 50 5.60611224 17.97070312 3787161 21.85807438 0.77482734 0.26005859
66fd66cbed40a2d11ecd17ae6d6d60cd60d476616864ecdd351fe69e644f30a1 51 5.61191936 17.97070312 3787161 24.09547798 0.85860804 0.24144072
75fbbe467353cfdeb93bc1872144855576797be83a0c71c51155ee6b355d6d5e 45 5.59816528 17.97070312 3787161 23.69998771 0.79003454 0.22838542
b5faa2a8ce980030125717352086bf9ec16c5d994bae3b3a732da3eb67cf4fa8 46 5.59887797 17.97070312 3787161 25.14984355 0.77819763 0.29315982
cc08c0bdc34ddd2867705d0b17a86ec2a9d7c7926ce99070ed1fdc66a812de07 41 5.61711324 17.97070312 3787161 26.85621178 0.86772781 0.16275248
ceb252f5d4419510655cf9ed7afbf3e8e688825f798d80414c7715dc8ace153a 47 5.61515634 17.97070312 3787161 25.41219115 0.85585316 0.19387882
d8de66037bd03dd0d39d54f9978bac3318d912e30e22c21e1ada82a98ed48c53 45 5.60214251 17.97070312 3787161 20.73286398 0.65894893 0.34926215
d904ae2998f775e4cb1dafe542b8df9706195c1983c4b2d5b2b5c71dcc75570a 51 5.77874886 17.97070312 3787161 19.82579721 0.66460059 0.35397518
ed16328235c610f15405ff08711eaf15d88a0503884f3a9ccb5a0ee69cb4acb5 45 5.61627279 17.97070312 3787161 21.57756157 0.59484950 0.33170573
f477ffc4b398bed8e0d921f0fba9825ca63f317381c535c84be23be991ae1d7a 39 5.67408555 17.97070312 3787161 25.87109179 0.87592857 0.25142728
```

### Dev quality over baseline seeds 0–4 (mean ± sample SD)

```text
scene  PSNR (dB)  SSIM  LPIPS
all  23.695818 ± 0.000103  0.774074 ± 0.000004  0.253044 ± 0.000029
```
