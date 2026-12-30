# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Fused zero-autograd CUDA training engine with async disk/H2D prefetching."""

from dataclasses import asdict
import hashlib
import json
import logging
import math
import os
import random
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity
from tqdm import tqdm
from diff_gaussian_rasterization_fastgs import _C as fastgs_C

from ftgspp.data.utils import MultiViewData
from ftgspp.models import ColorCorrectors, Gaussians
from ftgspp.models.fast_rgb import camera_settings
from ftgspp.train.build import load_extension
from ftgspp.train.optim import LRSchedulerCollection, OptimizerCollection
from ftgspp.train.phases import PhaseSamples
from ftgspp.train.relocation import relocate, relocation_binoms
from ftgspp.train.state import TrainState


class FastLpipsEngine:
    """Zero-autograd FP16 Tensor-Core AlexNet LPIPS with deterministic GEMM+Col2Im backward."""

    LOSS_SCALE = 1024.0

    def __init__(self, H: int, W: int, ext):
        self.H = H
        self.W = W
        self.ext = ext

        tm = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
        alex = tm.net
        shift = alex.scaling_layer.shift.detach().float().view(3).cuda()
        scale = alex.scaling_layer.scale.detach().float().view(3).cuda()
        self.lp_mul = (2.0 / scale).contiguous()
        self.lp_add = (-(1.0 + shift) / scale).contiguous()

        self.lin_ws = [
            lin.model[1].weight.detach().float().cuda().contiguous().view(-1)
            for lin in (alex.lin0, alex.lin1, alex.lin2, alex.lin3, alex.lin4)
        ]

        convs = (
            alex.net.slice1[0],
            alex.net.slice2[1],
            alex.net.slice3[1],
            alex.net.slice4[0],
            alex.net.slice5[0],
        )
        self.ws = [c.weight.detach().half().cuda().contiguous() for c in convs]
        self.bs = [c.bias.detach().half().cuda().contiguous() for c in convs]
        self.w_cols = [w.reshape(w.shape[0], -1).T.contiguous() for w in self.ws]
        del tm, alex

        H1, W1 = (H + 4 - 11) // 4 + 1, (W + 4 - 11) // 4 + 1
        H2, W2 = (H1 - 3) // 2 + 1, (W1 - 3) // 2 + 1
        H3, W3 = (H2 - 3) // 2 + 1, (W2 - 3) // 2 + 1
        self.shapes = ((H1, W1), (H2, W2), (H3, W3))

        self.lpips_in = torch.empty((2, 3, H, W), dtype=torch.float16, device="cuda")
        self.head_grads = [
            torch.empty((64, H1 * W1), dtype=torch.float16, device="cuda"),
            torch.empty((192, H2 * W2), dtype=torch.float16, device="cuda"),
            torch.empty((384, H3 * W3), dtype=torch.float16, device="cuda"),
            torch.empty((256, H3 * W3), dtype=torch.float16, device="cuda"),
            torch.empty((256, H3 * W3), dtype=torch.float16, device="cuda"),
        ]
        self.dz1 = torch.empty((64, H1 * W1), dtype=torch.float16, device="cuda")
        self.dz2 = torch.empty((192, H2 * W2), dtype=torch.float16, device="cuda")
        self.dz3 = torch.empty((384, H3 * W3), dtype=torch.float16, device="cuda")
        self.dz4 = torch.empty((256, H3 * W3), dtype=torch.float16, device="cuda")
        self.dz5 = torch.empty((256, H3 * W3), dtype=torch.float16, device="cuda")
        self.dpool1 = torch.empty((64, H2 * W2), dtype=torch.float16, device="cuda")
        self.dpool2 = torch.empty((192, H3 * W3), dtype=torch.float16, device="cuda")

        self.patches1 = torch.empty((363, H1 * W1), dtype=torch.float16, device="cuda")
        self.patches2 = torch.empty((1600, H2 * W2), dtype=torch.float16, device="cuda")
        self.patches3 = torch.empty((1728, H3 * W3), dtype=torch.float16, device="cuda")
        self.patches4 = torch.empty((3456, H3 * W3), dtype=torch.float16, device="cuda")
        self.patches5 = torch.empty((2304, H3 * W3), dtype=torch.float16, device="cuda")
        self.loss_acc = torch.zeros(1, dtype=torch.float32, device="cuda")

    def forward_backward(
        self,
        weight: float,
        need_loss: bool,
        pred_chw: torch.Tensor,
        dL_dpred_chw: torch.Tensor,
        stream: int,
    ):
        ext = self.ext
        (H1, W1), (H2, W2), (H3, W3) = self.shapes
        ws, bs, w_cols = self.ws, self.bs, self.w_cols

        if need_loss:
            self.loss_acc.zero_()
            loss_ptr = self.loss_acc.data_ptr()
        else:
            loss_ptr = 0

        y1 = F.relu(F.conv2d(self.lpips_in, ws[0], bs[0], stride=4, padding=2), inplace=True)
        p1, idx1 = F.max_pool2d(y1, 3, 2, return_indices=True)
        y2 = F.relu(F.conv2d(p1, ws[1], bs[1], stride=1, padding=2), inplace=True)
        p2, idx2 = F.max_pool2d(y2, 3, 2, return_indices=True)
        y3 = F.relu(F.conv2d(p2, ws[2], bs[2], stride=1, padding=1), inplace=True)
        y4 = F.relu(F.conv2d(y3, ws[3], bs[3], stride=1, padding=1), inplace=True)
        y5 = F.relu(F.conv2d(y4, ws[4], bs[4], stride=1, padding=1), inplace=True)

        for yb, lw, hg in zip((y1, y2, y3, y4, y5), self.lin_ws, self.head_grads):
            ext.lpips_head_layer(
                yb.shape[1],
                yb.shape[2] * yb.shape[3],
                weight,
                self.LOSS_SCALE,
                int(need_loss),
                yb[0].data_ptr(),
                yb[1].data_ptr(),
                lw.data_ptr(),
                hg.data_ptr(),
                loss_ptr,
                stream,
            )

        ext.lpips_relu_only(
            256 * H3 * W3, y5[0].data_ptr(), self.head_grads[4].data_ptr(), self.dz5.data_ptr(), stream
        )
        torch.mm(w_cols[4], self.dz5, out=self.patches5)
        ext.lpips_col2im_s1(
            1, 256, H3, W3, 1,
            self.patches5.data_ptr(), y4[0].data_ptr(), self.head_grads[3].data_ptr(), self.dz4.data_ptr(), stream,
        )

        torch.mm(w_cols[3], self.dz4, out=self.patches4)
        ext.lpips_col2im_s1(
            1, 384, H3, W3, 1,
            self.patches4.data_ptr(), y3[0].data_ptr(), self.head_grads[2].data_ptr(), self.dz3.data_ptr(), stream,
        )

        torch.mm(w_cols[2], self.dz3, out=self.patches3)
        ext.lpips_col2im_s1(
            1, 192, H3, W3, 0, self.patches3.data_ptr(), 0, 0, self.dpool2.data_ptr(), stream
        )
        ext.lpips_maxpool_bwd(
            192, H2, W2, H3, W3,
            self.dpool2.data_ptr(), idx2[0].data_ptr(), y2[0].data_ptr(),
            self.head_grads[1].data_ptr(), self.dz2.data_ptr(), stream,
        )

        torch.mm(w_cols[1], self.dz2, out=self.patches2)
        ext.lpips_col2im_s1(
            2, 64, H2, W2, 0, self.patches2.data_ptr(), 0, 0, self.dpool1.data_ptr(), stream
        )
        ext.lpips_maxpool_bwd(
            64, H1, W1, H2, W2,
            self.dpool1.data_ptr(), idx1[0].data_ptr(), y1[0].data_ptr(),
            self.head_grads[0].data_ptr(), self.dz1.data_ptr(), stream,
        )

        torch.mm(w_cols[0], self.dz1, out=self.patches1)
        ext.lpips_conv1_col2im(
            self.H, self.W, H1, W1, 1.0 / self.LOSS_SCALE,
            self.patches1.data_ptr(), pred_chw.data_ptr(),
            self.lp_mul.data_ptr(), dL_dpred_chw.data_ptr(), stream,
        )


def run_fast_train(
    *,
    gs: Gaussians,
    color_correctors: ColorCorrectors | None,
    train_set: MultiViewData,
    dataset: MultiViewData,
    optimizers: OptimizerCollection,
    schedulers: LRSchedulerCollection,
    iterations: int,
    start_iteration: int,
    relocation: bool,
    relocation_start: int,
    relocation_every: int,
    relocation_stop: int,
    relocation_opacity_threshold: float,
    relocation_mode: str,
    relocation_score_mode: str,
    relocation_score_mode_start: int,
    color_correction_start: int,
    loss_weights: Mapping[str, float],
    sh_degree_schedule: bool,
    lr_schedules: Mapping[str, float],
    schedule_iterations: int,
    run_path: Path,
    logger: logging.Logger,
    deadline,
    publication,
    variant: str,
) -> Gaussians:
    ext = load_extension()
    stream_obj = torch.cuda.current_stream()
    stream = stream_obj.cuda_stream

    N = len(gs)
    M_full = gs.sh_n.shape[1]
    H, W = train_set.height, train_set.width
    HW = H * W
    image_shape = (H, W)
    max_duration = float(gs.max_duration)
    inf_duration = int(math.isinf(max_duration))

    # Eagerly initialize Adam state buffers inside `optimizers` so relocation & state stay unified
    param_names_9 = (
        "means",
        "scales",
        "quats",
        "opacities",
        "sh_0",
        "times",
        "durations",
        "velocity_model",
        "marginal_gates",
    )
    opt_dict = optimizers.asdict()
    adam_m: dict[str, torch.Tensor] = {}
    adam_v: dict[str, torch.Tensor] = {}
    grad_bufs: dict[str, torch.Tensor] = {}
    lrs: dict[str, float] = {}
    dummy_zero = torch.zeros(1, dtype=torch.float32, device="cuda")

    for name in (*param_names_9, "sh_n"):
        param = getattr(gs, name)
        grad_bufs[name] = torch.zeros_like(param)
        if name in opt_dict:
            opt = opt_dict[name]
            st = opt.state[param]
            if len(st) == 0:
                st["step"] = torch.tensor(0.0, dtype=torch.float32)
                st["exp_avg"] = torch.zeros_like(param)
                st["exp_avg_sq"] = torch.zeros_like(param)
            adam_m[name] = st["exp_avg"]
            adam_v[name] = st["exp_avg_sq"]
            lrs[name] = float(opt.param_groups[0]["lr"])
        else:
            adam_m[name] = dummy_zero
            adam_v[name] = dummy_zero
            lrs[name] = 0.0

    lr_gammas = {
        name: float(sched ** (1.0 / schedule_iterations))
        for name, sched in lr_schedules.items()
        if name in opt_dict
    }
    gates_req_grad = int("marginal_gates" in opt_dict and gs.marginal_gates.requires_grad)
    vel_req_grad = int("velocity_model" in opt_dict and gs.velocity_model.requires_grad)

    # Color correctors flat GPU representation
    has_cc = color_correctors is not None
    cc_req_grad = has_cc and ("color_correctors" in opt_dict)
    num_all_cams = len(color_correctors) if has_cc else 0
    if has_cc:
        assert color_correctors is not None
        cc_rows = [
            torch.cat([c.mat.detach().reshape(9), c.vec.detach().reshape(3)])
            for c in color_correctors._correctors
        ]
        cc_params = torch.stack(cc_rows, dim=0).contiguous().cuda()
        cc_m = torch.zeros_like(cc_params)
        cc_v = torch.zeros_like(cc_params)
        cc_lr = float(opt_dict["color_correctors"].param_groups[0]["lr"]) if cc_req_grad else 0.0
        ref_views = getattr(color_correctors, "reference_views", None)
        if ref_views:
            num_ref = len(ref_views)
            ref_ids_t = torch.tensor(ref_views, dtype=torch.int32, device="cuda")
            is_ref_mask = torch.zeros(num_all_cams, dtype=torch.uint8, device="cuda")
            is_ref_mask[ref_views] = 1
        else:
            num_ref = 0
            ref_ids_t = None
            is_ref_mask = None
    else:
        cc_params = dummy_zero
        cc_m = dummy_zero
        cc_v = dummy_zero
        cc_lr = 0.0
        num_ref = 0
        ref_ids_t = None
        is_ref_mask = None

    def sync_cc_to_module():
        if has_cc:
            assert color_correctors is not None
            for j, corr in enumerate(color_correctors._correctors):
                corr.mat.data.copy_(cc_params[j, :9].view(3, 3))
                corr.vec.data.copy_(cc_params[j, 9:])

    # Relocation state
    state = TrainState.new(N) if relocation else TrainState.new(1)
    binoms = relocation_binoms().cuda() if relocation else None

    # LPIPS engine
    w_lpips = float(loss_weights["lpips"])
    lpips_engine = FastLpipsEngine(H, W, ext) if w_lpips > 0.0 else None
    lp_mul_ptr = lpips_engine.lp_mul.data_ptr() if lpips_engine is not None else dummy_zero.data_ptr()
    lp_add_ptr = lpips_engine.lp_add.data_ptr() if lpips_engine is not None else dummy_zero.data_ptr()
    lp_in_ptr = lpips_engine.lpips_in.data_ptr() if lpips_engine is not None else 0

    # Camera settings cache
    fixed_rig = (
        torch.equal(train_set.w2c, train_set.w2c[:1].expand_as(train_set.w2c))
        and torch.equal(train_set.intrinsic, train_set.intrinsic[:1].expand_as(train_set.intrinsic))
    )
    settings_cache = None
    if fixed_rig:
        settings_cache = {}
        for j, camera_id in enumerate(train_set[0].camera):
            view_j = train_set.w2c[0, j].cuda()
            intr_j = train_set.intrinsic[0, j].cuda()
            for deg in range(gs.sh_degree + 1):
                settings_cache[int(camera_id), deg] = camera_settings(view_j, intr_j, image_shape, deg)

    frame_view = train_set.w2c.cuda()
    frame_k = train_set.intrinsic.cuda()
    frame_time_cpu = train_set.time[:, :, 0].cpu().numpy().astype(np.float32)
    camera_ids = [list(map(int, train_set[i].camera)) for i in range(train_set.num_frames)]

    # Pre-generate deterministic view sampling sequence
    view_rng = random.Random(int(os.environ.get("FTGSPP_SEED", "42")))
    sample_hash = hashlib.sha256()
    balanced = os.environ.get("FTGS_BALANCED_SAMPLER") == "1"
    num_train_cams = train_set.num_cameras
    num_frames = len(train_set)
    if balanced:
        stride = max(1, round(num_train_cams * 0.61803398875))
        while math.gcd(stride, num_train_cams) != 1:
            stride -= 1
        bins = min(20, num_frames)

    frames_arr = np.empty(iterations, dtype=np.int32)
    cams_arr = np.empty(iterations, dtype=np.int32)
    for idx_s, it in enumerate(range(start_iteration, start_iteration + iterations)):
        if balanced:
            sweep, slot = divmod(it, num_train_cams)
            cam = (stride * slot + sweep) % num_train_cams
            stratum = (sweep + cam * 7) % bins
            frame = view_rng.randrange(
                stratum * num_frames // bins,
                (stratum + 1) * num_frames // bins,
            )
        else:
            frame = view_rng.randrange(num_frames)
            cam = view_rng.choices(range(num_train_cams), k=1)[0]
        frames_arr[idx_s] = frame
        cams_arr[idx_s] = cam

    # Pre-allocate reusable workspaces
    num_blocks = (N + 255) // 256
    temp_items = torch.empty(num_blocks * 256, dtype=torch.int32, device="cuda")
    bcounts = torch.empty(num_blocks, dtype=torch.int32, device="cuda")
    boffsets = torch.empty(num_blocks, dtype=torch.int32, device="cuda")
    dtotal = torch.empty(1, dtype=torch.int32, device="cuda")

    out_ids = torch.empty(N, dtype=torch.int32, device="cuda")
    out_means = torch.empty((N, 3), dtype=torch.float32, device="cuda")
    out_op = torch.empty((N, 1), dtype=torch.float32, device="cuda")
    out_scales = torch.empty((N, 3), dtype=torch.float32, device="cuda")
    out_rot = torch.empty((N, 4), dtype=torch.float32, device="cuda")
    out_dc = torch.empty((N, 1, 3), dtype=torch.float32, device="cuda")
    out_sh = torch.empty((N, max(1, M_full), 3), dtype=torch.float32, device="cuda")
    empty_f = torch.empty(0, dtype=torch.float32, device="cuda")

    eff_M = torch.eye(3, dtype=torch.float32, device="cuda").contiguous()
    eff_b = torch.zeros(3, dtype=torch.float32, device="cuda")
    pred_chw = torch.empty((3, H, W), dtype=torch.float32, device="cuda")
    gt_chw = torch.empty((3, H, W), dtype=torch.float32, device="cuda")
    ssim_map = torch.empty((3, H, W), dtype=torch.float32, device="cuda")
    dm_mu = torch.empty((3, H, W), dtype=torch.float32, device="cuda")
    dm_s1 = torch.empty((3, H, W), dtype=torch.float32, device="cuda")
    dm_s12 = torch.empty((3, H, W), dtype=torch.float32, device="cuda")
    dL_dpred = torch.empty((3, H, W), dtype=torch.float32, device="cuda")
    dL_draw = torch.empty((3, H, W), dtype=torch.float32, device="cuda")
    cc_partials = torch.empty(((HW + 255) // 256, 12), dtype=torch.float32, device="cuda")
    dM_db = torch.zeros(12, dtype=torch.float32, device="cuda")

    w_l1 = float(loss_weights["l1"])
    w_ssim = float(loss_weights["ssim"])
    w_reg_op = float(loss_weights["reg_opacity"])
    w_reg_scale = float(loss_weights["reg_scale"])
    w_gate = float(loss_weights["gate"])
    w_cc = float(loss_weights["color_correctors"])

    shn_interval = int(os.environ.get("FTGS_SHN_INTERVAL", "1"))
    lpips_interval = int(os.environ.get("FTGS_LPIPS_INTERVAL", "1"))
    lpips_coarse_until = int(os.environ.get("FTGS_LPIPS_COARSE_UNTIL", "0"))
    lpips_coarse_interval = int(os.environ.get("FTGS_LPIPS_COARSE_INTERVAL", "4"))
    allow_nearest_cold = int(os.environ.get("FTGS_COLD_STREAM", "1"))
    cooldown_min = float(os.environ.get("FTGS_COOLDOWN_MIN", "0.35"))
    post_reloc_lpips = float(os.environ.get("FTGS_POST_RELOC_LPIPS", "1.30"))
    reg_taper_min = float(os.environ.get("FTGS_REG_TAPER_MIN", "1.00"))
    tail_window = int(os.environ.get("FTGS_TAIL_WINDOW", "4500"))
    tail_stride = int(os.environ.get("FTGS_TAIL_STRIDE", "25"))

    shn_window = 0
    adam_step_9 = 0
    adam_step_shn = 0
    adam_step_cc = 0
    shn_active = False
    shn_numel = gs.sh_n.numel()

    gpu_ring = [torch.empty((H, W, 3), dtype=torch.uint8, device="cuda") for _ in range(8)]
    mmap_filename = str(getattr(dataset.rgb, "filename", "") or "")
    pf = ext.prefetcher_create(
        mmap_filename,
        train_set.rgb.data_ptr(),
        train_set.rgb.storage_offset(),
        train_set.rgb.stride(0),
        train_set.rgb.stride(1),
        H * W * 3,
        train_set.num_frames,
        train_set.num_cameras,
        iterations,
        allow_nearest_cold,
        frames_arr.ctypes.data,
        cams_arr.ctypes.data,
        [t.data_ptr() for t in gpu_ring],
    )

    tail_sum = None
    tail_weight_sum = 0.0
    tail_count = 0
    tail_average = os.environ.get("FTGS_TAIL_AVERAGE") == "1"
    eff_tail_window = min(tail_window, max(2000, iterations - relocation_stop - 200)) if relocation else tail_window
    sampled_losses = []
    phases = PhaseSamples()

    try:
        torch.cuda.synchronize()
        started = time.perf_counter()

        with torch.no_grad():
            for step_idx, it in enumerate(
                bar := tqdm(range(start_iteration, start_iteration + iterations), miniters=100)
            ):
                phases.begin(it + 1)

                slot = ext.prefetcher_wait(pf, step_idx, stream)
                rgb_u8_gpu = gpu_ring[slot]
                frame = int(frames_arr[step_idx])
                cam_local = int(cams_arr[step_idx])
                sample_hash.update(bytes([frame // 256, frame % 256, cam_local]))
                cam_id = camera_ids[frame][cam_local]
                t_val = float(frame_time_cpu[frame, cam_local])
                phases.mark("sample_and_transfer")

                degree = min(it // 1000, gs.sh_degree) if sh_degree_schedule else gs.sh_degree
                if settings_cache is not None:
                    settings = settings_cache[cam_id, degree]
                else:
                    settings = camera_settings(
                        frame_view[frame, cam_local], frame_k[frame, cam_local], image_shape, degree
                    )

                M_act = 0 if degree <= 0 else ((degree + 1) * (degree + 1) - 1)
                M_sh_tensor = max(1, M_act)

                fx = W / (2.0 * settings.tanfovx)
                fy = H / (2.0 * settings.tanfovy)
                jx2 = float(fx * fx * (1.0 + 1.69 * settings.tanfovx * settings.tanfovx))
                jy2 = float(fy * fy * (1.0 + 1.69 * settings.tanfovy * settings.tanfovy))

                P_act = ext.filter_and_gather(
                    N,
                    W,
                    H,
                    jx2,
                    jy2,
                    t_val,
                    max_duration,
                    inf_duration,
                    degree,
                    M_full,
                    gs.opacities.data_ptr(),
                    gs.marginal_gates.data_ptr(),
                    gs.durations.data_ptr(),
                    gs.times.data_ptr(),
                    gs.means.data_ptr(),
                    gs.velocity_model.data_ptr(),
                    gs.scales.data_ptr(),
                    gs.quats.data_ptr(),
                    gs.sh_0.data_ptr(),
                    gs.sh_n.data_ptr(),
                    settings.viewmatrix.data_ptr(),
                    settings.projmatrix.data_ptr(),
                    temp_items.data_ptr(),
                    bcounts.data_ptr(),
                    boffsets.data_ptr(),
                    dtotal.data_ptr(),
                    out_ids.data_ptr(),
                    out_means.data_ptr(),
                    out_op.data_ptr(),
                    out_scales.data_ptr(),
                    out_rot.data_ptr(),
                    out_dc.data_ptr(),
                    out_sh.data_ptr(),
                    stream,
                )

                if P_act > 0:
                    act_means = out_means[:P_act]
                    act_op = out_op[:P_act]
                    act_scales = out_scales[:P_act]
                    act_rot = out_rot[:P_act]
                    act_dc = out_dc[:P_act]
                    act_sh = out_sh.view(-1)[: P_act * M_sh_tensor * 3].view(P_act, M_sh_tensor, 3)

                    (
                        num_rendered,
                        num_buckets,
                        raw_color,
                        act_radii,
                        _,
                        geomB,
                        binB,
                        imgB,
                        sampB,
                        _,
                    ) = fastgs_C.rasterize_gaussians(
                        settings.bg,
                        act_means,
                        empty_f,
                        act_op,
                        act_scales,
                        act_rot,
                        settings.scale_modifier,
                        empty_f,
                        settings.metric_map,
                        settings.viewmatrix,
                        settings.projmatrix,
                        settings.tanfovx,
                        settings.tanfovy,
                        H,
                        W,
                        act_dc,
                        act_sh,
                        degree,
                        settings.campos,
                        settings.mult,
                        settings.prefiltered,
                        False,
                        False,
                    )
                else:
                    raw_color = torch.zeros((3, H, W), dtype=torch.float32, device="cuda")

                phases.mark("gaussians_and_raster_forward")

                use_cc = int(has_cc and it > color_correction_start)
                if use_cc:
                    ext.cc_prep_eff(
                        cam_id,
                        num_ref,
                        0 if ref_ids_t is None else ref_ids_t.data_ptr(),
                        cc_params.data_ptr(),
                        eff_M.data_ptr(),
                        eff_b.data_ptr(),
                        stream,
                    )

                need_loss = ((it + 1) % 100 == 0) or (it == start_iteration)
                cur_lp_iv = lpips_coarse_interval if (it < lpips_coarse_until) else lpips_interval
                run_lpips = (lpips_engine is not None) and (
                    need_loss or (cur_lp_iv <= 1) or (step_idx % cur_lp_iv == 0)
                )
                end_iter = start_iteration + iterations
                cool_start = relocation_stop if (relocation and relocation_stop < end_iter) else (start_iteration + int(round(iterations * (5.0 / 6.0))))
                if cool_start < end_iter and it >= cool_start:
                    cprog = min(1.0, float(it - cool_start) / float(max(1, end_iter - cool_start)))
                    csmooth = 0.5 * (1.0 - math.cos(math.pi * cprog))
                    cool_mult = 1.0 - (1.0 - cooldown_min) * csmooth
                    lpips_boost = 1.0 + (post_reloc_lpips - 1.0) * csmooth
                else:
                    cool_mult = 1.0
                    lpips_boost = 1.0

                eff_w_lpips = w_lpips * lpips_boost
                lpips_step_weight = (
                    eff_w_lpips
                    if (cur_lp_iv <= 1 or (need_loss and step_idx % cur_lp_iv != 0))
                    else (eff_w_lpips * float(cur_lp_iv))
                )

                ext.cc_gt_ssim_l1(
                    H,
                    W,
                    use_cc,
                    int(run_lpips),
                    int(need_loss),
                    w_l1,
                    w_ssim,
                    raw_color.data_ptr(),
                    rgb_u8_gpu.data_ptr(),
                    eff_M.data_ptr(),
                    eff_b.data_ptr(),
                    lp_mul_ptr,
                    lp_add_ptr,
                    pred_chw.data_ptr(),
                    gt_chw.data_ptr(),
                    lp_in_ptr,
                    ssim_map.data_ptr(),
                    dm_mu.data_ptr(),
                    dm_s1.data_ptr(),
                    dm_s12.data_ptr(),
                    dL_dpred.data_ptr(),
                    stream,
                )
                ext.prefetcher_consumed(pf, step_idx, stream)
                phases.mark("color_l1_ssim")

                if run_lpips:
                    assert lpips_engine is not None
                    lpips_engine.forward_backward(
                        lpips_step_weight, need_loss, pred_chw, dL_dpred, stream
                    )
                phases.mark("lpips_forward")

                if need_loss:
                    # Exact diagnostic scalar loss on logging steps (only 301 / 30000 steps)
                    t_t = torch.tensor(t_val, dtype=torch.float32, device="cuda")
                    l_l1 = w_l1 * float((pred_chw - gt_chw).abs().mean().item())
                    l_ssim = w_ssim * (1.0 - float(ssim_map[:, 5:-5, 5:-5].mean().item()))
                    raw_lp = float(lpips_engine.loss_acc.item()) if lpips_engine is not None else 0.0
                    l_lp = (
                        raw_lp * (w_lpips / lpips_step_weight)
                        if (lpips_engine is not None and lpips_step_weight > 0)
                        else 0.0
                    )
                    l_rop = w_reg_op * float(
                        (gs.opacities.sigmoid() * gs.temporal_opacity(t_t)).mean().item()
                    )
                    l_rsc = w_reg_scale * float(gs.scales.exp().mean().item())
                    l_gate = w_gate * float((1.0 - gs.gate()).mean().item()) if gates_req_grad else 0.0
                    l_cc = w_cc * float(cc_params.square().sum().item()) if has_cc else 0.0
                    logged_loss = l_l1 + l_ssim + l_lp + l_rop + l_rsc + l_gate + l_cc
                phases.mark("regularization_and_loss")

                ext.cc_bwd(
                    HW,
                    use_cc,
                    raw_color.data_ptr(),
                    dL_dpred.data_ptr(),
                    eff_M.data_ptr(),
                    dL_draw.data_ptr(),
                    cc_partials.data_ptr(),
                    dM_db.data_ptr(),
                    stream,
                )

                track_reloc = int(relocation and it <= relocation_stop)
                if P_act > 0:
                    ext.fast_raster_bwd_and_scatter(
                        P_act,
                        degree,
                        M_full,
                        num_rendered,
                        num_buckets,
                        W,
                        H,
                        inf_duration,
                        track_reloc,
                        gates_req_grad,
                        t_val,
                        max_duration,
                        float(settings.tanfovx),
                        float(settings.tanfovy),
                        settings.bg.data_ptr(),
                        settings.viewmatrix.data_ptr(),
                        settings.projmatrix.data_ptr(),
                        settings.campos.data_ptr(),
                        geomB.data_ptr(),
                        binB.data_ptr(),
                        imgB.data_ptr(),
                        sampB.data_ptr(),
                        dL_draw.data_ptr(),
                        out_ids.data_ptr(),
                        act_radii.data_ptr(),
                        act_means.data_ptr(),
                        act_scales.data_ptr(),
                        act_rot.data_ptr(),
                        act_sh.data_ptr(),
                        gs.opacities.data_ptr(),
                        gs.marginal_gates.data_ptr(),
                        gs.durations.data_ptr(),
                        gs.times.data_ptr(),
                        gs.velocity_model.data_ptr(),
                        gs.quats.data_ptr(),
                        grad_bufs["means"].data_ptr(),
                        grad_bufs["scales"].data_ptr(),
                        grad_bufs["quats"].data_ptr(),
                        grad_bufs["opacities"].data_ptr(),
                        grad_bufs["sh_0"].data_ptr(),
                        grad_bufs["sh_n"].data_ptr(),
                        grad_bufs["times"].data_ptr(),
                        grad_bufs["durations"].data_ptr(),
                        grad_bufs["velocity_model"].data_ptr(),
                        grad_bufs["marginal_gates"].data_ptr(),
                        state.grad2d.data_ptr(),
                        state.count.data_ptr(),
                        stream,
                    )
                phases.mark("backward")

                will_relocate = (
                    relocation
                    and (it % relocation_every == 0)
                    and (relocation_start < it < relocation_stop)
                )
                last_timed_step = False
                if deadline is not None:
                    torch.cuda.synchronize()
                    last_timed_step = time.perf_counter() >= deadline - 0.10
                flush = will_relocate or last_timed_step or (it + 1 == start_iteration + iterations)

                # Smooth taper of MCMC death regularization after relocation freezes topology
                if (
                    reg_taper_min < 1.0
                    and relocation
                    and relocation_stop < end_iter
                    and it >= relocation_stop
                ):
                    rprog = min(1.0, float(it - relocation_stop) / float(max(1, end_iter - relocation_stop)))
                    reg_mult = reg_taper_min + 0.5 * (1.0 - reg_taper_min) * (1.0 + math.cos(math.pi * rprog))
                else:
                    reg_mult = 1.0

                # Fused 9-param Adam + analytical regularization
                adam_step_9 += 1
                bc1_9 = 1.0 - (0.9 ** adam_step_9)
                bc2_9 = 1.0 - (0.999 ** adam_step_9)
                inv_bc2_9 = float(1.0 / math.sqrt(bc2_9))

                step_sizes_9 = [
                    float((lrs[k] if k in lr_gammas else lrs[k] * cool_mult) / bc1_9)
                    for k in param_names_9
                ]

                ext.fused_adam_9params(
                    N,
                    t_val,
                    max_duration,
                    inf_duration,
                    gates_req_grad,
                    w_reg_op * reg_mult,
                    w_reg_scale * reg_mult,
                    w_gate if gates_req_grad else 0.0,
                    0.9,
                    0.999,
                    inv_bc2_9,
                    1e-15,
                    *step_sizes_9,
                    gs.means.data_ptr(),
                    grad_bufs["means"].data_ptr(),
                    adam_m["means"].data_ptr(),
                    adam_v["means"].data_ptr(),
                    gs.scales.data_ptr(),
                    grad_bufs["scales"].data_ptr(),
                    adam_m["scales"].data_ptr(),
                    adam_v["scales"].data_ptr(),
                    gs.quats.data_ptr(),
                    grad_bufs["quats"].data_ptr(),
                    adam_m["quats"].data_ptr(),
                    adam_v["quats"].data_ptr(),
                    gs.opacities.data_ptr(),
                    grad_bufs["opacities"].data_ptr(),
                    adam_m["opacities"].data_ptr(),
                    adam_v["opacities"].data_ptr(),
                    gs.sh_0.data_ptr(),
                    grad_bufs["sh_0"].data_ptr(),
                    adam_m["sh_0"].data_ptr(),
                    adam_v["sh_0"].data_ptr(),
                    gs.times.data_ptr(),
                    grad_bufs["times"].data_ptr(),
                    adam_m["times"].data_ptr(),
                    adam_v["times"].data_ptr(),
                    gs.durations.data_ptr(),
                    grad_bufs["durations"].data_ptr(),
                    adam_m["durations"].data_ptr(),
                    adam_v["durations"].data_ptr(),
                    gs.velocity_model.data_ptr() if vel_req_grad else 0,
                    grad_bufs["velocity_model"].data_ptr(),
                    adam_m["velocity_model"].data_ptr(),
                    adam_v["velocity_model"].data_ptr(),
                    gs.marginal_gates.data_ptr(),
                    grad_bufs["marginal_gates"].data_ptr(),
                    adam_m["marginal_gates"].data_ptr(),
                    adam_v["marginal_gates"].data_ptr(),
                    stream,
                )

                # SH_N Adam update (skip zero-grad steps before degree > 0 when m == v == 0)
                if degree > 0 and shn_numel > 0:
                    shn_active = True
                shn_window += 1
                if flush or shn_window >= shn_interval:
                    adam_step_shn += 1
                    if shn_active:
                        bc1_sh = 1.0 - (0.9 ** adam_step_shn)
                        bc2_sh = 1.0 - (0.999 ** adam_step_shn)
                        ext.fused_adam_shn(
                            shn_numel,
                            1.0 / float(shn_window),
                            float((lrs["sh_n"] * cool_mult) / bc1_sh),
                            0.9,
                            0.999,
                            float(1.0 / math.sqrt(bc2_sh)),
                            1e-15,
                            gs.sh_n.data_ptr(),
                            grad_bufs["sh_n"].data_ptr(),
                            adam_m["sh_n"].data_ptr(),
                            adam_v["sh_n"].data_ptr(),
                            stream,
                        )
                    shn_window = 0

                # ColorCorrectors Adam update
                if cc_req_grad:
                    adam_step_cc += 1
                    bc1_cc = 1.0 - (0.9 ** adam_step_cc)
                    bc2_cc = 1.0 - (0.999 ** adam_step_cc)
                    ext.fused_cc_adam(
                        num_all_cams,
                        use_cc,
                        cam_id,
                        num_ref,
                        0 if is_ref_mask is None else is_ref_mask.data_ptr(),
                        dM_db.data_ptr(),
                        2.0 * w_cc,
                        float((cc_lr * cool_mult) / bc1_cc),
                        0.9,
                        0.999,
                        float(1.0 / math.sqrt(bc2_cc)),
                        1e-15,
                        cc_params.data_ptr(),
                        cc_m.data_ptr(),
                        cc_v.data_ptr(),
                        stream,
                    )

                # ExponentialLR schedule updates in exact float64
                for k, gamma in lr_gammas.items():
                    lrs[k] *= gamma
                phases.mark("adam_and_scheduler")

                if will_relocate:
                    assert binoms is not None
                    opacities_prob_raw = torch.sigmoid(gs.opacities).flatten()
                    probs = opacities_prob_raw / opacities_prob_raw.sum()
                    grad2d = state.grad2d_acc()
                    probs = probs + (grad2d / grad2d.sum())
                    if relocation_score_mode == "gate_included" and relocation_score_mode_start <= it:
                        gate_scores = 1.0 - gs.gate().flatten()
                        probs = probs + (gate_scores / gate_scores.sum())
                    if not torch.isfinite(probs).all():
                        probs = torch.ones_like(probs)

                    dead_mask = opacities_prob_raw <= relocation_opacity_threshold
                    n_gs = int(dead_mask.sum().item())
                    n_alive = N - n_gs
                    if n_gs > 0 and n_alive == 0:
                        logger.warning(
                            "Stopping early at iteration %d: all Gaussians are dead (threshold=%.6f).",
                            it,
                            relocation_opacity_threshold,
                        )
                        sync_cc_to_module()
                        return gs
                    if n_gs > 0:
                        relocate(
                            gs,
                            optimizers=optimizers,
                            probs=probs,
                            state=asdict(state),
                            mask=dead_mask,
                            binoms=binoms,
                            min_opacity=relocation_opacity_threshold,
                            mode=relocation_mode,
                        )
                    state.zero_()

                if tail_average and (it + 1 > iterations - eff_tail_window) and ((it + 1) % tail_stride == 0):
                    assert it > relocation_stop and start_iteration == 0 and iterations == 30000
                    sync_cc_to_module()
                    parameters = list(gs.parameters()) + (
                        list(color_correctors.parameters()) if color_correctors is not None else []
                    )
                    tail_count += 1
                    w_snap = float(tail_count)
                    if tail_sum is None:
                        tail_sum = [v.detach().mul(w_snap) for v in parameters]
                    else:
                        torch._foreach_add_(tail_sum, parameters, alpha=w_snap)
                    tail_weight_sum += w_snap

                phases.mark("relocation_statistics_and_update")

                if need_loss:
                    sampled_losses.append([it + 1, logged_loss])
                    logger.info("step=%d training_loss=%.7f", it + 1, logged_loss)
                    if (it + 1) % 5000 == 500:
                        phases.snapshot(run_path / "phases_latest.json")

                if last_timed_step:
                    break

        sync_cc_to_module()
        torch.cuda.synchronize()
        ready = time.perf_counter()
        elapsed = ready - started
        init_res, final_res, tot_views, seed_io, io_wait = ext.prefetcher_stats(pf)
        logger.info(
            "FastEngine finished: steps=%d elapsed=%.3fs (%.3f ms/step) resident=%d->%d/%d seed_io=%.3fs io_wait=%.3fs",
            it - start_iteration + 1,
            elapsed,
            1000.0 * elapsed / (it - start_iteration + 1),
            init_res,
            final_res,
            tot_views,
            seed_io,
            io_wait,
        )
    finally:
        ext.prefetcher_shutdown(pf)

    if publication is not None:
        publication.update(ready=ready, steps=it - start_iteration + 1)
    done_steps = it - start_iteration + 1
    phases.save(run_path / "phases.json")
    (run_path / "timing.json").write_text(
        json.dumps(
            {
                "seconds": elapsed,
                "steps": done_steps,
                "ms_per_step": 1000 * elapsed / done_steps,
                "variant": variant,
                "sample_sha256": sample_hash.hexdigest(),
                "loss": sampled_losses,
            },
            indent=2,
        )
    )
    if tail_average:
        assert tail_count > 0 and tail_weight_sum > 0.0
        gs.save(run_path / "last-gaussians.pt")
        torch.save(color_correctors, run_path / "last-color_correctors.pt")
        with torch.no_grad():
            parameters = list(gs.parameters()) + (
                list(color_correctors.parameters()) if color_correctors is not None else []
            )
            for value, total in zip(parameters, tail_sum):
                value.copy_(total.div_(tail_weight_sum))
    return gs
