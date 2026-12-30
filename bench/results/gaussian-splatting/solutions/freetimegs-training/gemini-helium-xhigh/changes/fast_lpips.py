# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Fast deterministic AlexNet LPIPS with exact FP32 conv1 fwd + FP16 B=2 conv2..5 + GEMM+fold bwd."""

import os
import torch
import torch.nn.functional as F

from ftgspp.train.fast_ops import get_fast_ops


class FastAlexLPIPS:
    def __init__(self, lpips_metric, shape_hw, lpips_weight: float):
        self.ops = get_fast_ops()
        self.H, self.W = shape_hw
        self.lpips_weight = float(lpips_weight)
        self.mode = os.environ.get("FTGS_LPIPS_MODE", "hybrid")
        self.use_f32_c1 = (self.mode in ("hybrid", "fp32")) and hasattr(self.ops, "conv1_fwd_f32_norm_fb")
        net = lpips_metric.net

        # Precompute exact FP32 channels_last state for mode == "fp32"
        self.is_fp32 = (self.mode == "fp32")
        if self.is_fp32:
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            self.sc_f32 = net.scaling_layer.scale.detach().to(device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
            self.sh_f32 = net.scaling_layer.shift.detach().to(device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
            self.s_f32 = (2.0 / self.sc_f32).contiguous()
            self.o_f32 = ((-1.0 - self.sh_f32) / self.sc_f32).contiguous()
            self.ws_f32 = []
            self.bs_f32 = []
            self.wf_f32 = [None]
            convs_tmp = [m for m in net.net.modules() if isinstance(m, torch.nn.Conv2d)]
            for i, c in enumerate(convs_tmp):
                self.ws_f32.append(c.weight.detach().to(device="cuda", dtype=torch.float32).contiguous(memory_format=torch.channels_last))
                self.bs_f32.append(c.bias.detach().to(device="cuda", dtype=torch.float32).contiguous())
                if i > 0:
                    self.wf_f32.append(
                        c.weight.detach().permute(1, 0, 2, 3).flip(-1, -2)
                        .to(device="cuda", dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                    )
            self.w1_mat_f32 = convs_tmp[0].weight.detach().to(device="cuda", dtype=torch.float32).flatten(1).T.contiguous()
            self.lw_f32 = [net.lins[i].model[1].weight.detach().view(1, -1, 1, 1).to(device="cuda", dtype=torch.float32).contiguous() for i in range(5)]

        shift = net.scaling_layer.shift.detach().flatten().float().tolist()
        scale = net.scaling_layer.scale.detach().flatten().float().tolist()
        # normalize=True maps x in [0,1] -> 2x-1 -> (2x - 1 - shift) / scale
        self.s = tuple(2.0 / scale[i] for i in range(3))
        self.o = tuple((-1.0 - shift[i]) / scale[i] for i in range(3))

        convs = [m for m in net.net.modules() if isinstance(m, torch.nn.Conv2d)]
        assert len(convs) == 5
        self.convs = convs

        # Prepare FP16 NHWC weights for forward, flipped weights for conv2..5 dgrad,
        # FP32 (11, 11, 3, 64) weights/bias for exact conv1 forward, and padded GEMM matrix for conv1 dgrad.
        self.w_fwd = []
        self.b_fwd = []
        self.w_dgrad_flip = [None]
        for i, c in enumerate(convs):
            w = c.weight.detach().to(device="cuda", dtype=torch.float16).contiguous(
                memory_format=torch.channels_last
            )
            b = c.bias.detach().to(device="cuda", dtype=torch.float16).contiguous()
            self.w_fwd.append(w)
            self.b_fwd.append(b)
            if i > 0:
                wf = (
                    c.weight.detach()
                    .permute(1, 0, 2, 3)
                    .flip(-1, -2)
                    .to(device="cuda", dtype=torch.float16)
                    .contiguous(memory_format=torch.channels_last)
                )
                self.w_dgrad_flip.append(wf)

        # (64, 3, 11, 11) -> (11, 11, 3, 64) FP32 for exact conv1 fwd & FP16 for direct dgrad fallback
        self.w1_kkck_f32 = (
            convs[0].weight.detach()
            .permute(2, 3, 1, 0)
            .to(device="cuda", dtype=torch.float32)
            .contiguous()
        )
        self.b1_f32 = convs[0].bias.detach().to(device="cuda", dtype=torch.float32).contiguous()
        self.w1_kkck = self.w1_kkck_f32.to(torch.float16).contiguous()
        # (64, 3, 11, 11) -> (64, 368) padded for Tensor Core GEMM + coalesced fold
        w1_raw = convs[0].weight.detach().permute(0, 2, 3, 1).reshape(64, 363).to(device="cuda", dtype=torch.float16)
        self.w1_mat = torch.zeros((64, 368), device="cuda", dtype=torch.float16)
        self.w1_mat[:, :363] = w1_raw
        self.use_gemm_c1 = True
        self.lin_w = [
            net.lins[i].model[1].weight.detach().flatten().to(device="cuda", dtype=torch.float32).contiguous()
            for i in range(5)
        ]

        # Scale gradients up by g_scale during FP16 backprop to avoid FP16 underflow,
        # then divide by g_scale when accumulating into FP32 dL_dpred_cc.
        self.g_scale = 0.01 * float(self.H * self.W) / max(self.lpips_weight, 1e-12)
        H1, W1 = (self.H + 2 * 2 - 11) // 4 + 1, (self.W + 2 * 2 - 11) // 4 + 1
        Hp1, Wp1 = (H1 - 3) // 2 + 1, (W1 - 3) // 2 + 1
        H2, W2 = Hp1, Wp1
        Hp2, Wp2 = (H2 - 3) // 2 + 1, (W2 - 3) // 2 + 1
        H3, W3 = Hp2, Wp2

        self.shapes = [
            (H1, W1, 64),
            (H2, W2, 192),
            (H3, W3, 384),
            (H3, W3, 256),
            (H3, W3, 256),
        ]
        self.pool_shapes = [(Hp1, Wp1, 64), (Hp2, Wp2, 192)]

        # Input buffers for fp16 fallback mode
        self.x0_nhwc = torch.empty((1, self.H, self.W, 3), device="cuda", dtype=torch.float16)
        self.x1_nhwc = torch.empty((1, self.H, self.W, 3), device="cuda", dtype=torch.float16)
        self.x0_cl = self.x0_nhwc.permute(0, 3, 1, 2)
        self.x1_cl = self.x1_nhwc.permute(0, 3, 1, 2)

        def _alloc_act(hwc, b=1):
            nhwc = torch.empty((b, hwc[0], hwc[1], hwc[2]), device="cuda", dtype=torch.float16)
            return nhwc, nhwc.permute(0, 3, 1, 2)

        # Layer-0 output buffers (written directly by fused FP32 conv1_fwd_f32_norm_fb)
        self.o0_l0 = _alloc_act(self.shapes[0], 1)
        self.o1_l0 = _alloc_act(self.shapes[0], 1)
        # Batched B=2 pool buffers for conv2..5 batched FP16 forward
        self.p_b2 = [_alloc_act(s, 2) for s in self.pool_shapes]
        self.arg0 = [torch.empty((1, s[0], s[1], s[2]), device="cuda", dtype=torch.uint8) for s in self.pool_shapes]
        self.arg1 = [torch.empty((1, s[0], s[1], s[2]), device="cuda", dtype=torch.uint8) for s in self.pool_shapes]
        self.g_branch = [_alloc_act(s) for s in self.shapes]
        self.g_in = [_alloc_act(s) for s in self.shapes]
        self.c1_patches = torch.empty((H1 * W1, 368), device="cuda", dtype=torch.float16)
        self.loss_buf = torch.zeros((1,), device="cuda", dtype=torch.float32)

    @torch.no_grad()
    def _conv_into(self, x_cl, w_cl, b, stride, padding):
        y_cl = F.conv2d(x_cl, w_cl, None, stride, padding)
        y_nhwc = y_cl.permute(0, 2, 3, 1)
        self.ops.bias_relu_f16_inplace(y_nhwc, b)
        return y_nhwc, y_cl

    @torch.no_grad()
    def forward_backward_into(
        self,
        pred_cc: torch.Tensor,
        dL_dpred_cc: torch.Tensor,
        gt_u8: torch.Tensor | None = None,
        compute_loss: bool = False,
    ):
        """Run full AlexNet LPIPS forward + backward.

        In hybrid mode (default), runs exact FP32 conv1 forward directly from pred_cc + gt_u8
        fused with bias+ReLU+FP32 L2 norm+diff+lin+grad, then batched B=2 FP16 conv2..5 forward,
        then deterministic FP16 flipped-fprop backward + Tensor Core GEMM+fold conv1 dgrad.
        Accumulates d(lpips_weight * LPIPS) / d(pred_cc) directly into dL_dpred_cc.
        """
        ops = self.ops
        if self.is_fp32 and gt_u8 is not None:
            return self._fwd_bwd_fp32(pred_cc, dL_dpred_cc, gt_u8, compute_loss)
        if compute_loss:
            self.loss_buf.zero_()

        o0_cl = []
        if self.use_f32_c1 and gt_u8 is not None:
            h1, w1, _ = self.shapes[0]
            scale0 = (self.lpips_weight * self.g_scale) / float(h1 * w1)
            o0_nhwc, o0_cur_cl = self.o0_l0
            o1_nhwc, o1_cur_cl = self.o1_l0
            ops.conv1_fwd_f32_norm_fb(
                pred_cc, gt_u8, self.w1_kkck_f32, self.b1_f32, self.lin_w[0],
                o0_nhwc, o1_nhwc, self.g_branch[0][0], self.loss_buf,
                self.s[0], self.s[1], self.s[2], self.o[0], self.o[1], self.o[2],
                scale0, compute_loss,
            )
            o0_cl.append((o0_nhwc, o0_cur_cl))
        else:
            conv = self.convs[0]
            o0_nhwc, o0_cur_cl = self._conv_into(self.x0_cl, self.w_fwd[0], self.b_fwd[0], conv.stride, conv.padding)
            o1_nhwc, o1_cur_cl = self._conv_into(self.x1_cl, self.w_fwd[0], self.b_fwd[0], conv.stride, conv.padding)
            o0_cl.append((o0_nhwc, o0_cur_cl))
            h1, w1, _ = self.shapes[0]
            scale0 = (self.lpips_weight * self.g_scale) / float(h1 * w1)
            ops.lpips_norm_diff_lin_fb(
                o0_nhwc, o1_nhwc, self.lin_w[0], self.g_branch[0][0],
                self.loss_buf, scale0, False, compute_loss,
            )

        # Layers 1..4 batched B=2 FP16 Tensor Core forward!
        cur_b2_cl = None
        for k in range(1, 5):
            if k == 1:
                pb, pb_cl = self.p_b2[0]
                ops.maxpool3x3_s2_fwd_f16(o0_nhwc, pb[0:1], self.arg0[0])
                ops.maxpool3x3_s2_fwd_f16(o1_nhwc, pb[1:2], self.arg1[0])
                cur_b2_cl = pb_cl
            elif k == 2:
                pb, pb_cl = self.p_b2[1]
                ops.maxpool3x3_s2_fwd_f16(o0_nhwc, pb[0:1], self.arg0[1])
                ops.maxpool3x3_s2_fwd_f16(o1_nhwc, pb[1:2], self.arg1[1])
                cur_b2_cl = pb_cl
            conv = self.convs[k]
            y_nhwc, cur_b2_cl = self._conv_into(cur_b2_cl, self.w_fwd[k], self.b_fwd[k], conv.stride, conv.padding)
            o0_nhwc = y_nhwc[0:1]
            o1_nhwc = y_nhwc[1:2]
            o0_cl.append((o0_nhwc, cur_b2_cl[0:1]))
            h, w, _ = self.shapes[k]
            scale = (self.lpips_weight * self.g_scale) / float(h * w)
            ops.lpips_norm_diff_lin_fb(
                o0_nhwc, o1_nhwc, self.lin_w[k], self.g_branch[k][0],
                self.loss_buf, scale, (k == 4), compute_loss,
            )

        # Backward from layer 4 -> 0
        g_cur_cl = self.g_branch[4][1]
        for k in (4, 3, 2, 1):
            conv = self.convs[k]
            g_prev_cl = F.conv2d(g_cur_cl, self.w_dgrad_flip[k], None, 1, conv.padding)
            g_prev_nhwc = g_prev_cl.permute(0, 2, 3, 1)
            prev_o0_nhwc = o0_cl[k - 1][0]
            if k in (4, 3):
                g_out = self.g_in[k - 1][0]
                ops.add_relu_mask_f16(g_prev_nhwc, self.g_branch[k - 1][0], prev_o0_nhwc, g_out)
                g_cur_cl = self.g_in[k - 1][1]
            else:
                pid = k - 1
                ops.maxpool3x3_s2_bwd_add_relu_f16(
                    prev_o0_nhwc, self.g_branch[k - 1][0], g_prev_nhwc, self.arg0[pid], self.g_in[k - 1][0]
                )
                g_cur_cl = self.g_in[k - 1][1]

        # Layer 0 conv1 dgrad fused with scaling_layer bwd + clamp mask + accumulate into dL_dpred_cc
        inv_gs = 1.0 / self.g_scale
        if self.use_gemm_c1 and hasattr(ops, "fold_conv1_patches_accum_rgb"):
            h1, w1, _ = self.shapes[0]
            torch.mm(self.g_in[0][0].view(h1 * w1, 64), self.w1_mat, out=self.c1_patches)
            ops.fold_conv1_patches_accum_rgb(
                self.c1_patches, pred_cc, dL_dpred_cc, h1, w1,
                self.s[0] * inv_gs, self.s[1] * inv_gs, self.s[2] * inv_gs
            )
        else:
            ops.conv1_dgrad_accum_rgb(
                self.g_in[0][0], self.w1_kkck, pred_cc, dL_dpred_cc,
                self.s[0] * inv_gs, self.s[1] * inv_gs, self.s[2] * inv_gs
            )
        if compute_loss:
            return self.loss_buf / self.g_scale
        return self.loss_buf

    def _fwd_bwd_fp32(self, pred_cc: torch.Tensor, dL_dpred_cc: torch.Tensor, gt_u8: torch.Tensor, compute_loss: bool):
        """Exact IEEE FP32 deterministic AlexNet LPIPS (no_grad gt, channels_last, flipped-fprop + fold)."""
        with torch.no_grad():
            gt_f = (gt_u8.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32) * (1.0 / 255.0))
            h1 = gt_f.mul(self.s_f32).add_(self.o_f32).contiguous(memory_format=torch.channels_last)
            f1_list = []
            for k, c in enumerate(self.convs):
                if k in (1, 2):
                    h1 = F.max_pool2d(h1, 3, 2)
                h1 = F.relu(F.conv2d(h1, self.ws_f32[k], self.bs_f32[k], c.stride, c.padding), inplace=True)
                f1_list.append(h1 / (h1.square().sum(1, keepdim=True).sqrt() + 1e-10))

        # Forward + manual deterministic backward for pred (no autograd graph overhead!)
        pred_cl = pred_cc.clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0)
        h0 = (pred_cl * self.s_f32 + self.o_f32).contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            h0_list = []
            pool_idx = {}
            g_branch = []
            tot_loss = self.loss_buf.zero_() if compute_loss else self.loss_buf
            for k, c in enumerate(self.convs):
                if k in (1, 2):
                    h0, idx = F.max_pool2d_with_indices(h0, 3, 2)
                    pool_idx[k - 1] = idx
                h0 = F.relu(F.conv2d(h0, self.ws_f32[k], self.bs_f32[k], c.stride, c.padding), inplace=True)
                h0_list.append(h0)
                sq = h0.square().sum(1, keepdim=True)
                inv = 1.0 / (sq.sqrt() + 1e-10)
                f0 = h0 * inv
                d = f0 - f1_list[k]
                lw = self.lw_f32[k]
                if compute_loss:
                    tot_loss = tot_loss + (d.square() * lw).sum(1).mean()
                scale = (2.0 * self.lpips_weight) / float(h0.shape[2] * h0.shape[3])
                df0 = (scale * lw) * d
                dot = (f0 * df0).sum(1, keepdim=True)
                gb = inv * (df0 - f0 * dot)
                g_branch.append(gb)

            # Backward layer 4 -> 0
            g_cur = g_branch[4] * (h0_list[4] > 0)
            for k in (4, 3, 2, 1):
                c = self.convs[k]
                g_prev = F.conv2d(g_cur, self.wf_f32[k], None, 1, c.padding)
                if k in (2, 1):
                    pid = k - 1
                    g_prev = torch.ops.aten.max_pool2d_with_indices_backward(
                        g_prev, h0_list[pid], (3, 3), (2, 2), (0, 0), (1, 1), False, pool_idx[pid]
                    )
                g_cur = (g_prev + g_branch[k - 1]) * (h0_list[k - 1] > 0)

            # Exact deterministic conv1 dgrad via GEMM + F.fold
            patches = self.w1_mat_f32 @ g_cur.contiguous().flatten(2)
            dx = F.fold(patches, (self.H, self.W), (11, 11), padding=self.convs[0].padding, stride=self.convs[0].stride)
            dx = (dx * self.s_f32)[0].permute(1, 2, 0)
            mask = (pred_cc >= 0.0) & (pred_cc <= 1.0)
            dL_dpred_cc.add_(dx * mask)
        return (tot_loss * self.lpips_weight) if compute_loss else self.loss_buf
