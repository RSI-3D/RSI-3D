import copy
import heapq
import os
import sys
import time
import math
import cv2

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision
import triton
import triton.language as tl
from easydict import EasyDict as edict
from einops.layers.torch import Rearrange
from einops import rearrange
from PIL import Image

from .loss import PerceptualLoss

from functools import partial

from utils.metrics import compute_psnr, compute_lpips, compute_ssim
from utils import camera_utils 
from .block import Block, _init_weights
from .lact_ttt import full_ttt_op, ar_ttt_op
from utils import sp_support

import matplotlib.pyplot as plt
from gsplat import rasterization
from .gaussian_renderer import GaussianRenderer


# ---------------------------------------------------------------------------
# Bit-exact GPU-resident lossless canonical Huffman exponent compression
# ---------------------------------------------------------------------------

_HUFF_CHUNK = 512


def _build_canonical_huff_max8(counts, max_len=8):
    nz = [(int(c), s) for s, c in enumerate(counts) if c > 0]
    nz.sort(reverse=True)
    k_keep = min(len(nz), 255)
    while True:
        kept = nz[:k_keep]
        tail_cnt = sum(c for c, _ in nz[k_keep:])
        items = kept if (k_keep == len(nz) and tail_cnt == 0) else (kept + [(max(tail_cnt, 1), 256)])
        if len(items) == 1:
            code_lens = {items[0][1]: 1}
            break
        heap = [(c, i, [s]) for i, (c, s) in enumerate(items)]
        heapq.heapify(heap)
        uid = len(items)
        lens = {s: 0 for _, s in items}
        while len(heap) > 1:
            c1, _, s1 = heapq.heappop(heap)
            c2, _, s2 = heapq.heappop(heap)
            for s in s1:
                lens[s] += 1
            for s in s2:
                lens[s] += 1
            heapq.heappush(heap, (c1 + c2, uid, s1 + s2))
            uid += 1
        if max(lens.values()) <= max_len:
            code_lens = lens
            break
        k_keep -= 1
        if k_keep <= 0:
            code_lens = {256: 1}
            break

    ordered = sorted(code_lens.items(), key=lambda kv: (kv[1], kv[0]))
    code = 0
    prev_len = 0
    enc_code = [-1] * 257
    enc_len = [0] * 257
    lut = [0] * 256
    for sym, clen in ordered:
        code <<= (clen - prev_len)
        prev_len = clen
        rc = 0
        for b in range(clen):
            if (code >> (clen - 1 - b)) & 1:
                rc |= (1 << b)
        enc_code[sym] = rc
        enc_len[sym] = clen
        entry = (clen << 9) | sym
        step = 1 << clen
        for idx in range(rc, 256, step):
            lut[idx] = entry
        code += 1
    return (
        torch.tensor(enc_code[:256], dtype=torch.int32),
        torch.tensor(enc_len[:256], dtype=torch.int32),
        int(enc_code[256] if enc_len[256] > 0 else 0),
        int(enc_len[256]),
        torch.tensor(lut, dtype=torch.uint16),
    )


@triton.jit
def _huff_encode_exp_kernel(
    exp_ptr, enc_code_ptr, enc_len_ptr, out_bs_ptr, out_len_ptr,
    n_elems, esc_code, esc_len, CHUNK: tl.constexpr, STRIDE_BYTES: tl.constexpr,
):
    tid = tl.program_id(0)
    start = tid * CHUNK
    if start >= n_elems:
        return
    end = tl.minimum(start + CHUNK, n_elems)
    base_out = tid * STRIDE_BYTES
    acc = tl.zeros((), dtype=tl.uint32)
    nbits = 0
    bpos = 0
    for i in range(start, end):
        sym = tl.load(exp_ptr + i).to(tl.int32)
        c = tl.load(enc_code_ptr + sym)
        if c >= 0:
            cl = tl.load(enc_len_ptr + sym)
            acc = acc | (c.to(tl.uint32) << nbits)
            nbits += cl
        else:
            acc = acc | (esc_code.to(tl.uint32) << nbits)
            nbits += esc_len
            acc = acc | (sym.to(tl.uint32) << nbits)
            nbits += 8
        while nbits >= 8:
            tl.store(out_bs_ptr + base_out + bpos, (acc & 0xFF).to(tl.uint8))
            acc = acc >> 8
            nbits -= 8
            bpos += 1
    if nbits > 0:
        tl.store(out_bs_ptr + base_out + bpos, (acc & 0xFF).to(tl.uint8))
        bpos += 1
    tl.store(out_len_ptr + tid, bpos)


@triton.jit
def _compact_chunks_kernel(
    src_ptr, src_stride, off_ptr, len_ptr, dst_ptr, n_chunks,
    BLOCK: tl.constexpr,
):
    tid = tl.program_id(0)
    if tid >= n_chunks:
        return
    l = tl.load(len_ptr + tid)
    dst_off = tl.load(off_ptr + tid)
    src_base = tid * src_stride
    for s in range(0, l, BLOCK):
        idx = s + tl.arange(0, BLOCK)
        m = idx < l
        val = tl.load(src_ptr + src_base + idx, mask=m, other=0)
        tl.store(dst_ptr + dst_off + idx, val, mask=m)


@triton.jit
def _huff_decode_bf16_vec_kernel(
    sm_ptr, bs_ptr, off_ptr, lut_ptr, out_u16_ptr,
    n_elems, CHUNK: tl.constexpr, N_LANES: tl.constexpr,
):
    pid = tl.program_id(0)
    lane = tl.arange(0, N_LANES)
    tid = pid * N_LANES + lane
    start = tid * CHUNK
    valid = start < n_elems
    bpos = tl.load(off_ptr + tid, mask=valid, other=0).to(tl.int64)
    acc = tl.zeros((N_LANES,), dtype=tl.uint32)
    nbits = tl.zeros((N_LANES,), dtype=tl.int32)
    for k in range(CHUNK):
        idx = start + k
        m = idx < n_elems
        need = m & (nbits < 16)
        b0 = tl.load(bs_ptr + bpos, mask=need, other=0).to(tl.uint32)
        acc = tl.where(need, acc | (b0 << nbits), acc)
        bpos = tl.where(need, bpos + 1, bpos)
        nbits = tl.where(need, nbits + 8, nbits)
        need2 = m & (nbits < 16)
        b1 = tl.load(bs_ptr + bpos, mask=need2, other=0).to(tl.uint32)
        acc = tl.where(need2, acc | (b1 << nbits), acc)
        bpos = tl.where(need2, bpos + 1, bpos)
        nbits = tl.where(need2, nbits + 8, nbits)
        entry = tl.load(lut_ptr + (acc & 255), mask=m, other=0).to(tl.int32)
        cl = entry >> 9
        sym = entry & 511
        acc = tl.where(m, acc >> cl, acc)
        nbits = tl.where(m, nbits - cl, nbits)
        is_esc = m & (sym == 256)
        need_e = is_esc & (nbits < 8)
        be = tl.load(bs_ptr + bpos, mask=need_e, other=0).to(tl.uint32)
        acc = tl.where(need_e, acc | (be << nbits), acc)
        bpos = tl.where(need_e, bpos + 1, bpos)
        nbits = tl.where(need_e, nbits + 8, nbits)
        sym = tl.where(is_esc, (acc & 255).to(tl.int32), sym)
        acc = tl.where(is_esc, acc >> 8, acc)
        nbits = tl.where(is_esc, nbits - 8, nbits)
        sm = tl.load(sm_ptr + idx, mask=m, other=0).to(tl.uint16)
        u = ((sym.to(tl.uint16) & 0xFF) << 7) | ((sm & 0x80) << 8) | (sm & 0x7F)
        tl.store(out_u16_ptr + idx, u, mask=m)


@triton.jit
def _huff_decode_fp16_vec_kernel(
    lo_ptr, hm_ptr, bs_ptr, off_ptr, lut_ptr, out_u16_ptr,
    n_elems, CHUNK: tl.constexpr, N_LANES: tl.constexpr,
):
    pid = tl.program_id(0)
    lane = tl.arange(0, N_LANES)
    tid = pid * N_LANES + lane
    start = tid * CHUNK
    valid = start < n_elems
    bpos = tl.load(off_ptr + tid, mask=valid, other=0).to(tl.int64)
    acc = tl.zeros((N_LANES,), dtype=tl.uint32)
    nbits = tl.zeros((N_LANES,), dtype=tl.int32)
    for k in range(CHUNK):
        idx = start + k
        m = idx < n_elems
        need = m & (nbits < 16)
        b0 = tl.load(bs_ptr + bpos, mask=need, other=0).to(tl.uint32)
        acc = tl.where(need, acc | (b0 << nbits), acc)
        bpos = tl.where(need, bpos + 1, bpos)
        nbits = tl.where(need, nbits + 8, nbits)
        need2 = m & (nbits < 16)
        b1 = tl.load(bs_ptr + bpos, mask=need2, other=0).to(tl.uint32)
        acc = tl.where(need2, acc | (b1 << nbits), acc)
        bpos = tl.where(need2, bpos + 1, bpos)
        nbits = tl.where(need2, nbits + 8, nbits)
        entry = tl.load(lut_ptr + (acc & 255), mask=m, other=0).to(tl.int32)
        cl = entry >> 9
        sym = entry & 511
        acc = tl.where(m, acc >> cl, acc)
        nbits = tl.where(m, nbits - cl, nbits)
        is_esc = m & (sym == 256)
        need_e = is_esc & (nbits < 8)
        be = tl.load(bs_ptr + bpos, mask=need_e, other=0).to(tl.uint32)
        acc = tl.where(need_e, acc | (be << nbits), acc)
        bpos = tl.where(need_e, bpos + 1, bpos)
        nbits = tl.where(need_e, nbits + 8, nbits)
        sym = tl.where(is_esc, (acc & 255).to(tl.int32), sym)
        acc = tl.where(is_esc, acc >> 8, acc)
        nbits = tl.where(is_esc, nbits - 8, nbits)
        lo = tl.load(lo_ptr + idx, mask=m, other=0).to(tl.uint16)
        bit_off = idx * 3
        hb = bit_off >> 3
        hs = bit_off & 7
        hv0 = tl.load(hm_ptr + hb, mask=m, other=0).to(tl.uint32)
        hv1 = tl.load(hm_ptr + hb + 1, mask=m & (hs > 5), other=0).to(tl.uint32)
        hm = (((hv0 | (hv1 << 8)) >> hs) & 7).to(tl.uint16)
        u = ((hm & 4) << 13) | ((sym.to(tl.uint16) & 0x1F) << 10) | ((hm & 3) << 8) | lo
        tl.store(out_u16_ptr + idx, u, mask=m)


@triton.jit
def _ttt_act_bwd_inplace_kernel(
    gate_ptr, hbm_ptr, dhid_ptr, n_elems, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < n_elems
    g = tl.load(gate_ptr + idx, mask=m, other=0.0).to(tl.float32)
    h = tl.load(hbm_ptr + idx, mask=m, other=0.0).to(tl.float32)
    d = tl.load(dhid_ptr + idx, mask=m, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    sg = g * sig
    tl.store(hbm_ptr + idx, (sg * h).to(tl.bfloat16), mask=m)
    tl.store(dhid_ptr + idx, (d * sg).to(tl.bfloat16), mask=m)
    tl.store(gate_ptr + idx, (d * h * sig * (1.0 + g * (1.0 - sig))).to(tl.bfloat16), mask=m)


@triton.jit
def _scatter_gaussians_kernel(
    g_ptr, ro_ptr, rd_ptr, pos_ptr,
    xyz_ptr, feat_ptr, scale_ptr, rot_ptr, op_ptr,
    n_gc, G: tl.constexpr, FEAT_D: tl.constexpr,
    max_dist, max_scaling,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < n_gc
    p = tl.load(pos_ptr + idx, mask=m, other=-1).to(tl.int64)
    keep = m & (p >= 0)
    base_g = idx.to(tl.int64) * G
    x0 = tl.load(g_ptr + base_g + 0, mask=keep, other=0.0).to(tl.float32)
    x1 = tl.load(g_ptr + base_g + 1, mask=keep, other=0.0).to(tl.float32)
    x2 = tl.load(g_ptr + base_g + 2, mask=keep, other=0.0).to(tl.float32)
    depth = tl.sigmoid((x0 + x1 + x2) * (1.0 / 3.0)) * max_dist
    ro_b = idx.to(tl.int64) * 3
    p3 = p * 3
    for c in tl.static_range(3):
        ro_c = tl.load(ro_ptr + ro_b + c, mask=keep, other=0.0)
        rd_c = tl.load(rd_ptr + ro_b + c, mask=keep, other=0.0)
        tl.store(xyz_ptr + p3 + c, ro_c + depth * rd_c, mask=keep)
    pf = p * FEAT_D
    for c in range(FEAT_D):
        fc = tl.load(g_ptr + base_g + 3 + c, mask=keep, other=0.0).to(tl.float32)
        tl.store(feat_ptr + pf + c, fc, mask=keep)
    for c in tl.static_range(3):
        sc = tl.load(g_ptr + base_g + 3 + FEAT_D + c, mask=keep, other=0.0).to(tl.float32) - 2.3
        sc = tl.minimum(sc, max_scaling)
        tl.store(scale_ptr + p3 + c, sc, mask=keep)
    p4 = p * 4
    for c in tl.static_range(4):
        rc = tl.load(g_ptr + base_g + 3 + FEAT_D + 3 + c, mask=keep, other=0.0).to(tl.float32)
        tl.store(rot_ptr + p4 + c, rc, mask=keep)
    oc = tl.load(g_ptr + base_g + 3 + FEAT_D + 7, mask=keep, other=0.0).to(tl.float32) - 2.0
    tl.store(op_ptr + p, oc, mask=keep)


def _compress_one_exp_to_cpu_bytes(t: torch.Tensor, kind: str, chunk=_HUFF_CHUNK):
    """Compress a CUDA tensor's exponents losslessly using canonical Huffman; return dict of CPU uint8 parts."""
    dev = t.device
    flat = t.contiguous().reshape(-1)
    n = flat.numel()
    if kind == "bf16":
        u = flat.view(torch.uint16).int()
        exp = ((u >> 7) & 0xFF).to(torch.uint8)
        payload = [(((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8).cpu()]
        del u
    elif kind == "fp16":
        u = flat.view(torch.uint16).int()
        exp = ((u >> 10) & 0x1F).to(torch.uint8)
        lo = (u & 0xFF).to(torch.uint8).cpu()
        hm = (((u >> 15) << 2) | ((u >> 8) & 0x3)).to(torch.uint8)
        del u
        pad = (-n) % 8
        if pad:
            hm = torch.cat([hm, torch.zeros(pad, dtype=torch.uint8, device=dev)])
        h8 = hm.view(-1, 8).int()
        v24 = h8[:,0] | (h8[:,1]<<3) | (h8[:,2]<<6) | (h8[:,3]<<9) | (h8[:,4]<<12) | (h8[:,5]<<15) | (h8[:,6]<<18) | (h8[:,7]<<21)
        hm_p = torch.stack([(v24 & 0xFF), ((v24 >> 8) & 0xFF), ((v24 >> 16) & 0xFF)], dim=1).to(torch.uint8).reshape(-1)
        hm_p = torch.cat([hm_p, torch.zeros(1, dtype=torch.uint8, device=dev)]).cpu()
        del hm, h8, v24
        payload = [lo, hm_p]
    elif kind == "fp32":
        u = flat.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        exp = ((u >> 23) & 0xFF).to(torch.uint8)
        b0 = (u & 0xFF).to(torch.uint8).cpu()
        b1 = ((u >> 8) & 0xFF).to(torch.uint8).cpu()
        b2 = (((u >> 16) & 0x7F) | (((u >> 31) & 1) << 7)).to(torch.uint8).cpu()
        del u
        payload = [b0, b1, b2]
    else:
        raise ValueError(kind)

    counts = torch.bincount(exp.int(), minlength=256).cpu().tolist()
    enc_code, enc_len, esc_c, esc_l, lut = _build_canonical_huff_max8(counts, max_len=8)
    n_chunks = (n + chunk - 1) // chunk
    stride_bytes = chunk * 2 + 16
    tmp_bs = torch.empty(n_chunks * stride_bytes, dtype=torch.uint8, device=dev)
    lens = torch.empty(n_chunks, dtype=torch.int32, device=dev)
    _huff_encode_exp_kernel[(n_chunks,)](
        exp, enc_code.to(dev), enc_len.to(dev), tmp_bs, lens, n, esc_c, esc_l,
        CHUNK=chunk, STRIDE_BYTES=stride_bytes, num_warps=1,
    )
    del exp
    offs = torch.zeros(n_chunks, dtype=torch.int32, device=dev)
    cs = torch.cumsum(lens, dim=0)
    if n_chunks > 1:
        offs[1:].copy_(cs[:-1])
    total_bytes = int(cs[-1].item())
    bs = torch.zeros(total_bytes + 4, dtype=torch.uint8, device=dev)
    _compact_chunks_kernel[(n_chunks,)](tmp_bs, stride_bytes, offs, lens, bs, n_chunks, BLOCK=256, num_warps=4)
    del tmp_bs, lens, cs
    bs_cpu = bs.cpu()
    offs_cpu = offs.cpu().view(torch.uint8)
    lut_cpu = lut.view(torch.uint8)
    del bs, offs
    return dict(kind=kind, shape=tuple(t.shape), n=n, n_chunks=n_chunks, payload=payload, bs=bs_cpu, offs=offs_cpu, lut=lut_cpu)


def _pack_entries_into_gpu_slab(entries, dev):
    """Pack a list of CPU compressed entries into one exact-sized contiguous GPU uint8 slab."""
    def _align4(x):
        return (x + 3) & ~3
    parts = []
    metas = []
    cur = 0
    for e in entries:
        p_offs = []
        for p in e["payload"]:
            cur = _align4(cur)
            p_offs.append(cur)
            parts.append((cur, p))
            cur += p.numel()
        cur = _align4(cur)
        bs_off = cur
        parts.append((cur, e["bs"]))
        cur += e["bs"].numel()
        cur = _align4(cur)
        offs_off = cur
        parts.append((cur, e["offs"]))
        cur += e["offs"].numel()
        cur = _align4(cur)
        lut_off = cur
        parts.append((cur, e["lut"]))
        cur += e["lut"].numel()
        metas.append((e["kind"], e["shape"], e["n"], e["n_chunks"], p_offs, bs_off, offs_off, lut_off))
    slab_cpu = torch.zeros(cur, dtype=torch.uint8)
    for off, t_cpu in parts:
        slab_cpu[off:off + t_cpu.numel()].copy_(t_cpu)
    slab_gpu = slab_cpu.to(dev)
    del slab_cpu, parts
    # Return GPU tensor views per entry
    handles = []
    for kind, shape, n, n_chunks, p_offs, bs_off, offs_off, lut_off in metas:
        p_g = [slab_gpu[o:] for o in p_offs]
        bs_g = slab_gpu[bs_off:]
        offs_g = slab_gpu[offs_off:offs_off + n_chunks * 4].view(torch.int32)
        lut_g = slab_gpu[lut_off:lut_off + 256 * 2].view(torch.uint16)
        handles.append((kind, shape, n, n_chunks, p_g, bs_g, offs_g, lut_g))
    return slab_gpu, handles


@triton.jit
def _dequant_q8_g64_to_bf16_kernel(
    q_ptr, sc_ptr, out_ptr, n_elems, G: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < n_elems
    q = tl.load(q_ptr + idx, mask=m, other=0).to(tl.float32)
    sc = tl.load(sc_ptr + (idx // G), mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + idx, (q * sc).to(tl.bfloat16), mask=m)


def _quantize_q8_group_to_cpu(t: torch.Tensor, group=64):
    flat = t.detach().contiguous().reshape(-1)
    n = flat.numel()
    assert n % group == 0
    wg = flat.float().view(-1, group)
    amax = wg.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    sc = (amax / 127.0).clamp(min=1e-6).to(torch.float16)
    q = torch.round(wg / sc.float()).clamp(-127, 127).to(torch.int8).reshape(-1)
    return dict(kind="q8", group=group, shape=tuple(t.shape), n=n, q=q.cpu().view(torch.uint8), sc=sc.reshape(-1).cpu().view(torch.uint8))


@triton.jit
def _dequant_q6_g64_to_bf16_kernel(
    p_ptr, sc_ptr, out_ptr, n_elems, G: tl.constexpr, BLOCK4: tl.constexpr,
):
    pid = tl.program_id(0)
    g4 = pid * BLOCK4 + tl.arange(0, BLOCK4)
    idx0 = g4 * 4
    m4 = idx0 < n_elems
    bbase = g4 * 3
    b0 = tl.load(p_ptr + bbase + 0, mask=m4, other=0).to(tl.uint32)
    b1 = tl.load(p_ptr + bbase + 1, mask=m4, other=0).to(tl.uint32)
    b2 = tl.load(p_ptr + bbase + 2, mask=m4, other=0).to(tl.uint32)
    v24 = b0 | (b1 << 8) | (b2 << 16)
    sc = tl.load(sc_ptr + (idx0 // G), mask=m4, other=0.0).to(tl.float32)
    q0 = ((v24 & 63).to(tl.int32) - 32).to(tl.float32) * sc
    q1 = (((v24 >> 6) & 63).to(tl.int32) - 32).to(tl.float32) * sc
    q2 = (((v24 >> 12) & 63).to(tl.int32) - 32).to(tl.float32) * sc
    q3 = (((v24 >> 18) & 63).to(tl.int32) - 32).to(tl.float32) * sc
    tl.store(out_ptr + idx0 + 0, q0.to(tl.bfloat16), mask=idx0 + 0 < n_elems)
    tl.store(out_ptr + idx0 + 1, q1.to(tl.bfloat16), mask=idx0 + 1 < n_elems)
    tl.store(out_ptr + idx0 + 2, q2.to(tl.bfloat16), mask=idx0 + 2 < n_elems)
    tl.store(out_ptr + idx0 + 3, q3.to(tl.bfloat16), mask=idx0 + 3 < n_elems)


def _quantize_q6_group_to_cpu(t: torch.Tensor, group=64):
    flat = t.detach().contiguous().reshape(-1)
    n = flat.numel()
    assert n % group == 0 and group % 4 == 0
    wg = flat.float().view(-1, group)
    amax = wg.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    sc = (amax / 31.0).clamp(min=1e-6).to(torch.float16)
    q = (torch.round(wg / sc.float()).clamp(-31, 31).to(torch.int32) + 32).view(-1, 4)
    v24 = q[:, 0] | (q[:, 1] << 6) | (q[:, 2] << 12) | (q[:, 3] << 18)
    p = torch.stack([(v24 & 0xFF), ((v24 >> 8) & 0xFF), ((v24 >> 16) & 0xFF)], dim=1).to(torch.uint8).reshape(-1)
    return dict(kind="q6", group=group, shape=tuple(t.shape), n=n, q=p.cpu(), sc=sc.reshape(-1).cpu().view(torch.uint8))


def _pack_q8_and_huff_into_gpu_slab(q8_entries, huff_entries, dev):
    def _align4(x):
        return (x + 3) & ~3
    parts = []
    q8_metas = []
    huff_metas = []
    cur = 0
    for e in q8_entries:
        cur = _align4(cur)
        q_off = cur
        parts.append((cur, e["q"]))
        cur += e["q"].numel()
        cur = _align4(cur)
        sc_off = cur
        parts.append((cur, e["sc"]))
        cur += e["sc"].numel()
        q8_metas.append((e["kind"], e["shape"], e["n"], e["group"], q_off, sc_off))
    for e in huff_entries:
        p_offs = []
        for p in e["payload"]:
            cur = _align4(cur)
            p_offs.append(cur)
            parts.append((cur, p))
            cur += p.numel()
        cur = _align4(cur)
        bs_off = cur
        parts.append((cur, e["bs"]))
        cur += e["bs"].numel()
        cur = _align4(cur)
        offs_off = cur
        parts.append((cur, e["offs"]))
        cur += e["offs"].numel()
        cur = _align4(cur)
        lut_off = cur
        parts.append((cur, e["lut"]))
        cur += e["lut"].numel()
        huff_metas.append((e["kind"], e["shape"], e["n"], e["n_chunks"], p_offs, bs_off, offs_off, lut_off))

    slab_cpu = torch.zeros(cur, dtype=torch.uint8)
    for off, t_cpu in parts:
        slab_cpu[off:off + t_cpu.numel()].copy_(t_cpu)
    slab_gpu = slab_cpu.to(dev)
    del slab_cpu, parts

    q8_handles = []
    for kind, shape, n, group, q_off, sc_off in q8_metas:
        if kind == "q6":
            q_g = slab_gpu[q_off:q_off + (n * 3) // 4]
        else:
            q_g = slab_gpu[q_off:q_off + n].view(torch.int8)
        n_g = n // group
        sc_g = slab_gpu[sc_off:sc_off + n_g * 2].view(torch.float16)
        q8_handles.append((kind, shape, n, group, q_g, sc_g))
    huff_handles = []
    for kind, shape, n, n_chunks, p_offs, bs_off, offs_off, lut_off in huff_metas:
        p_g = [slab_gpu[o:] for o in p_offs]
        bs_g = slab_gpu[bs_off:]
        offs_g = slab_gpu[offs_off:offs_off + n_chunks * 4].view(torch.int32)
        lut_g = slab_gpu[lut_off:lut_off + 256 * 2].view(torch.uint16)
        huff_handles.append((kind, shape, n, n_chunks, p_g, bs_g, offs_g, lut_g))
    return slab_gpu, q8_handles, huff_handles


def _decode_to_buf(handle, out_buf):
    if handle[0] == "q6":
        _, shape, n, group, p_g, sc_g = handle
        out_v = out_buf[:n].view(torch.bfloat16)
        _dequant_q6_g64_to_bf16_kernel[(triton.cdiv(n // 4, 256),)](
            p_g, sc_g, out_v, n, G=group, BLOCK4=256, num_warps=4,
        )
        return out_v.view(shape)
    if handle[0] == "q8":
        _, shape, n, group, q_g, sc_g = handle
        out_v = out_buf[:n].view(torch.bfloat16)
        _dequant_q8_g64_to_bf16_kernel[(triton.cdiv(n, 1024),)](
            q_g, sc_g, out_v, n, G=group, BLOCK=1024, num_warps=4,
        )
        return out_v.view(shape)
    kind, shape, n, n_chunks, p_g, bs_g, offs_g, lut_g = handle
    out_u16 = out_buf[:n].view(torch.uint16)
    grid = (triton.cdiv(n_chunks, 64),)
    if kind == "bf16":
        _huff_decode_bf16_vec_kernel[grid](
            p_g[0], bs_g, offs_g, lut_g, out_u16, n, CHUNK=_HUFF_CHUNK, N_LANES=64, num_warps=4,
        )
        return out_buf[:n].view(torch.bfloat16).view(shape)
    elif kind == "fp16":
        _huff_decode_fp16_vec_kernel[grid](
            p_g[0], p_g[1], bs_g, offs_g, lut_g, out_u16, n, CHUNK=_HUFF_CHUNK, N_LANES=64, num_warps=4,
        )
        return out_buf[:n].view(torch.float16).view(shape)
    raise ValueError(kind)


def _pack_weights_lossless_gpu(model):
    """Pack blocks' linear/fast weights in per-group-64 INT8 and unused depth_anything FP32 weights via lossless Huffman."""
    if getattr(model, "_weights_packed", False):
        return
    model._weights_packed = True
    dev = next(model.blocks.parameters()).device

    if isinstance(model.tokenizer[1], nn.Linear) and model.tokenizer[1].weight.dtype == torch.float32:
        model.tokenizer[1].weight.data = model.tokenizer[1].weight.data.to(torch.bfloat16)

    q8_entries = []
    for i, blk in enumerate(model.blocks):
        ml = blk.module_list
        for m in (ml[0]["f"].to_qkv, ml[0]["f"].c_proj, ml[1]["f"].to_qkv, ml[1]["f"].c_proj, ml[2]["f"].c_fc, ml[2]["f"].c_proj):
            p = m.weight
            if p.dtype in (torch.float32, torch.bfloat16) and p.numel() > 0:
                q8_entries.append(_quantize_q6_group_to_cpu(p.data, group=64))
                m.weight = nn.Parameter(torch.empty(0, dtype=torch.bfloat16, device=dev), requires_grad=False)
                del p
    n_lin = len(q8_entries)

    for i, blk in enumerate(model.blocks):
        t = blk.module_list[1]["f"]
        for attr in ("w0", "w1", "w2"):
            p = getattr(t, attr)
            if p.dtype in (torch.float32, torch.bfloat16) and p.numel() > 0:
                q8_entries.append(_quantize_q6_group_to_cpu(p.data, group=64))
                setattr(t, attr, nn.Parameter(torch.empty(0, dtype=torch.bfloat16, device=dev), requires_grad=False))
                del p
    n_fw = len(q8_entries) - n_lin

    huff_entries = []
    tiny_params = []
    if hasattr(model, "depth_anything"):
        for name, p in list(model.depth_anything.named_parameters()):
            if p.is_cuda and p.numel() > 0:
                parts = name.split(".")
                mod = model.depth_anything
                for part in parts[:-1]:
                    mod = getattr(mod, part)
                attr = parts[-1]
                if p.dtype == torch.float32 and p.numel() >= 4096:
                    w_src = p.data
                    setattr(mod, attr, nn.Parameter(torch.empty(0, dtype=torch.float32, device=dev), requires_grad=False))
                    del p
                    huff_entries.append(_compress_one_exp_to_cpu_bytes(w_src, "fp32"))
                    del w_src
                else:
                    t_cpu = p.data.cpu().clone()
                    setattr(mod, attr, nn.Parameter(torch.empty(0, dtype=t_cpu.dtype, device=dev), requires_grad=False))
                    del p
                    tiny_params.append((mod, attr, t_cpu))

    for root in (model.blocks, model.input_layernorm, model.tokenizer, model.decoder):
        for name, p in list(root.named_parameters()):
            if p.is_cuda and p.numel() > 0:
                parts = name.split(".") if name else []
                mod = root
                for part in parts[:-1]:
                    mod = getattr(mod, part)
                attr = parts[-1]
                t_cpu = p.data.cpu().clone()
                setattr(mod, attr, nn.Parameter(torch.empty(0, dtype=t_cpu.dtype, device=dev), requires_grad=False))
                del p
                tiny_params.append((mod, attr, t_cpu))

    torch.cuda.empty_cache()
    slab, q8_handles, huff_handles = _pack_q8_and_huff_into_gpu_slab(q8_entries, huff_entries, dev)
    del q8_entries, huff_entries
    for mod, attr, t_cpu in tiny_params:
        setattr(mod, attr, nn.Parameter(t_cpu.to(dev), requires_grad=False))
    del tiny_params
    model._weight_slab = slab
    lin_handles = q8_handles[:n_lin]
    fw_handles = q8_handles[n_lin:n_lin + n_fw]
    model._lin_handles = [lin_handles[i * 6:(i + 1) * 6] for i in range(model.num_layers)]
    model._fw_handles = [fw_handles[i * 3:(i + 1) * 3] for i in range(model.num_layers)]
    model._da_handles = huff_handles
    torch.cuda.empty_cache()


def _compute_rays_patch_chunk(fxfycxcy, c2w, wp, ps, ts, te):
    """Compute (ro, rd) of shape (B, (te-ts)*ps*ps, 3) for patch range [ts, te) matching (v h w ph pw) order."""
    B = fxfycxcy.size(0)
    dev = c2w.device
    t = torch.arange(ts, te, device=dev)
    hh = t // wp
    ww = t % wp
    dy = torch.arange(ps, device=dev)
    dx = torch.arange(ps, device=dev)
    idx_y = (hh[:, None, None] * ps + dy[None, :, None]).expand(-1, ps, ps).reshape(1, -1).expand(B, -1)
    idx_x = (ww[:, None, None] * ps + dx[None, None, :]).expand(-1, ps, ps).reshape(1, -1).expand(B, -1)
    fx = fxfycxcy[:, 0:1]
    fy = fxfycxcy[:, 1:2]
    cx = fxfycxcy[:, 2:3]
    cy = fxfycxcy[:, 3:4]
    x = (idx_x + 0.5 - cx) / fx
    y = (idx_y + 0.5 - cy) / fy
    z = torch.ones_like(x)
    ray_d = torch.stack([x, y, z], dim=1)  # (B, 3, n_gc)
    ray_d = torch.bmm(c2w[:, :3, :3], ray_d)
    ray_d = ray_d / torch.norm(ray_d, dim=1, keepdim=True)
    ray_d = ray_d.transpose(1, 2).contiguous()  # (B, n_gc, 3)
    ray_o = c2w[:, :3, 3].unsqueeze(1).expand(B, ray_d.size(1), 3).contiguous()
    return ray_o, ray_d


# ---------------------------------------------------------------------------
# Original geometry / model helpers
# ---------------------------------------------------------------------------

def compute_rays(fxfycxcy, c2w, h, w):
    b, v = fxfycxcy.size(0), fxfycxcy.size(1)
    idx_x = torch.arange(w, device=c2w.device)[None, :].expand(h, -1)
    idx_y = torch.arange(h, device=c2w.device)[:, None].expand(-1, w)
    idx_x = idx_x.flatten().expand(b * v, -1)
    idx_y = idx_y.flatten().expand(b * v, -1)
    fxfycxcy = fxfycxcy.reshape(b * v, 4)
    c2w = c2w.reshape(b * v, 4, 4)
    x = (idx_x + 0.5 - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]
    y = (idx_y + 0.5 - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]
    z = torch.ones_like(x)
    ray_d = torch.stack([x, y, z], dim=1)
    ray_d = torch.bmm(c2w[:, :3, :3], ray_d)
    ray_d = ray_d / torch.norm(ray_d, dim=1, keepdim=True)
    ray_o = c2w[:, :3, 3:4].expand(b * v, -1, h * w)
    ray_o = ray_o.reshape(b, v, 3, h, w)
    ray_d = ray_d.reshape(b, v, 3, h, w)
    return ray_o, ray_d

gs_renderer = GaussianRenderer.apply

class Renderer(nn.Module):
    def __init__(self, config, sh_degree=None):
        super().__init__()
        self.config = config

    @torch.amp.custom_fwd(cast_inputs=torch.float32, device_type='cuda')
    def forward(self, xyz, features, scaling, rotation, opacity, C2W, fxfycxcy, W, H, sh_degree, near_plane, far_plane):
        renderings = gs_renderer(xyz, features, scaling, rotation, opacity, C2W, fxfycxcy, W, H, sh_degree, near_plane, far_plane).permute(0, 1, 4, 2, 3)
        depth = renderings[:, :, 3:4]
        return edict(render=renderings[:, :, :3], depth=depth)

def prepare_input_target(data, config):
    input, target, virtual = {}, {}, {}
    if config.training.get("sample_ar", False) or config.training.get("sample_mixed_length", False):
        num_input_views = data['num_input_views'][0].item()
        num_virtual_views = num_input_views
        num_target_views = num_input_views
    else:
        num_input_views = config.training.num_input_views
        num_target_views = config.training.num_target_views
        num_virtual_views = config.training.num_virtual_views
    
    target_idx = None
    for key, value in data.items():
        if key.startswith('virtual'):
            continue
        elif key in ['apos', 'scene_scale', 'num_input_views', 'scene_name']:
            input[key] = value
            continue
        input[key] = value[:, :num_input_views]
        if target_idx is None:
            bsz, num_views = value.shape[:2]
            if config.training.target_has_input:
                target_idx = np.array([random.sample(range(num_views), num_target_views) for _ in range(bsz)])
            else:
                target_idx = np.array([np.arange(num_input_views, data['image'][i].size(0)).tolist() for i in range(bsz)])
            target_idx = torch.from_numpy(target_idx).long().to(value.device)
        value_index = target_idx.reshape(target_idx.size(0), target_idx.size(1), *[1] * (value.dim() - 2)) if value.dim() > 2 else target_idx
        target[key] = torch.gather(value, dim=1, index=value_index.expand(-1, -1, *value.size()[2:]))
    virtual = {k[len("virtual_"):]: data[k] for k in data.keys() if k.startswith("virtual_")}
    return edict(input), edict(target), edict(virtual)


def _get_seq_slice(inp_tok, qry_tok, s, e):
    ni = inp_tok.size(1)
    if e <= ni:
        yield inp_tok, s, e
    elif s >= ni:
        yield qry_tok, s - ni, e - ni
    else:
        yield inp_tok, s, ni
        yield qry_tok, 0, e - ni


def _run_chunked_self_attn(ln_mod, attn_mod, w_qkv, w_proj, inp_tok, qry_tok, num_views_in, num_views_qry, num_img_tokens):
    dh = attn_mod.head_dim
    causal = attn_mod.causal
    use_qk_norm = attn_mod.use_qk_norm
    b_qkv = attn_mod.to_qkv.bias
    b_proj = attn_mod.c_proj.bias
    for buf, nv in ((inp_tok, num_views_in), (qry_tok, num_views_qry)):
        B, _, D = buf.shape
        nh = D // dh
        for v in range(nv):
            s = v * num_img_tokens
            e = s + num_img_tokens
            x_v = buf[:, s:e, :]
            h = ln_mod(x_v)
            qkv = F.linear(h, w_qkv, b_qkv)
            del h
            q, k, v_t = qkv.view(B, num_img_tokens, 3, nh, dh).permute(2, 0, 3, 1, 4)
            mm_dt = v_t.dtype
            v_c = v_t.contiguous()
            if use_qk_norm:
                q = attn_mod.q_norm(q).to(mm_dt)
                k = attn_mod.k_norm(k).to(mm_dt)
            else:
                q = q.contiguous()
                k = k.contiguous()
            del qkv
            o = F.scaled_dot_product_attention(q, k, v_c, is_causal=causal)
            del q, k, v_c
            o = o.transpose(1, 2).reshape(B, num_img_tokens, D)
            o = F.linear(o, w_proj, b_proj)
            x_v.add_(o)
            del o


def _run_chunked_mlp(ln_mod, mlp_mod, w_fc, w_proj, buf, chunk_size=2048):
    b_fc = mlp_mod.c_fc.bias
    b_proj = mlp_mod.c_proj.bias
    L = buf.size(1)
    for s in range(0, L, chunk_size):
        e = min(s + chunk_size, L)
        x_c = buf[:, s:e, :]
        h = ln_mod(x_c)
        h = F.linear(h, w_fc, b_fc)
        h = mlp_mod.gelu(h)
        h = F.linear(h, w_proj, b_proj)
        x_c.add_(h)
        del h


def _run_chunked_fast_weight_ttt(
    ln_mod,
    ttt_mod,
    w_qkv,
    w_proj,
    fw_handles,
    lin_buf,
    inp_tok,
    qry_tok,
    ttt_config,
    skip_apply_before=0,
    chunk_size=1024,
):
    lact_mod = sys.modules[type(ttt_mod).__module__]
    zeropower_via_newtonschulz5 = lact_mod.zeropower_via_newtonschulz5

    B = inp_tok.size(0)
    D = inp_tok.size(2)
    H_ttt = ttt_mod.num_heads
    dh = ttt_mod.head_dim
    lr_dim = ttt_mod.lr_dim
    muon_steps = ttt_mod.muon_update_steps
    x_dtype = inp_tok.dtype
    use_bf16 = torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16
    mm_dtype = torch.bfloat16 if use_bf16 else x_dtype
    fast_1h = (H_ttt == 1)

    qkv_b = ttt_mod.to_qkv.bias
    proj_b = ttt_mod.c_proj.bias
    w_q = w_qkv[:D]
    w_kv = w_qkv[D:]
    b_q = qkv_b[:D] if qkv_b is not None else None
    b_kv = qkv_b[D:] if qkv_b is not None else None
    base_lr_inv = ttt_mod.base_lr_inv

    h_w0, h_w1, h_w2 = fw_handles
    # Disjoint half of lin_buf after w_qkv (3*D*D) + w_proj (1*D*D) for single-matrix fp16 decode
    fw_tmp = lin_buf[4 * D * D:]

    # Decode initial fast weights once into mm_dtype for Pass 1 (do NOT keep 27 MiB FP32 copies during chunk loop)
    def _decode_fw_fp32(h):
        return _decode_to_buf(h, fw_tmp).to(torch.float32).repeat(B, 1, 1)

    # Check if full scan has a single update step (common case): avoid holding FP32 copies across chunk loop!
    is_single_update = (len(ttt_config) >= 1 and ttt_config[0][2] and ttt_config[0][3] and not any(st[2] for st in ttt_config[1:]))

    if not is_single_update:
        w0 = _decode_fw_fp32(h_w0)
        w1 = _decode_fw_fp32(h_w1)
        w2 = _decode_fw_fp32(h_w2)
        w0_norm = w0.detach().norm(dim=1, keepdim=True)
        w1_norm = w1.detach().norm(dim=1, keepdim=True)
        w2_norm = w2.detach().norm(dim=1, keepdim=True)
    else:
        w0 = w1 = w2 = None
        w0_norm = w1_norm = w2_norm = None

    for start, end, fast_weight, update, apply in ttt_config:
        w0_now, w1_now, w2_now = w0, w1, w2
        if fast_weight:
            if is_single_update:
                t0 = _decode_to_buf(h_w0, fw_tmp)
                w0_m = t0.to(mm_dtype).repeat(B, 1, 1)
                t1 = _decode_to_buf(h_w1, fw_tmp)
                w1_mt = t1.transpose(-1, -2).contiguous().to(mm_dtype).repeat(B, 1, 1)
                t2 = _decode_to_buf(h_w2, fw_tmp)
                w2_m = t2.to(mm_dtype).repeat(B, 1, 1)
                del t0, t1, t2
                w0_grad = torch.zeros((B, *h_w0[1][1:]), dtype=torch.float32, device=inp_tok.device)
                w1_grad = torch.zeros((B, *h_w1[1][1:]), dtype=torch.float32, device=inp_tok.device)
                w2_grad = torch.zeros((B, *h_w2[1][1:]), dtype=torch.float32, device=inp_tok.device)
            else:
                w0_m = w0_now.to(mm_dtype)
                w1_mt = w1_now.transpose(-1, -2).contiguous().to(mm_dtype)
                w2_m = w2_now.to(mm_dtype)
                w0_grad = torch.zeros_like(w0, dtype=torch.float32)
                w1_grad = torch.zeros_like(w1, dtype=torch.float32)
                w2_grad = torch.zeros_like(w2, dtype=torch.float32)

            for buf, ls, le in _get_seq_slice(inp_tok, qry_tok, start, end):
                for s in range(ls, le, chunk_size):
                    e = min(s + chunk_size, le)
                    Lc = e - s
                    x_c = buf[:, s:e, :]
                    h_c = ln_mod(x_c)
                    kv = F.silu(F.linear(h_c, w_kv, b_kv), inplace=True)
                    if fast_1h:
                        ki, vi = kv.chunk(2, dim=-1)
                    else:
                        ki, vi = kv.view(B, Lc, 2, H_ttt, dh).permute(2, 0, 3, 1, 4).reshape(2, B * H_ttt, Lc, dh)
                    kn = (ki.norm(dim=2, keepdim=True) + 1e-5).to(x_dtype)
                    ki = (ki / kn).to(mm_dtype)
                    vi = vi.to(mm_dtype)
                    with torch.autocast(device_type="cuda", enabled=False):
                        lr = ttt_mod.lr_fc(h_c.float())
                    del h_c, kn
                    lr = F.softplus(lr.float() + base_lr_inv)
                    if fast_1h and lr_dim == 1:
                        lr0i, lr1i, lr2i = lr.chunk(3, dim=-1)
                    else:
                        lr0i, lr1i, lr2i = lr.view(B, Lc, H_ttt, 3, lr_dim).permute(3, 0, 2, 1, 4).reshape(3, B * H_ttt, Lc, lr_dim)
                    del lr

                    # 3 chunk buffers only; fused Triton kernel updates all 3 in-place
                    gate_buf = torch.bmm(ki, w0_m)
                    hbm_buf = torch.bmm(ki, w2_m)
                    dhid_buf = torch.bmm(vi, w1_mt)
                    n_el = gate_buf.numel()
                    _ttt_act_bwd_inplace_kernel[(triton.cdiv(n_el, 1024),)](
                        gate_buf, hbm_buf, dhid_buf, n_el, BLOCK=1024, num_warps=4,
                    )
                    # After kernel: hbm_buf = hidden, dhid_buf = dhidden_before_mul, gate_buf = dgate_before_act
                    w1_grad.add_(torch.bmm((hbm_buf * lr1i).to(mm_dtype).transpose(-1, -2), vi).float())
                    del hbm_buf, lr1i, vi
                    w0_grad.add_(torch.bmm((ki * lr0i).to(mm_dtype).transpose(-1, -2), gate_buf).float())
                    del lr0i, gate_buf
                    w2_grad.add_(torch.bmm((ki * lr2i).to(mm_dtype).transpose(-1, -2), dhid_buf).float())
                    del ki, lr2i, dhid_buf, kv

            if is_single_update:
                # Release Pass-1 bf16 weights before promoting one matrix at a time in FP32
                del w0_m, w1_mt, w2_m
                w0_f = _decode_fw_fp32(h_w0)
                n0 = w0_f.detach().norm(dim=1, keepdim=True)
                w0_f = w0_f + zeropower_via_newtonschulz5(w0_grad, muon_steps)
                del w0_grad
                w0_m_new = (w0_f / (w0_f.norm(dim=1, keepdim=True) + 1e-5) * n0).to(mm_dtype)
                del w0_f, n0

                w1_f = _decode_fw_fp32(h_w1)
                n1 = w1_f.detach().norm(dim=1, keepdim=True)
                w1_f = w1_f + zeropower_via_newtonschulz5(w1_grad, muon_steps)
                del w1_grad
                w1_m_new = (w1_f / (w1_f.norm(dim=1, keepdim=True) + 1e-5) * n1).to(mm_dtype)
                del w1_f, n1

                w2_f = _decode_fw_fp32(h_w2)
                n2 = w2_f.detach().norm(dim=1, keepdim=True)
                w2_f = w2_f + zeropower_via_newtonschulz5(w2_grad, muon_steps)
                del w2_grad
                w2_m_new = (w2_f / (w2_f.norm(dim=1, keepdim=True) + 1e-5) * n2).to(mm_dtype)
                del w2_f, n2
            else:
                del w0_m, w1_mt, w2_m
                w1_grad = zeropower_via_newtonschulz5(w1_grad, muon_steps)
                w0_grad = zeropower_via_newtonschulz5(w0_grad, muon_steps)
                w2_grad = zeropower_via_newtonschulz5(w2_grad, muon_steps)
                w1_now = w1_now + w1_grad
                w0_now = w0_now + w0_grad
                w2_now = w2_now + w2_grad
                del w0_grad, w1_grad, w2_grad
                w0_now = w0_now / (w0_now.norm(dim=1, keepdim=True) + 1e-5) * w0_norm
                w1_now = w1_now / (w1_now.norm(dim=1, keepdim=True) + 1e-5) * w1_norm
                w2_now = w2_now / (w2_now.norm(dim=1, keepdim=True) + 1e-5) * w2_norm
                if update:
                    w0, w1, w2 = w0_now, w1_now, w2_now

        if apply:
            a_start = max(start, skip_apply_before)
            if a_start >= end:
                continue
            if is_single_update:
                w0_m, w1_m, w2_m = w0_m_new, w1_m_new, w2_m_new
            else:
                w0_m = w0_now.to(mm_dtype)
                w1_m = w1_now.to(mm_dtype)
                w2_m = w2_now.to(mm_dtype)
            for buf, ls, le in _get_seq_slice(inp_tok, qry_tok, a_start, end):
                for s in range(ls, le, chunk_size):
                    e = min(s + chunk_size, le)
                    Lc = e - s
                    x_c = buf[:, s:e, :]
                    h_c = ln_mod(x_c)
                    qi = F.silu(F.linear(h_c, w_q, b_q), inplace=True)
                    del h_c
                    if not fast_1h:
                        qi = qi.view(B, Lc, H_ttt, dh).transpose(1, 2).reshape(B * H_ttt, Lc, dh)
                    qi = (qi / (qi.norm(dim=2, keepdim=True) + 1e-5).to(x_dtype)).to(mm_dtype)
                    g = F.silu(torch.bmm(qi, w0_m), inplace=True)
                    g.mul_(torch.bmm(qi, w2_m))
                    del qi
                    oi = torch.bmm(g, w1_m)
                    del g
                    if not fast_1h:
                        oi = oi.view(B, H_ttt, Lc, dh).transpose(1, 2).reshape(B, Lc, D)
                    oi = ttt_mod.o_norm(oi)
                    oi = F.linear(oi, w_proj, proj_b)
                    x_c.add_(oi)
                    del oi
            if not is_single_update:
                del w0_m, w1_m, w2_m

    if is_single_update:
        del w0_m_new, w1_m_new, w2_m_new


class tttLRM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        if self.config.training.depth_loss_weight > 0.0:
            if self.config.model.get('use_moge', False):
                from moge.model.v2 import MoGeModel
                self.depth_anything = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl")
            else:
                from depth_anything_v2.dpt import DepthAnythingV2
                model_configs = {
                    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
                    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
                    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
                }
                encoder = 'vits'
                self.depth_anything = DepthAnythingV2(**model_configs[encoder])
                self.depth_anything.load_state_dict(torch.load(f'depth_anything_v2/depth_anything_{encoder}.pth'))

            for param in self.depth_anything.parameters():
                param.requires_grad = False
        
        if self.config.training.perceptual_loss_weight > 0.0:
            self.perceptual_loss_module = PerceptualLoss()
            self.perceptual_loss_module.eval()
            for param in self.perceptual_loss_module.parameters():
                param.requires_grad = False

        self.dim = config.model.transformer.d
        self.num_input_views = config.training.num_input_views 
        self.ttt_scan = config.model.ttt_scan
        self.num_layers = config.model.transformer.n_layer
        self.dim = config.model.transformer.d
        self.patch_size = config.model.patch_size

        self.blocks = nn.ModuleList()
        for _ in range(self.num_layers):
            self.blocks.append(Block(dim=self.dim, bias=False, block_config=config.model.block_config))
        self.blocks.apply(_init_weights)

        self.tokenizer = nn.Sequential(
            Rearrange('b v c (hh ph) (ww pw) -> (b v) (hh ww) (ph pw c)', ph=self.patch_size, pw=self.patch_size),
            nn.Linear(config.model.in_channels * self.patch_size**2, self.dim, bias=False)
        )
        self.tokenizer.apply(_init_weights)
        self.input_layernorm = nn.LayerNorm(self.dim, bias=False)
        self.decoder = nn.Sequential(
            nn.LayerNorm(self.dim, bias=False),
            nn.Linear(self.dim, (3 + (config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1) * self.patch_size ** 2, bias=False)
        )
        self.decoder.apply(_init_weights)
        self.renderer = Renderer(config)

        # Store heavy transformer block linear/fast weights in BF16 from construction so
        # setup-time GPU placement never peaks at the full 1.51 GiB FP32 footprint.
        for blk in self.blocks:
            if hasattr(blk, "module_list") and len(blk.module_list) == 3:
                ml = blk.module_list
                for m in (
                    ml[0]["f"].to_qkv, ml[0]["f"].c_proj,
                    ml[1]["f"].to_qkv, ml[1]["f"].c_proj,
                    ml[2]["f"].c_fc, ml[2]["f"].c_proj,
                ):
                    if isinstance(m, nn.Linear) and m.weight.dtype == torch.float32:
                        m.weight.data = m.weight.data.to(torch.bfloat16)
                t = ml[1]["f"]
                for attr in ("w0", "w1", "w2"):
                    if hasattr(t, attr):
                        p = getattr(t, attr)
                        if p.dtype == torch.float32:
                            p.data = p.data.to(torch.bfloat16)

    def train(self, mode=True):
        super().train(mode)
        if self.config.training.perceptual_loss_weight > 0.0:
            self.perceptual_loss_module.eval()
        if self.config.training.depth_loss_weight > 0.0:
            self.depth_anything.eval()

    def get_overview(self):
        count_train_params = lambda model: sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        overview = edict(
            tokenizer=count_train_params(self.tokenizer),
            blocks=count_train_params(self.blocks)
            + count_train_params(self.input_layernorm),
            image_token_decoder=count_train_params(self.decoder),
        )
        return overview

    def compute_loss(self, rendering, target, xyz, c2w, opacity, disp_rel=None):
        B, V, _, H, W = rendering.size()
        rendering = rendering.reshape(B * V, -1, H, W)
        target = target.reshape(B * V, -1, H, W)

        l2_loss = F.mse_loss(rendering, target)
        psnr = -10.0 * torch.log10(l2_loss)
        psnr_values = compute_psnr(target, rendering)
        psnr_real = psnr_values.reshape(B, V).mean(dim=0).mean()

        perceptual_loss = torch.tensor(0.0).to(l2_loss.device)
        if self.config.training.get('perceptual_loss_weight', 0.0) > 0.0:
            perceptual_loss = self.perceptual_loss_module(rendering, target)

        opacity_loss = torch.tensor(0.0).to(l2_loss.device)
        if self.config.training.get('opacity_loss_weight', 0.0) > 0.0:
            opacity_loss = opacity.sigmoid().mean()

        depth_loss = torch.tensor(0.0).to(l2_loss.device)
        if self.config.training.get('depth_loss_weight', 0.0) > 0.0:
            xyz = xyz.flatten(3, 4)
            w2c = c2w.inverse()
            xyz_cam = torch.matmul(w2c[:, :, :3, :3], xyz) + w2c[:, :, :3, 3:4]
            depth = xyz_cam[:, :, 2:3, :]
            disp_rel = disp_rel.flatten(3,4)
            disp = 1.0 / depth.clamp(min=1e-2)
            disp_median = torch.median(disp, dim=-1, keepdim=True)[0]
            disp_var = (disp - disp_median).abs().mean(dim=-1, keepdim=True)
            disp_rel_median = torch.median(disp_rel, dim=-1, keepdim=True)[0]
            disp_rel_var = (disp_rel - disp_rel_median).abs().mean(dim=-1, keepdim=True)
            disp = (disp - disp_median) / (disp_var + 1e-6)
            disp_rel = (disp_rel - disp_rel_median) / (disp_rel_var + 1e-6)
            depth_loss = F.smooth_l1_loss(disp, disp_rel)

        loss = (
            self.config.training.l2_loss_weight * l2_loss
            + self.config.training.perceptual_loss_weight * perceptual_loss
            + self.config.training.opacity_loss_weight * opacity_loss
            + self.config.training.depth_loss_weight * depth_loss
        )
        loss_dict = {
            'loss': loss,
            'l2_loss': l2_loss,
            'psnr': psnr,
            'psnr_real': psnr_real,
            'perceptual_loss': perceptual_loss,
            'opacity_loss': opacity_loss,
            'depth_loss': depth_loss,
        }
        return edict(loss_dict)

    def _can_use_fast_lowmem(self, sp_world_size):
        if sp_world_size != 1 or torch.is_grad_enabled() or self.training:
            return False
        if not (torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16):
            return False
        if not hasattr(self.blocks[0], "module_list"):
            return False
        ml = self.blocks[0].module_list
        if len(ml) != 3:
            return False
        m0, m1, m2 = ml[0]["f"], ml[1]["f"], ml[2]["f"]
        if type(m0).__name__ != "SelfAttention" or type(m1).__name__ != "FastWeightGluMLPMultihead" or type(m2).__name__ != "MLP":
            return False
        if getattr(m1, "elastic_lambda", 0.0) > 0.0:
            return False
        return True

    def _reconstruct_lowmem(self, input, virtual):
        _pack_weights_lossless_gpu(self)

        num_input_views = input.image.size(1)
        num_virtual_views = virtual.c2w.size(1)
        B, V_in, C, H, W = input['image'].shape
        device = input['image'].device
        ps = self.patch_size
        hp, wp = H // ps, W // ps
        N_patches = hp * wp
        num_img_tokens = N_patches
        num_input_tokens = num_input_views * num_img_tokens
        num_target_tokens = num_virtual_views * num_img_tokens

        # 1. Stream tokenization view-by-view directly into separated BF16 input/query buffers (saves 377 MiB!)
        input_tokens = None
        query_tokens = None
        in_fxfy = input['fxfycxcy']
        in_c2w = input['c2w']
        in_img = input['image']
        tok_dtype = torch.bfloat16
        for v in range(num_input_views):
            ro, rd = compute_rays(in_fxfy[:, v:v+1], in_c2w[:, v:v+1], H, W)
            posed = torch.cat([ro, rd, torch.cross(ro, rd, dim=2), in_img[:, v:v+1] * 2.0 - 1.0], dim=2)
            del ro, rd
            tok = self.input_layernorm(self.tokenizer(posed).reshape(B, N_patches, self.dim))
            del posed
            if input_tokens is None:
                input_tokens = torch.empty((B, num_input_tokens, self.dim), dtype=tok_dtype, device=device)
            input_tokens[:, v * N_patches:(v + 1) * N_patches, :].copy_(tok.to(tok_dtype))
            del tok

        vir_fxfy = virtual['fxfycxcy']
        vir_c2w = virtual['c2w']
        has_idx = 'input_indices' in virtual
        vir_idx = virtual['input_indices'].long() if has_idx else None
        vir_img_full = virtual.get('image', None)
        for v in range(num_virtual_views):
            ro, rd = compute_rays(vir_fxfy[:, v:v+1], vir_c2w[:, v:v+1], H, W)
            if has_idx:
                idx_v = vir_idx[:, v:v+1].view(B, 1, 1, 1, 1).expand(-1, -1, C, H, W)
                img_v = torch.gather(in_img, dim=1, index=idx_v)
            else:
                img_v = vir_img_full[:, v:v+1]
            posed = torch.cat([ro, rd, torch.cross(ro, rd, dim=2), img_v * 2.0 - 1.0], dim=2)
            del ro, rd, img_v
            tok = self.input_layernorm(self.tokenizer(posed).reshape(B, N_patches, self.dim))
            del posed
            if query_tokens is None:
                query_tokens = torch.empty((B, num_target_tokens, self.dim), dtype=tok_dtype, device=device)
            query_tokens[:, v * N_patches:(v + 1) * N_patches, :].copy_(tok.to(tok_dtype))
            del tok

        # 2. Build TTT schedule
        if self.ttt_scan == "ar":
            ttt_config = ar_ttt_op(
                update_minibatch=num_img_tokens * self.config.model.get("miniupdate_views", 4),
                length=num_input_tokens + num_target_tokens,
                update_length=num_input_tokens,
            )
        elif self.ttt_scan == "full":
            ttt_config = full_ttt_op(
                update_minibatch=num_input_tokens,
                apply_only_minibatch=0,
                length=num_input_tokens + num_target_tokens,
                update_length=num_input_tokens,
            )
        else:
            return self._reconstruct_orig(input, virtual)

        # Single reusable linear/fw decompression workspace (sized to max of SA/TTT/MLP pairs, 9.0 MiB for D=768)
        D = self.dim
        max_pair = max(
            h[2] for l_hs in self._lin_handles for h in (l_hs[0], l_hs[2], l_hs[4])
        ) + max(
            h[2] for l_hs in self._lin_handles for h in (l_hs[1], l_hs[3], l_hs[5])
        )
        max_fw = max(h[2] for fw_hs in self._fw_handles for h in fw_hs)
        lin_buf = torch.empty(max(max_pair, 4 * D * D + max_fw), dtype=torch.bfloat16, device=device)

        # 3. Run all transformer blocks in-place with lossless on-the-fly weight decode & chunked sub-layers
        for i in range(self.num_layers):
            is_last = (i == self.num_layers - 1)
            ml = self.blocks[i].module_list
            h_sa_qkv, h_sa_proj, h_ttt_qkv, h_ttt_proj, h_mlp_fc, h_mlp_proj = self._lin_handles[i]

            # Sub-layer 0: per-view SelfAttention
            w_qkv = _decode_to_buf(h_sa_qkv, lin_buf)
            w_proj = _decode_to_buf(h_sa_proj, lin_buf[h_sa_qkv[2]:])
            _run_chunked_self_attn(
                ml[0]["ln"], ml[0]["f"], w_qkv, w_proj, input_tokens, query_tokens,
                num_input_views, num_virtual_views, num_img_tokens
            )

            # Sub-layer 1: LaCT TTT
            w_qkv = _decode_to_buf(h_ttt_qkv, lin_buf)
            w_proj = _decode_to_buf(h_ttt_proj, lin_buf[h_ttt_qkv[2]:])
            _run_chunked_fast_weight_ttt(
                ml[1]["ln"], ml[1]["f"], w_qkv, w_proj, self._fw_handles[i], lin_buf,
                input_tokens, query_tokens, ttt_config,
                skip_apply_before=(num_input_tokens if is_last else 0),
                chunk_size=2048,
            )

            # Sub-layer 2: token-wise MLP
            w_fc = _decode_to_buf(h_mlp_fc, lin_buf)
            w_proj = _decode_to_buf(h_mlp_proj, lin_buf[h_mlp_fc[2]:])
            if not is_last:
                _run_chunked_mlp(ml[2]["ln"], ml[2]["f"], w_fc, w_proj, input_tokens, chunk_size=4096)
            _run_chunked_mlp(ml[2]["ln"], ml[2]["f"], w_fc, w_proj, query_tokens, chunk_size=4096)

        del lin_buf, input_tokens, w_qkv, w_proj, w_fc
        torch.cuda.empty_cache()

        # 4. Two-pass chunked decoding + exact gsplat alpha-threshold culling + zero-sync Triton scatter
        sh_deg = self.config.model.gaussians.sh_degree
        sh_dim = (sh_deg + 1) ** 2
        feat_d = sh_dim * 3
        G = 3 + feat_d + 3 + 4 + 1
        max_scaling = float(self.config.model.gaussians.get('max_scaling', -1.2))
        max_dist = float(self.config.model.get('max_dist', 500))
        dec_ln = self.decoder[0]
        dec_lin = self.decoder[1]
        p2 = ps * ps
        total_gaussians = num_virtual_views * N_patches * p2

        prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
        if prune_ratio > 0.0:
            random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
            if num_input_views >= 64:
                prune_ratio = self.config.model.gaussians.get("prune_ratio_64", 0.30)
                random_ratio = self.config.model.gaussians.get("random_ratio_64", 0.05)
            random_ratio = (1 - prune_ratio) * random_ratio
            keepnum = int(prune_ratio * total_gaussians)

            # Pass 1: opacity only (FP32 decoder!)
            w_op = dec_lin.weight.view(p2, G, self.dim)[:, -1, :].contiguous()
            b_op = dec_lin.bias.view(p2, G)[:, -1].contiguous() if dec_lin.bias is not None else None
            opacity_all = torch.empty((B, total_gaussians), dtype=torch.float32, device=device)
            tok_chunk = 2048
            with torch.autocast(device_type="cuda", enabled=False):
                for s in range(0, num_target_tokens, tok_chunk):
                    e = min(s + tok_chunk, num_target_tokens)
                    h = dec_ln(query_tokens[:, s:e, :].float())
                    op = F.linear(h, w_op, b_op) - 2.0
                    opacity_all[:, s * p2:e * p2].copy_(op.reshape(B, (e - s) * p2))
                    del h, op
            del w_op, b_op

            query_cpu = query_tokens.cpu()
            del query_tokens
            torch.cuda.empty_cache()

            sort_idx = opacity_all.argsort(dim=1, descending=True)
            keep_idx = sort_idx[:, :keepnum]
            if random_ratio > 0.0:
                randnum = int(random_ratio * total_gaussians)
                rest_idx = sort_idx[:, keepnum:]
                rand_idx = torch.randperm(rest_idx.size(1))[:randnum]
                keep_idx = torch.cat((keep_idx, rest_idx[:, rand_idx]), dim=1)
                del rest_idx, rand_idx
            else:
                keep_idx = keep_idx.contiguous()
            del sort_idx

            # Exact gsplat hard-cull: opacity_sig < 1/255 is never projected/rasterized
            kept_op_sig = opacity_all.gather(1, keep_idx).sigmoid()
            del opacity_all
            if B == 1:
                valid = kept_op_sig[0] >= (1.0 / 255.0 - 1e-6)
                if int(valid.sum().item()) > 0:
                    keep_idx = keep_idx[:, valid]
                del valid
            del kept_op_sig
            K = keep_idx.size(1)

            inv_pos = torch.full((B, total_gaussians), -1, dtype=torch.int32, device=device)
            slots = torch.arange(K, dtype=torch.int32, device=device).unsqueeze(0).expand(B, -1)
            inv_pos.scatter_(1, keep_idx, slots)
            del keep_idx, slots
            # Keep inv_pos on CPU so GPU holds 0 MiB of index map alongside output buffers!
            inv_pos_cpu = inv_pos.cpu()
            del inv_pos
            torch.cuda.empty_cache()
        else:
            query_cpu = query_tokens.cpu()
            del query_tokens
            torch.cuda.empty_cache()
            K = total_gaussians
            inv_pos_cpu = None

        # Preallocate final FP32 output buffers (largest first)
        feat_out = torch.empty((B, K, sh_dim, 3), dtype=torch.float32, device=device)
        rot_out = torch.empty((B, K, 4), dtype=torch.float32, device=device)
        xyz_out = torch.empty((B, K, 3), dtype=torch.float32, device=device)
        scale_out = torch.empty((B, K, 3), dtype=torch.float32, device=device)
        op_out = torch.empty((B, K, 1), dtype=torch.float32, device=device)

        g_per_view = N_patches * p2
        dec_tok_chunk = 256
        for v in range(num_virtual_views):
            vs_tok = v * N_patches
            vg_base = v * g_per_view
            vf_v = vir_fxfy[:, v]
            vc_v = vir_c2w[:, v]

            with torch.autocast(device_type="cuda", enabled=False):
                for ts in range(0, N_patches, dec_tok_chunk):
                    te = min(ts + dec_tok_chunk, N_patches)
                    gs_c = vg_base + ts * p2
                    ge_c = vg_base + te * p2
                    n_gc = (te - ts) * p2
                    qc = query_cpu[:, vs_tok + ts:vs_tok + te, :].to(device).float()
                    h = dec_ln(qc)
                    del qc
                    g_v = dec_lin(h).reshape(B, n_gc, G).contiguous()
                    del h
                    ro_c, rd_c = _compute_rays_patch_chunk(vf_v, vc_v, wp, ps, ts, te)

                    if inv_pos_cpu is not None:
                        pos_c = inv_pos_cpu[:, gs_c:ge_c].to(device)
                        for b_i in range(B):
                            _scatter_gaussians_kernel[(triton.cdiv(n_gc, 128),)](
                                g_v[b_i], ro_c[b_i], rd_c[b_i], pos_c[b_i],
                                xyz_out[b_i], feat_out[b_i].view(K, feat_d), scale_out[b_i], rot_out[b_i], op_out[b_i].view(K),
                                n_gc, G=G, FEAT_D=feat_d, max_dist=max_dist, max_scaling=max_scaling,
                                BLOCK=128, num_warps=4,
                            )
                        del pos_c
                    else:
                        xyz_b, feat_b, scale_b, rot_b, op_b = g_v.split([3, feat_d, 3, 4, 1], dim=-1)
                        depth_b = xyz_b.mean(dim=-1, keepdim=True).sigmoid() * max_dist
                        xyz_out[:, gs_c:ge_c] = (ro_c + depth_b * rd_c).float()
                        feat_out[:, gs_c:ge_c] = feat_b.reshape(B, n_gc, sh_dim, 3).float()
                        scale_out[:, gs_c:ge_c] = (scale_b - 2.3).clamp(max=max_scaling).float()
                        rot_out[:, gs_c:ge_c] = rot_b.float()
                        op_out[:, gs_c:ge_c] = (op_b - 2.0).float()
                        del xyz_b, feat_b, scale_b, rot_b, op_b, depth_b
                    del g_v, ro_c, rd_c

        del query_cpu, inv_pos_cpu
        return dict(xyz=xyz_out, feature=feat_out, scale=scale_out, rotation=rot_out, opacity=op_out)

    def reconstruct(self, input, virtual):
        sp_world_size = sp_support.get_sp_world_size()
        if self._can_use_fast_lowmem(sp_world_size):
            return self._reconstruct_lowmem(input, virtual)
        return self._reconstruct_orig(input, virtual)

    def _reconstruct_orig(self, input, virtual):
        num_input_views = input.image.size(1)
        num_virtual_views = virtual.c2w.size(1) 
        sp_world_size = sp_support.get_sp_world_size()
        num_input_views = num_input_views // sp_world_size
        num_virtual_views = num_virtual_views // sp_world_size

        if self.config.training.depth_loss_weight > 0.0:
            input_image_local = sp_support.sp_input_broadcast_scatter(input.image)
            b, v, _, h, w = input_image_local.size()
            h_ = (h // 14) * 14
            w_ = (w // 14) * 14
            imgs_ = nn.functional.interpolate(input_image_local.reshape(b*v,_,h,w), (h_,w_), mode='bilinear')
            with torch.no_grad():
                if self.config.model.get('use_moge', False):
                    disp_rel = self.depth_anything.infer(imgs_)['depth'].unsqueeze(1)
                    disp_rel = 1 / disp_rel
                else:
                    disp_rel = self.depth_anything(imgs_).unsqueeze(1)
            disp_rel = nn.functional.interpolate(disp_rel, (h, w), mode='nearest').reshape(b,v,1,h,w).to(input.image.dtype)
     
        B, V, C, H, W = input['image'].shape
        input['ray_o'], input['ray_d'] = compute_rays(input['fxfycxcy'], input['c2w'], H, W)
        virtual['ray_o'], virtual['ray_d'] = compute_rays(virtual['fxfycxcy'], virtual['c2w'], H, W)
        if 'input_indices' in virtual:
            idx = virtual['input_indices'].long().view(B, -1, 1, 1, 1).expand(-1, -1, C, H, W)
            virtual['image'] = torch.gather(input['image'], dim=1, index=idx)
        
        input_c2w_local = sp_support.sp_input_broadcast_scatter(input['c2w'])
        posed_input = torch.cat([input['ray_o'], input['ray_d'], torch.cross(input['ray_o'], input['ray_d'], dim=2), input['image'] * 2.0 - 1.0], dim=2)
        posed_input = sp_support.sp_input_broadcast_scatter(posed_input, scatter_dim=1)
        for key in virtual:
            virtual[key] = sp_support.sp_input_broadcast_scatter(virtual[key].contiguous(), scatter_dim=1)
        B, V, C, H, W = posed_input.size()
        posed_query = torch.cat([virtual['ray_o'], virtual['ray_d'], torch.cross(virtual['ray_o'], virtual['ray_d'], dim=2), virtual['image'] * 2.0 - 1.0], dim=2)
        model_input = torch.cat((posed_input, posed_query), dim=1)

        image_tokens = self.tokenizer(model_input)
        _, N_patches, D = image_tokens.shape
        image_tokens = image_tokens.reshape(-1, (num_input_views + num_virtual_views) * N_patches, D)
        image_tokens = self.input_layernorm(image_tokens)
          
        num_img_tokens = H * W // (self.patch_size**2)
        num_input_tokens = num_input_views * num_img_tokens
        num_target_tokens = num_virtual_views * num_img_tokens
        if self.ttt_scan == "ar":
            ttt_config = ar_ttt_op(
                update_minibatch=num_img_tokens * self.config.model.get("miniupdate_views", 4) // sp_world_size,
                length=num_input_tokens + num_target_tokens,
                update_length=num_input_tokens,
            )
        elif self.ttt_scan == "full":
            ttt_config = full_ttt_op(
                update_minibatch=num_input_tokens,
                apply_only_minibatch=0,
                length=num_input_tokens + num_target_tokens,
                update_length=num_input_tokens,
            )
        info = {
            "num_img_tokens": num_img_tokens,
            "num_input_tokens": num_input_tokens,
            "num_target_tokens": num_target_tokens,
            "ttt_config": ttt_config
        }

        for i in range(self.num_layers):
            image_tokens, _ = self.blocks[i](image_tokens, shape_info=info)
        
        input_tokens, query_tokens = image_tokens.split([num_input_views * N_patches, num_target_tokens], dim=1)     
        gaussians = self.decoder(query_tokens)
        gaussians = gaussians.reshape(B, -1, (3 + (self.config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1))
        num_local_gaussians = gaussians.size(1)
     
        xyz, features, scaling, rotation, opacity = gaussians.split([3, (self.config.model.gaussians.sh_degree + 1) ** 2 * 3, 3, 4, 1], dim=2)
        features = features.reshape(features.size(0), features.size(1), (self.config.model.gaussians.sh_degree + 1) ** 2, 3).contiguous()
        scaling = (scaling - 2.3).clamp(max=self.config.model.gaussians.get('max_scaling', -1.2))
        opacity = opacity - 2.0

        xyz = rearrange(xyz, "b (v h w ph pw) c -> b v c (h ph) (w pw)", v=num_virtual_views, h=H // self.patch_size, w=W // self.patch_size, ph=self.patch_size, pw=self.patch_size)
        xyz = xyz.mean(dim=2, keepdim=True).sigmoid() * self.config.model.get('max_dist', 500)
        xyz = virtual['ray_o'] + xyz * virtual['ray_d']
        xyz_local = xyz.clone()
        xyz = rearrange(xyz, "b v c (h ph) (w pw) -> b (v h w ph pw) c", ph=self.patch_size, pw=self.patch_size)

        opacity_local = opacity.clone()  

        xyz = sp_support.sp_all_gather(xyz, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        features = sp_support.sp_all_gather(features, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        scaling = sp_support.sp_all_gather(scaling, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        rotation = sp_support.sp_all_gather(rotation, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        opacity = sp_support.sp_all_gather(opacity, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
     
        threshold = None
        keep_idx = None
        gaussian_usage = (opacity.sigmoid() > self.config.get('usage_threshold', 0.001)).float().mean(dim=1).squeeze(-1)
        prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
        if prune_ratio > 0.0:
            random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
            if num_input_views >= 64:
                prune_ratio = self.config.model.gaussians.get("prune_ratio_64", 0.30)
                random_ratio = self.config.model.gaussians.get("random_ratio_64", 0.05)

            random_ratio = (1 - prune_ratio) * random_ratio
            keepnum = int(prune_ratio * xyz.size(1))
            sort_idx = opacity.argsort(dim=1, descending=True)
            keep_idx = sort_idx[:, :keepnum]
            rest_idx = sort_idx[:, keepnum:]
            if random_ratio > 0.0:
                randnum = int(random_ratio * xyz.size(1))
                rand_idx = torch.randperm(rest_idx.size(1))[:randnum]
                keep_idx = torch.cat((keep_idx, rest_idx[:, rand_idx]), dim=1)
            xyz = xyz.gather(1, keep_idx.expand(-1, -1, xyz.size(2)))
            features = features.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, features.size(2), features.size(3)))
            scaling = scaling.gather(1, keep_idx.expand(-1, -1, scaling.size(2)))
            rotation = rotation.gather(1, keep_idx.expand(-1, -1, rotation.size(2)))
            opacity = opacity.gather(1, keep_idx.expand(-1, -1, opacity.size(2)))

        return dict(xyz=xyz.float(), feature=features.float(), scale=scaling.float(), rotation=rotation.float(), opacity=opacity.float())

    def save_gaussian_ply(self, gaussian_dict, save_path, opacity_threshold=None):
        from plyfile import PlyData, PlyElement
        xyz = gaussian_dict["xyz"].detach().cpu().float()
        normal = torch.zeros_like(xyz)
        N = xyz.shape[0]
        feature = gaussian_dict["feature"].detach().cpu().float()
        f_dc = feature[:, 0].contiguous()
        f_rest_full = torch.zeros(N, 3*(3+1)**2-3).float()
        if feature.shape[1] > 1:
            f_rest = feature[:, 1:].transpose(1, 2).reshape(N, -1)
            f_rest_full[:, :f_rest.shape[1]] = f_rest
        f_rest_full = f_rest_full.contiguous()
        scale = gaussian_dict["scale"].detach().cpu().float()
        opacity = gaussian_dict["opacity"].detach().cpu().float()
        rotation = gaussian_dict["rotation"].detach().cpu().float()
        attributes = np.concatenate([xyz.numpy(), 
                                     normal.numpy().astype(np.uint8),
                                     f_dc.numpy(),
                                     f_rest_full.numpy(),
                                     opacity.numpy(),
                                     scale.numpy(),
                                     rotation.numpy()
                                    ], axis=1)
        if opacity_threshold is not None:                             
            attributes = attributes[opacity.squeeze(-1).sigmoid().numpy() > opacity_threshold]
        attribute_list = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        attribute_list += ['f_dc_{}'.format(i) for i in range(f_dc.shape[1])]
        attribute_list += ['f_rest_{}'.format(i) for i in range(f_rest_full.shape[1])]
        attribute_list += ['opacity']
        attribute_list += ['scale_{}'.format(i) for i in range(scale.shape[1])]
        attribute_list += ['rot_{}'.format(i) for i in range(rotation.shape[1])]
        dtype_full = [(attribute, 'f4') for attribute in attribute_list]
        dtype_full[3:6] = [(attribute, 'u1') for attribute in attribute_list[3:6]]
        elements = np.empty(attributes.shape[0], dtype=dtype_full)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(save_path)
    
    def save_input_video(self, input_intr, input_c2ws, gaussian_dict, H, W, save_path, insert_frame_num = 8):
        import cv2
        import subprocess
        V = input_intr.shape[0]
        device = input_intr.device
        input_intr = input_intr.detach().cpu().float()
        input_c2ws = input_c2ws.detach().cpu().float()

        input_intr_mat = torch.zeros((V, 3, 3))
        input_intr_mat[:, 0, 0] = input_intr[:, 0]
        input_intr_mat[:, 1, 1] = input_intr[:, 1]
        input_intr_mat[:, 0, 2] = input_intr[:, 2]
        input_intr_mat[:, 1, 2] = input_intr[:, 3]
        input_c2ws = torch.cat([input_c2ws, input_c2ws[:1]], dim=0)
        input_intr_mat = torch.cat([input_intr_mat, input_intr_mat[:1]], dim=0)
        c2ws, intr_mat, _ = camera_utils.get_interpolated_poses_many(input_c2ws[:, :3, :4], input_intr_mat, steps_per_transition = insert_frame_num)
        V = c2ws.shape[0]
        c2ws_mat = torch.eye(4).unsqueeze(0).repeat(V, 1, 1)
        c2ws_mat[:, :3, :4] = c2ws
        intr_fxfycxcy = torch.zeros(V, 4)
        intr_fxfycxcy[:, 0] = intr_mat[:, 0, 0]
        intr_fxfycxcy[:, 1] = intr_mat[:, 1, 1]
        intr_fxfycxcy[:, 2] = intr_mat[:, 0, 2]
        intr_fxfycxcy[:, 3] = intr_mat[:, 1, 2]
        c2ws_mat = c2ws_mat.to(device)
        intr_fxfycxcy = intr_fxfycxcy.to(device)

        xyz = gaussian_dict["xyz"].detach().float().to(device)
        feature = gaussian_dict["feature"].detach().float().to(device)
        scale = gaussian_dict["scale"].detach().float().to(device)
        rotation = gaussian_dict["rotation"].detach().float().to(device)
        opacity = gaussian_dict["opacity"].detach().float().to(device)

        renderings = []
        with torch.autocast(enabled=False, device_type="cuda"):
            for i in range(V):
                rendering = GaussianRenderer.render(xyz, feature, scale, rotation, opacity,
                                                    c2ws_mat[i], intr_fxfycxcy[i], W, H,
                                                    self.config.model.gaussians.sh_degree,
                                                    self.config.model.get("near_plane", 0.1),
                                                    self.config.model.get("far_plane", 10000000000.0))
                rendering = rendering.squeeze(0).clamp(0, 1).cpu().numpy()
                rendering = (rendering * 255).astype(np.uint8)
                rendering = cv2.cvtColor(rendering, cv2.COLOR_RGB2BGR)
                renderings.append(rendering)
        tmp_save_path = save_path.replace(".mp4", "_tmp.mp4")
        video_writer = cv2.VideoWriter(tmp_save_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (W, H))
        for r in renderings:
            video_writer.write(r)
        video_writer.release()
        subprocess.run(f"ffmpeg -y -i {tmp_save_path} -vcodec libx264 -f mp4 {save_path} -loglevel quiet", shell=True) 
        os.remove(tmp_save_path)

    def save_evaluations(self, save_dir, output_dict, batch):
        import torchvision
        input_images = output_dict["input"]["image"]
        target_images = output_dict["target"]["image"]
        renderings = output_dict["render"]["render"]
        gaussians = output_dict["gaussians"]
        gaussian_usage = output_dict["loss_metrics"]["gaussian_usage"]
        B, V, _, H, W = target_images.shape

        for i in range(B):
            uid = output_dict['input']['index'][i, 0, -1].item()
            scene_name = batch["scene_name"][i]
            scene_dir = os.path.join(save_dir, "%06d_%s" % (uid, scene_name))
            os.makedirs(scene_dir, exist_ok=True)
            psnr = compute_psnr(renderings[i], target_images[i])
            ssim = compute_ssim(renderings[i], target_images[i])
            lpips = compute_lpips(renderings[i], target_images[i])
            with open(os.path.join(scene_dir, "metrics.csv"), "w") as f:
                f.write("index, psnr, ssim, lpips\n")
                for j in range(V):
                    f.write(f"{j}, {psnr[j].item()}, {ssim[j].item()}, {lpips[j].item()}\n")
                f.write(f"mean, {psnr.mean().item()}, {ssim.mean().item()}, {lpips.mean().item()}\n")
                f.write(f"gaussian_usage, {gaussian_usage[i].item()}\n")
                f.close()
            print(f'uid: {uid}, psnr: {psnr.mean().item()}, ssim: {ssim.mean().item()}, lpips: {lpips.mean().item()}')
            if self.config.get('metrics_only', True):
                continue
            input_images_path = os.path.join(scene_dir, "input_images.png")
            input_image = input_images[i].permute(1, 2, 0, 3).flatten(2, 3)
            torchvision.utils.save_image(input_image, input_images_path)
            os.makedirs(os.path.join(scene_dir, "target"), exist_ok=True)
            os.makedirs(os.path.join(scene_dir, "rendering"), exist_ok=True)
            for j in range(V):
                target_path = os.path.join(scene_dir, "target", f"{j}.png")
                rendering_path = os.path.join(scene_dir, "rendering", f"{j}.png")
                torchvision.utils.save_image(target_images[i, j], target_path)
                torchvision.utils.save_image(renderings[i, j], rendering_path)
            gaussian = {k: v[i] for k, v in gaussians.items()}
            opacity_threshold = self.config.model.gaussians.get("usage_threshold", 0.001)
            self.save_gaussian_ply(gaussian, os.path.join(scene_dir, f"gaussians_{str(opacity_threshold).split('.')[-1]}.ply"), opacity_threshold)
            input_intr = output_dict['input']["fxfycxcy"][i]
            input_c2ws = output_dict['input']["c2w"][i]
            self.save_input_video(input_intr, input_c2ws, gaussian, H, W, os.path.join(scene_dir, "input_traj.mp4"), insert_frame_num=8)
