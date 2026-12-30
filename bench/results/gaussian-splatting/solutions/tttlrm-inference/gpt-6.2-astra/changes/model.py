import copy
import os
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

import triton
import triton.language as tl


@triton.jit
def _encode_rows(X, W, O, S, rows, width: tl.constexpr, stride: tl.constexpr,
                 MODE: tl.constexpr, EPS: tl.constexpr, QUANT: tl.constexpr,
                 BLOCK: tl.constexpr, ROWS: tl.constexpr):
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, BLOCK)
    valid = (r[:, None] < rows) & (c[None, :] < width)
    x = tl.load(X + r[:, None] * stride + c[None, :], valid, other=0.).to(tl.float32)
    if MODE == 'ln' or MODE == 'rms':
        if MODE == 'ln':
            mean = tl.sum(x, 1) / width
            x = tl.where(c[None, :] < width, x - mean[:, None], 0.)
        var = tl.sum(x * x, 1) / width
        x = x * tl.rsqrt(var + EPS)[:, None]
        w = tl.load(W + c, c < width, other=0.).to(tl.float32)
        x = x * w[None, :]
    elif MODE == 'gelu':
        x = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
    if QUANT:
        scale = tl.maximum(tl.max(tl.abs(x), 1), 1.e-12) / 127.
        q = tl.extra.cuda.libdevice.rint(x / scale[:, None]).to(tl.int8)
        tl.store(O + r[:, None] * width + c[None, :], q, valid)
        tl.store(S + r, scale, r < rows)
    else:
        tl.store(O + r[:, None] * width + c[None, :], x.to(tl.bfloat16), valid)


def _encode(x, mode='copy', weight=None, eps=1.e-5, quant=True, half=False):
    width = x.shape[-1]
    rows = x.numel() // width
    x = x.reshape(rows, width)
    dtype = torch.int8 if quant else (torch.float16 if half else torch.bfloat16)
    out = torch.empty((rows, width), device=x.device, dtype=dtype)
    scales = torch.empty(rows, device=x.device, dtype=torch.float32) if quant else out
    height = 4 if width <= 1024 else 2
    _encode_rows[(triton.cdiv(rows, height),)](
        x, x if weight is None else weight, out, scales, rows, width, x.stride(0),
        mode, eps, quant, triton.next_power_of_2(width), height,
    )
    return out, scales


@triton.jit
def _pack_qkv(QKV, QW, KW, Q, K, V, QS, KS, L: tl.constexpr,
              HEADS: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr,
              PACK8: tl.constexpr, T: tl.constexpr):
    seq = tl.program_id(0) * T + tl.arange(0, T)
    z = tl.program_id(1)
    head = z % HEADS
    batch = z // HEADS
    d = tl.arange(0, D)
    mask = seq[:, None] < L
    src = ((batch * L + seq[:, None]) * 3 * HEADS + head) * D + d[None, :]
    q = tl.load(QKV + src, mask, other=0.).to(tl.float32)
    k = tl.load(QKV + src + HEADS * D, mask, other=0.).to(tl.float32)
    v = tl.load(QKV + src + 2 * HEADS * D, mask, other=0.).to(tl.float32)
    qw = tl.load(QW + d)
    kw = tl.load(KW + d)
    q = q * tl.rsqrt(tl.sum(q*q, 1) / D + EPS)[:, None] * qw[None, :]
    k = k * tl.rsqrt(tl.sum(k*k, 1) / D + EPS)[:, None] * kw[None, :]
    qscale = tl.maximum(tl.max(tl.abs(q), 1), 1.e-12) / 127.
    kscale = tl.maximum(tl.max(tl.abs(k), 1), 1.e-12) / 127.
    dest = (z * L + seq[:, None]) * D + d[None, :]
    tl.store(Q + dest, tl.extra.cuda.libdevice.rint(q/qscale[:, None]).to(tl.int8), mask)
    tl.store(K + dest, tl.extra.cuda.libdevice.rint(k/kscale[:, None]).to(tl.int8), mask)
    tl.store(QS + z*L + seq, qscale, seq < L)
    tl.store(KS + z*L + seq, kscale, seq < L)
    if PACK8:
        # Transpose for the column-major FP8 operand to the tensor cores.
        tl.store(V + (z*D+d[None, :])*L+seq[:, None], tl.minimum(tl.maximum(v*8., -448.), 448.), mask)
    else:
        tl.store(V + dest, v, mask)


@triton.jit
def _self_attn(Q, K, V, QS, KS, OUT, L: tl.constexpr, HEADS: tl.constexpr,
               D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               PACK8: tl.constexpr):
    m = tl.program_id(0)*BM + tl.arange(0, BM)
    z = tl.program_id(1)
    n = tl.arange(0, BN)
    d = tl.arange(0, D)
    q = tl.load(Q + (z*L+m[:, None])*D+d[None, :], m[:, None] < L, other=0)
    qs = tl.load(QS + z*L+m, m < L, other=0.) * (1.4426950408889634 / tl.sqrt(float(D)))
    maxq = tl.full((BM,), -float('inf'), tl.float32)
    denom = tl.full((BM,), 0., tl.float32)
    acc = tl.full((BM, D), 0., tl.float32)
    for it in range(tl.cdiv(L, BN)):
        j = it*BN+n
        k = tl.load(K + (z*L+j[:, None])*D+d[None, :], j[:, None] < L, other=0)
        ks = tl.load(KS+z*L+j, j < L, other=0.)
        score = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * qs[:, None] * ks[None, :]
        score = tl.where(j[None, :] < L, score, -float('inf'))
        newmax = tl.maximum(maxq, tl.max(score, 1))
        alpha = tl.exp2(maxq-newmax)
        p = tl.exp2(score-newmax[:, None])
        denom = denom*alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        if PACK8:
            vt = tl.load(V + (z*D+d[:, None])*L+j[None, :], j[None, :] < L, other=0.)
            acc += tl.dot((p * 256.).to(tl.float8e4nv), tl.trans(vt), out_dtype=tl.float32)
        else:
            v = tl.load(V + (z*L+j[:, None])*D+d[None, :], j[:, None] < L, other=0.)
            acc += tl.dot(p.to(tl.float16), v, out_dtype=tl.float16).to(tl.float32)
        maxq = newmax
    if PACK8:
        denom *= 2048.
    output = acc / denom[:, None]
    dest = ((z//HEADS*L + m[:, None])*HEADS + z%HEADS)*D+d[None, :]
    tl.store(OUT + dest, output, m[:, None] < L)


def _quant_attention(qkv, module, pack8=False):
    batch, seq, width = qkv.shape
    d = module.head_dim
    h = width // (3*d)
    shape = (batch*h, seq, d)
    q = torch.empty(shape, device=qkv.device, dtype=torch.int8)
    k = torch.empty_like(q)
    qs = torch.empty(shape[:2], device=q.device, dtype=torch.float32)
    ks = torch.empty_like(qs)
    if pack8:
        v = torch.empty((batch*h,d,seq), device=q.device, dtype=torch.float8_e4m3fn)
    else:
        v = torch.empty(shape, device=q.device, dtype=torch.float16)
    eps = module.q_norm.eps
    if eps is None:
        eps = torch.finfo(qkv.dtype).eps
    _pack_qkv[(triton.cdiv(seq, 16), batch*h)](
        qkv, module.q_norm.weight, module.k_norm.weight, q, k, v, qs, ks,
        seq, h, d, eps, pack8, 16)
    out = torch.empty((batch,seq,h*d), device=q.device, dtype=qkv.dtype)
    _self_attn[(triton.cdiv(seq, 128), batch*h)](
        q, k, v, qs, ks, out, seq, h, d, 128, 64, pack8, num_warps=8, num_stages=2)
    return out

@triton.jit
def _unit_silu(X, O, rows, WIDTH: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    x = tl.load(X + row * STRIDE + c, c < WIDTH, other=0.).to(tl.float32)
    y = (x * tl.sigmoid(x)).to(tl.bfloat16).to(tl.float32)
    norm = tl.sqrt(tl.sum(y*y, 0)) + 1.e-5
    tl.store(O + row*WIDTH+c, y / norm, c < WIDTH)


def _key_or_query(x, as_float=False):
    m, d = x.shape
    o = torch.empty((m,d), device=x.device, dtype=torch.float32 if as_float else torch.bfloat16)
    _unit_silu[(m,)](x, o, m, d, x.stride(0), triton.next_power_of_2(d))
    return o


@triton.jit
def _backprop_elements(G, H, DY, LR, DOT1, DG, DH, elems, D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    a = tl.load(G+i, i<elems, other=0.).to(tl.float32)
    h = tl.load(H+i, i<elems, other=0.).to(tl.float32)
    dy = tl.load(DY+i, i<elems, other=0.).to(tl.float32)
    lr = tl.load(LR+(i//D)*3+1, i<elems, other=0.).to(tl.float32)
    sig = tl.sigmoid(a)
    silu = a*sig
    tl.store(DOT1+i, h*silu*lr, i<elems)
    tl.store(DG+i, dy*h*sig*(1.+a*(1.-sig)), i<elems)
    tl.store(DH+i, dy*silu, i<elems)


def _adapt_weights(module, key, value, rates):
    """Form the three GLU gradients and apply the normalized fast-weight update."""
    from .lact_ttt import zeropower_via_newtonschulz5
    w0, w1, w2 = module.w0[0], module.w1[0], module.w2[0]
    if not hasattr(module, '_frozen_norms'):
        module._frozen_norms = tuple(w.detach().norm(dim=0) for w in (w0,w1,w2))
    kbf = key.bfloat16()
    gate, hidden = kbf @ w0, kbf @ w2
    dy = value @ w1.T
    count = gate.numel()
    product = torch.empty_like(gate)
    dg, dh = torch.empty_like(gate), torch.empty_like(gate)
    _backprop_elements[(triton.cdiv(count,512),)](
        gate, hidden, dy, rates, product, dg, dh, count, gate.shape[-1], 512)
    del gate, hidden, dy
    grad1 = value.T @ product
    grad0 = (key * rates[:,0:1]).bfloat16().T @ dg
    grad2 = (key * rates[:,2:3]).bfloat16().T @ dh
    grads = zeropower_via_newtonschulz5(torch.stack((grad0,grad1,grad2)), module.muon_update_steps)
    updated = []
    for base, change, norm in zip((w0,w1,w2), (grads[0],grads[1].T,grads[2]), module._frozen_norms):
        weight = base + change
        updated.append((weight / (weight.norm(dim=0) + 1.e-5) * norm).bfloat16())
    return updated


def _fast_weights(normed, module, sample_idx):
    x = normed.reshape(-1, normed.shape[-1])
    samples, d = x.shape
    if sample_idx is None:
        query_linear, key_linear, value_linear = module.to_qkv(x).split(d, -1)
        selected = x
    else:
        selected = x.index_select(0, sample_idx)
        query_linear = F.linear(x, module.to_qkv.weight[:d])
        key_linear, value_linear = F.linear(selected, module.to_qkv.weight[d:]).split(d, -1)
    q = _key_or_query(query_linear)
    k = _key_or_query(key_linear, True)
    v = F.silu(value_linear).contiguous()
    del query_linear, key_linear, value_linear
    with torch.autocast(device_type='cuda', enabled=False):
        rates = F.softplus(module.lr_fc(selected.float()) + module.base_lr_inv)
    w0, w1, w2 = _adapt_weights(module, k, v, rates)
    del k, v, selected, rates
    out = _apply_weights_tuned(q,w0,w1,w2)
    return module.c_proj(module.o_norm(out)).reshape(1,samples,-1)


def _inference_layers(model, x, info, patch_columns, sample_stride=1):
    """Evaluate the Full block sequence on a single GPU, keeping residuals in FP32."""
    tokens = info["num_img_tokens"]
    length, dim = x.shape[1:]
    subsets = []
    if sample_stride > 1:
        # Stagger the sample locations across rows, views, and successive blocks.
        group = torch.arange(info["num_input_tokens"] // sample_stride, device=x.device)
        start = group * sample_stride
        offset = start // patch_columns + start // tokens
        subsets = [start + (offset + phase) % sample_stride for phase in range(sample_stride)]
    for i, block in enumerate(model.blocks):
        a, t, m = block.module_list
        attention = a['f']
        normed_a=_encode(x,'ln',a['ln'].weight,a['ln'].eps,False,True)[0]
        qkv=_linear_linear(normed_a,attention.to_qkv).reshape(-1,tokens,3*dim)
        context=_quant_attention(qkv,attention)
        x=_linear_residual(context,attention.c_proj,x).view(1,length,dim)
        del context, qkv
        normed = _encode(x,'ln',t['ln'].weight,t['ln'].eps,False)[0]
        sub = subsets[i % sample_stride] if subsets else None
        if sub is None and info["num_input_tokens"] < length:
            sub = torch.arange(info["num_input_tokens"], device=x.device)
        x = x + _fast_weights(normed, t['f'], sub)
        del normed
        mlp = m['f']
        normed_m=_encode(x,'ln',m['ln'].weight,m['ln'].eps,False,True)[0]
        hidden=_linear_gelu(normed_m,mlp.c_fc)
        x=_linear_residual(hidden,mlp.c_proj,x).view(1,length,dim)
        del hidden
    return x



@triton.jit
def _seal_gaussians(IDX, PARAMS, DEPTH, CAM, INTR, XYZ, FEATURES, SCALES, QUAT, OPACITY,
                    count, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, PATCH: tl.constexpr,
                    COLORS: tl.constexpr, MAXDIST: tl.constexpr, MAX_SCALE: tl.constexpr,
                    USE_DEPTH: tl.constexpr, PEAK: tl.constexpr, ROWS: tl.constexpr, COLBLOCK: tl.constexpr):
    """Write selected field arrays and project each depth along its source-camera ray."""
    row = tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    valid = row < count
    idx = tl.load(IDX+row, valid, other=0).to(tl.int32)
    col = tl.arange(0,COLBLOCK)
    stride = COLORS + 11
    base = idx * stride
    token = idx // (PATCH*PATCH)
    within = idx % (PATCH*PATCH)
    perview = HEIGHT // PATCH * (WIDTH // PATCH)
    view = token // perview
    py = (token%perview // (WIDTH//PATCH))*PATCH+within//PATCH
    px = token%(WIDTH//PATCH)*PATCH+within%PATCH
    fx = tl.load(INTR+view*4)
    fy = tl.load(INTR+view*4+1)
    cx = tl.load(INTR+view*4+2)
    cy = tl.load(INTR+view*4+3)
    u = (px.to(tl.float32)+0.5-cx)/fx
    v = (py.to(tl.float32)+0.5-cy)/fy
    rx = tl.load(CAM+view*16)*u + tl.load(CAM+view*16+1)*v + tl.load(CAM+view*16+2)
    ry = tl.load(CAM+view*16+4)*u + tl.load(CAM+view*16+5)*v + tl.load(CAM+view*16+6)
    rz = tl.load(CAM+view*16+8)*u + tl.load(CAM+view*16+9)*v + tl.load(CAM+view*16+10)
    if USE_DEPTH:
        logit = tl.load(DEPTH+idx, valid, other=0.).to(tl.float32)
    else:
        logit = (tl.load(PARAMS+base,valid,other=0.).to(tl.float32)
                 + tl.load(PARAMS+base+1,valid,other=0.).to(tl.float32)
                 + tl.load(PARAMS+base+2,valid,other=0.).to(tl.float32)) / 3.
    distance = MAXDIST * tl.sigmoid(logit) * tl.rsqrt(rx*rx+ry*ry+rz*rz)
    tl.store(XYZ+row*3, tl.load(CAM+view*16+3)+rx*distance, valid)
    tl.store(XYZ+row*3+1, tl.load(CAM+view*16+7)+ry*distance, valid)
    tl.store(XYZ+row*3+2, tl.load(CAM+view*16+11)+rz*distance, valid)
    f = tl.load(PARAMS+base[:,None]+3+col[None,:], valid[:,None] & (col[None,:] < COLORS), other=0.)
    tl.store(FEATURES+row[:,None]*COLORS+col[None,:], f, valid[:,None] & (col[None,:] < COLORS))
    source_alpha=tl.load(PARAMS+base+COLORS+10,valid,other=0.).to(tl.float32)-2.
    if PEAK>1./255.:
        probability,area=_splat_survival(source_alpha,PEAK)
        log_scale=.5*tl.log(area)
        alpha_logit=tl.maximum(source_alpha,tl.log(PEAK/(1.-PEAK)))
    else:
        log_scale=0.
        alpha_logit=source_alpha
    for j in tl.static_range(3):
        s = tl.load(PARAMS+base+COLORS+3+j,valid,other=0.).to(tl.float32)
        tl.store(SCALES+row*3+j, tl.minimum(s-2.3, MAX_SCALE)+log_scale,valid)
    for j in tl.static_range(4):
        r = tl.load(PARAMS+base+COLORS+6+j,valid,other=0.).to(tl.float32)
        tl.store(QUAT+row*4+j,r,valid)
    tl.store(OPACITY+row,alpha_logit,valid)


@triton.jit
def _splat_survival(logit, PEAK: tl.constexpr):
    alpha=tl.sigmoid(logit)
    floor=1./255.
    rel=tl.maximum(1.e-6,tl.log(tl.maximum(alpha,floor)/floor)/tl.log(PEAK/floor))
    area=tl.minimum(1.,tl.maximum(.36,tl.exp(.4*tl.log(rel))))
    survive=tl.maximum(0.,tl.minimum(1.,(alpha-floor)/((PEAK-floor)*area)))
    return survive,area


@triton.jit
def _thin_visible(ALPHA, MASK, PHASE, count, PATCH: tl.constexpr, PEAK: tl.constexpr, TILE: tl.constexpr):
    i=tl.program_id(0)*TILE+tl.arange(0,TILE)
    valid=i<count
    visible=tl.load(MASK+i,valid,other=False)
    value=tl.load(ALPHA+i,valid,other=-20.).to(tl.float32)
    within=i%(PATCH*PATCH)
    x,y=within%PATCH,within//PATCH
    cell=i//(PATCH*PATCH)*(PATCH//4)**2+(y//4)*(PATCH//4)+x//4
    lo=2*((x^y)&1)+(y&1)
    hi=2*(((x>>1)^(y>>1))&1)+((y>>1)&1)
    phase=tl.load(PHASE+cell,valid,other=0.)+(lo*4+hi)/16.
    rate,_=_splat_survival(value,PEAK)
    tl.store(MASK+i,visible & (phase-tl.floor(phase)<rate),valid)


def _select_opacity(alpha, prune, tail, min_logit, patch, peak):
    if 0 < prune < 1:
        keep = int(prune*alpha.numel())
        ranked = alpha.argsort(descending=True)
        nrandom = int((1-prune) * tail * alpha.numel())
        if nrandom > 0:
            ranks = torch.randperm(ranked.numel()-keep)[:nrandom]
            selected = torch.cat((ranked[:keep],ranked[keep:][ranks]))
        else:
            selected = ranked[:keep]
        mask = torch.zeros_like(alpha, dtype=torch.bool)
        mask[selected] = alpha[selected] >= math.log(1 / 254)
    else:
        mask = alpha >= math.log(1 / 254)
    if 0 < prune < 1:
        phase=torch.rand((triton.cdiv(alpha.numel(),16),),device=alpha.device)
        _thin_visible[(triton.cdiv(alpha.numel(),512),)](alpha,mask,phase,alpha.numel(),patch,peak,512)
    return mask


def _pack_precise(model, decoded, depths, virtual, height, width):
    alpha = decoded[:, -1] - 2.
    prune = model.config.model.gaussians.get('prune_ratio',0.)
    tail = model.config.model.gaussians.get('random_ratio', 0.)
    mask = _select_opacity(alpha, prune, tail, math.log(1./254.), model.patch_size, 0.012)
    ids = torch.where(mask)[0]
    count = ids.numel()
    colors = decoded.shape[-1] - 11
    out = [torch.empty((1,count,*shape), device=decoded.device, dtype=torch.float32)
           for shape in ((3,), (colors//3,3), (3,), (4,), (1,))]
    if count:
        _seal_gaussians[(triton.cdiv(count,32),)](
            ids,decoded,decoded if depths is None else depths,virtual.c2w.contiguous(),
            virtual.fxfycxcy.contiguous(), *out, count, height,width,model.patch_size,colors,
            model.config.model.get('max_dist',500.),model.config.model.gaussians.get('max_scaling',-1.2),
            depths is not None,0.012 if 0 < prune < 1 else 0.,32,triton.next_power_of_2(colors))
    return dict(zip(('xyz','feature','scale','rotation','opacity'),out))


@triton.jit
def _half_matrix(A,W,RES,O,M,K:tl.constexpr,N:tl.constexpr,EPILOGUE:tl.constexpr,
               BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr, GROUP_K:tl.constexpr):
    pid=tl.program_id(0)
    nm=tl.cdiv(M,BM)
    nn=tl.cdiv(N,BN)
    group=pid//(8*nn)
    gsize=tl.minimum(8,nm-group*8)
    m=(group*8+pid%(8*nn)%gsize)*BM+tl.arange(0,BM)
    n=(pid%(8*nn)//gsize)*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    ap=A+m[:,None]*K+kk[None,:]
    wp=W+n[:,None]*K+kk[None,:]
    acc=tl.full((BM,BN),0.,tl.float32)
    for _ in range(K//(BK*GROUP_K)):
        part=tl.full((BM,BN),0.,tl.float16)
        for _k in tl.static_range(GROUP_K):
            a=tl.load(ap,m[:,None]<M,other=0.).to(tl.float16)
            b=tl.load(wp,n[:,None]<N,other=0.).to(tl.float16)
            part=tl.dot(a,tl.trans(b),part,out_dtype=tl.float16)
            ap+=BK
            wp+=BK
        acc+=part.to(tl.float32)
    mask=(m[:,None]<M)&(n[None,:]<N)
    index=m[:,None]*N+n[None,:]
    y=acc.to(tl.bfloat16).to(tl.float32)
    if EPILOGUE=='gelu':
        y=(.5*y*(1.+tl.erf(y*.7071067811865476))).to(tl.bfloat16)
    elif EPILOGUE=='residual':
        y=y+tl.load(RES+index,mask,other=0.).to(tl.float32)
    tl.store(O+index,y,mask)


@triton.jit
def _half_glu(A,W0,W2,O,M,K:tl.constexpr,N:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr, GROUP_K:tl.constexpr):
    pid=tl.program_id(0)
    nm=tl.cdiv(M,BM)
    nn=tl.cdiv(N,BN)
    group=pid//(8*nn)
    gsize=tl.minimum(8,nm-group*8)
    m=(group*8+pid%(8*nn)%gsize)*BM+tl.arange(0,BM)
    n=(pid%(8*nn)//gsize)*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    ap=A+m[:,None]*K+k[None,:]
    wp=n[:,None]*K+k[None,:]
    gate=tl.full((BM,BN),0.,tl.float32)
    val=tl.full((BM,BN),0.,tl.float32)
    for _ in range(K//(BK*GROUP_K)):
        pg=tl.full((BM,BN),0.,tl.float16)
        pv=tl.full((BM,BN),0.,tl.float16)
        for _k in tl.static_range(GROUP_K):
            a=tl.load(ap,m[:,None]<M,other=0.).to(tl.float16)
            g=tl.load(W0+wp,n[:,None]<N,other=0.).to(tl.float16)
            v=tl.load(W2+wp,n[:,None]<N,other=0.).to(tl.float16)
            pg=tl.dot(a,tl.trans(g),pg,out_dtype=tl.float16)
            pv=tl.dot(a,tl.trans(v),pv,out_dtype=tl.float16)
            ap+=BK
            wp+=BK
        gate+=pg.to(tl.float32)
        val+=pv.to(tl.float32)
    x=gate.to(tl.bfloat16).to(tl.float32)
    y=val.to(tl.bfloat16).to(tl.float32)
    tl.store(O+m[:,None]*N+n[None,:],x*tl.sigmoid(x)*y,(m[:,None]<M)&(n[None,:]<N))



def _linear_linear(x, module, residual=None):
    if not hasattr(module,'_packed_weight'):
        module._packed_weight=module.weight.detach().bfloat16().to(torch.float16).contiguous()
    weight=module._packed_weight
    x=x.to(torch.float16)
    n,k=weight.shape
    m=x.numel()//k
    out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
    _half_matrix[(triton.cdiv(m,128)*triton.cdiv(n,128),)](
        x,weight,x if residual is None else residual,out,m,k,n,'linear',128,128,32, 1,
        num_warps=4,num_stages=3)
    return out


def _linear_gelu(x, module, residual=None):
    if not hasattr(module,'_packed_weight'):
        module._packed_weight=module.weight.detach().bfloat16().to(torch.float16).contiguous()
    weight=module._packed_weight
    x=x.to(torch.float16)
    n,k=weight.shape
    m=x.numel()//k
    out=torch.empty((m,n),device=x.device,dtype=torch.float16)
    _half_matrix[(triton.cdiv(m,128)*triton.cdiv(n,128),)](
        x,weight,x if residual is None else residual,out,m,k,n,'gelu',128,128,32, 1,
        num_warps=4,num_stages=3)
    return out


def _linear_residual(x, module, residual=None):
    if not hasattr(module,'_packed_weight'):
        module._packed_weight=module.weight.detach().bfloat16().to(torch.float16).contiguous()
    weight=module._packed_weight
    x=x.to(torch.float16)
    n,k=weight.shape
    m=x.numel()//k
    out=torch.empty((m,n),device=x.device,dtype=torch.float32)
    _half_matrix[(triton.cdiv(m,128)*triton.cdiv(n,128),)](
        x,weight,x if residual is None else residual,out,m,k,n,'residual',128,128,32, 1,
        num_warps=4,num_stages=3)
    return out


def _apply_weights_tuned(q,w0,w1,w2):
    m,k=q.shape
    n=w0.shape[1]
    out=torch.empty((m,n),device=q.device,dtype=torch.bfloat16)
    _half_glu[(triton.cdiv(m,64)*triton.cdiv(n,128),)](
        q.to(torch.float16),w0.T.to(torch.float16).contiguous(),w2.T.to(torch.float16).contiguous(),out,
        m,k,n,64,128,32, 2,num_warps=4,num_stages=3)
    return out@w1


def compute_rays(fxfycxcy, c2w, h, w):
    """Transform target before computing loss
    Args:
        fxfycxcy (torch.tensor): [b, v, 4]
        c2w (torch.tensor): [b, v, 4, 4]
    Returns:
        ray_o: (b, v, 3, h, w)
        ray_d: (b, v, 3, h, w)
    """
    b, v = fxfycxcy.size(0), fxfycxcy.size(1)

    # Efficient meshgrid equivalent using broadcasting
    idx_x = torch.arange(w, device=c2w.device)[None, :].expand(h, -1)  # [h, w]
    idx_y = torch.arange(h, device=c2w.device)[:, None].expand(-1, w)  # [h, w]

    # Reshape for batched matrix multiplication
    idx_x = idx_x.flatten().expand(b * v, -1)           # [b*v, h*w]
    idx_y = idx_y.flatten().expand(b * v, -1)           # [b*v, h*w]

    fxfycxcy = fxfycxcy.reshape(b * v, 4)               # [b*v, 4]
    c2w = c2w.reshape(b * v, 4, 4)                      # [b*v, 4, 4]

    x = (idx_x + 0.5 - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]     # [b*v, h*w]
    y = (idx_y + 0.5 - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]     # [b*v, h*w]
    z = torch.ones_like(x)                                      # [b*v, h*w]

    ray_d = torch.stack([x, y, z], dim=1)                       # [b*v, 3, h*w]
    ray_d = torch.bmm(c2w[:, :3, :3], ray_d)                    # [b*v, 3, h*w]
    ray_d = ray_d / torch.norm(ray_d, dim=1, keepdim=True)      # [b*v, 3, h*w]

    ray_o = c2w[:, :3, 3:4].expand(b * v, -1, h*w)              # [b*v, 3, h*w]

    ray_o = ray_o.reshape(b, v, 3, h, w)                        # [b, v, 3, h, w]
    ray_d = ray_d.reshape(b, v, 3, h, w)                        # [b, v, 3, h, w]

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
        # The first num_input_views views are always used as input
        input[key] = value[:, :num_input_views]
        if target_idx is None:
            bsz, num_views = value.shape[:2]
            if config.training.target_has_input:
                target_idx = np.array([random.sample(range(num_views), num_target_views) for _ in range(bsz)])
            else: # For inference, the target views are the remaining views
                target_idx = np.array([np.arange(num_input_views, data['image'][i].size(0)).tolist() for i in range(bsz)])
            target_idx = torch.from_numpy(target_idx).long().to(value.device)
        value_index = target_idx.reshape(target_idx.size(0), target_idx.size(1), *[1] * (value.dim() - 2)) if value.dim() > 2 else target_idx
        target[key] = torch.gather(value, dim=1, index=value_index.expand(-1, -1, *value.size()[2:]))
    virtual = {k[len("virtual_"):]: data[k] for k in data.keys() if k.startswith("virtual_")}

    return edict(input), edict(target), edict(virtual)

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
                '''
                self.depth_anything = DepthAnything.from_pretrained('LiheYoung/depth_anything_{:}14'.format('vits')).eval()
                '''
                model_configs = {
                    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
                    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
                    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
                }
                encoder = 'vits' # or 'vitb', 'vits'
                self.depth_anything = DepthAnythingV2(**model_configs[encoder])
                self.depth_anything.load_state_dict(torch.load(f'depth_anything_v2/depth_anything_{encoder}.pth'))

            for param in self.depth_anything.parameters():
                param.requires_grad = False
        
        if self.config.training.perceptual_loss_weight > 0.0:
            self.perceptual_loss_module = PerceptualLoss()
            self.perceptual_loss_module.eval()
            # freeze the perceptual loss module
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

    def train(self, mode=True):
        # override the train method to keep the fronzon modules in eval mode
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

    def reconstruct(self, input, virtual):
        num_input_views = input.image.size(1)
        num_virtual_views = virtual.c2w.size(1) 
        sp_world_size = sp_support.get_sp_world_size()
        num_input_views = num_input_views // sp_world_size
        num_virtual_views = num_virtual_views // sp_world_size

        if self.training and self.config.training.depth_loss_weight > 0.0:
            input_image_local = sp_support.sp_input_broadcast_scatter(input.image)
            b, v, _, h, w = input_image_local.size()
            h_ = (h // 14) * 14
            w_ = (w // 14) * 14
            imgs_ = nn.functional.interpolate(input_image_local.reshape(b*v,_,h,w), (h_,w_), mode='bilinear') # bv x 3 x h x w
            with torch.no_grad():
                if self.config.model.get('use_moge', False):
                    disp_rel = self.depth_anything.infer(imgs_)['depth'].unsqueeze(1)
                    disp_rel = 1 / disp_rel
                else:
                    disp_rel = self.depth_anything(imgs_).unsqueeze(1) # bv x 1 x h x w
            disp_rel = nn.functional.interpolate(disp_rel, (h, w), mode='nearest').reshape(b,v,1,h,w).to(input.image.dtype) # bv x 1 x h x w
     
        B, V, C, H, W = input['image'].shape
        input['ray_o'], input['ray_d'] = compute_rays(input.fxfycxcy, input.c2w, H, W)
        same_cameras = (not self.training and sp_world_size == 1 and self.ttt_scan == "full"
                        and virtual.c2w.shape == input.c2w.shape
                        and torch.equal(virtual.c2w, input.c2w)
                        and torch.equal(virtual.fxfycxcy, input.fxfycxcy))
        if same_cameras:
            virtual['ray_o'], virtual['ray_d'] = input.ray_o, input.ray_d
        else:
            virtual['ray_o'], virtual['ray_d'] = compute_rays(virtual.fxfycxcy, virtual.c2w, H, W)
        if 'input_indices' in virtual:
            indices = virtual.input_indices.long().reshape(B, -1)
            identity = torch.arange(V, device=indices.device).expand(B, -1)
            same_images = same_cameras and torch.equal(indices, identity)
            if same_images:
                virtual['image'] = input.image
            else:
                idx = indices.view(B, -1, 1, 1, 1).expand(-1, -1, C, H, W)
                virtual['image'] = torch.gather(input.image, 1, idx)
        else:
            same_images = same_cameras and torch.equal(virtual.image, input.image)
        # A full update applies the same fast weights to both streams. Identical
        # posed views therefore share their tokenizer and all block activations.
        fold_views = same_cameras and same_images
        posed_input = torch.cat([input.ray_o, input.ray_d, torch.cross(input.ray_o, input.ray_d, dim=2),
                                 input.image * 2.0 - 1.0], dim=2)
        if sp_world_size > 1:
            posed_input = sp_support.sp_input_broadcast_scatter(posed_input, scatter_dim=1)
            for key in virtual:
                virtual[key] = sp_support.sp_input_broadcast_scatter(virtual[key].contiguous(), scatter_dim=1)
        if fold_views:
            model_input = posed_input
        else:
            posed_query = torch.cat([virtual.ray_o, virtual.ray_d, torch.cross(virtual.ray_o, virtual.ray_d, dim=2),
                                     virtual.image * 2.0 - 1.0], dim=2)
            model_input = torch.cat((posed_input, posed_query), dim=1)

        # Start Model Forward
        image_tokens = self.tokenizer(model_input)  # [b*v, n_patches, d]
        _, N_patches, D = image_tokens.shape
        image_tokens = image_tokens.reshape(B, -1, D)
        image_tokens = self.input_layernorm(image_tokens)
          
        num_img_tokens = H * W // (self.patch_size**2)
        num_input_tokens = num_input_views * num_img_tokens
        num_target_tokens = 0 if fold_views else num_virtual_views * num_img_tokens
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

        if (not self.training and B == 1 and sp_world_size == 1 and self.ttt_scan == 'full'
                and torch.is_autocast_enabled() and torch.get_autocast_dtype('cuda') == torch.bfloat16
                and len(self.blocks[0].module_list) == 3 and self.blocks[0].module_list[1]['f'].w0.shape[0] == 1):
            image_tokens = _inference_layers(self, image_tokens, info, W // self.patch_size, 2)
        else:
            for block in self.blocks:
                image_tokens, _ = block(image_tokens, shape_info=info)
        
        query_tokens = image_tokens if fold_views else image_tokens[:, num_input_tokens:]     
        single = B == 1 and sp_world_size == 1 and not self.training
        if single:
            normalized = self.decoder[0](query_tokens)
            gaussians = self.decoder[1](normalized)
            nfields = 11 + 3 * (1 + self.config.model.gaussians.sh_degree)**2
            if not hasattr(self, '_ray_depth_weight'):
                weights = self.decoder[1].weight.detach().reshape(self.patch_size**2, nfields, D)
                self._ray_depth_weight = weights[:, :3].float().mean(dim=1).contiguous()
            with torch.autocast(device_type='cuda', enabled=False):
                depths = F.linear(normalized.float(), self._ray_depth_weight).reshape(-1)
        else:
            gaussians = self.decoder(query_tokens)
        gaussians = gaussians.reshape(B, -1, (3 + (self.config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1))
        if B == 1 and sp_world_size == 1 and not self.training:
            return _pack_precise(self, gaussians[0], depths, virtual, H, W)
        num_local_gaussians = gaussians.size(1)
     
        xyz, features, scaling, rotation, opacity = gaussians.split([3, (self.config.model.gaussians.sh_degree + 1) ** 2 * 3, 3, 4, 1], dim=2)
        features = features.reshape(features.size(0), features.size(1), (self.config.model.gaussians.sh_degree + 1) ** 2, 3).contiguous()
        scaling = (scaling - 2.3).clamp(max=self.config.model.gaussians.get('max_scaling', -1.2))
        opacity = opacity - 2.0

        # Align position to each ray
        xyz = rearrange(xyz, "b (v h w ph pw) c -> b v c (h ph) (w pw)", v=num_virtual_views, h=H // self.patch_size, w=W // self.patch_size, ph=self.patch_size, pw=self.patch_size)
        xyz = xyz.mean(dim=2, keepdim=True).sigmoid() * self.config.model.get('max_dist', 500)
        xyz = virtual['ray_o'] + xyz * virtual['ray_d']
        xyz_local = xyz.clone()
        xyz = rearrange(xyz, "b v c (h ph) (w pw) -> b (v h w ph pw) c", ph=self.patch_size, pw=self.patch_size)

        # Save local xyz and opacity for loss computation
        opacity_local = opacity.clone()  

        # Gather Gaussians for the same sequence for rendering
        xyz = sp_support.sp_all_gather(xyz, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        features = sp_support.sp_all_gather(features, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        scaling = sp_support.sp_all_gather(scaling, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        rotation = sp_support.sp_all_gather(rotation, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
        opacity = sp_support.sp_all_gather(opacity, gather_dim=1, length=num_local_gaussians * sp_support.get_sp_world_size())
     
        # Gaussian Pruning
        threshold = None
        keep_idx = None
        gaussian_usage = (opacity.sigmoid() > self.config.get('usage_threshold', 0.001)).float().mean(dim=1).squeeze(-1) # (B,)
        prune_ratio = self.config.model.gaussians.get("prune_ratio", 0.0)
        if prune_ratio > 0.0:
            random_ratio = self.config.model.gaussians.get("random_ratio", 0.0)
            if num_input_views >= 64: # assuming batch size is 1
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
        """
        Adapted from the original 3D GS implementation
        https://github.com/graphdeco-inria/gaussian-splatting/blob/main/scene/gaussian_model.py
        """
        from plyfile import PlyData, PlyElement
        xyz = gaussian_dict["xyz"].detach().cpu().float() # (N, 3)
        normal = torch.zeros_like(xyz) # (N, 3)
        N = xyz.shape[0]
        feature = gaussian_dict["feature"].detach().cpu().float() # (N, (sh_degree+1)**2, 3)
        f_dc = feature[:, 0].contiguous() # (N, 3)
        f_rest_full = torch.zeros(N, 3*(3+1)**2-3).float()
        if feature.shape[1] > 1:
            f_rest = feature[:, 1:].transpose(1, 2).reshape(N, -1) # (N, 3*(sh_degree+1)**2-3)
            f_rest_full[:, :f_rest.shape[1]] = f_rest
        f_rest_full = f_rest_full.contiguous()
        scale = gaussian_dict["scale"].detach().cpu().float() # (N, 3)
        opacity = gaussian_dict["opacity"].detach().cpu().float() # (N, 1)
        rotation = gaussian_dict["rotation"].detach().cpu().float() # (N, 4)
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
        """
        Interpolate input frames and save rendered video
        input_intr: (V, 4), (fx, fy, cx, cy)
        input_c2ws: (V, 4, 4)
        """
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
        input_c2ws = torch.cat([input_c2ws, input_c2ws[:1]], dim=0) # wrap around
        input_intr_mat = torch.cat([input_intr_mat, input_intr_mat[:1]], dim=0) # wrap around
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

        xyz = gaussian_dict["xyz"].detach().float().to(device) # (N, 3)
        feature = gaussian_dict["feature"].detach().float().to(device) # (N, (sh_degree+1)**2, 3)
        scale = gaussian_dict["scale"].detach().float().to(device) # (N, 3)
        rotation = gaussian_dict["rotation"].detach().float().to(device) # (N, 4)
        opacity = gaussian_dict["opacity"].detach().float().to(device) # (N, 1)

        renderings = []
        with torch.autocast(enabled=False, device_type="cuda"):
            for i in range(V):
                rendering = GaussianRenderer.render(xyz, feature, scale, rotation, opacity,
                                                    c2ws_mat[i], intr_fxfycxcy[i], W, H,
                                                    self.config.model.gaussians.sh_degree,
                                                    self.config.model.get("near_plane", 0.1),
                                                    self.config.model.get("far_plane", 10000000000.0))
                rendering = rendering.squeeze(0).clamp(0, 1).cpu().numpy() # (H, W, 3)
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

        input_images = output_dict["input"]["image"] # (B, Vin, 3, H, W)
        target_images = output_dict["target"]["image"] # (B, V, 3, H, W)
        renderings = output_dict["render"]["render"] # (B, V, H, W, 3)
        gaussians = output_dict["gaussians"]
        gaussian_usage = output_dict["loss_metrics"]["gaussian_usage"] # (B,)
        B, V, _, H, W = target_images.shape

        for i in range(B):
            uid = output_dict['input']['index'][i, 0, -1].item()
            scene_name = batch["scene_name"][i]
            scene_dir = os.path.join(save_dir, "%06d_%s" % (uid, scene_name))
            os.makedirs(scene_dir, exist_ok=True)

            # evaluation metrics
            psnr = compute_psnr(renderings[i], target_images[i]) # (V,)
            ssim = compute_ssim(renderings[i], target_images[i]) # (V,)
            lpips = compute_lpips(renderings[i], target_images[i]) # (V,)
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

            # save images
            input_images_path = os.path.join(scene_dir, "input_images.png")
            input_image = input_images[i].permute(1, 2, 0, 3).flatten(2, 3) # (3, H, Vin*W)
            torchvision.utils.save_image(input_image, input_images_path)
            os.makedirs(os.path.join(scene_dir, "target"), exist_ok=True)
            os.makedirs(os.path.join(scene_dir, "rendering"), exist_ok=True)
            for j in range(V):
                target_path = os.path.join(scene_dir, "target", f"{j}.png")
                rendering_path = os.path.join(scene_dir, "rendering", f"{j}.png")
                torchvision.utils.save_image(target_images[i, j], target_path)
                torchvision.utils.save_image(renderings[i, j], rendering_path)

            # save gaussian ply
            gaussian = {k: v[i] for k, v in gaussians.items()}
            opacity_threshold = self.config.model.gaussians.get("usage_threshold", 0.001)
            self.save_gaussian_ply(gaussian, os.path.join(scene_dir, f"gaussians_{str(opacity_threshold).split('.')[-1]}.ply"), opacity_threshold)

            # save input traj video
            input_intr = output_dict['input']["fxfycxcy"][i]
            input_c2ws = output_dict['input']["c2w"][i]
            self.save_input_video(input_intr, input_c2ws, gaussian, H, W, os.path.join(scene_dir, "input_traj.mp4"), insert_frame_num=8)