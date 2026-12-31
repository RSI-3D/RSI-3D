# Modified for batched matching and a GPU RGB input.
"""Images -> features -> verified pairs. Everything stays on the GPU."""

import math, torch, numpy as np, ctypes, time
from .lib import call

DEV = "cuda"


class Timer:
    def __init__(s, on=True):
        s.on = on
        s.t = {}
        s.last = None

    def start(s):
        if s.on:
            torch.cuda.synchronize()
        s.last = time.perf_counter()

    def lap(s, k):
        if s.on:
            torch.cuda.synchronize()
        n = time.perf_counter()
        s.t[k] = s.t.get(k, 0) + n - s.last
        s.last = n


_sift = {}


def sift_ctx(B, W, H, K):
    k = (B, W, H, K)
    if k not in _sift:
        for v in _sift.values():
            call("fs_sift_destroy", v)
        _sift.clear()
        _sift[k] = ctypes.c_void_p(call("fs_sift_create", B, W, H, K, ret=ctypes.c_void_p))
    return _sift[k]


def extract(images, K=4096, B=16, peak=0.02 / 3, edge=10.0, ori=2):
    N, H, W = len(images.names), images.H, images.W
    h = sift_ctx(B, W, H, K)
    kp = torch.zeros(N, K, 4, device=DEV)
    de = torch.zeros(N, K, 128, dtype=torch.uint8, device=DEV)
    cn = torch.zeros(N, dtype=torch.int32, device=DEV)
    sz = torch.from_numpy(images.size).to(DEV, non_blocking=True)
    keep = []
    for i in range(0, N, B):
        g = images.gray(i, min(N, i + B))
        keep.append(g)
        call("fs_sift_run", h, g, sz[i:], g.shape[0], i, kp, de, cn, peak, edge, ori)
        if len(keep) > 4:
            keep.pop(0)
    cn.clamp_(max=K)
    # Sort by combined contrast and scale priority.
    o = torch.argsort(kp[..., 3], dim=1, descending=True)
    kp = torch.gather(kp, 1, o[..., None].expand(-1, -1, 4)).contiguous()
    de = torch.gather(de, 1, o[..., None].expand(-1, -1, 128)).contiguous()
    return kp, de, cn


def shuffle(d):
    out=torch.empty_like(d)
    call('permuteSIFT',d.shape[0]*d.shape[1],d,out)
    return out


def vote(desc, cnt, k=512, tile=8, ratio=0.8, maxd=0.7):
    n,stride=desc.shape[:2]
    assert k%128==0 and k<=stride
    V=torch.zeros((n,n),device=DEV,dtype=torch.int32)
    pairs=torch.triu_indices(n,n,1,device=DEV).T.int().contiguous()
    for sub in pairs.split(65535):
        call('voteSIFT',n,stride,k,len(sub),desc,cnt,sub,ratio,math.cos(maxd),V)
    return V+V.T


def select_pairs(V, k=24, minv=6, always=10, extra=0):
    N = V.shape[0]
    v, j = V.topk(min(k, N - 1), dim=1)
    M = torch.zeros(N, N, dtype=torch.bool, device=DEV)
    ok = v >= minv
    ok[:, :always] |= v[:, :always] > 0
    M.scatter_(1, j, ok)
    if extra:
        # Favor edges between dissimilar neighborhoods in the voting graph
        # in addition to immediate neighbors (starter matcher.retrieve).
        sim=(V.float()-2.).clamp_min_(0.)
        rows=torch.nn.functional.normalize(sim,dim=1)
        score=sim*(1.10-rows@rows.T).clamp_min_(.05).pow_(1.5)
        score.masked_fill_(M|M.T,0.)
        value,other=score.topk(min(extra,N),dim=1)
        M.scatter_(1,other,(value>1.)|M.gather(1,other))
    return torch.triu(M | M.t(), 1).nonzero().int().contiguous()


def match(desc, cnt, pairs, K=4096, M=1024, tile=None, ratio=0.8, maxd=0.7):
    P=len(pairs)
    assert K%128==0 and K<=min(8192,desc.shape[1])
    # Similarities are accumulated in int32 using tensor cores.
    col=torch.zeros(P,K,dtype=torch.int32,device=DEV)
    best=torch.zeros_like(col)
    m=torch.zeros(P,M,2,dtype=torch.int32,device=DEV)
    nm=torch.zeros(P,dtype=torch.int32,device=DEV)
    if P:
        call('matchSIFT',desc.shape[1],K,P,M,desc,cnt,pairs,ratio,math.cos(maxd),col,best,m,nm)
    return m,nm


def two_view(kp, foc, pp, pairs, m, nm, thr=2.0, hyps=2, sel=None, fscale=1.0, want_inl=True, fsv=None):
    P = pairs.shape[0] if sel is None else sel.shape[0]
    K, M = kp.shape[1], m.shape[1]
    R = torch.empty(P, 3, 3, device=DEV)
    t = torch.empty(P, 3, device=DEV)
    n = torch.empty(P, dtype=torch.int32, device=DEV)
    a = torch.empty(P, device=DEV)
    s = torch.empty(P, device=DEV)
    inl = torch.empty(P, M, dtype=torch.uint8, device=DEV) if want_inl else None
    call(
        "fs_twoview", kp, foc, pp, pairs, m, nm, P, K, M, float(thr), hyps, R, t, n, a, s, inl, sel, float(fscale), fsv
    )
    return R, t, n, a, s, inl
