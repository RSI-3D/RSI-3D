import copy
import os
import time
import math
import cv2
import triton
import triton.language as tl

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
from .lact_ttt import full_ttt_op, ar_ttt_op, zeropower_via_newtonschulz5
from utils import sp_support

import matplotlib.pyplot as plt
from gsplat import rasterization
from .gaussian_renderer import GaussianRenderer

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

@triton.jit
def _gate_derivatives(G, M, D, Rate, elements, width: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    mask = i < elements
    g = tl.load(G + i, mask).to(tl.float32)
    m = tl.load(M + i, mask).to(tl.float32)
    dh = tl.load(D + i, mask).to(tl.float32)
    lr = tl.load(Rate + (i // width) * 3 + 1, mask)
    dtype: tl.constexpr = G.dtype.element_ty
    sig = tl.sigmoid(g)
    activation = (g * sig).to(dtype).to(tl.float32)
    hidden = (activation * m).to(dtype).to(tl.float32)
    dgate = (dh * m).to(dtype).to(tl.float32)
    # Compute the SiLU backward factor while the gate is still in registers.
    dg = dgate * sig * (1.0 + g * (1.0 - sig))
    tl.store(G + i, dg, mask)
    tl.store(M + i, dh * activation, mask)
    tl.store(D + i, hidden * lr, mask)


@triton.jit
def _sh_value(term, x, y, z):
    value = tl.where(term == 0, 0.28209479177, 0.0)
    value = tl.where(term == 1, -0.48860251190*y, value)
    value = tl.where(term == 2, 0.48860251190*z, value)
    value = tl.where(term == 3, -0.48860251190*x, value)
    value = tl.where(term == 4, 1.09254843059*x*y, value)
    value = tl.where(term == 5, -1.09254843059*y*z, value)
    value = tl.where(term == 6, 0.31539156525*(3*z*z-1), value)
    value = tl.where(term == 7, -1.09254843059*x*z, value)
    value = tl.where(term == 8, 0.54627421530*(x*x-y*y), value)
    value = tl.where(term == 9, -0.59004358993*y*(3*x*x-y*y), value)
    value = tl.where(term == 10, 2.89061144264*x*y*z, value)
    value = tl.where(term == 11, -0.45704579946*y*(5*z*z-1), value)
    value = tl.where(term == 12, 0.37317633259*z*(5*z*z-3), value)
    value = tl.where(term == 13, -0.45704579946*x*(5*z*z-1), value)
    value = tl.where(term == 14, 1.44530572132*z*(x*x-y*y), value)
    value = tl.where(term == 15, -0.59004358993*x*(x*x-3*y*y), value)
    return value


@triton.jit
def _adjacent_half(value):
    near = value.to(tl.float16)
    base = near.to(tl.float32)
    bits = near.to(tl.uint16, bitcast=True)
    step = tl.where(value > base, 1, -1)
    step = tl.where((bits & 32768) == 0, step, -step)
    adjacent = (bits.to(tl.int32) + step).to(tl.uint16).to(tl.float16, bitcast=True)
    other = tl.where(base == 0.0, tl.where(value >= 0.0, 5.96046448e-8, -5.96046448e-8), adjacent.to(tl.float32))
    other = tl.where(base == value, base, other)
    return base, other


@triton.jit
def _pixel_sample(Image, ix, iy, fx, fy, ch: tl.constexpr, width: tl.constexpr,
                  pixels: tl.constexpr, valid):
    p = Image+ch*pixels+iy*width+ix
    a = tl.load(p,valid,other=0.).to(tl.float32)
    b = tl.load(p+1,valid,other=0.).to(tl.float32)
    c = tl.load(p+width,valid,other=0.).to(tl.float32)
    d = tl.load(p+width+1,valid,other=0.).to(tl.float32)
    return (1.-fy)*((1.-fx)*a+fx*b)+fy*((1.-fx)*c+fx*d)


@triton.jit
def _write_gaussians(Raw, Inverse, Directions, Center, Xyz, Feature, Scale, Rotation, RGB, Nearby, Camera, Intr,
                     offset, view_offset, count, pixels: tl.constexpr, width: tl.constexpr,
                     P: tl.constexpr, SH: tl.constexpr, max_dist: tl.constexpr,
                     max_scale: tl.constexpr, B: tl.constexpr, K: tl.constexpr,
                     geometry: tl.constexpr, guide: tl.constexpr, neighbor: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < count
    dest = tl.load(Inverse + view_offset + offset + i, valid, other=-1)
    use = valid & (dest >= 0)
    channels: tl.constexpr = 11 + SH
    dtype: tl.constexpr = Raw.dtype.element_ty
    raw = Raw + i * channels
    patch = (offset + i) // (P * P)
    intra = (offset + i) % (P * P)
    row = (patch // (width // P)) * P + intra // P
    col = (patch % (width // P)) * P + intra % P
    address = row * width + col
    if geometry:
        x = tl.load(raw, use, other=0).to(tl.float32)
        y = tl.load(raw + 1, use, other=0).to(tl.float32)
        z = tl.load(raw + 2, use, other=0).to(tl.float32)
        depth = ((x + y + z) * (1.0 / 3.0)).to(dtype).to(tl.float32)
        depth = (tl.sigmoid(depth).to(dtype).to(tl.float32) * max_dist).to(dtype).to(tl.float32)
        dx = tl.load(Directions + address, use, other=0)
        dy = tl.load(Directions + pixels + address, use, other=0)
        dz = tl.load(Directions + 2*pixels + address, use, other=0)
        wx = tl.load(Center) + depth*dx
        wy = tl.load(Center+1) + depth*dy
        wz = tl.load(Center+2) + depth*dz
        if Xyz.dtype.element_ty == tl.float16:
            nx, ax = _adjacent_half(wx)
            ny, ay = _adjacent_half(wy)
            nz, az = _adjacent_half(wz)
            best = tl.full((B,), float("inf"), tl.float32)
            bx, by, bz = nx, ny, nz
            for j in tl.static_range(8):
                cx = nx if (j & 1) == 0 else ax
                cy = ny if (j & 2) == 0 else ay
                cz = nz if (j & 4) == 0 else az
                ex, ey, ez = cx-wx, cy-wy, cz-wz
                along = ex*dx + ey*dy + ez*dz
                cost = ex*ex + ey*ey + ez*ez - 0.75*along*along
                replace = cost < best
                bx, by, bz = tl.where(replace,cx,bx), tl.where(replace,cy,by), tl.where(replace,cz,bz)
                best = tl.minimum(best, cost)
            wx, wy, wz = bx, by, bz
        tl.store(Xyz + dest*3, wx, use)
        tl.store(Xyz + dest*3+1, wy, use)
        tl.store(Xyz + dest*3+2, wz, use)
        k = tl.arange(0, 4)
        qw = tl.load(raw + 6 + SH, use, other=1).to(tl.float32)
        qx = tl.load(raw + 7 + SH, use, other=0).to(tl.float32)
        qy = tl.load(raw + 8 + SH, use, other=0).to(tl.float32)
        qz = tl.load(raw + 9 + SH, use, other=0).to(tl.float32)
        best = tl.full((B,), -1.0, tl.float32)
        result_q = tl.full((B, 4), 0.0, tl.float32)
        permutation = tl.full((B,), 0, tl.int32)
        # A signed permutation of the covariance axes gives the same ellipsoid.
        # Search equivalent orientations and positive scales for an accurate E4M3 direction.
        for perm in range(6):
            rx = tl.where((perm == 1) | (perm == 4), 1., tl.where(perm == 5, -1., 0.))
            ry = tl.where((perm == 2) | (perm == 4), 1., tl.where(perm == 5, -1., 0.))
            rz = tl.where((perm == 3) | (perm == 4), 1., tl.where(perm == 5, -1., 0.))
            w1 = qw-qx*rx-qy*ry-qz*rz
            x1 = qx+qw*rx+qy*rz-qz*ry
            y1 = qy+qw*ry+qz*rx-qx*rz
            z1 = qz+qw*rz+qx*ry-qy*rx
            q = tl.where(k[None, :] == 0, w1[:, None], tl.where(k[None, :] == 1, x1[:, None],
                         tl.where(k[None, :] == 2, y1[:, None], z1[:, None])))
            q = q / tl.maximum(tl.max(tl.abs(q), 1), 1.e-20)[:, None]
            norm2 = tl.maximum(tl.sum(q*q, 1), 1.e-20)
            for step in tl.static_range(8):
                rounded = (q * (8.0 + step)).to(Rotation.dtype.element_ty).to(tl.float32)
                dot = tl.sum(rounded*q, 1)
                score = dot*dot / tl.maximum(tl.sum(rounded*rounded, 1)*norm2, 1.e-20)
                replace = score > best
                result_q = tl.where(replace[:, None], rounded, result_q)
                permutation = tl.where(replace, perm, permutation)
                best = tl.maximum(best, score)
        tl.store(Rotation + dest[:, None]*4 + k[None, :], result_q, use[:, None])
        sx = tl.load(raw+3+SH, use, other=0).to(tl.float32)
        sy = tl.load(raw+4+SH, use, other=0).to(tl.float32)
        sz = tl.load(raw+5+SH, use, other=0).to(tl.float32)
        a = tl.where((permutation==2)|(permutation==5), sz, tl.where((permutation==3)|(permutation==4), sy, sx))
        b = tl.where((permutation==1)|(permutation==4), sz, tl.where((permutation==3)|(permutation==5), sx, sy))
        c = tl.where((permutation==2)|(permutation==4), sx, tl.where((permutation==1)|(permutation==5), sy, sz))
        tl.store(Scale + dest*3, tl.minimum((a-2.3).to(dtype).to(tl.float32), max_scale), use)
        tl.store(Scale + dest*3+1, tl.minimum((b-2.3).to(dtype).to(tl.float32), max_scale), use)
        tl.store(Scale + dest*3+2, tl.minimum((c-2.3).to(dtype).to(tl.float32), max_scale), use)
    else:
        f = tl.arange(0, K)
        mask = use[:, None] & (f[None, :] < SH)
        color = tl.load(raw[:, None] + 3 + f[None, :], mask, other=0)
        if SH >= 12:
            dx = tl.load(Directions + address, use, other=0)
            dy = tl.load(Directions + pixels + address, use, other=0)
            dz = tl.load(Directions + 2*pixels + address, use, other=0)
            term = f[None, :] // 3
            basis = _sh_value(term, dx[:, None], dy[:, None], dz[:, None])
            color = color.to(tl.float32)
            channel = f[None, :] % 3
            if guide > 0:
                residual = tl.full((B, K), 0, tl.float32)
                squared = tl.full((B,), 0, tl.float32)
                if neighbor:
                    depth = (tl.load(raw,use,other=0).to(tl.float32)
                             +tl.load(raw+1,use,other=0).to(tl.float32)
                             +tl.load(raw+2,use,other=0).to(tl.float32))*(1./3.)
                    depth = (tl.sigmoid(depth.to(dtype).to(tl.float32)).to(dtype).to(tl.float32)*max_dist).to(dtype).to(tl.float32)
                    rx = (tl.load(Center)-tl.load(Camera+3))+depth*dx
                    ry = (tl.load(Center+1)-tl.load(Camera+7))+depth*dy
                    rz = (tl.load(Center+2)-tl.load(Camera+11))+depth*dz
                    u = rx*tl.load(Camera)+ry*tl.load(Camera+4)+rz*tl.load(Camera+8)
                    v = rx*tl.load(Camera+1)+ry*tl.load(Camera+5)+rz*tl.load(Camera+9)
                    zc = rx*tl.load(Camera+2)+ry*tl.load(Camera+6)+rz*tl.load(Camera+10)
                    inv_z = 1./tl.maximum(zc,1.e-6)
                    u = u*inv_z*tl.load(Intr)+tl.load(Intr+2)-.5
                    v = v*inv_z*tl.load(Intr+1)+tl.load(Intr+3)-.5
                    seen = use & (zc>1.e-5) & (u>=0.) & (v>=0.) & (u<width-1) & (v<pixels//width-1)
                    ix, iy = u.to(tl.int32),v.to(tl.int32)
                    norm = tl.rsqrt(tl.maximum(rx*rx+ry*ry+rz*rz,1.e-18))
                    nearby_basis = _sh_value(term,(rx*norm)[:,None],(ry*norm)[:,None],(rz*norm)[:,None])
                    neighboring = tl.full((B,K),0.,tl.float32)
                    difference = tl.full((B,),0.,tl.float32)
                for c in tl.static_range(3):
                    pred = 0.5 + tl.sum(tl.where(channel == c, color * basis, 0), axis=1)
                    observed = tl.load(RGB + c*pixels + address, use, other=0)
                    delta = observed - pred
                    squared += delta * delta
                    residual = tl.where(channel == c, delta[:, None], residual)
                    if neighbor:
                        sampled = _pixel_sample(Nearby,ix,iy,u-ix,v-iy,c,width,pixels,seen)
                        pred2 = .5+tl.sum(tl.where(channel==c,color*nearby_basis,0.),1)
                        other_delta = sampled-pred2
                        neighboring = tl.where(channel==c,other_delta[:,None],neighboring)
                        difference += (delta-other_delta)*(delta-other_delta)
                reliability = 1.0 / (1.0 + squared / 0.0225)
                if neighbor:
                    # Project into another training image. Agreement between its residual
                    # and the generating ray supports a shared diffuse color correction.
                    agreement = tl.where(seen,1./(1.+difference/.0064),0.)
                    residual = .30*residual + .35*agreement[:,None]*(residual+neighboring)
                color += tl.where(term == 0, (guide / 0.28209479177) * residual * reliability[:, None], 0.)
            # Transfer the angular quantization error at the input ray into the first-order basis.
            rounded = color.to(Feature.dtype.element_ty).to(tl.float32)
            loss = tl.where((term == 0) | (term >= 4), (color-rounded)*basis, 0.)
            error = tl.full((B, K), 0, tl.float32)
            for c in tl.static_range(3):
                e = tl.sum(tl.where(channel == c, loss, 0.), axis=1)
                error = tl.where(channel == c, e[:, None], error)
            linear = tl.where(term == 1, -dy[:, None], tl.where(term == 2, dz[:, None],
                              tl.where(term == 3, -dx[:, None], 0.0)))
            color += error * linear * (1.0 / 0.48860251190)
        tl.store(Feature + (offset+i)[:, None] * SH + f[None, :], color, mask)


@triton.jit
def _ray_field_kernel(Intr, Cam, Out, h: tl.constexpr, w: tl.constexpr,
                      projection_dtype: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    v = tl.program_id(1)
    use = i < h*w
    intr = Intr + v*4
    cam = Cam + v*16
    x = tl.div_rn((i % w).to(tl.float32) + 0.5 - tl.load(intr + 2).to(tl.float32), tl.load(intr).to(tl.float32))
    y = tl.div_rn((i // w).to(tl.float32) + 0.5 - tl.load(intr + 3).to(tl.float32), tl.load(intr + 1).to(tl.float32))
    x = x.to(projection_dtype).to(tl.float32)
    y = y.to(projection_dtype).to(tl.float32)
    dx = (tl.load(cam).to(projection_dtype).to(tl.float32)*x
          + tl.load(cam+1).to(projection_dtype).to(tl.float32)*y
          + tl.load(cam+2).to(projection_dtype).to(tl.float32)).to(projection_dtype).to(tl.float32)
    dy = (tl.load(cam+4).to(projection_dtype).to(tl.float32)*x
          + tl.load(cam+5).to(projection_dtype).to(tl.float32)*y
          + tl.load(cam+6).to(projection_dtype).to(tl.float32)).to(projection_dtype).to(tl.float32)
    dz = (tl.load(cam+8).to(projection_dtype).to(tl.float32)*x
          + tl.load(cam+9).to(projection_dtype).to(tl.float32)*y
          + tl.load(cam+10).to(projection_dtype).to(tl.float32)).to(projection_dtype).to(tl.float32)
    norm = tl.sqrt(dx*dx + dy*dy + dz*dz)
    out = Out + v*3*h*w + i
    tl.store(out, tl.div_rn(dx, norm), use)
    tl.store(out + h*w, tl.div_rn(dy, norm), use)
    tl.store(out + 2*h*w, tl.div_rn(dz, norm), use)


def _ray_field(intrinsics, cameras, h, w):
    views = cameras.shape[1]
    directions = torch.empty((1, views, 3, h, w), device=cameras.device, dtype=torch.float32)
    dtype = tl.bfloat16 if torch.get_autocast_dtype("cuda") == torch.bfloat16 else tl.float16
    _ray_field_kernel[(triton.cdiv(h*w, 256), views)](
        intrinsics.contiguous(), cameras.contiguous(), directions, h, w, dtype, 256,
        enable_fp_fusion=False)
    return directions


@triton.jit
def _pack_camera_patches(Image, Directions, Cameras, Out, h: tl.constexpr, w: tl.constexpr,
                         sv: tl.constexpr, sc: tl.constexpr, sy: tl.constexpr, sx: tl.constexpr,
                         p: tl.constexpr, block: tl.constexpr):
    pix = tl.program_id(0) * block + tl.arange(0, block)
    view = tl.program_id(1)
    use = pix < h * w
    patch = pix // (p * p)
    offset = pix % (p * p)
    row = (patch // (w // p)) * p + offset // p
    col = (patch % (w // p)) * p + offset % p
    d = Directions + view * (3*h*w) + row*w + col
    ox = tl.load(Cameras + view*16 + 3)
    oy = tl.load(Cameras + view*16 + 7)
    oz = tl.load(Cameras + view*16 + 11)
    dx = tl.load(d, use, other=0).to(tl.float32)
    dy = tl.load(d + h*w, use, other=0).to(tl.float32)
    dz = tl.load(d + 2*h*w, use, other=0).to(tl.float32)
    out = Out + (view*h*w + pix)*12
    tl.store(out, ox, use)
    tl.store(out + 1, oy, use)
    tl.store(out + 2, oz, use)
    tl.store(out + 3, dx, use)
    tl.store(out + 4, dy, use)
    tl.store(out + 5, dz, use)
    tl.store(out + 6, oy * dz - oz * dy, use)
    tl.store(out + 7, oz * dx - ox * dz, use)
    tl.store(out + 8, ox * dy - oy * dx, use)
    for c in tl.static_range(3):
        rgb = tl.load(Image + view*sv + c*sc + row*sy + col*sx, use, other=0).to(tl.float32)
        tl.store(out + 9 + c, rgb*2.0 - 1.0, use)


@triton.jit
def _normalize_qk(QKV, QWeight, KWeight, rows, heads: tl.constexpr, dim: tl.constexpr,
                  eps: tl.constexpr, rows_per_block: tl.constexpr):
    row = tl.program_id(0) * rows_per_block + tl.arange(0, rows_per_block)
    col = tl.arange(0, dim)
    offset = ((row // heads) * 3 * heads + row % heads) * dim
    addr = offset[:, None] + col[None, :]
    valid = row[:, None] < rows
    dtype: tl.constexpr = QKV.dtype.element_ty
    for i in tl.static_range(2):
        x = tl.load(QKV + addr + i * heads * dim, valid, other=0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=1) / dim + eps)
        normalized = (x * r[:, None]).to(dtype).to(tl.float32)
        if i == 0:
            w = tl.load(QWeight + col).to(tl.float32)
        else:
            w = tl.load(KWeight + col).to(tl.float32)
        tl.store(QKV + addr + i * heads * dim, normalized * w[None, :], valid)


def _image_attention(module, group):
    f = module["f"]
    b, n, hidden = group.shape
    d = f.head_dim
    heads = hidden // d
    qkv = f.to_qkv(module["ln"](group))
    if f.use_qk_norm:
        eps = f.q_norm.eps if f.q_norm.eps is not None else torch.finfo(qkv.dtype).eps
        rows = b * n * heads
        _normalize_qk[(triton.cdiv(rows, 16),)](
            qkv, f.q_norm.weight, f.k_norm.weight, rows, heads, d, eps, 16)
    q, k, v = qkv.view(b, n, 3, heads, d).permute(2, 0, 3, 1, 4).unbind(0)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=f.causal)
    group.add_(f.c_proj(out.transpose(1, 2).reshape(b, n, hidden)))


def _accumulate_fast_gradients(f, ln, chunk, weights, grads):
    x = ln(chunk)
    dim = f.dim
    kv = F.silu(F.linear(x, f.to_qkv.weight[dim:]), inplace=True)
    k, v = kv.split(dim, dim=-1)
    with torch.autocast(device_type="cuda", enabled=False):
        lr = F.softplus(f.lr_fc(x.float()) + f.base_lr_inv)
    del x
    k = k / (k.norm(dim=-1, keepdim=True) + 1e-5)
    kb = k.to(v.dtype)
    w0, w1, w2 = weights
    gate = kb @ w0
    mul = kb @ w2
    dh = v @ w1.T
    _gate_derivatives[(triton.cdiv(gate.numel(), 256),)](
        gate, mul, dh, lr, gate.numel(), gate.size(1), 256)
    grads[1].add_(dh.T @ v)
    grads[0].add_((k * lr[:, 0:1]).to(v.dtype).T @ gate)
    grads[2].add_((k * lr[:, 2:3]).to(v.dtype).T @ mul)


def _updated_fast_weight(weight, grad, steps, dtype):
    orthogonalize = getattr(zeropower_via_newtonschulz5, "_torchdynamo_orig_callable", zeropower_via_newtonschulz5)
    delta = orthogonalize(grad.unsqueeze(0).bfloat16(), steps)[0]
    original = weight[0].float()
    updated = original + delta
    updated.div_(updated.norm(dim=0, keepdim=True) + 1e-5)
    updated.mul_(original.norm(dim=0, keepdim=True))
    return updated.to(dtype)


def _apply_fast_weights(f, ln, group, weights):
    x = ln(group)
    q = F.silu(F.linear(x, f.to_qkv.weight[:f.dim]), inplace=True)
    q = (q / (q.norm(dim=-1, keepdim=True) + 1e-5)).to(weights[0].dtype)
    w0, w1, w2 = weights
    gate = F.silu(q @ w0, inplace=True)
    gate.mul_(q @ w2)
    out = f.c_proj(f.o_norm(gate @ w1))
    group.add_(out)



@triton.jit
def _unpack_codes(Codes, Meta, Out, count, width: tl.constexpr, bits: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0)*block + tl.arange(0, block)
    valid = i < count
    if bits == 8:
        q = tl.load(Codes + i, valid, other=0).to(tl.float32)
    else:
        bit = i*bits
        byte = bit >> 3
        lo = tl.load(Codes+byte, valid, other=0).to(tl.uint32)
        hi = tl.load(Codes+byte+1, valid & (byte+1 < count*bits//8), other=0).to(tl.uint32)
        q = (((lo | (hi << 8)) >> (bit & 7)) & ((1 << bits)-1)).to(tl.float32)
    meta = tl.load(Meta + i//32, valid, other=0).to(tl.uint32)
    scale0 = tl.load(Meta + count//32 + i//width, valid, other=0).to(tl.float16, bitcast=True).to(tl.float32)
    scale = scale0 * (meta >> 8).to(tl.float32)
    zero = (meta & 255).to(tl.float32) * (1.0 / (1 << (8-bits)))
    channel = tl.load(Meta + count//32 + count//width + i%width, valid, other=0).to(tl.float16,bitcast=True).to(tl.float32)
    phases = tl.load(Meta+count//32+count//width+width+i//32,valid,other=0).to(tl.uint32)
    shift = ((phases >> ((i%32)//2)) & 1).to(tl.float32)*0.5
    tl.store(Out+i, (q + shift - zero) * scale * channel, valid)


@triton.jit
def _nearest_grid(x):
    return tl.inline_asm_elementwise("cvt.rni.s32.f32 $0, $1;", constraints="=r,f",
                                     args=[x], dtype=tl.int32, is_pure=True, pack=1).to(tl.float32)


@triton.jit
def _fit_code_groups(X, Units, Columns, Q, Policy, PairPhase, groups, width: tl.constexpr,
                     bits: tl.constexpr, blocks: tl.constexpr):
    row = tl.program_id(0)*blocks + tl.arange(0, blocks)
    i = row[:, None]*32 + tl.arange(0,32)[None, :]
    valid = row < groups
    x = tl.load(X+i, valid[:, None], other=0)
    column = tl.load(Columns+i%width,valid[:,None],other=1.).to(tl.float32)
    target = x*column
    inv2 = 1. / (column*column)
    lo = tl.minimum(tl.min(x,1),0.)
    hi = tl.maximum(tl.max(x,1),0.)
    limit: tl.constexpr = (1 << bits)-1
    phases: tl.constexpr = 1 << (8-bits)
    basis = tl.maximum((hi-lo)/limit,5.96046448e-8)
    unit = tl.load(Units+row//(width//32),valid,other=1.).to(tl.float32)
    best = tl.full((blocks,), float("inf"), tl.float32)
    step_code = tl.full((blocks,),1.,tl.float32)
    origin = tl.full((blocks,),0.,tl.float32)
    for trial in range(10):
        factor = tl.where(trial==0,.984,tl.where(trial==1,.993,tl.where(trial==2,1.,
                 tl.where(trial==3,1.005,tl.where(trial==4,1.012,tl.where(trial==5,1.022,
                 tl.where(trial==6,1.036,tl.where(trial==7,1.053,tl.where(trial==8,1.073,1.098)))))))))
        code = tl.minimum(255.,tl.maximum(1.,_nearest_grid(basis*factor/unit)))
        scale = code*unit
        bias = _nearest_grid(-lo/scale)
        scaled = x/scale[:,None]
        for phase in tl.static_range(1 if bits >= 7 else (1 << (7-bits))):
            zero = tl.minimum(limit,tl.maximum(0.,bias+phase/phases))
            v = scaled+zero[:,None]
            a = tl.minimum(limit,tl.maximum(0.,_nearest_grid(v)))
            b = tl.minimum(limit,tl.maximum(0.,_nearest_grid(v-0.5)))
            ya = ((a-zero[:,None])*scale[:,None]*column).to(tl.bfloat16).to(tl.float32)
            yb = ((b+0.5-zero[:,None])*scale[:,None]*column).to(tl.bfloat16).to(tl.float32)
            ea = tl.sum(tl.reshape((target-ya)*(target-ya)*inv2,(blocks,16,2)),2)
            eb = tl.sum(tl.reshape((target-yb)*(target-yb)*inv2,(blocks,16,2)),2)
            error = tl.sum(tl.minimum(ea,eb),1)
            step_code = tl.where(error<best,code,step_code)
            origin = tl.where(error<best,zero,origin)
            best = tl.minimum(error,best)
    scale = step_code*unit
    v = x/scale[:,None]+origin[:,None]
    a = tl.minimum(limit,tl.maximum(0.,_nearest_grid(v)))
    b = tl.minimum(limit,tl.maximum(0.,_nearest_grid(v-0.5)))
    ya = ((a-origin[:,None])*scale[:,None]*column).to(tl.bfloat16).to(tl.float32)
    yb = ((b+0.5-origin[:,None])*scale[:,None]*column).to(tl.bfloat16).to(tl.float32)
    ea = tl.sum(tl.reshape((target-ya)*(target-ya)*inv2,(blocks,16,2)),2)
    eb = tl.sum(tl.reshape((target-yb)*(target-yb)*inv2,(blocks,16,2)),2)
    take_b = eb < ea
    which = tl.reshape(tl.broadcast_to(take_b[:,:,None],(blocks,16,2)),(blocks,32))
    q = tl.where(which,b,a)
    tl.store(Q+i,q.to(tl.uint8),valid[:,None])
    word = tl.sum(take_b.to(tl.int32) << tl.arange(0,16)[None,:],1)
    tl.store(PairPhase+row,word.to(tl.uint16),valid)
    meta = (step_code.to(tl.int32)<<8) | (origin*phases).to(tl.int32)
    tl.store(Policy+row,meta.to(tl.uint16),valid)


def _quantize_matrix(weight, bits):
    destination = weight.device
    if destination.type == "cpu" and torch.cuda.is_available():
        # Stage one matrix at a time. The checkpoint and completed codes stay on the host
        # until the normal device transfer installs the complete packed model on the GPU.
        weight = weight.detach().to(torch.device("cuda",torch.cuda.current_device()))
    width = weight.size(-1)
    limit = (1 << bits)-1
    phase_count = 1 << (8-bits)
    flat = weight.detach().reshape(-1, width).float()
    channel = flat.square().mean(0).clamp_min_(1.e-16)
    channel = (channel/channel.mean()).pow_(0.28).clamp_(0.125,8.).half()
    x = (flat/channel.float()).view(-1, 32)
    lo = x.amin(1, True).clamp_max_(0)
    hi = x.amax(1, True).clamp_min_(0)
    basis = ((hi-lo) / limit).clamp_min_(2**-24)
    units = (basis.view(-1, width//32).amax(1, True) / 245).clamp_min_(2**-24).half()
    unit = units.float().expand(-1, width//32).reshape(-1, 1)
    paired = torch.empty((x.size(0),), dtype=torch.uint16, device=x.device)
    if x.is_cuda:
        q = torch.empty_like(x, dtype=torch.uint8)
        policy = torch.empty((x.size(0),), dtype=torch.uint16, device=x.device)
        _fit_code_groups[(triton.cdiv(x.size(0),8),)](
            x,units,channel,q,policy,paired,x.size(0),width,bits,8,num_warps=4,enable_fp_fusion=False)
    else:
        best = torch.full_like(basis, float("inf"))
        chosen_scale = torch.zeros_like(basis)
        chosen_zero = torch.zeros_like(basis)
        for factor in (0.995, 1., 1.005, 1.012, 1.022, 1.036, 1.057, 1.085):
            code = (basis * factor / unit).round_().clamp_(1,255)
            scale = code * unit
            bias = (-lo / scale).round_()
            for phase in range(phase_count):
                zero = (bias + phase / phase_count).clamp_(0, limit)
                q = (x / scale + zero).round_().clamp_(0, limit)
                y = ((q-zero)*scale).bfloat16().float()
                error = (y-x).square_().sum(1, True)
                keep = error < best
                chosen_scale = torch.where(keep, code, chosen_scale)
                chosen_zero = torch.where(keep, zero, chosen_zero)
                best = torch.minimum(best, error)
        scale = chosen_scale*unit
        v = x/scale + chosen_zero
        a, b = v.round().clamp_(0,limit), (v-.5).round().clamp_(0,limit)
        ya = ((a-chosen_zero)*scale).bfloat16().float()
        yb = ((b+.5-chosen_zero)*scale).bfloat16().float()
        shift = (x-yb).square().view(-1,16,2).sum(2) < (x-ya).square().view(-1,16,2).sum(2)
        q = torch.where(shift.repeat_interleave(2,1),b,a).to(torch.uint8)
        paired = (shift.int() << torch.arange(16,device=x.device)).sum(1).to(torch.uint16)
        policy = (chosen_scale.int() * 256 + (chosen_zero*phase_count).int()).to(torch.uint16)
    meta = torch.cat((policy.view(-1), units.view(torch.uint16).view(-1), channel.view(torch.uint16),paired))
    if bits == 8:
        return q.view_as(weight).to(device=destination,dtype=torch.uint8), meta.to(destination)
    q = q.to(torch.int16).view(-1,8)
    packed = torch.empty((q.size(0),bits), device=q.device, dtype=torch.uint8)
    for byte in range(bits):
        first, shift = divmod(8*byte, bits)
        value = q[:,first] >> shift
        for word in range(first+1, (byte*8+7)//bits+1):
            value = value | (q[:,word] << (word*bits-byte*8))
        packed[:,byte] = value.to(torch.uint8)
    return packed.view(*weight.shape[:-1],width*bits//8).to(destination), meta.to(destination)


def _unpack_matrix(codes, meta, dtype, bits):
    width = codes.size(-1)*8//bits
    shape = (*codes.shape[:-1], width)
    count = math.prod(shape)
    if not codes.is_cuda:
        if bits == 8:
            q = codes.flatten().int()
        else:
            bit = torch.arange(count)*bits
            data = F.pad(codes.flatten().int(),(0,1))
            q = (((data[bit//8] | (data[bit//8+1] << 8)) >> (bit%8)) & ((1<<bits)-1)).int()
        params = meta[:count//32].int().view(-1,width//32,1)
        unit = meta[count//32:count//32+count//width].view(torch.float16).float().view(-1,1,1)
        start = count//32+count//width
        channel = meta[start:start+width].view(torch.float16).float().view(1,width//32,32)
        phase_words = meta[start+width:].int().view(-1,1)
        shift = ((phase_words >> (torch.arange(32)//2)) & 1).float().view(-1,width//32,32)*.5
        zero = (params & 255).float()/(1 << (8-bits))
        return ((q.view(-1,width//32,32)+shift-zero)*(params >> 8)*unit*channel).reshape(shape).to(dtype)
    out = torch.empty(shape, device=codes.device, dtype=dtype)
    _unpack_codes[(triton.cdiv(count,1024),)](codes, meta, out, count, width, bits, 1024)
    return out


class _PackedLinear(nn.Module):
    def __init__(self, layer, bits):
        super().__init__()
        self.bits = bits
        codes, scales = _quantize_matrix(layer.weight, bits)
        self.codes = nn.Parameter(codes, requires_grad=False)
        self.register_buffer("scales", scales)
        self.bias = layer.bias
        self.train(layer.training)

    @property
    def weight(self):
        return _unpack_matrix(self.codes, self.scales, torch.get_autocast_dtype("cuda"), self.bits)

    def forward(self, x):
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        return F.linear(x, _unpack_matrix(self.codes, self.scales, dtype, self.bits), self.bias)


def _pack_linears(module, bits=8):
    if hasattr(module, "c_fc") and hasattr(module, "gelu"):
        bits = 5
    elif hasattr(module, "w0") and hasattr(module, "lr_fc"):
        bits = 5
    elif hasattr(module, "to_qkv") and hasattr(module, "use_qk_norm"):
        bits = 5
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            if name != "lr_fc" and child.weight.numel() % 32 == 0 and child.weight.size(-1) % 32 == 0:
                setattr(module, name, _PackedLinear(child, bits))
        else:
            _pack_linears(child, bits)


def _fast_matrix(f, name, dtype):
    weight = getattr(f, name)
    scales = getattr(f, name + "_scales", None)
    if scales is None:
        return weight.to(dtype)
    return _unpack_matrix(weight, scales, dtype, 5)


def _selected_gaussians(opacity, config):
    host = opacity.detach().contiguous().cpu()
    frac = config.get("prune_ratio", 0.0)
    if frac > 0:
        # CUDA's large-key radix sort preserves source order within each half-precision bin.
        bits = host.view(torch.int16).numpy().view(np.uint16)
        keys = np.where((bits & 0x8000) != 0, bits, bits ^ np.uint16(0x7fff))
        order = torch.from_numpy(np.argsort(keys, kind="stable"))
        top = int(frac * order.numel())
        extra = int((1-frac) * config.get("random_ratio", 0.0) * order.numel())
        if extra:
            draws = torch.randperm(order.numel() - top)[:extra]
            selected = torch.cat((order[:top], order[top:][draws]))
        else:
            selected = order[:top]
    else:
        selected = torch.arange(host.numel())
    active = selected[host[selected].float() >= -math.log(254.0)]
    if active.numel() == 0:
        active = selected[:1]
    inverse = torch.full((host.numel(),), -1, dtype=torch.int32)
    inverse[active] = torch.arange(active.numel(), dtype=torch.int32)
    values = host[active].view(1, -1, 1)
    return inverse.to(opacity.device), values.to(opacity.device), active


class tttLRM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if torch.cuda.is_available():
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")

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
        self._streamable = self.ttt_scan == "full" and all(
            len(block.module_list) == 3 and block.length_dim_list[0] == "l"
            and hasattr(block.module_list[0]["f"], "to_qkv")
            and getattr(block.module_list[1]["f"], "num_heads", 0) == 1
            and getattr(block.module_list[1]["f"], "elastic_lambda", 0.0) == 0.0
            and hasattr(block.module_list[2]["f"], "c_fc") for block in self.blocks)
        if self._streamable:
            self._store_inference_weights(torch.bfloat16)
        self.register_load_state_dict_post_hook(self._loaded_weights)

    @staticmethod
    def _loaded_weights(model, incompatible_keys):
        model._weights_loaded = True
        if not model.training or next(model.parameters()).device.type == "cpu":
            model._pack_inference()

    def _store_inference_weights(self, dtype):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and not name.endswith("lr_fc"):
                if module.weight.dtype != dtype:
                    module.weight.data = module.weight.data.to(dtype)
            if hasattr(module, "w0"):
                for weight in (module.w0, module.w1, module.w2):
                    if weight.dtype != torch.float16:
                        weight.data = weight.data.to(torch.float16)

    def train(self, mode=True):
        # override the train method to keep the fronzon modules in eval mode
        super().train(mode)
        if not mode and getattr(self, "_weights_loaded", False):
            self._pack_inference()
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

    def _tokenize_views(self, images, cameras, intrinsics):
        _, views, _, h, w = images.shape
        p = self.patch_size
        directions = _ray_field(intrinsics, cameras, h, w)
        patches = torch.empty((views, h*w//(p*p), p*p*12), device=images.device,
                              dtype=torch.get_autocast_dtype("cuda"))
        _pack_camera_patches[(triton.cdiv(h*w, 128), views)](
            images, directions.contiguous(), cameras.contiguous(), patches, h, w,
            *images.stride()[1:], p, 128, enable_fp_fusion=False)
        return self.input_layernorm(self.tokenizer[1](patches))

    def _inference_tokens(self, obs, virtual):
        images = obs.image
        _, n_input, _, h, w = images.shape
        n_query = virtual.c2w.size(1)
        device = images.device
        indices = virtual.get("input_indices")
        if indices is not None:
            indices = indices.reshape(-1).long()
            same = (torch.equal(obs.c2w.index_select(1, indices), virtual.c2w)
                    and torch.equal(obs.fxfycxcy.index_select(1, indices), virtual.fxfycxcy))
        else:
            same = (torch.equal(obs.c2w, virtual.c2w)
                    and torch.equal(obs.fxfycxcy, virtual.fxfycxcy)
                    and torch.equal(images, virtual.image))
        # Each attention group is a single image. After the fast weight update,
        # a query with identical image and camera follows the same token path.
        n_total = n_input if same else n_input + n_query
        per_view = (h // self.patch_size) * (w // self.patch_size)
        tokens = None
        for start in range(n_input):
            sl = slice(start, start + 1)
            part = self._tokenize_views(images[:, sl], obs.c2w[:, sl], obs.fxfycxcy[:, sl])
            if tokens is None:
                pin = n_total * per_view * self.dim * 2 <= 224 * 2**20
                tokens = torch.empty((n_total, per_view, self.dim), dtype=torch.float16,
                                     device="cpu", pin_memory=pin)
            tokens[sl].copy_(part.half(), non_blocking=tokens.is_pinned())
            del part
        if not same:
            for start in range(n_query):
                end = start + 1
                sl = slice(start, end)
                rgb = virtual.image[:, sl] if indices is None else images.index_select(1, indices[sl])
                tokens[n_input + start:n_input + end].copy_(
                    self._tokenize_views(rgb, virtual.c2w[:, sl], virtual.fxfycxcy[:, sl]).half(),
                    non_blocking=tokens.is_pinned())
            query_indices = range(n_input, n_total)
        elif indices is None:
            query_indices = range(n_input)
        else:
            query_indices = indices.tolist()
        return tokens, n_input * per_view, query_indices

    def _staged_blocks(self, tokens, n_input):
        views, per_view, dim = tokens.shape
        dtype = torch.get_autocast_dtype("cuda")
        device = self.decoder[0].weight.device
        schedule = full_ttt_op(n_input, 0, views * per_view, n_input)
        info = dict(num_img_tokens=per_view, num_input_tokens=n_input,
                    num_target_tokens=views * per_view - n_input, ttt_config=schedule)
        previous_weights = None
        for i in range(len(self.blocks) + 1):
            if i > 0:
                _, previous, mlp = self.blocks[i - 1].module_list
            if i < len(self.blocks):
                attention, current, _ = self.blocks[i].module_list
                fast = current["f"]
                names = ("w0", "w1", "w2")
                initial = [_fast_matrix(fast, name, dtype)[0] for name in names]
                grads = [torch.zeros_like(w, dtype=torch.float32) for w in initial]
            for j in range(views):
                host = tokens[j:j + 1]
                group = host.to(device, non_blocking=True).float()
                if i > 0:
                    for chunk in group.view(-1, dim).split(2048):
                        _apply_fast_weights(previous["f"], previous["ln"], chunk, previous_weights)
                        chunk.add_(mlp["f"](mlp["ln"](chunk), None, info)[0])
                if i < len(self.blocks):
                    _image_attention(attention, group)
                    if j * per_view < n_input:
                        for chunk in group.view(-1, dim).split(2048):
                            _accumulate_fast_gradients(fast, current["ln"], chunk, initial, grads)
                host.copy_(group.half(), non_blocking=host.is_pinned())
            if i < len(self.blocks):
                del initial
                previous_weights = []
                for k, name in enumerate(names):
                    original = _fast_matrix(fast, name, torch.float16)
                    previous_weights.append(_updated_fast_weight(original, grads[k], fast.muon_update_steps, dtype))
                    grads[k] = None
                    del original
                del grads
        return tokens

    def _decode_tiles(self, tokens, indices, virtual, h, w, inverse, outputs, geometry, observed):
        cfg = self.config.model.gaussians
        sh = 3 * (cfg.sh_degree + 1) ** 2
        p = self.patch_size
        pixels = h * w
        feature_buffer = inverse if geometry else torch.empty(
            (pixels,sh),device=inverse.device,dtype=torch.float8_e4m3fn)
        sources = list(indices)
        neighbors = [-1]*len(sources)
        if not geometry and observed is not None and len(sources)>1:
            cameras = virtual.c2w[0].detach().float().cpu().numpy()
            centers = cameras[:,:3,3]
            forward = cameras[:,:3,2]
            separation = np.linalg.norm(centers[:,None,:]-centers[None,:,:],axis=-1)
            spacing = separation[separation>1.e-7]
            if spacing.size:
                cosines = forward @ forward.T
                costs = separation + .4*np.median(spacing)*(1.-cosines)
                invalid = (np.asarray(sources)>=observed.size(1))[None,:]
                costs[(separation<1.e-7)|(cosines<.3)|invalid] = np.inf
                nearest = costs.argmin(1)
                neighbors = np.where(np.isfinite(costs[np.arange(len(sources)),nearest]),nearest,-1).tolist()
        for view, source in enumerate(indices):
            directions = _ray_field(virtual.fxfycxcy[:, view:view+1], virtual.c2w[:, view:view+1], h, w)
            center = virtual.c2w[0, view, :3, 3].contiguous()
            aligned_rgb = observed is not None and source < observed.size(1)
            rgb = observed[0, source].contiguous() if aligned_rgb and not geometry else inverse
            adjacent = neighbors[view]
            neighbor = aligned_rgb and adjacent>=0 and not geometry
            near_rgb = observed[0,sources[adjacent]].contiguous() if neighbor else inverse
            near_camera = virtual.c2w[0,adjacent].contiguous() if neighbor else inverse
            near_intr = virtual.fxfycxcy[0,adjacent].contiguous() if neighbor else inverse
            guide = (0.10 if neighbor else 0.03) if aligned_rgb and not geometry else 0.0
            for start in range(0, tokens.size(1), 512):
                tile = tokens[source, start:start+512].to(inverse.device, non_blocking=True).float()
                raw = self.decoder(tile).reshape(-1, sh + 11)
                _write_gaussians[(triton.cdiv(raw.size(0), 32),)](
                    raw, inverse, directions, center, outputs.get("xyz", inverse),
                    feature_buffer, outputs.get("scale", inverse),
                    outputs.get("rotation", inverse), rgb, near_rgb, near_camera, near_intr, start*p*p, view*pixels, raw.size(0),
                    pixels, w, p, sh, self.config.model.get("max_dist", 500),
                    cfg.get("max_scaling", -1.2), 32, triton.next_power_of_2(sh), geometry, guide, neighbor,
                    enable_fp_fusion=False)
                del tile, raw
            if not geometry:
                outputs["feature"][view].copy_(feature_buffer.view(torch.uint8))

    def _decode_views(self, tokens, query_indices, virtual, h, w, n_input_views, observed=None):
        p = self.patch_size
        sh_count = (1 + self.config.model.gaussians.sh_degree) ** 2
        channels = 11 + 3 * sh_count
        linear = self.decoder[1]
        opacity_weight = linear.weight.reshape(p * p, channels, self.dim)[:, -1].contiguous()
        opacity_slices = []
        for index in query_indices:
            normed = self.decoder[0](tokens[index].to(self.decoder[0].weight.device, non_blocking=True).float())
            opacity_slices.append((F.linear(normed, opacity_weight) - 2.0).reshape(-1))
        opacity = torch.cat(opacity_slices)
        del opacity_slices, normed, opacity_weight
        cfg = self.config.model.gaussians
        inverse, selected_opacity, active = _selected_gaussians(opacity, cfg)
        count = selected_opacity.size(1)
        del opacity
        torch.cuda.empty_cache()
        device = selected_opacity.device
        options = dict(device=device, dtype=selected_opacity.dtype)
        position_bound = virtual.c2w[:, :, :3, 3].abs().amax().item() + self.config.model.get("max_dist", 500)
        xyz_dtype = torch.float16 if position_bound < 65000 else torch.float32
        geom = dict(xyz=torch.empty((1, count, 3), device=device, dtype=xyz_dtype),
                    scale=torch.empty((1, count, 3), **options),
                    rotation=torch.empty((1, count, 4), device=device, dtype=torch.float8_e4m3fn),
                    opacity=selected_opacity)
        del selected_opacity
        self._decode_tiles(tokens, query_indices, virtual, h, w, inverse, geom, True, observed)
        # Stage the smaller attributes until the spherical harmonics have been filled.
        host_geom = {name: tensor.cpu() for name, tensor in geom.items()}
        del geom
        torch.cuda.empty_cache()
        # Decode one source image at a time. The host gather restores the ranked
        # order without a full-size appearance allocation alongside the device inverse.
        source = torch.empty((len(query_indices),h*w,sh_count*3),device="cpu",dtype=torch.uint8)
        self._decode_tiles(tokens, query_indices, virtual, h, w, inverse, dict(feature=source), False, observed)
        del inverse
        torch.cuda.synchronize(device)
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        selected = source.view(-1,sh_count*3).index_select(0,active)
        host_geom["feature"] = selected.view(1,count,sh_count,3).view(torch.float8_e4m3fn)
        del selected, source, active
        # One backing allocation also avoids fragmentation between differently sized fields.
        offsets = {}
        size = 0
        for name, value in host_geom.items():
            size = (size+7)//8*8
            offsets[name] = size
            size += value.numel()*value.element_size()
        backing = torch.empty(size,device=device,dtype=torch.uint8)
        result = {}
        for name, value in host_geom.items():
            length = value.numel()*value.element_size()
            view = backing.narrow(0,offsets[name],length).view(value.dtype).view_as(value)
            view.copy_(value)
            result[name] = view
        return dict(xyz=result["xyz"],feature=result["feature"],scale=result["scale"],
                    rotation=result["rotation"],opacity=result["opacity"])

    def _pack_inference(self):
        if not self._streamable or getattr(self, "_compact_weights", False):
            return
        for name, module in self.named_children():
            if name not in ("tokenizer", "decoder"):
                _pack_linears(module)
        if self.ttt_scan == "full":
            for block in self.blocks:
                f = block.module_list[1]["f"]
                if getattr(f, "num_heads", 0) == 1 and hasattr(f, "w0"):
                    for name in ("w0", "w1", "w2"):
                        parameter = getattr(f, name)
                        codes, scales = _quantize_matrix(parameter, 5)
                        parameter.requires_grad_(False)
                        parameter.data = codes
                        f.register_buffer(name + "_scales", scales)
        self._compact_weights = True
        if next(self.parameters()).device.type == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _compact_reconstruct(self, obs, virtual):
        self._pack_inference()
        tokens, n_input, query_indices = self._inference_tokens(obs, virtual)
        torch.cuda.empty_cache()
        self._staged_blocks(tokens, n_input)
        torch.cuda.empty_cache()
        result = self._decode_views(tokens, query_indices, virtual, *obs.image.shape[-2:], obs.image.shape[1], obs.image)
        return result


    def reconstruct(self, input, virtual):
        if (self._streamable and not self.training and input.image.is_cuda and torch.is_autocast_enabled()
                and input.image.size(0) == 1 and sp_support.get_sp_world_size() == 1):
            with torch.no_grad():
                return self._compact_reconstruct(input, virtual)
        if not getattr(self, "_compact_weights", False):
            return self._native_reconstruct(input, virtual)
        originals = []
        try:
            for block in self.blocks:
                f = block.module_list[1]["f"]
                for name in ("w0", "w1", "w2"):
                    p = getattr(f, name)
                    if p.dtype in (torch.int8, torch.uint8):
                        decoded = _fast_matrix(f, name, torch.float32)
                        originals.append((p, p.data))
                        p.data = decoded
            return self._native_reconstruct(input, virtual)
        finally:
            for p, packed in originals:
                p.data = packed

    def _native_reconstruct(self, input, virtual):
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
            imgs_ = nn.functional.interpolate(input_image_local.reshape(b*v,_,h,w), (h_,w_), mode='bilinear') # bv x 3 x h x w
            with torch.no_grad():
                if self.config.model.get('use_moge', False):
                    disp_rel = self.depth_anything.infer(imgs_)['depth'].unsqueeze(1)
                    disp_rel = 1 / disp_rel
                else:
                    disp_rel = self.depth_anything(imgs_).unsqueeze(1) # bv x 1 x h x w
            disp_rel = nn.functional.interpolate(disp_rel, (h, w), mode='nearest').reshape(b,v,1,h,w).to(input.image.dtype) # bv x 1 x h x w
     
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

        # Start Model Forward
        image_tokens = self.tokenizer(model_input)  # [b*v, n_patches, d]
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