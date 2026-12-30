"""Specialized inference path for the three Scaffold-GS decoders."""
import ctypes as ct
import math
from pathlib import Path
import torch

_ptr = ct.c_void_p
_int = ct.c_int
_float = ct.c_float


def pointers(tensors):
    return (_ptr * len(tensors))(*(v.data_ptr() for v in tensors))


def pack(matrix):
    # Per-thread fragments for m16n8k16: each lane gets 2 columns
    # from each successive group of 8 columns of a single row.
    return matrix.half().reshape(-1, 4, 4, 2).transpose(1, 2).contiguous()


def spatial_order(anchor):
    # Quantized, compressed coordinates keep outlying geometry from
    # collapsing all of the foreground into one cell.
    def interleave(x):
        x = (x | (x << 16)) & 0x030000FF
        x = (x | (x << 8)) & 0x0300F00F
        x = (x | (x << 4)) & 0x030C30C3
        x = (x | (x << 2)) & 0x09249249
        return x
    v = anchor - anchor.mean(0)
    scaled = v / v.abs().mean(0).clamp_min(1e-7)
    code = interleave((512 + 325 * torch.atan(scaled)).int())
    return torch.argsort(code[:, 0] + 2 * code[:, 1] + 4 * code[:, 2], stable=True)


def supports(pc):
    return (not pc.use_feat_bank and not pc.appearance_dim
            and not (pc.add_opacity_dist or pc.add_color_dist or pc.add_cov_dist)
            and pc.n_offsets == 10 and pc._anchor_feat.shape[1] == 32
            and 0 < pc._anchor_feat.shape[0] < (1 << 25) // 10
            and not pc.get_color_mlp.training)


class Renderer:
    def __init__(self, pc):
        lib = ct.CDLL(str(Path(__file__).with_name('inference.so')))
        self.render = lib.render
        self.render.argtypes = [_ptr, _ptr, _ptr, _int, _int, _ptr, _ptr, _ptr, _ptr,
                                _float, _float, _float, _int, _int, _ptr]
        self.render.restype = _int
        anchor = pc.get_anchor
        self.device = anchor.device
        self.n = n = anchor.shape[0]
        order = spatial_order(anchor)
        anchor = anchor[order]
        scale = pc.get_scaling[order].contiguous()
        rot = pc.get_rotation[order].contiguous()
        delta = (pc._offset[order] * scale[:, None, :3]).reshape(n, 30)
        step = delta.abs().amax(dim=1, keepdim=True).clamp_min(1e-10) / 32767.
        xyz = torch.empty((n, 24), device=anchor.device, dtype=torch.float32)
        xyz[:, :3] = anchor
        xyz[:, 3:4] = step
        xyz[:, 4:7] = scale[:, 3:6]
        xyz[:, 8:].view(torch.int16)[:, :30] = (delta / step).round().short()
        anchor_bounds = torch.cat((anchor, scale[:, :3].amax(dim=1, keepdim=True)), dim=1)
        hidden, direction, weight, shift = [], [], [], []
        for mlp, padded in zip((pc.get_opacity_mlp, pc.get_color_mlp, pc.get_cov_mlp),
                               (16, 32, 72)):
            params = dict(mlp.named_parameters())
            a, b = params['0.weight'], params['0.bias']
            hidden.append(a[:, :32])
            direction.append(torch.nn.functional.pad(torch.cat((a[:, 32:], b[:, None]), 1), (0, 4)))
            w, bias = params['2.weight'], params['2.bias']
            weight.append(torch.nn.functional.pad(w, (0, 0, 0, padded - len(w))))
            shift.append(torch.nn.functional.pad(bias, (0, padded - len(bias))))
        self.params = (anchor_bounds, xyz.contiguous(), scale, rot, pack(pc._anchor_feat[order]),
                       torch.cat((pack(torch.cat(hidden)).flatten(), torch.cat(direction).half().flatten())),
                       pack(torch.cat(weight)), torch.cat(shift))
        self.model_ptrs = pointers(self.params)
        # Sizes in bytes, in the same order as Scratch in inference.cu.
        # Tile indices use 16 bits. Keep part of the key arena available
        # to share between tiles with unexpectedly long lists.
        tiles = 1 << 16
        self.capacity = 36 << 20
        sizes = (
            64, 16 * n, 16 * 10 * n, 24 * 10 * n,
            8 * self.capacity, 8 * self.capacity, 8 * tiles,
            4 * (tiles + max(10 * n, 4 * tiles)),
        )
        self.buf = [torch.empty(size, device=self.device, dtype=torch.uint8) for size in sizes]
        self.buf_ptrs = pointers(self.buf)

    def __call__(self, camera, bg, scale):
        width, height = int(camera.image_width), int(camera.image_height)
        output = torch.empty((3, height, width), device=self.device, dtype=torch.float32)
        view = camera.world_view_transform.contiguous()
        proj = camera.full_proj_transform.contiguous()
        center = camera.camera_center.contiguous()
        stream = torch.cuda.current_stream().cuda_stream
        status = self.render(stream, self.model_ptrs, self.buf_ptrs, self.capacity,
                             self.n, view.data_ptr(), proj.data_ptr(), center.data_ptr(),
                             bg.data_ptr(), math.tan(camera.FoVx * .5), math.tan(camera.FoVy * .5),
                             scale, width, height, output.data_ptr())
        if status:
            raise RuntimeError(f"Scaffold renderer CUDA error {-status}")
        return output
