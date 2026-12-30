# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Direct FastGS derivatives and fused Adam for the explicit-velocity model."""

import ctypes as ct
import math
import tempfile
from pathlib import Path

import torch
from diff_gaussian_rasterization_fastgs import _C

FIELDS = ("means", "velocity_model", "scales", "quats", "opacities", "times",
          "durations", "marginal_gates", "sh_0", "sh_n")
Ptr = ct.c_void_p
Parameters = Ptr * len(FIELDS)
Geometry = Ptr * 4
Gradients = Ptr * 9


class Rates(ct.Structure):
    _fields_ = [("lr", ct.c_float * len(FIELDS))] + [
        (key, ct.c_float) for key in ("bias1", "bias2", "reg_opacity", "reg_scale",
                                      "reg_gate", "max_duration")
    ]


def load_kernels():
    path = Path(__file__).resolve().with_name("fit_kernels.so")
    if not path.is_file():
        from ftgspp.train.build import build
        path = Path(tempfile.mkdtemp()) / path.name
        build(path)
    lib = ct.CDLL(str(path))
    lib.transform_gaussians.argtypes = [ct.c_int, ct.c_float, ct.c_float, Ptr, Ptr, Ptr]
    lib.update_gaussians.argtypes = [
        ct.c_int, ct.c_float, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr,
        ct.c_int, ct.c_int, ct.c_int, Ptr,
    ]
    lib.split_gaussians.argtypes = [ct.c_int, Ptr, Ptr, Ptr, Ptr, ct.c_float, Ptr]
    lib.select_gaussians.argtypes = [ct.c_int,Ptr,Ptr,ct.c_int,ct.c_int,Ptr,Ptr]
    lib.gather_rows.argtypes = [ct.c_int]*3 + [Ptr]*9
    return lib


class GaussianFit:
    def __init__(self, gs, lrs, schedules, weights, extent, steps, state):
        self.gs = gs
        self.n = len(gs)
        self.state = state
        self.params = [getattr(gs, name) for name in FIELDS]
        self.first = [torch.zeros_like(p) for p in self.params]
        self.second = [torch.zeros_like(p) for p in self.params]
        self.param_ptrs, self.first_ptrs, self.second_ptrs = [
            Parameters(*(p.data_ptr() for p in group)) for group in
            (self.params, self.first, self.second)
        ]
        self.xyz = torch.empty_like(gs.means)
        self.scale = torch.empty_like(gs.scales)
        self.rotation = torch.empty_like(gs.quats)
        self.opacity = torch.empty_like(gs.opacities)
        self.geometry = Geometry(*(v.data_ptr() for v in
                                   (self.xyz, self.scale, self.rotation, self.opacity)))
        self.stream = torch.cuda.current_stream().cuda_stream
        self.lib = load_kernels()
        self.empty = gs.means.new_empty(0)
        self.active_mask = torch.empty(self.n,dtype=torch.bool,device="cuda")
        self.inverse = torch.empty(self.n,dtype=torch.int32,device="cuda")
        self.packed_arrays=[torch.empty_like(t) for t in (self.xyz,self.scale,self.rotation,self.opacity,gs.sh_0)]
        self.packed_geometry=Geometry(*(t.data_ptr() for t in self.packed_arrays[:4]))
        self.packed_sh=torch.empty_like(gs.sh_n).flatten()
        self.pack_history = {}
        self.packed_steps = 0
        self.packed_points = 0
        self.rates = Rates()
        self.rates.reg_opacity = weights["reg_opacity"] / self.n
        self.rates.reg_scale = weights["reg_scale"] / (3 * self.n)
        self.rates.reg_gate = weights["gate"] / self.n
        self.rates.max_duration = gs.max_duration
        self.lrs = [lrs.get(name, 0.0) * (extent if name in ("means", "velocity_model") else 1.)
                    for name in FIELDS]
        self.decays = [(j, math.log(schedules[k]) / steps)
                       for j, k in enumerate(FIELDS) if k in schedules]
        for j, lr in enumerate(self.lrs):
            self.rates.lr[j] = lr

    @torch.no_grad()
    def forward(self, time, settings):
        error = self.lib.transform_gaussians(self.n, time, self.gs.max_duration,
                                             self.param_ptrs, self.geometry, self.stream)
        if error:
            raise RuntimeError(f"Gaussian transform launch failed ({error})")
        self.time = time
        self.settings = s = settings
        key = s.projmatrix.data_ptr()
        wait = self.pack_history.get(key,0)
        ids = None
        if wait <= 0:
            error = self.lib.select_gaussians(self.n, self.geometry, s.projmatrix.data_ptr(),
                          s.image_height,s.image_width,self.active_mask.data_ptr(),self.stream)
            if error:
                raise RuntimeError(f"View selection failed ({error})")
            selection = self.active_mask.nonzero(as_tuple=True)[0]
            if 0 < len(selection) < .67*self.n:
                ids = selection
                self.inverse.fill_(-1)
                self.packed_steps += 1
                self.packed_points += len(ids)
                wait = 0
            else:
                wait = 24
        else:
            wait -= 1
        self.pack_history[key] = wait
        used = (s.sh_degree+1)**2-1
        if ids is not None:
            count=len(ids)
            xyz,scale,rot,opacity,dc=(v[:count] for v in self.packed_arrays)
            error=self.lib.gather_rows(count,3*self.gs.sh_n.shape[1],3*used,ids.data_ptr(),
                        self.geometry,self.gs.sh_0.data_ptr(),self.gs.sh_n.data_ptr(),
                        self.inverse.data_ptr(),self.packed_geometry,dc.data_ptr(),self.packed_sh.data_ptr(),
                        self.stream)
            if error:
                raise RuntimeError(f"Packed Gaussian copy failed ({error})")
            if used in (3,8,15):
                sh=self.packed_sh[:3*used*count].view(count,used,3)
            elif used:
                sh=self.gs.sh_n[:,:used].index_select(0,ids)
            else:
                sh=dc
        else:
            xyz,scale,rot,opacity,dc=self.xyz,self.scale,self.rotation,self.opacity,self.gs.sh_0
            sh=self.gs.sh_n[:,:used].contiguous() if used else dc
        self.inputs = xyz,scale,rot,dc,sh
        self.packed = ids is not None
        pair_count, buckets, image, radii, _, geom, bins, img, sample, _ = _C.rasterize_gaussians(
            s.bg, xyz, self.empty, opacity, scale, rot, s.scale_modifier,
            self.empty, s.metric_map, s.viewmatrix, s.projmatrix, s.tanfovx, s.tanfovy,
            s.image_height, s.image_width, dc, sh, s.sh_degree, s.campos,
            s.mult, s.prefiltered, s.debug, False,
        )
        self.workspace = (pair_count, buckets, radii, geom, bins, img, sample)
        return image

    @torch.no_grad()
    def step(self, image_grad, step, collect):
        s = self.settings
        pair_count, buckets, radii, geom, bins, img, sample = self.workspace
        xyz,scale,rot,dc,sh = self.inputs
        grads = _C.rasterize_gaussians_backward(
            s.bg, xyz, radii, self.empty, scale, rot, s.scale_modifier,
            self.empty, s.viewmatrix, s.projmatrix, s.tanfovx, s.tanfovy, image_grad.contiguous(),
            dc, sh, s.sh_degree, s.campos, geom, pair_count, bins, img,
            buckets, sample, s.debug,
        )
        pointers = Gradients(*(grads[k].data_ptr() for k in (0, 2, 3, 5, 6, 7, 8)), radii.data_ptr(),
                             self.inverse.data_ptr() if self.packed else None)
        self.rates.bias1 = 1 / (1 - 0.9 ** step)
        self.rates.bias2 = 1 / math.sqrt(1 - 0.999 ** step)
        for j, decay in self.decays:
            self.rates.lr[j] = self.lrs[j] * math.exp((step-1) * decay)
        width = 3 * self.gs.sh_n.shape[1]
        used = 3 * ((s.sh_degree + 1)**2 - 1)
        error = self.lib.update_gaussians(
            self.n, self.time, self.param_ptrs, self.first_ptrs, self.second_ptrs,
            self.geometry, pointers, ct.byref(self.rates), self.state.grad2d.data_ptr(),
            self.state.count.data_ptr(), collect, width, used, self.stream,
        )
        if error:
            raise RuntimeError(f"Gaussian optimizer launch failed ({error})")
        self.workspace = None
