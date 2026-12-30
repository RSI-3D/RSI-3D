import ctypes as ct
import math
from pathlib import Path

import torch

class Group(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("param", "gradient", "mean", "square")] + [
        ("rate", ct.c_float)]

class Geometry(ct.Structure):
    _fields_ = [(name, Group) for name in ("xyz", "f_dc", "opacity", "scaling", "rotation")]

_path = Path(__file__).resolve().parents[1] / "kernels" / "photometric.so"
lib = ct.CDLL(str(_path)) if _path.is_file() else None
if lib:
    lib.step_geometry.argtypes = [ct.POINTER(Geometry), ct.c_int, ct.c_float, ct.c_float,
                                  ct.c_void_p, ct.c_float,ct.c_uint, ct.c_void_p]
    lib.step_geometry.restype = None
    lib.accumulate_stats.argtypes = [ct.c_int] + [ct.c_void_p] * 7
    lib.accumulate_stats.restype = None


def accumulate_stats(model, screen, radii):
    model.stats_steps = getattr(model, "stats_steps", 0) + 1
    lib.accumulate_stats(len(radii), screen.grad.data_ptr(), radii.data_ptr(), model.max_radii2D.data_ptr(),
                         model.xyz_gradient_accum.data_ptr(), model.xyz_gradient_accum_abs.data_ptr(),
                         model.denom.data_ptr(), torch.cuda.current_stream().cuda_stream)


def step_geometry(model, sparse):
    groups = {}
    if model._xyz.grad is None:
        return
    update = getattr(model, "geometry_updates", 0) + 1
    model.geometry_updates = update
    for group in model.optimizer.param_groups:
        param = group["params"][0]
        state = model.optimizer.state[param]
        if not state:
            state["exp_avg"] = torch.zeros_like(param,dtype=torch.bfloat16)
            state["exp_avg_sq"] = torch.zeros_like(param,dtype=torch.bfloat16)
            state["step"] = 0
        if param.grad is not None:
            group["fit_updates"] = group.get("fit_updates", 0) + 1
            state["step"] = group["fit_updates"]
        groups[group["name"]] = Group(param.data_ptr(), param.grad.data_ptr() if param.grad is not None else None,
                                      state["exp_avg"].data_ptr(), state["exp_avg_sq"].data_ptr(), group["lr"])
    square_correction = math.sqrt(1 - 0.999 ** update)
    correction = square_correction / (1 - 0.9 ** update)
    lib.step_geometry(Geometry(**groups), len(model._xyz), correction, 1.e-15*square_correction,
                      model.denom.data_ptr() if sparse else None, getattr(model, "stats_steps", 0),update,
                      torch.cuda.current_stream().cuda_stream)
    model.optimizer.zero_grad(set_to_none=True)

if lib:
    lib.step_sh.argtypes=[ct.c_int]+[ct.c_void_p]*4+[ct.c_float]*3+[ct.c_void_p]
    lib.step_sh.restype=None


class FitAdam:
    """Named parameter groups with native geometry and compact SH moments."""
    def __init__(self, groups):
        from collections import defaultdict
        self.param_groups=groups
        self.state=defaultdict(dict)

    def zero_grad(self, set_to_none=True):
        for group in self.param_groups:
            for parameter in group["params"]:
                if set_to_none:
                    parameter.grad=None
                elif parameter.grad is not None:
                    parameter.grad.zero_()

    def step(self):
        for group in self.param_groups:
            p=group["params"][0]
            if p.grad is None:
                continue
            state=self.state[p]
            if not state:
                state["exp_avg"]=torch.zeros_like(p,dtype=torch.float16)
                state["exp_avg_sq"]=torch.zeros_like(p,dtype=torch.float16)
                state["step"]=0
            state["step"]+=1
            t=state["step"]
            root=math.sqrt(1.-.999**t)
            lib.step_sh(p.numel(),p.data_ptr(),p.grad.data_ptr(),state["exp_avg"].data_ptr(),
                        state["exp_avg_sq"].data_ptr(),group["lr"],root/(1.-.9**t),
                        1.e-15*root,torch.cuda.current_stream().cuda_stream)

    def state_dict(self):
        groups=[]; state={}
        for idx,group in enumerate(self.param_groups):
            groups.append(dict(group,params=[idx]))
            p=group["params"][0]
            if p in self.state:
                data=dict(self.state[p])
                factor=65536. if group["name"]=="f_rest" else 1.
                data["exp_avg"]=data["exp_avg"].float()/factor
                data["exp_avg_sq"]=(data["exp_avg_sq"].float()/factor).square()
                data["step"]=torch.as_tensor(data["step"])
                state[idx]=data
        return {"state":state,"param_groups":groups}

    def load_state_dict(self, saved):
        for dest,src in zip(self.param_groups,saved["param_groups"]):
            p=dest["params"][0]
            dest.update({k:v for k,v in src.items() if k!="params"})
            idx=src["params"][0]
            if idx not in saved["state"]:
                continue
            state=dict(saved["state"][idx])
            state["step"]=int(state["step"])
            factor=65536. if dest["name"]=="f_rest" else 1.
            dtype=torch.float16 if dest["name"]=="f_rest" else torch.bfloat16
            state["exp_avg"]=(factor*state["exp_avg"]).to(p.device,dtype)
            state["exp_avg_sq"]=(factor*state["exp_avg_sq"].sqrt()).to(p.device,dtype)
            self.state[p]=state


if lib:
    lib.pack_ply.argtypes=[ct.c_int]*4+[ct.c_void_p]*8
    lib.pack_ply.restype=None

@torch.no_grad()
def export_ply(model,path):
    import os
    import tempfile
    from pathlib import Path
    path=Path(path)
    count=len(model._xyz)
    names=model.construct_list_of_attributes()
    header=["ply","format binary_little_endian 1.0",f"element vertex {count}"]
    header.extend("property float "+name for name in names)
    header.append("end_header")
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix=".partial")
    try:
        with os.fdopen(fd,"wb") as file:
            file.write(("\n".join(header)+"\n").encode("ascii"))
            if count:
                chunk=min(count,65536)
                buffers=[model._xyz.new_empty((chunk,len(names))) for _ in range(2)]
                hosts=[torch.empty((chunk,len(names)),dtype=torch.float32,pin_memory=True) for _ in buffers]
                events=[torch.cuda.Event() for _ in buffers]
                params=(model._xyz,model._features_dc,model._features_rest,model._opacity,model._scaling,model._rotation)
                ptrs=tuple(p.data_ptr() for p in params)
                stream=torch.cuda.current_stream()
                previous=None
                for j,begin in enumerate(range(0,count,chunk)):
                    slot=j%2
                    size=min(chunk,count-begin)
                    lib.pack_ply(begin,size,model._features_rest.shape[1],(model.max_sh_degree+1)**2-1,
                                 *ptrs,buffers[slot].data_ptr(),stream.cuda_stream)
                    hosts[slot][:size].copy_(buffers[slot][:size],non_blocking=True)
                    events[slot].record(stream)
                    if previous is not None:
                        ready,rows=previous
                        events[ready].synchronize()
                        file.write(memoryview(hosts[ready][:rows].numpy()).cast("B"))
                    previous=slot,size
                ready,rows=previous
                events[ready].synchronize()
                file.write(memoryview(hosts[ready][:rows].numpy()).cast("B"))
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


if lib:
    lib.spatial_codes.argtypes=[ct.c_int]+[ct.c_void_p]*5
    lib.remap_rows.argtypes=[ct.c_int]*5+[ct.c_void_p]*9
    lib.spatial_codes.restype=lib.remap_rows.restype=None


def spatial_codes(xyz,center,scale):
    keys=xyz.new_empty((len(xyz),),dtype=torch.int32)
    lib.spatial_codes(len(xyz),xyz.data_ptr(),center.data_ptr(),scale.data_ptr(),keys.data_ptr(),
                      torch.cuda.current_stream().cuda_stream)
    return keys


def remap_rows(old,replacement,parents,order,kept,state,reset):
    shape=(len(parents),*old.shape[1:])
    data=old.new_empty(shape) if replacement is None else replacement
    m=v=first=second=None
    if state is not None:
        first,second=state["exp_avg"],state["exp_avg_sq"]
        m,v=first.new_empty(shape),second.new_empty(shape)
    if replacement is None or m is not None:
        ptr=lambda x: x.data_ptr() if x is not None else None
        width=math.prod(old.shape[1:])
        lib.remap_rows(len(parents),width,kept,first is not None and first.element_size()==2,reset,
                       parents.data_ptr(),order.data_ptr(),old.data_ptr(),ptr(data) if replacement is None else None,
                       ptr(first),ptr(second),ptr(m),ptr(v),torch.cuda.current_stream().cuda_stream)
    if state is not None:
        state["exp_avg"],state["exp_avg_sq"]=m,v
    return data
