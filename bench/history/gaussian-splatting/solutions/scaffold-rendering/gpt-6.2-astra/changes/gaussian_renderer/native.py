import ctypes as ct
import math
from pathlib import Path

import torch


class RasterArgs(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in (
        "xyz", "rgb", "opacity", "scale", "rotation", "view", "proj", "background", "radii", "image"
    )] + [(name, ct.c_int) for name in ("n", "width", "height")] + [
        (name, ct.c_float) for name in ("tanx", "tany", "modifier")] + [
        (name, ct.c_void_p) for name in ("group_starts", "group_counts", "group_offsets")
    ] + [("groups",ct.c_int),("runs",ct.c_void_p),("depth_scale",ct.c_float),("worklist",ct.c_void_p),("groups_prepared",ct.c_int)]


class Rasterizer:
    def __init__(self, device):
        lib = ct.CDLL(str(Path(__file__).with_name("scaffold_inference.so")))
        ptr, integer = ct.c_void_p, ct.c_int
        lib.geometry_size.argtypes = [integer]
        lib.geometry_size.restype = ct.c_size_t
        lib.bins_size.argtypes = [integer, integer]
        lib.bins_size.restype = ct.c_size_t
        lib.prepare_image.argtypes = [ct.POINTER(RasterArgs), ptr, ptr]
        lib.raster_image.argtypes = [ct.POINTER(RasterArgs), integer, ptr, ptr, ptr]
        lib.bind_geometry.argtypes = [ptr,integer]
        lib.bind_geometry.restype = ptr
        lib.bind_bins.argtypes = [ptr,integer,integer]
        lib.bind_bins.restype = ptr
        lib.free_geometry.argtypes = [ptr]
        lib.free_bins.argtypes = [ptr]
        self.geom_layout = self.bin_layout = None
        self.lib = lib
        self.device = device
        self.geometry = self.bins = None
        self.geom_capacity = self.bin_capacity = self.tile_capacity = -1

    def __del__(self):
        if getattr(self,"geom_layout",None):
            self.lib.free_geometry(self.geom_layout)
        if getattr(self,"bin_layout",None):
            self.lib.free_bins(self.bin_layout)

    def reserve_geometry(self, n):
        if n > self.geom_capacity:
            self.geom_capacity = max(1, n + n // 5)
            self.geometry = torch.empty(self.lib.geometry_size(self.geom_capacity),
                                        device=self.device, dtype=torch.uint8)

            if self.geom_layout:
                self.lib.free_geometry(self.geom_layout)
            self.geom_layout=self.lib.bind_geometry(self.geometry.data_ptr(),self.geom_capacity)

    def reserve_bins(self, count, tiles):
        if count > self.bin_capacity or tiles > self.tile_capacity:
            self.bin_capacity = max(self.bin_capacity, count + count // 5, 1)
            self.tile_capacity = max(self.tile_capacity, tiles)
            self.bins = torch.empty(self.lib.bins_size(self.bin_capacity, self.tile_capacity),
                                    device=self.device, dtype=torch.uint8)

            if self.bin_layout:
                self.lib.free_bins(self.bin_layout)
            self.bin_layout=self.lib.bind_bins(self.bins.data_ptr(),self.bin_capacity,self.tile_capacity)

    def draw(self, camera, background, modifier, xyz, rgb, opacity, scales, rotations):
        n = xyz.shape[0]
        w, h = int(camera.image_width), int(camera.image_height)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        image = torch.empty((3, h, w), device=self.device, dtype=torch.float32)
        radii = torch.empty(n, device=self.device, dtype=torch.int32)
        tensors = (xyz, rgb, opacity, scales, rotations, camera.world_view_transform,
                   camera.full_proj_transform, background, radii, image)
        tensors = tuple(t.contiguous() for t in tensors)
        args = RasterArgs(*(t.data_ptr() for t in tensors), n, w, h, math.tan(camera.FoVx * .5),
                          math.tan(camera.FoVy * .5), modifier)
        self.reserve_geometry(n)
        count = self.lib.prepare_image(ct.byref(args), self.geometry.data_ptr(), stream)
        if count < 0:
            raise RuntimeError(f"CUDA projection failed ({-count})")
        self.reserve_bins(count, ((w+31)//32)*((h+15)//16))
        error = self.lib.raster_image(ct.byref(args), count, self.geometry.data_ptr(),
                                      self.bins.data_ptr(), stream)
        if error:
            raise RuntimeError(f"CUDA rasterization failed ({error})")
        return image, radii


class NeuralArgs(ct.Structure):
    _fields_ = [(key, ct.c_void_p) for key in (
        "anchors", "centers", "scale", "hidden", "direction_weights", "output_weights",
        "output_bias", "indices", "eye", "appearance_bias", "anchors_in_group", "visible")
    ] + [("num_anchors",ct.c_int),("direction_pairs",ct.c_void_p)]


def spatial_order(xyz):
    low = xyz.amin(dim=0)
    cell = ((xyz-low)*(1023.0/(xyz.amax(dim=0)-low).clamp_min(1e-10))).to(torch.int32)
    def spread(x):
        x = (x | (x << 16)) & 0x030000ff
        x = (x | (x << 8)) & 0x0300f00f
        x = (x | (x << 4)) & 0x030c30c3
        return (x | (x << 2)) & 0x09249249
    key = spread(cell[:,0]) | (spread(cell[:,1]) << 1) | (spread(cell[:,2]) << 2)
    return torch.argsort(key, stable=True)


class NeuralModel:
    @staticmethod
    def supports(pc):
        if pc.use_feat_bank or pc.n_offsets != 10:
            return False
        heads = (pc.get_opacity_mlp, pc.get_color_mlp, pc.get_cov_mlp)
        n = pc._anchor_feat.shape[1] + 3
        widths = (n + pc.add_opacity_dist, n + pc.add_color_dist + pc.appearance_dim,
                  n + pc.add_cov_dist)
        for head, out, width in zip(heads, (10, 30, 70), widths):
            params = dict(head.named_parameters())
            if (set(params) != {"0.weight", "0.bias", "2.weight", "2.bias"} or
                    tuple(params["0.weight"].shape) != (32, width) or
                    tuple(params["2.weight"].shape) != (out, 32)):
                return False
        return True

    def __init__(self, pc, centers, scales):
        self.raster = Rasterizer(pc.get_anchor.device)
        ptr=ct.c_void_p
        self.raster.lib.draw_cached.argtypes=[ct.POINTER(RasterArgs),ct.POINTER(NeuralArgs),ptr,ptr,ct.c_int,ptr,ptr]
        self.raster.lib.draw_cached.restype=ct.c_longlong
        self.raster.lib.raster_cached.argtypes=[ct.POINTER(RasterArgs),ct.c_int,ct.c_int,ptr,ptr,ptr]
        self.status=torch.empty(2,dtype=torch.int32,pin_memory=True,device="cpu")
        spatial=getattr(pc,"_inference_filter",None)
        self.order=spatial.order if spatial is not None else spatial_order(pc.get_anchor).int()

        self.anchors = pc.get_anchor.index_select(0,self.order)
        self.centers = centers.index_select(0,self.order)
        self.scales = scales[:,3:].index_select(0,self.order).contiguous()
        feat = pc._anchor_feat.index_select(0,self.order)
        n, f = feat.shape
        dev = feat.device
        self.hidden = torch.empty((n,3,32), device=dev, dtype=torch.float16)
        self.direction_weights = torch.zeros((3,32,4), device=dev)
        self.output_weights = torch.zeros((128,32), device=dev, dtype=torch.float16)
        self.output_bias = torch.zeros(128, device=dev)
        self.appearance_weight = None
        for h,(head,offset,dist) in enumerate(zip(
                (pc.get_opacity_mlp, pc.get_color_mlp, pc.get_cov_mlp), (0,16,48),
                (pc.add_opacity_dist, pc.add_color_dist, pc.add_cov_dist))):
            pars = dict(head.named_parameters())
            w, b = pars["0.weight"], pars["0.bias"]
            for start in range(0,n,65536):
                self.hidden[start:start+65536,h] = torch.nn.functional.linear(
                    feat[start:start+65536], w[:, :f], b)
            width = 3 + int(dist)
            self.direction_weights[h,:,:width] = w[:,f:f+width]
            if h == 1 and pc.appearance_dim:
                self.appearance_weight = w[:,f+width:].contiguous()
            w2, b2 = pars["2.weight"], pars["2.bias"]
            self.output_weights[offset:offset+w2.shape[0]] = w2
            self.output_bias[offset:offset+b2.numel()] = b2

        self.direction_pairs=None
        if not (pc.appearance_dim or pc.add_opacity_dist or pc.add_cov_dist or pc.add_color_dist):
            self.direction_pairs=self.direction_weights[:,:,:3].transpose(1,2).half().contiguous()
        self.num_splats=n*10
        self.meta=self.order
        self.groups=(n+15)//16
        self.group_counts=torch.empty(self.groups,device=dev,dtype=torch.int32)
        self.group_offsets=torch.empty_like(self.group_counts)
        self.runs=torch.empty((self.groups+1,2),device=dev,dtype=torch.int32)
        self.worklist=torch.empty_like(self.runs)
        self.raster.reserve_geometry(max(self.groups,min(self.num_splats,n)))
        sample=self.anchors[::max(1,n//32768)]
        center=sample.median(dim=0).values
        self.depth_scale=max(.2,float((sample-center).norm(dim=1).median().item()))
    def draw(self, pc, camera, background, modifier, visible):
        w, h = int(camera.image_width), int(camera.image_height)
        dev = self.anchors.device
        stream = torch.cuda.current_stream(dev).cuda_stream
        mask=visible.contiguous() if visible is not None else None
        token=getattr(visible,"_scaffold_groups",None)
        ready=bool(token is not None and token[0] is self.order and visible._version==token[1])
        worklist=token[2] if ready else self.worklist
        n=self.raster.geom_capacity
        radii = torch.empty(self.num_splats,device=dev,dtype=torch.int32)
        image = torch.empty((3,h,w), device=dev)
        view, proj = camera.world_view_transform.contiguous(), camera.full_proj_transform.contiguous()
        eye = camera.camera_center.contiguous()
        args = RasterArgs(None,None,None,None,None,view.data_ptr(),proj.data_ptr(),background.data_ptr(),
                          radii.data_ptr(),image.data_ptr(), n,w,h,math.tan(camera.FoVx*.5),
                          math.tan(camera.FoVy*.5), modifier,None,
                          self.group_counts.data_ptr(),self.group_offsets.data_ptr(),self.groups,self.runs.data_ptr(),self.depth_scale,worklist.data_ptr(),ready)
        appearance = None
        if self.appearance_weight is not None:
            uid = torch.full((1,), camera.uid, dtype=torch.long, device=dev)
            appearance = torch.nn.functional.linear(pc.get_appearance(uid), self.appearance_weight)
        inputs = (self.anchors,self.centers,self.scales,self.hidden,self.direction_weights,
                  self.output_weights,self.output_bias,None,eye,appearance,self.meta,mask)
        model = NeuralArgs(*(v.data_ptr() if v is not None else None for v in inputs),self.anchors.shape[0],
                           self.direction_pairs.data_ptr() if self.direction_pairs is not None else None)
        r = self.raster
        tiles=((w+31)//32)*((h+15)//16)
        while True:
            args.n=r.geom_capacity
            bins=r.bin_layout if tiles<=r.tile_capacity else None
            status=r.lib.draw_cached(ct.byref(args),ct.byref(model),r.geom_layout,bins,
                                     r.bin_capacity,self.status.data_ptr(),stream)
            if status<0:
                raise RuntimeError(f"CUDA neural rasterization failed ({-status})")
            needed,count=divmod(status,1<<32)
            if needed>r.geom_capacity:
                r.reserve_geometry(needed)
                continue
            if not bins or count>r.bin_capacity:
                r.reserve_bins(count,tiles)
                error=r.lib.raster_cached(ct.byref(args),count,needed,r.geom_layout,r.bin_layout,stream)
                if error:
                    raise RuntimeError(f"CUDA rasterization failed ({error})")
            break
        return image, radii


class AnchorFilter:
    def __init__(self, anchors, scales, rotations):
        dev = anchors.device
        self.raster = Rasterizer(dev)
        self.lib = self.raster.lib
        ptr = ct.c_void_p
        self.lib.anchor_geometry.argtypes = [ct.c_int, ptr, ptr, ptr, ptr]
        self.lib.filter_anchors.argtypes = [ct.POINTER(RasterArgs), ptr, ptr, ptr, ptr]
        self.order=spatial_order(anchors).int()
        self.positions = torch.cat((anchors, scales.amax(1, keepdim=True)),dim=1).index_select(0,self.order)
        n = anchors.shape[0]
        self.cov = torch.empty((n, 6), device=dev)
        ss=scales.index_select(0,self.order)
        rr=rotations.index_select(0,self.order)
        self.lib.anchor_geometry(n,ss.data_ptr(),rr.data_ptr(),self.cov.data_ptr(),
                                 torch.cuda.current_stream(dev).cuda_stream)

    def visible(self, camera, modifier):
        n = self.positions.shape[0]
        dev = self.positions.device
        with torch.inference_mode(False):
            mask = torch.empty(n,device=dev,dtype=torch.bool)
        groups=(n+15)//16
        worklist=torch.empty((groups+1,2),device=dev,dtype=torch.int32)
        mask._scaffold_groups=(self.order,mask._version,worklist)
        view, proj = camera.world_view_transform.contiguous(), camera.full_proj_transform.contiguous()
        args = RasterArgs(None,None,None,None,None,view.data_ptr(),proj.data_ptr(),None,None,None,
                          n,int(camera.image_width),int(camera.image_height),
                          math.tan(camera.FoVx*.5),math.tan(camera.FoVy*.5),modifier)
        args.group_starts=self.order.data_ptr()
        args.worklist=worklist.data_ptr()
        args.groups=groups
        self.lib.filter_anchors(ct.byref(args),self.positions.data_ptr(),self.cov.data_ptr(),
                                mask.data_ptr(),torch.cuda.current_stream(dev).cuda_stream)
        return mask
