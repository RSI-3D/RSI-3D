import ctypes
from pathlib import Path
import weakref

import torch
from torch.nn import functional as F


def _camera_matrices(settings):
    view, projection = settings.viewmatrix, settings.projmatrix
    view_transposed = view.stride() == (1, 4)
    projection_transposed = projection.stride() == (1, 4)
    return (view if view_transposed else view.contiguous(),
            projection if projection_transposed else projection.contiguous(),
            view_transposed + 2 * projection_transposed)


def _align(byte_count):
    return (byte_count + 255) & ~255


def _layer_name(layer):
    return getattr(layer, "original_name", type(layer).__name__)


def _decoders(pc, modules):
    feature_size = pc._anchor_feat.shape[1]
    dimensions = (pc.n_offsets, 7 * pc.n_offsets, 3 * pc.n_offsets)
    distance = (pc.add_opacity_dist, pc.add_cov_dist, pc.add_color_dist)
    appearance = (0, 0, pc.appearance_dim)
    activations = (["Tanh"], [], ["Sigmoid"])
    layers = []
    for model, size, add_dist, embed_size, activation in zip(modules, dimensions, distance, appearance, activations):
        children = list(model.children())
        if [_layer_name(child) for child in children] != ["Linear", "ReLU", "Linear"] + activation:
            return None
        first, second = children[0], children[2]
        if (first.weight.shape != (32, feature_size + 3 + add_dist + embed_size)
                or second.weight.shape != (size, 32)):
            return None
        layers.append((first, second))
    return layers


class _DecoderWeights(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("anchor", "centers", "scaling", "base", "direction")]
    _fields_ += [("weights", ctypes.c_void_p * 3), ("biases", ctypes.c_void_p * 3)]


class _NeuralModel:
    def __init__(self, pc, modules, sources, versions, layers, anchor_scales):
        self.modules = modules
        self.sources = sources
        self.versions = versions
        self.ready = layers is not None
        if not self.ready:
            return
        features = pc._anchor_feat
        feature_size = features.shape[1]
        has_distance = (pc.add_opacity_dist, pc.add_cov_dist, pc.add_color_dist)
        weights = torch.cat([first.weight[:, :feature_size] for first, _ in layers])
        bias = torch.cat([first.bias for first, _ in layers])
        self.base = F.linear(features, weights, bias).half()
        direction = [first.weight[:, feature_size:feature_size + 3 + add_dist]
                     for (first, _), add_dist in zip(layers, has_distance)]
        self.direction = torch.cat([F.pad(w, (0, 4 - w.shape[1])) for w in direction])
        self.appearance = None
        if pc.appearance_dim:
            self.appearance = layers[2][0].weight[:, -pc.appearance_dim:].contiguous()
        self.second = [F.pad(second.weight.half(), (0, 0, 0, (-second.weight.shape[0]) % 16))
                       for _, second in layers]
        self.bias = [second.bias.half() for _, second in layers]
        self.anchor = pc.get_anchor.contiguous()
        self.centers = (self.anchor[:, None] + pc._offset * anchor_scales[:, None, :3]).contiguous()
        self.scaling = anchor_scales[:, 3:].contiguous()
        self.native = _DecoderWeights(
            self.anchor.data_ptr(), self.centers.data_ptr(), self.scaling.data_ptr(),
            self.base.data_ptr(), self.direction.data_ptr(),
            (ctypes.c_void_p * 3)(*(weight.data_ptr() for weight in self.second)),
            (ctypes.c_void_p * 3)(*(bias.data_ptr() for bias in self.bias)),
        )


class _Workspace:
    def __init__(self, device):
        self.device = device
        self.host_counts = torch.empty(3, dtype=torch.int32, pin_memory=True)
        self.counts = (ctypes.c_int32 * 3).from_address(self.host_counts.data_ptr())
        self.visible = None
        self.logits = None
        self.geometry_layout = None
        self.visibility_layout = None
        self.geometry = None
        self.binning = None

    def reserve(self, name, size):
        buffer = getattr(self, name)
        if buffer is None or buffer.numel() < size:
            capacity = ((size + 1048575) // 1048576) * 1048576
            buffer = torch.empty(capacity, device=self.device, dtype=torch.uint8)
            setattr(self, name, buffer)
        return buffer.data_ptr()


class FastRaster:
    def __init__(self, path):
        native = ctypes.CDLL(str(path))
        int_t, float_t, ptr = ctypes.c_int, ctypes.c_float, ctypes.c_void_p
        native.scaffold_prepare_anchors.argtypes = [int_t] + [ptr] * 4
        native.scaffold_prepare_anchors.restype = int_t
        native.scaffold_filter_anchors.argtypes = [int_t] * 3 + [float_t] * 2 + [ptr] * 6 + [int_t]
        native.scaffold_filter_anchors.restype = int_t
        native.scaffold_visibility_bytes.argtypes = [int_t, ptr]
        native.scaffold_visibility_bytes.restype = ctypes.c_size_t
        native.scaffold_select_visible.argtypes = [int_t] + [ptr] * 4
        native.scaffold_select_visible.restype = int_t
        native.scaffold_geometry_bytes.argtypes = [int_t, int_t, ptr]
        native.scaffold_geometry_bytes.restype = ctypes.c_size_t
        native.scaffold_binning_bytes.argtypes = [int_t, int_t, ptr]
        native.scaffold_binning_bytes.restype = ctypes.c_size_t
        native.scaffold_project.argtypes = [int_t] * 3 + [float_t] * 3 + [ptr] * 10 + [int_t]
        native.scaffold_project.restype = int_t
        native.scaffold_prepare_frame.argtypes = [int_t] * 4 + [float_t] * 3 + [ptr] * 13 + [int_t]
        native.scaffold_prepare_frame.restype = int_t
        native.scaffold_blend.argtypes = [int_t] * 4 + [ptr] * 6
        native.scaffold_blend.restype = int_t
        native.scaffold_error.argtypes = [int_t]
        native.scaffold_error.restype = ctypes.c_char_p
        self.native = native
        self.workspaces = {}
        self.models = weakref.WeakKeyDictionary()
        self.anchor_cache = weakref.WeakKeyDictionary()

    def _check(self, status):
        if status:
            raise RuntimeError(self.native.scaffold_error(status).decode())

    def _workspace(self, device):
        stream = torch.cuda.current_stream(device).cuda_stream
        key = (device, stream)
        work = self.workspaces.get(key)
        if work is None:
            work = _Workspace(device)
            self.workspaces[key] = work
        return work, stream

    def _blend(self, points, width, height, tiles, device, background, color, geometry, work, stream):
        count = work.counts[0]
        frame = torch.empty_strided((3, height, width), (1, width * 3, 3), dtype=torch.float32, device=device)
        binning = work.reserve("binning", self.native.scaffold_binning_bytes(count, tiles, stream)) if count else 0
        self._check(self.native.scaffold_blend(
            points, count, width, height, color, background.data_ptr(),
            frame.data_ptr(), geometry, binning, stream,
        ))
        return frame

    def __call__(self, xyz, color, opacity, scale, rotation, settings):
        n = xyz.shape[0]
        height, width = settings.image_height, settings.image_width
        tiles = ((width + 15) // 16) * ((height + 15) // 16)
        work, stream = self._workspace(xyz.device)
        xyz, color, opacity, scale, rotation = (
            array.contiguous() for array in (xyz, color, opacity, scale, rotation)
        )
        view, proj, layout = _camera_matrices(settings)
        background = settings.bg.contiguous()
        radii = torch.empty(n, dtype=torch.int32, device=xyz.device)
        geometry = work.reserve("geometry", self.native.scaffold_geometry_bytes(n, tiles, stream))
        self._check(self.native.scaffold_project(
            n, width, height, settings.tanfovx, settings.tanfovy, settings.scale_modifier,
            xyz.data_ptr(), scale.data_ptr(), rotation.data_ptr(), opacity.data_ptr(),
            view.data_ptr(), proj.data_ptr(), radii.data_ptr(), geometry, work.host_counts.data_ptr(), stream, layout,
        ))
        return self._blend(n, width, height, tiles, xyz.device, background,
                           color.data_ptr(), geometry, work, stream), radii

    def prefilter(self, pc, scales, rotations, settings):
        anchors = pc.get_anchor.contiguous()
        count = anchors.shape[0]
        stream = torch.cuda.current_stream(anchors.device).cuda_stream
        cached = self.anchor_cache.get(pc)
        if cached is None or cached[0] is not scales or cached[1] is not rotations:
            covariances = torch.empty((count, 6), device=anchors.device, dtype=torch.float32)
            self._check(self.native.scaffold_prepare_anchors(
                count, scales.data_ptr(), rotations.data_ptr(), covariances.data_ptr(), stream,
            ))
            self.anchor_cache[pc] = (scales, rotations, covariances)
        else:
            covariances = cached[2]
        view, proj, layout = _camera_matrices(settings)
        visible = torch.empty(count, dtype=torch.bool, device=anchors.device)
        self._check(self.native.scaffold_filter_anchors(
            count, settings.image_width, settings.image_height, settings.tanfovx, settings.tanfovy,
            anchors.data_ptr(), covariances.data_ptr(), view.data_ptr(), proj.data_ptr(),
            visible.data_ptr(), stream, layout,
        ))
        return visible

    def neural(self, pc, camera, visible_mask, anchor_scales, settings):
        if pc.use_feat_bank:
            return None
        modules = pc.get_opacity_mlp, pc.get_cov_mlp, pc.get_color_mlp
        sources = (pc._anchor_feat, pc.get_anchor, pc._offset, pc._scaling) + tuple(
            t for module in modules for t in module.parameters()
        )
        versions = tuple(t._version if not t.is_inference() else None for t in sources)
        model = self.models.get(pc)
        if (model is None or model.versions != versions
                or any(a is not b for a, b in zip(model.modules, modules))
                or any(a is not b for a, b in zip(model.sources, sources))):
            model = _NeuralModel(pc, modules, sources, versions, _decoders(pc, modules), anchor_scales)
            self.models[pc] = model
        if not model.ready:
            return None
        device = model.anchor.device
        work, stream = self._workspace(device)
        n = model.anchor.shape[0]
        if visible_mask is not None and (
            visible_mask.dtype != torch.bool or visible_mask.shape != (n,) or visible_mask.device != device
        ):
            return None
        height, width = settings.image_height, settings.image_width
        if not n:
            return torch.zeros((3, height, width), device=device), torch.empty(0, dtype=torch.int32, device=device)
        offsets = pc.n_offsets
        tiles = ((width + 15) // 16) * ((height + 15) // 16)
        visible = visible_mask.contiguous() if visible_mask is not None else None
        visibility = 0
        selected = 0
        if visible is not None:
            if work.visibility_layout is None or work.visibility_layout[0] != n:
                work.visibility_layout = (n, self.native.scaffold_visibility_bytes(n, stream))
            visibility = work.reserve("visible", work.visibility_layout[1])
            # Size geometry buffers from the compact count on very large models.
            if n * offsets > 10_000_000:
                self._check(self.native.scaffold_select_visible(
                    n, visible.data_ptr(), visibility, work.host_counts.data_ptr(), stream,
                ))
                n = work.counts[0]
                selected = visibility
                visible = None
                if not n:
                    return torch.zeros((3, height, width), device=device), torch.empty(0, dtype=torch.int32, device=device)
        capacity = n * offsets
        layout_key = (capacity, tiles)
        if work.geometry_layout is None or work.geometry_layout[0] != layout_key:
            work.geometry_layout = (layout_key, self.native.scaffold_geometry_bytes(capacity, tiles, stream))
        geometry = work.reserve("geometry", work.geometry_layout[1])
        logits = work.reserve("logits", _align(capacity * 2) + _align(capacity * 14)
                              + _align(capacity * 6) + capacity * 4)
        radii = torch.empty(capacity, dtype=torch.int32, device=device)
        center = settings.campos.contiguous()
        appearance = None
        if model.appearance is not None:
            appearance_idx = torch.full((1,), camera.uid, dtype=torch.long, device=device)
            appearance = F.linear(pc.get_appearance(appearance_idx), model.appearance)
        view, proj, layout = _camera_matrices(settings)
        background = settings.bg.contiguous()
        self._check(self.native.scaffold_prepare_frame(
            n, offsets, width, height, settings.tanfovx, settings.tanfovy, settings.scale_modifier,
            ctypes.addressof(model.native), 0 if visible is None else visible.data_ptr(), selected, center.data_ptr(),
            0 if appearance is None else appearance.data_ptr(), view.data_ptr(), proj.data_ptr(), radii.data_ptr(),
            visibility, logits, geometry, work.host_counts.data_ptr(), stream, layout,
        ))
        active = work.counts[1]
        if not active:
            return torch.zeros((3, height, width), device=device), radii[:0]
        return self._blend(work.counts[2], width, height, tiles, device, background,
                           0, geometry, work, stream), radii[:active]


_library = Path(__file__).with_name("libscaffold_cuda.so")
fast_raster = FastRaster(_library) if _library.is_file() else None
