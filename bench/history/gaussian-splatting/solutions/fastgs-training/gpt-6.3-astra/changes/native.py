"""Persistent GPU training buffers and the ABI shared with the CUDA kernels."""
import ctypes as ct
from pathlib import Path
import torch

lib = ct.CDLL(str(Path(__file__).with_name("fit.so")))
lib.resizeImages.restype = None
lib.yuvToRGB.restype = None


def addr(tensor):
    return ct.c_void_p(tensor.data_ptr())


def resize(batch, size):
    n, c, h, w = batch.shape
    if size == (w, h):
        return batch.float().mul_(1/255)
    ow, oh = size
    tmp = batch.new_empty((n, c, h, ow))
    output = torch.empty((n, c, oh, ow), dtype=torch.float32, device='cuda')
    lib.resizeImages(n, w, h, ow, oh, addr(batch), addr(tmp), addr(output))
    return output


class Camera(ct.Structure):
    _fields_ = [('pose', ct.c_float*17), ('width', ct.c_int), ('height', ct.c_int),
                ('image', ct.c_void_p), ('dx', ct.c_float), ('dy', ct.c_float), ('filter', ct.c_float), ('offset', ct.c_void_p)]


class Schedule(ct.Structure):
    _fields_ = [(name, ct.c_float) for name in
                ('position', 'scale', 'rotation', 'opacity', 'dc', 'sh', 'dssim', 'mult')]
    _fields_ += [('degree', ct.c_int), ('iteration', ct.c_int), ('inv_radius', ct.c_float)]


class Workspace(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in
                ('splat', 'grad', 'keys', 'ids', 'keys_out', 'ids_out', 'count', 'ranges',
                 'buckets', 'checkpoints', 'colors', 'image_grads', 'large', 'visible')]
    _fields_ += [('capacity', ct.c_int)]


def make_cameras(views):
    cameras = []
    poses = torch.stack([v.matrix.T for v in views]).cpu().numpy()
    centers = torch.stack([v.center for v in views]).cpu().numpy()
    for view, pose, center in zip(views, poses, centers):
        h, w = view.image.shape[1:]
        args = [*pose[:3, :3].ravel(), *pose[:3, 3], *center, w/(2*view.tanx), h/(2*view.tany)]
        camera = Camera((ct.c_float*17)(*args), w, h, addr(view.image), 0., 0., .3)
        camera.target = view.image
        cameras.append(camera)
    return cameras


def subsample(cameras, offset_x, offset_y):
    """Pixel lattice with camera center and filter variance in sample units."""
    result = []
    for c in cameras:
        img = c.target[:, offset_y::2, offset_x::2].contiguous()
        h, w = img.shape[1:]
        v = Camera.from_buffer_copy(c)
        v.image = addr(img)
        v.target = img
        v.width, v.height = w, h
        v.pose[15] *= .5
        v.pose[16] *= .5
        v.dx = .25*(c.width-1) - .5*(offset_x+w-1)
        v.dy = .25*(c.height-1) - .5*(offset_y+h-1)
        v.filter = .075
        result.append(v)
    return result


def block(x):
    return torch.cat((x.reshape(x.shape[0],3), torch.zeros_like(x[:, :1])), dim=1)


def pack_sh(model):
    """Pad the 15 non-DC terms to two aligned groups of eight for each channel."""
    n, terms, _ = model._features_rest.shape
    sh = torch.nn.functional.pad(model._features_rest, (0, 0, 0, 16-terms))
    return sh.half().reshape(n, 2, 8, 3).permute(1, 3, 0, 2).contiguous().reshape(6, n, 8)


class Renderer:
    def __init__(self, model, views, background):
        self.cameras = make_cameras(views)
        self.background = ct.c_float(float(background))
        self.params = [
            torch.cat((model._xyz, model._opacity), dim=1),
            block(model._scaling), model._rotation.contiguous(),
            block(model._features_dc[:, 0]),
            pack_sh(model),
        ]
        self.state = [[torch.zeros_like(p, dtype=torch.int16) for p in self.params] for _ in range(2)]
        self.memory = {}
        self.work = Workspace()
        self.work.capacity = 0
        self.n_storage = 0
        self.allocate()
        self.set_data()

    def align(self, ids):
        lib.alignInitial.restype = None
        lib.alignInitial(self.n, self.ptrs, addr(ids))

    def alloc(self, name, *shape, dtype=torch.float32):
        a = torch.empty(shape, device='cuda', dtype=dtype)
        self.memory[name] = a
        setattr(self.work, name, addr(a))

    def allocate(self):
        self.tiles = max(((c.width+7)//8)*((c.height+7)//8) for c in self.cameras)
        size = max(c.width*c.height for c in self.cameras)
        self.alloc('count', 3, dtype=torch.int)
        self.alloc('ranges', self.tiles, 2, dtype=torch.int)
        self.alloc('colors', size, 4)
        self.alloc('image_grads', size, 4)
        self.reserve(max(500000, self.params[0].shape[0]*8))

    def reserve(self, capacity):
        self.work.capacity = capacity
        groups = self.tiles + (capacity+31)//32
        for name in ('keys', 'ids', 'keys_out', 'ids_out'):
            self.alloc(name, capacity, dtype=torch.int)
        self.alloc('buckets', groups, 2, dtype=torch.int)
        self.alloc('checkpoints', groups, 64, 4)

    def set_data(self):
        self.n = self.params[0].shape[0]
        if self.n > self.n_storage:
            self.n_storage = int(self.n*1.5)
            self.alloc('visible', self.n_storage, dtype=torch.uint8)
            self.alloc('splat', self.n_storage, 8)
            self.alloc('grad', self.n_storage, 6)
            self.alloc('large', self.n_storage, 4, dtype=torch.int)
        self.stats = torch.zeros((self.n,4), device='cuda')
        self.sh_grad = torch.zeros_like(self.params[4])
        arrays = self.params + self.state[0] + self.state[1] + [self.stats, self.sh_grad]
        assert all(t.is_contiguous() for t in arrays)
        self.ptrs = (ct.c_void_p*len(arrays))(*(t.data_ptr() for t in arrays))

    def step(self, camera, schedule, l2=0., threshold=.20):
        while True:
            count = lib.trainStep(self.n, ct.byref(camera), self.ptrs, ct.byref(schedule),
                                  ct.byref(self.work), self.background, ct.c_float(l2),
                                  ct.c_float(threshold))
            if count < 0:
                raise RuntimeError(f'CUDA renderer failed ({count})')
            if count <= self.work.capacity:
                return count
            self.reserve((count*3)//2)

    def export(self, model, path):
        pos, scale, quat, dc, sh = self.params
        model._xyz, model._opacity = pos[:, :3], pos[:, 3:]
        model._scaling, model._rotation = scale[:, :3], quat
        model._features_dc = dc[:, None, :3]
        terms = (model.max_sh_degree+1)**2 - 1
        coeffs = sh.reshape(2,3,self.n,8).permute(2,0,3,1).reshape(self.n,16,3)
        model._features_rest = coeffs[:, :terms].float()
        model.save_ply(str(path))
