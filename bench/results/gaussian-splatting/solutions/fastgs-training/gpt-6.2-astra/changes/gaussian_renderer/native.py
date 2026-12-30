import ctypes as ct
from pathlib import Path

import torch

class Reserved(ct.Structure):
    _fields_=[("ptr",ct.c_void_p*4),("capacity",ct.c_size_t*4)]


class TrainingWorkspace:
    def __init__(self):
        self.reserved=Reserved()
        self.buffers=[None]*4
        self.derivatives=None

    def gradients(self,xyz):
        n=len(xyz)
        padded=(n+31)//32*32
        if self.derivatives is None or self.derivatives.numel()!=25*padded:
            self.derivatives=xyz.new_empty(25*padded)
        if not hasattr(self,"covariance") or self.covariance.shape[0]!=n:
            self.covariance=xyz.new_empty((n,6))
        self.derivatives.zero_()
        offset=0
        values=[]
        for width in (4,4,3,1,3,3,3,4):
            values.append(self.derivatives[offset:offset+width*n].view(n,width))
            offset+=width*padded
        screen,conic,color,opacity,position,dc,scale,rotation=values
        return screen,conic,opacity,color,position,dc,scale,rotation,self.covariance

    def add_batch(self,params):
        xyz,dc,_,opacity,scale,rotation=params
        count=len(xyz)
        stride=(count+31)//32*32
        source=self.derivatives[11*stride:]
        if not hasattr(self,"batch") or self.batch.numel()!=source.numel():
            self.batch=torch.empty_like(source)
        if xyz.grad is None:
            self.batch.copy_(source)
            offset=0
            for param,width in ((opacity,1),(xyz,3),(dc,3),(scale,3),(rotation,4)):
                param.grad=self.batch[offset:offset+width*count].view_as(param)
                offset+=width*stride
        else:
            self.batch.add_(source)


class TrainingFrame:
    def save_for_backward(self,*values):
        self.saved_tensors=values

    def mark_non_differentiable(self,*unused):
        pass

    def backward(self,image_grad):
        gradients=Raster.backward(self,image_grad,None,None)
        self.grad=gradients[0]
        if getattr(self.frame,"accumulate_batch",False):
            self.frame.workspace.add_batch(self.saved_tensors[:6])
            self.saved_tensors=()
            return
        for param,grad in zip(self.saved_tensors[:6],gradients[3:9]):
            if grad is not None:
                if param.grad is None:
                    param.grad=grad
                else:
                    param.grad.add_(grad)
        self.saved_tensors=()


class Frame(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("width", "height", "points", "degree", "coefficients")] + [
        (name, ct.c_float) for name in ("tan_x", "tan_y", "mult", "variance")]+[("pattern",ct.c_int),("transmittance_limit",ct.c_float),("covariance",ct.c_void_p)]

class Inputs(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in (
        "xyz", "dc", "sh", "opacity", "scale", "rotation", "background", "view",
        "projection", "camera", "metric")]

class Gradients(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in (
        "screen", "conic", "opacity", "color", "xyz", "covariance", "dc", "sh",
        "scale", "rotation")]

_allocate = ct.CFUNCTYPE(ct.c_void_p, ct.c_int, ct.c_size_t)
_path = Path(__file__).resolve().parents[1] / "kernels" / "raster.so"
library = ct.CDLL(str(_path)) if _path.is_file() else None
if library:
    library.fit_covariances.argtypes=[ct.c_int]+[ct.c_void_p]*4
    library.fit_covariances.restype=None
    library.raster_forward.argtypes = [ct.POINTER(Frame), ct.POINTER(Inputs), _allocate,
                                       ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_int),ct.POINTER(Reserved)]
    library.raster_backward.argtypes = [ct.POINTER(Frame), ct.POINTER(Inputs), ct.c_int, ct.c_int,
                                        ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_void_p, ct.POINTER(Gradients)]
    library.appearance_view.argtypes = [ct.c_int]*5 + [ct.POINTER(ct.c_void_p)] + [ct.c_void_p]*7
    library.appearance_solve.argtypes = [ct.c_int]*2 + [ct.c_void_p]*4 + [ct.c_float]*2
    library.appearance_view.restype = library.appearance_solve.restype = None
    library.residual_detail.argtypes=[ct.c_int]*2+[ct.c_void_p]*3+[ct.c_float,ct.c_void_p]
    library.residual_detail.restype=None
    library.score_view.argtypes=[ct.c_int]*5+[ct.POINTER(ct.c_void_p),ct.c_void_p,ct.c_void_p]
    library.score_view.restype=None
    library.raster_forward.restype = ct.c_int
    library.raster_backward.restype = None


class Raster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, screen, frame, want_counts, *inputs):
        xyz = inputs[0]
        ptr = Inputs(*(tensor.data_ptr() for tensor in inputs))
        image = xyz.new_empty((3, frame.height, frame.width))
        radii = xyz.new_empty((frame.points,), dtype=torch.int32)
        counts = xyz.new_zeros((frame.points if want_counts else 0,), dtype=torch.int32)
        cache=getattr(frame,"workspace",None)
        buffers=cache.buffers if cache else [None]*4
        allocation_errors = []

        @_allocate
        def allocate(index, n):
            try:
                if cache:
                    buffers[index]=None
                    n+=min(n//10,8*1024*1024)
                buffer = xyz.new_empty((n,), dtype=torch.uint8)
                if cache:
                    cache.reserved.ptr[index]=buffer.data_ptr()
                    cache.reserved.capacity[index]=n
                buffers[index] = buffer
                return buffer.data_ptr()
            except RuntimeError as error:
                allocation_errors.append(error)
                return None

        sizes = (ct.c_int * 2)()
        status = library.raster_forward(frame, ptr, allocate, image.data_ptr(), radii.data_ptr(),
                                        None if hasattr(frame,"score") else counts.data_ptr(), sizes,cache.reserved if cache else None)
        if status:
            if allocation_errors:
                raise allocation_errors[0]
            raise RuntimeError("Could not allocate rasterization buffers")
        if hasattr(frame,"score"):
            target,threshold=frame.score
            error=(image-target).abs().mean(0)
            frame.score_mean=error.mean()
            low,high=torch.aminmax(error)
            mask=error>low+threshold*(high-low)
            pointers=(ct.c_void_p*4)(*(v.data_ptr() for v in buffers))
            library.score_view(len(xyz),frame.width,frame.height,*sizes,pointers,mask.data_ptr(),counts.data_ptr())
        if hasattr(frame, "appearance"):
            target,normal,rhs,*options=frame.appearance
            if options and options[0]:
                adjusted=torch.empty_like(target)
                library.residual_detail(frame.width,frame.height,image.data_ptr(),target.data_ptr(),adjusted.data_ptr(),
                                        options[0],torch.cuda.current_stream().cuda_stream)
                target=adjusted
            sums = xyz.new_zeros((len(xyz), 4))
            pointers = (ct.c_void_p * 4)(*(v.data_ptr() for v in buffers))
            library.appearance_view(len(xyz), frame.width, frame.height, *sizes, pointers,
                                    image.data_ptr(), target.data_ptr(), xyz.data_ptr(), inputs[9].data_ptr(),
                                    sums.data_ptr(),normal.data_ptr() if normal is not None else None,rhs.data_ptr())
        ctx.frame = frame
        ctx.sizes = tuple(sizes)
        ctx.save_for_backward(*inputs, radii, *buffers, image)
        ctx.mark_non_differentiable(radii, counts)
        return image, radii, counts

    @staticmethod
    def backward(ctx, image_grad, unused_radii, unused_counts):
        saved = ctx.saved_tensors
        xyz = saved[0]
        inputs = Inputs(*(tensor.data_ptr() for tensor in saved[:11]))
        radii = saved[11]
        buffers = (ct.c_void_p * 4)(*(tensor.data_ptr() for tensor in saved[12:16]))
        frame = ctx.frame
        n = frame.points
        if hasattr(frame,"workspace"):
            screen,conic,opacity,color,dxyz,dc,scale,rotation,cov=frame.workspace.gradients(xyz)
            dc=dc.view_as(saved[1])
        else:
            screen = xyz.new_zeros((n, 4))
            conic = xyz.new_zeros((n, 4))
            opacity = torch.zeros_like(saved[3])
            color = xyz.new_zeros((n, 3))
            dxyz = torch.zeros_like(xyz)
            cov = xyz.new_empty((n, 6))
            dc = torch.zeros_like(saved[1])
            scale, rotation = torch.zeros_like(saved[4]), torch.zeros_like(saved[5])
        reuse_sh = hasattr(frame, "sh_grad")
        sh = frame.sh_grad if reuse_sh else torch.zeros_like(saved[2])
        gradients = Gradients(*(v.data_ptr() for v in
                                (screen, conic, opacity, color, dxyz, cov, dc, sh, scale, rotation)))
        image_grad = image_grad.contiguous()
        library.raster_backward(frame, inputs, *ctx.sizes, radii.data_ptr(), buffers,
                                image_grad.data_ptr(), saved[16].data_ptr(), gradients)
        return screen, None, None, dxyz, dc, None if reuse_sh else sh, opacity, scale, rotation, None, None, None, None, None
