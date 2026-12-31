"""Inference for fixed Gaussian models. Scratch is reused in stream order."""
import ctypes as ct
import math
from pathlib import Path

import torch
from optics import linear, quartic, pedestal, curve, learn_lens, lens_strength

class Field(ct.Structure):
    _fields_ = [('texture',ct.c_uint64)] + [(k,ct.c_void_p) for k in ('bases','offsets','active')]
    _fields_ += [(k,ct.c_int) for k in ('n','cols','rows')]
    _fields_ += [(k,ct.c_float) for k in ('iradius','orient','power','amount','directional','level','exposure','tscale','tbias','coherence','gate','second','mix','scale','occlude','slack','extrude','chroma','local','transport')]
    _fields_ += [("geometry",ct.c_uint64),("choice",ct.c_void_p),("tiles",ct.c_void_p),("frames",ct.c_void_p),("interpolation",ct.c_void_p),("motion",ct.c_void_p),("calibration",ct.c_void_p),("warp",ct.c_uint64),("gridX",ct.c_int),("gridY",ct.c_int)]

class Tune(ct.Structure):
    _fields_ = [(key,ct.c_float) for key in ('variance','alpha','stop','threshold','boost','contrast','linear','quartic','pedestal','curve','bias','leak','gamma','chroma','slope','soft','expose','compensation','shared','translate','zoom','roll','affine','perspective','balance','biasdist','distance','axis','band','noise','rx','ry','rz','rw','bx','by','bz','bw')]


from optics import alpha_filter, alpha_bias
tune=Tune(.251,alpha_bias,.014,6.45,.075,8.,linear,quartic,pedestal,curve,0.,0.,0.,.67)
tune.compensation=alpha_filter
support=.585
tune.translate=tune.zoom=tune.roll=tune.affine=tune.perspective=1.
tune.balance=4.1
tune.biasdist=.0025
tune.distance=1.65
tune.axis=.18

_lib = None


def library():
    global _lib
    if _lib is None:
        _lib = ct.CDLL(str(Path(__file__).with_name('inference.so')))
        ptr = ct.c_void_p
        i, f = ct.c_int, ct.c_float
        _lib.prepare.argtypes = [ptr, i] + [ptr]*10 + [i]
        _lib.draw.argtypes = [ptr, i, i, i, f, f, f, Tune] + [ptr]*13 + [Field]
    return _lib


def ptr(t):
    return t.data_ptr()


def spatial_order(xyz):
    # Morton code in a bounded space, with finer spacing near the model center.
    p = xyz - xyz.median(0).values
    p = p / p.abs().median(0).values.clamp_min(1e-6)
    p = ((p / (1 + p.abs()) + 1) * 511.99).int()
    p = (p | (p << 16)) & 0x030000FF
    p = (p | (p << 8)) & 0x0300F00F
    p = (p | (p << 4)) & 0x030C30C3
    p = (p | (p << 2)) & 0x09249249
    code = p[:, 0] | (p[:, 1] << 1) | (p[:, 2] << 2)
    return torch.argsort(code, stable=True).int()


class Renderer:
    def __init__(self, pc, stream, pkg=None):
        xyz = pc.get_xyz
        self.lib = library()
        gain = lens_strength(pc) if learn_lens else 1.
        self.tune = Tune.from_buffer_copy(tune)
        self.tune.linear *= gain
        self.tune.quartic *= gain
        self.device = xyz.device
        self.stream = stream
        self.n = n = xyz.shape[0]
        self.positions = self.alloc(n, 4)
        self.cov = self.alloc(n, 8)

        self.projected = self.alloc(n, 8)
        self.large = self.alloc(2*n, 4, dtype=torch.int32)
        opacity, scales, rotation = pc.get_opacity, pc.get_scaling, pc.get_rotation
        order = spatial_order(xyz)
        dc = pc.get_features_dc.contiguous()
        sh = pc.get_features_rest.contiguous()
        # Degree two and three share a scalar directional component.
        # Detect exact channel equality in the loaded model, once.
        shared = torch.equal(sh[:,3:],sh[:,3:,:1].expand_as(sh[:,3:]))
        self.tune.shared=float(shared)
        self.sh = self.alloc((n+31)//32*32, 48,dtype=torch.int8)
        err = self.lib.prepare(
            stream, n, ptr(order), ptr(xyz), ptr(opacity), ptr(scales),
            ptr(rotation), ptr(dc), ptr(sh),
            ptr(self.positions), ptr(self.cov), ptr(self.sh), int(shared),
        )
        if err:
            raise RuntimeError(f'CUDA prepare failed ({err})')
        self.tile_capacity = 0
        self.field = Field()
        if pkg is not None and "bases" in pkg.buffers:
            self.load_field(pkg)

    def load_field(self, pkg):
        import weakref
        from coding import decode
        grid = decode(pkg)
        n,h,w,_ = grid.shape
        assert n<=1024
        # Require stronger agreement at high contrast. As the effective
        # sample size grows, give more weight to the fitted fine detail.
        sharp = max(0.,min(1.,(pkg.metadata["detail"]-.019)/.037))
        evidence = max(0.,min(1.,(pkg.metadata["revisits"]-9.)/13.))
        assert grid.size(-1)==13
        w*=4
        h*=4
        self.atlas = self.alloc((n+15)//16,h,16,w,4,dtype=torch.int8)
        self.lib.expandField.argtypes = [ct.c_void_p]*3+[ct.c_int]*3+[ct.c_float]*7+[ct.c_int]*2
        self.lib.expandField.restype = None
        mode=pkg.metadata["slopes"]
        self.lib.expandField(self.stream,ptr(grid),ptr(self.atlas),n,w//4,h//4,
                             1.39+.14*evidence if mode else -1.,.96,1.,100.,130.,50.,240.,mode,grid.size(-1))
        self.bases = pkg.buffers["bases"].clone()
        self.bases[:,3::4]*=4.
        self.offsets = pkg.buffers["offsets"]
        self.active = self.alloc(256)
        self.lib.createField.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_uint64)]
        self.lib.closeField.argtypes = [ct.c_uint64]
        self.lib.closeField.restype = None
        texture = ct.c_uint64()
        err = self.lib.createField(ptr(self.atlas),w*16,self.atlas.size(0)*h,ct.byref(texture))
        if err:
            raise RuntimeError(f"Texture creation failed ({err})")
        weakref.finalize(self,self.lib.closeField,texture)
        # Low-contrast regions provide little evidence for choosing
        # between depths. Narrow the interval as the texture decays.
        contrast=max(0.,min(1.,(pkg.metadata["detail"]-.022)/.018))
        farther=.6875-contrast*(.129-.029*evidence)
        nearer=.6875+contrast*(.143-.028*evidence)
        # Strong detail needs more support from fine coefficients on
        # high-contrast edges. Measure the typical texture at training.
        fine=max(0.,min(1.,(pkg.metadata["detail"]-.040)/.023))
        # Smooth views require stronger shrinkage. At a high revisit
        # count, more of the projected base luminance is reliable.
        gain=.807+.114*contrast
        regularizer=.103-.031*contrast
        transport=.066+.084*evidence+.134*fine
        self.field = Field(texture.value,ptr(self.bases),ptr(self.offsets),ptr(self.active),
                           n,w,h,1.1/pkg.metadata["radius"],.255,1.000,gain,
                           18.+9.*sharp,regularizer,.955,40.,.5-40.*farther,
                           .552+.094*evidence,1150.,.5-40.*nearer,.39,9.,140.,.025,20.,1050.,-.34+.84*fine,transport)
        self.tune.variance=.25+.034*evidence
        self.tune.soft=.012*(1.-evidence)
        self.tune.boost=.126-.041*evidence
        self.tune.chroma=.565
        self.tune.slope=.089*fine-.128*(1.-contrast)

        self.adapt(pkg.metadata["spectrum"])

        # Detect chromatic displacement at residual edges. Allow only a
        # partial correction since the fitted field also carries chroma.
        for key,value in zip(('rx','ry','rz','rw','bx','by','bz','bw'),pkg.metadata['color_shift']):
            setattr(self.tune,key,.000053*value)
        visibility=pkg.metadata['visibility']*.0001
        sharp=pkg.metadata['bandwidth']*.0001
        sparse=min(1.,max(0.,(.415-visibility)*3.5))
        dense=min(1.,max(0.,(visibility-.48)*4.))
        self.tune.band=.132+.050*dense+.036*sparse
        self.tune.noise=18500.
        self.tune.chroma=.545
        self.tune.variance-=.018
        self.tune.boost-=.032
        self.tune.slope-=.057
        self.tune.contrast=16.
        self.tune.leak=.14
        self.tune.stop=.012
        self.tune.threshold=6.82
        # A broad, nearly parallel path supports more view-specific detail.
        # In sparse, textured views temper the brightness correction.
        self.field.amount*=.966+.065*sharp-.084*contrast
        self.field.coherence*=.82+.115*sharp
        self.field.local*=.86
        self.field.chroma*=1.75
        self.field.level*=1.06+.16*sparse
        self.field.power*=.92+.08*sharp
        self.field.transport*=.90+.30*sharp

        # When views are nearly parallel, adjust the width of the
        # appearance filter for the number of revisits per training view.
        parallel = max(0., min(1., (.20-pkg.metadata["spectrum"][3])/.15))
        demand = max(-1., min(1., (pkg.metadata["revisits"]-13.)/6.))
        self.field.power += .18*demand*parallel+.065

        self.depth=self.alloc((n+15)//16,h//2,16,w//2,4,dtype=torch.int8)
        lookup = ct.c_uint64()
        err = self.lib.createField(ptr(self.depth),w*8,self.depth.size(0)*(h//2),ct.byref(lookup))
        if err:
            raise RuntimeError(f"Confidence texture creation failed ({err})")
        weakref.finalize(self,self.lib.closeField,lookup)
        self.field.geometry=lookup.value
        self.choice=self.alloc(16,2)
        self.field.choice=ptr(self.choice)
        self.field.exposure*=1.035
        self.field.orient*=.96
        self.field.transport*=.89
        self.field.amount*=1.021
        # Keep the residual and confidence fields in sensor coordinates.
        self.source=pkg.buffers['source'].float().contiguous()
        self.field.calibration=ptr(self.source)
        self.confidence()
        gx=((w+23)//24+2)&~1
        gy=(h+23)//24+1
        self.field.gridX,self.field.gridY=gx,gy
        self.cache=self.alloc((n+15)//16,gy,16,gx,4,dtype=torch.int8)
        fn=self.lib.coefficientCache
        fn.argtypes=[ct.c_void_p,Field,ct.c_void_p]
        err=fn(self.stream,self.field,ptr(self.cache))
        if err:
            raise RuntimeError(f"Sensor coefficient evaluation failed ({err})")
        handle=ct.c_uint64()
        err=self.lib.createField(ptr(self.cache),gx*16,self.cache.size(0)*gy,ct.byref(handle))
        if err:
            raise RuntimeError(f"Sensor texture creation failed ({err})")
        weakref.finalize(self,self.lib.closeField,handle)
        self.field.warp=handle.value
        self.frames=pkg.buffers['alignment']
        self.interp=self.alloc(7,11,4)
        self.motion=self.alloc(n+1,48,2)
        self.motion[:n].copy_(pkg.buffers['flow'].reshape(n,48,2))
        self.field.frames=ptr(self.frames)
        self.field.interpolation=ptr(self.interp)
        self.field.motion=ptr(self.motion)

    def adapt(self, spectrum):
        """Match appearance weighting to contrast, motion and resolution."""
        compactness, high, distance, angle = spectrum
        def clip(x):
            return max(-1., min(1., x))
        edges = clip((.54-compactness)/.10)
        resolution = clip((high-.60)/.04)
        close = clip((.09-distance)/.07)
        parallel = clip((.20-angle)/.20)

        # Strong edges separated by smooth areas favor a narrower angular
        # interpolation kernel. Dense views also need less averaging.
        self.field.power += .23*close + .11*edges
        self.field.amount *= 1. + .045*parallel + .04*resolution + .042
        self.tune.boost += .075*resolution - .07

    def confidence(self,center=.694, width=.076):
        """Cache a per-ray reliability feature from the decoded Gaussians.
        Only the fixed forward evaluator and angular basis are needed.
        """
        basis=self.bases.view(-1,4,4)
        n=len(basis)
        intrinsics=basis[:,:,3]
        sizes=intrinsics.tolist()
        cols,rows=self.field.cols,self.field.rows
        nt=((cols+15)//16)*((rows+15)//16)
        r=basis[:,:3,:3]
        eye=basis[:,3,:3].contiguous()
        v=self.alloc(n,4,4)
        v.zero_()
        v[:,:3,:3].copy_(r.transpose(1,2))
        v[:,3,:3].copy_(-(r*eye[:,None,:]).sum(2))
        v[:,3,3]=1.
        p=v.clone()
        p[:,:,:2]*=(intrinsics[:,:2]/intrinsics[:,2:])[:,None,:]
        p[:,:,3].copy_(v[:,:,2])
        counts=self.alloc(3*nt+8+(self.n+31)//32,dtype=torch.int32)
        bins=self.alloc(nt+384,16384,dtype=torch.int64)
        raw=self.alloc(cols*rows,4)
        args=(ptr(self.positions),ptr(self.cov),ptr(self.sh),ptr(self.projected),
              ptr(self.large),ptr(counts),ptr(bins),ptr(raw))
        s=Field()
        s.n=-2
        s.iradius=self.field.iradius/1.1
        s.tscale=1./width
        s.tbias=.5-center/width
        opt=Tune.from_buffer_copy(tune)
        opt.variance=.26
        opt.shared=1.
        i,z=ct.c_int,ct.c_void_p
        pack=self.lib.modelKeyCUDA
        pack.argtypes=[z,i,i,i,i,i,z,z,z]
        pack.restype=None
        for j,(fx,fy,cx,cy) in enumerate(sizes):
            w,h=int(2*cx),int(2*cy)
            s.calibration=ptr(self.source)+512*j
            err=self.lib.draw(self.stream,self.n,w,h,cx/fx,cy/fy,support,opt,
                              ptr(v)+64*j,ptr(p)+64*j,ptr(eye)+12*j,None,*args,None,s)
            if err:
                raise RuntimeError(f"Confidence evaluation failed ({err})")
            pack(self.stream,w,h,cols,rows,j,ptr(raw),ptr(self.atlas),ptr(self.depth))

    def alloc(self, *shape, dtype=torch.float32):
        return torch.empty(shape, device=self.device, dtype=dtype)

    def __call__(self, view, bg, mult):
        w, h = int(view.image_width), int(view.image_height)
        nt = ((w + 15) // 16) * ((h + 15) // 16)
        if nt > self.tile_capacity:
            # Tile counts, dense job list, overflow sizes and a visibility mask.
            # Allocate once for typical views. Larger images grow the buffers.
            self.tile_capacity = max(8192, nt)
            self.counts = self.alloc(3*self.tile_capacity + 8 + (self.n+31)//32, dtype=torch.int32)
            self.bins = self.alloc(self.tile_capacity+384, 16384, dtype=torch.int64)
            # Five samples with 16 floats and one four-component offset.
            self.nearby=self.alloc(self.tile_capacity,84)
            self.field.tiles=ptr(self.nearby)
            self.workspace = (
                ptr(self.positions), ptr(self.cov), ptr(self.sh),
                ptr(self.projected), ptr(self.large),
                ptr(self.counts), ptr(self.bins),
            )
        out = self.alloc(3, h, w)
        temp = torch.empty_like(out)
        matrix = view.world_view_transform.contiguous()
        projection = view.full_proj_transform.contiguous()
        center = view.camera_center.contiguous()
        err = self.lib.draw(
            self.stream, self.n, w, h, math.tan(view.FoVx * 0.5),
            math.tan(view.FoVy * 0.5), support, self.tune,
            ptr(matrix), ptr(projection), ptr(center), ptr(bg),
            *self.workspace, ptr(out),ptr(temp),self.field,
        )
        if err:
            raise RuntimeError(f'CUDA render failed ({err})')
        return out


def prepare(model, pipe, bg, mult, pkg=None):
    renderer = Renderer(model, torch.cuda.current_stream().cuda_stream, pkg)
    def draw(camera):
        return renderer(camera, bg, mult)
    draw.renderer=renderer
    return draw
