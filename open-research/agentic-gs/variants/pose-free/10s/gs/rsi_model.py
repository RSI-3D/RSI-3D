"""Fit Gaussian geometry and SH with registration, then refit the
per-pixel angular correction on the final static geometry.
"""
from rsi_package import package
import torch
from train import training
from radiometry import library,solve
from coding import encode

slopes=3

def image_spectrum(views,bases,radius):
    # Measure gradients at one and two sensor pixels. Center normalization
    # makes the spatial shape insensitive to the overall contrast.
    x=torch.stack([v.image[1,:-40:8] for v in views[:48]])
    center=x[:,:,:-40:8].float()
    step=(x[:,:,1:-39:8].float()-center).abs()
    wide=(x[:,:,2:-38:8].float()-center).abs()
    rms=step.square().mean((1,2)).sqrt().mean()
    hi,lo=step.mean(),wide.mean()
    # Locate nearest angular support. Use a longitudinal adjustment to
    # favor camera motion that leaves surface detail at a similar position.
    eye=bases[:,12:15]*(1.1/radius)
    axis=bases[:,8:11]
    off=eye[None,:,:]-eye[:,None,:]
    turn=axis[None,:,:]-axis[:,None,:]
    lateral=(off*off).sum(2)
    rotation=(turn*turn).sum(2)
    angle=(off*axis[:,None,:]).sum(2)
    cost=lateral+.255*.255*rotation+.255*(off*turn).sum(2)-.45*angle.square()
    cost.fill_diagonal_(1.e6)
    support=lateral.gather(1,cost.argmin(1,keepdim=True)).sqrt().mean()
    angular=rotation.gather(1,cost.argmin(1,keepdim=True)).sqrt().mean()
    return torch.stack([hi/(rms+1.e-6),hi/(lo+1.e-6),support,angular]).tolist()


def quantized(engine):
    import torch
    from native import addr, lib
    xyz = torch.empty((3, engine.n), device="cuda")
    attr = torch.empty((12, engine.n), device="cuda", dtype=torch.float16)
    codes = torch.empty((21, engine.n), device="cuda", dtype=torch.int8)
    lib.encodeSmallCUDA.restype = None
    lib.encodeSmallCUDA(engine.ptrs, engine.n, addr(xyz), addr(attr), addr(codes))
    return package({"xyz": xyz, "attributes": attr, "codes": codes}, counts={"xyz": 1})


def attach(result, engine, grid, mode):
    result["buffers"].update(grid=grid, bases=engine.bases, offsets=engine.offsets)
    result["metadata"].update(radius=float(engine.radius), slopes=int(mode),
                              revisits=engine.revisits, detail=engine.detail,
                              spectrum=engine.spectrum, visibility=engine.visibility,
                              bandwidth=engine.bandwidth, color_shift=engine.color_shift)
    return result



def fit(ctx):
    library()
    engine=training(ctx,expand=False,collect=False)
    # Fit the angular correction against the same projection, depth
    # ordering and filter kernel as the delivered model.
    views=ctx.views
    h,w=views[0].image.shape[-2:]
    rows,cols=(h+3)//4,(w+3)//4
    engine.radius=ctx.pc.spatial_lr_scale
    engine.offsets=ctx.offsets
    def basis(cam):
        p=cam.pose
        return [*p[:3],p[15]*.25,*p[3:6],p[16]*.25,*p[6:9],w*.125,*p[12:15],h*.125]
    engine.bases=torch.tensor([basis(c) for c in engine.cameras],device='cuda')
    engine.spectrum=image_spectrum(views,engine.bases,engine.radius)
    engine.grid=torch.full((len(views),rows,cols,13),-128,device='cuda',dtype=torch.int8)
    # Use the individual sensor calibration here. The smoothed modes below
    # interpolate the calibration of an unseen camera at query time.
    # High-contrast views amplify phase errors in the dense residual.
    # Assign more of the correction to image resampling in those views.
    detail=max(0.,min(1.,(engine.detail-.022)/.020))
    engine.sample_shift=.021+.228*detail
    engine.source=((.968-engine.sample_shift)*engine.registration).contiguous()
    solve(ctx,engine,engine.strength,slopes,ctx.deadline-.12)
    from projected import neighbor_weights,record_motion
    # Estimate pose-conditioned sensor modes by leave-one-out regression.
    frames=torch.stack([v.matrix.T.contiguous() for v in views])
    frames[:,3,:3]=torch.stack([v.center for v in views])
    frames[:,:,3]=torch.tensor([(.5/v.tanx,.5/v.tany,1./(engine.radius**2),1.) for v in views],device='cuda')
    engine.poses=torch.cat((frames,frames.new_zeros(len(views),7,4)),dim=1)
    engine.kernel=neighbor_weights(engine.poses)
    record_motion(engine,engine.registration)
    result=attach(quantized(engine),engine,engine.grid,slopes)
    result['buffers'].update(alignment=engine.poses,flow=engine.flow.half(),source=engine.source.half())
    return encode(result)

def decoded_rows(pkg):
    import torch
    import ctypes as ct
    from rsi_renderer import library
    if "splats" in pkg.buffers:
        return package({"splats": pkg.buffers["splats"]}, counts="splats")
    if "xyz" in pkg.buffers:
        attr = pkg.buffers["attributes"].float()
        g = torch.cat((pkg.buffers["xyz"], attr[:11]), dim=0)
        h = (pkg.buffers["codes"].float() * (attr[11] * (1/127))).half()
    else:
        g, h = pkg.buffers["geometry"], pkg.buffers["sh"]
    n = g.size(1)
    rest = torch.empty((45, n), device="cuda", dtype=torch.float32)
    decode = library().decodeSHCUDA
    decode.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    decode.restype = None
    decode(torch.cuda.current_stream().cuda_stream, n, h.data_ptr(), rest.data_ptr())
    rows = torch.cat((g[:3], torch.zeros_like(g[:3]), g[11:14], rest,
                      g[3:11]), dim=0).T.contiguous()
    return package({"splats": rows}, counts="splats")


def prepare(pkg):
    import torch
    from rsi_package import legacy_model
    import rsi_renderer
    model = legacy_model(decoded_rows(pkg)["buffers"]["splats"])
    return rsi_renderer.prepare(model, None, torch.zeros(3, device="cuda"), 0.5, pkg)
