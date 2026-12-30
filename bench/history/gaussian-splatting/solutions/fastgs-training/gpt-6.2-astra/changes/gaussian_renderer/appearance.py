import torch

from gaussian_renderer import native, render_fastgs


@torch.no_grad()
def refit_appearance(model, cameras, pipe, background, mult, sweeps=5):
    if not native.library or model.active_sh_degree < 2 or pipe.compute_cov3D_python or pipe.convert_SHs_python:
        return
    n = len(model.get_xyz)
    split=sweeps>=3 and len(cameras)>1
    normal=model.get_xyz.new_zeros((45,n))
    first=None
    rhs=model.get_xyz.new_empty((27,n))
    for sweep in range(sweeps):
        rhs.zero_()
        half=split and sweep<2
        selected=cameras[sweep::2] if half else cameras
        if split and sweep==1:
            first=normal
            normal=torch.zeros_like(first)
        if split and sweep==2:
            normal.add_(first)
            first=None
        accumulate=half or (not split and sweep==0)
        detail=.055 if sweeps>1 and sweep>=2 else 0.
        for camera in selected:
            render_fastgs(camera,model,pipe,background,mult,indexed_visibility=False,
                          appearance=(normal if accumulate else None,rhs,detail))
        step=.85 if sweep<2 else 1.0
        native.library.appearance_solve(n,model.get_features_rest.shape[1],normal.data_ptr(),rhs.data_ptr(),
            model.get_features_dc.data_ptr(),model.get_features_rest.data_ptr(),step,.12)
    return normal[0].clone()/max(1,len(selected))
