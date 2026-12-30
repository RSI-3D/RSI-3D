import ctypes as ct
import math
import numpy as np
import torch
from pathlib import Path

class Camera(ct.Structure):
    _fields_=[("rgb",ct.c_void_p),("rotation",ct.c_float*9),("translation",ct.c_float*3),
              ("fx",ct.c_float),("fy",ct.c_float),("width",ct.c_int),("height",ct.c_int)]

class Neighbors(ct.Structure):
    _fields_=[("cameras",Camera*3),("count",ct.c_int)]

path=Path(__file__).resolve().parents[1]/"kernels"/"photometric.so"
lib=ct.CDLL(str(path)) if path.is_file() else None
if lib:
    lib.stereo_match.argtypes=([ct.c_int]*3+[ct.c_float]*2+[ct.c_void_p]*6+
                               [ct.POINTER(Neighbors),ct.c_void_p,ct.c_void_p])
    lib.stereo_match.restype=None

def match(view,neighbors,u,v,base,anchor,slope,fx,fy):
    group=Neighbors()
    group.count=len(neighbors)
    sources=[]
    for i,cam in enumerate(neighbors):
        rotation=view.R.T@cam.R
        translation=(-view.R@view.T)@cam.R+cam.T
        rgb=cam.original_image.cuda().contiguous()
        sources.append(rgb)
        group.cameras[i]=Camera(rgb.data_ptr(),(ct.c_float*9)(*rotation.ravel()),(ct.c_float*3)(*translation),
                     cam.image_width/(2*math.tan(cam.FoVx/2)),cam.image_height/(2*math.tan(cam.FoVy/2)),
                     cam.image_width,cam.image_height)
    rgb=view.original_image.cuda().contiguous()
    output=torch.empty_like(base)
    lib.stereo_match(len(u),view.image_width,view.image_height,fx,fy,rgb.data_ptr(),u.data_ptr(),v.data_ptr(),
                     base.data_ptr(),anchor.data_ptr(),slope.data_ptr(),group,output.data_ptr(),
                     torch.cuda.current_stream().cuda_stream)
    return output
