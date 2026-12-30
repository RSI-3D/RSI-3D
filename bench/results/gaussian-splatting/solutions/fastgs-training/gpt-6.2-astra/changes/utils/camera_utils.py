#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from scene.cameras import Camera
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import torch
from PIL import Image
from utils.graphics_utils import fov2focal

WARNED = False

def _image_size(args, cam_info, resolution_scale):
    orig_w, orig_h = cam_info.image.size

    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))

    return resolution


def _read_image(args, cam_info, resolution_scale):
    resolution = _image_size(args, cam_info, resolution_scale)
    # Reopen file-backed images to release each full-resolution decode promptly.
    if getattr(cam_info.image, "filename", None):
        with Image.open(cam_info.image.filename) as im:
            resized = im.resize(resolution)
    else:
        resized = cam_info.image.resize(resolution)
    pixels = np.array(resized)
    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    return torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))


def loadCam(args, id, cam_info, resolution_scale, pixels=None):
    if pixels is None:
        pixels = _read_image(args, cam_info, resolution_scale)
    gt_image = pixels[:3]
    loaded_mask = pixels[3:4].float().div_(255.0) if pixels.shape[0] == 4 else None

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, 
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    if not cam_infos:
        return []
    # Decode in first-epoch order while the GPU initializes and fits earlier views.
    size=len(cam_infos)
    world=np.zeros((size,4,4),dtype=np.float32)
    world[:,:3,:3]=np.stack([info.R for info in cam_infos])
    world[:,3,:3]=np.stack([info.T for info in cam_infos])
    world[:,3,3]=1.
    centers=-np.einsum("nij,nj->ni",world[:,:3,:3],world[:,3,:3])
    projection=np.zeros_like(world)
    projection[:,0,0]=1./np.tan(.5*np.array([info.FovX for info in cam_infos]))
    projection[:,1,1]=1./np.tan(.5*np.array([info.FovY for info in cam_infos]))
    projection[:,2,2]=100./99.99
    projection[:,2,3]=1.
    projection[:,3,2]=-1./99.99
    world=torch.from_numpy(world).cuda()
    projection=torch.from_numpy(projection).cuda()
    combined=torch.bmm(world,projection)
    centers=torch.from_numpy(centers).cuda()
    cameras = [
        Camera(colmap_id=info.uid, R=info.R, T=info.T, FoVx=info.FovX, FoVy=info.FovY,
               image=None, gt_alpha_mask=None, image_name=info.image_name, uid=index,
               data_device=args.data_device, dimensions=_image_size(args, info, resolution_scale),
               transforms=(world[index],projection[index],combined[index],centers[index]))
        for index, info in enumerate(cam_infos)
    ]
    for cam,info in zip(cameras,cam_infos):
        cam.tracked_ids=getattr(info,"tracked_ids",None)
    sampler = TrainingViews(cameras)
    sequence = [sampler.next() for _ in cameras]
    sampler.epoch = sequence[::-1]
    cameras[0]._first_sampler = sampler
    pool = ThreadPoolExecutor(max_workers=min(16, len(cameras)))
    for cam in sequence:
        cam._pixel_future = pool.submit(_read_image, args, cam_infos[cam.uid], resolution_scale)
    pool.shutdown(wait=False)
    return cameras

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry


def interlaced_view(camera, phase):
    """Render one phase of a two-pixel lattice in the original camera."""
    import math
    from types import SimpleNamespace
    if not hasattr(camera, "_interlaced"):
        camera._interlaced = {}
    if phase in camera._interlaced:
        return camera._interlaced[phase]
    px, py = phase % 2, phase // 2
    pixels = camera.original_image[:, py::2, px::2].contiguous()
    _, height, width = pixels.shape
    rx = camera.image_width / (2 * width)
    ry = camera.image_height / (2 * height)
    dx = (camera.image_width + 1 - 2 * px - 2 * width) / (2 * width)
    dy = (camera.image_height + 1 - 2 * py - 2 * height) / (2 * height)
    projection = camera.full_proj_transform.clone().contiguous()
    projection[:, 0] = rx * projection[:, 0] + dx * projection[:, 3]
    projection[:, 1] = ry * projection[:, 1] + dy * projection[:, 3]
    view = SimpleNamespace(
        original_image=pixels, image_width=width, image_height=height,
        FoVx=2 * math.atan(math.tan(camera.FoVx / 2) / rx),
        FoVy=2 * math.atan(math.tan(camera.FoVy / 2) / ry),
        world_view_transform=camera.world_view_transform, full_proj_transform=projection,
        camera_center=camera.camera_center, pixel_variance=0.075)
    camera._interlaced[phase] = view
    return view

class TrainingViews:
    """Balanced pose strata for multi-view gradient accumulation."""
    def __init__(self, cameras):
        import random
        self.random = random
        self.cameras = cameras
        centers = np.stack([-cam.R @ cam.T for cam in cameras])
        centers = centers - centers.mean(axis=0)
        centers /= max(1e-7, np.sqrt(np.mean(centers ** 2)))
        axes = np.stack([cam.R[:, 2] for cam in cameras])
        poses = np.concatenate([centers, 1.5 * axes], axis=1)
        groups = [np.arange(len(cameras))]
        for depth in range(4):
            if min(map(len, groups)) < 2:
                break
            children = []
            for ids in groups:
                dim = np.argmax(poses[ids].var(axis=0))
                order = ids[np.argsort(poses[ids, dim], kind="stable")]
                half = len(order) // 2
                children.extend((order[:half], order[half:]))
            groups = children
        self.groups = [[self.cameras[i] for i in group] for group in groups]
        self.epoch = []

    def next(self):
        if not self.epoch:
            groups = [group.copy() for group in self.groups]
            for group in groups:
                self.random.shuffle(group)
            for row in range(max(map(len, groups))):
                batch = [group[row] for group in groups if row < len(group)]
                self.random.shuffle(batch)
                self.epoch.extend(batch)
        return self.epoch.pop()


def mip_view(camera):
    """Average each two-by-two pixel footprint at its optical center."""
    import math
    from types import SimpleNamespace
    if hasattr(camera,"_mipmap"): return camera._mipmap
    full=camera.original_image
    pixels=torch.nn.functional.avg_pool2d(full[None],2,2)[0].contiguous()
    _,h,w=pixels.shape
    rx=camera.image_width/(2*w)
    ry=camera.image_height/(2*h)
    projection=camera.full_proj_transform.clone().contiguous()
    projection[:,0]=rx*projection[:,0]+(rx-1.)*projection[:,3]
    projection[:,1]=ry*projection[:,1]+(ry-1.)*projection[:,3]
    camera._mipmap=SimpleNamespace(original_image=pixels,image_width=w,image_height=h,
        FoVx=2*math.atan(math.tan(camera.FoVx/2)/rx),FoVy=2*math.atan(math.tan(camera.FoVy/2)/ry),
        world_view_transform=camera.world_view_transform,full_proj_transform=projection,camera_center=camera.camera_center,
        pixel_variance=.1375)
    return camera._mipmap
