"""Seed fine surface details with local stereo matches between training views."""
import math
import numpy as np
import torch
import torch.nn.functional as F

from gaussian_renderer import render_fastgs
from utils.sh_utils import RGB2SH
from utils import stereo_match
from utils.camera_utils import TrainingViews


def _neighbors(cameras):
    centers = np.stack([-cam.R @ cam.T for cam in cameras])
    forward = np.stack([cam.R[:, 2] for cam in cameras])
    spread = max(1.e-8, np.linalg.norm(centers - centers.mean(0), axis=1).mean())
    distances = np.linalg.norm(centers[:, None] - centers[None], axis=2) / spread
    distances += 1.5 * (1.0 - np.clip(forward @ forward.T, -1., 1.))
    np.fill_diagonal(distances, np.inf)
    result = {}
    for index, cam in enumerate(cameras):
        order = np.argsort(distances[index])[:-1]
        where = np.unique(np.minimum([1, 4, 8], len(order) - 1))
        result[cam.uid] = [cameras[order[k]] for k in where]
    return result


def _focal(view):
    return (view.image_width / (2 * math.tan(view.FoVx / 2)),
            view.image_height / (2 * math.tan(view.FoVy / 2)))


def _stereo_seeds(view, neighbors, model, pipe, background, mult, n, track_depth=None):
    gt = view.original_image.cuda()
    height, width = gt.shape[-2:]
    if min(width, height) < 12:
        return None
    matrix = view.world_view_transform
    z = (model.get_xyz @ matrix[:3, 2] + matrix[3, 2]).clamp_min(0.2)
    inv = z.reciprocal()
    attributes = torch.stack((torch.ones_like(z), inv, inv.square()), dim=1)
    black = torch.zeros_like(background)
    moments = render_fastgs(view, model, pipe, black, mult, override_color=attributes,
                            indexed_visibility=False)["render"]
    render = render_fastgs(view, model, pipe, background, mult, indexed_visibility=False)["render"]
    # Use a translated sparse grid to distribute proposals across the image.
    y0, x0 = np.random.randint(3, 7, size=2)
    sy, sx = slice(y0, height-3, 4), slice(x0, width-3, 4)
    alpha, mz, zz = moments[:, sy, sx]
    inverse_depth = mz / alpha.clamp_min(1.e-6)
    variance = (zz / alpha.clamp_min(1.e-6) - inverse_depth.square()).clamp_min(0.)
    valid = (alpha > 0.35) & (inverse_depth > 0) & (variance < 0.08 * inverse_depth.square())
    residual = (gt[:, sy, sx] - render[:, sy, sx]).abs().mean(0)
    contrast = (gt[:, y0:height-3:4, x0+1:width-2:4] - gt[:, sy, sx]).abs().mean(0)
    weights = (residual + 0.5 * contrast).clamp_min(1.e-5)
    if track_depth is None:
        weights = weights * valid
    candidates = (weights.flatten() > 0).nonzero().flatten()
    if candidates.numel() == 0:
        return None
    k = min(n, candidates.numel())
    ids = candidates[torch.multinomial(weights.flatten()[candidates], k, replacement=False)]
    u = x0 + 4 * (ids % weights.shape[1])
    v = y0 + 4 * (ids // weights.shape[1])
    reliable = valid.flatten()[ids]
    rendered_depth = inverse_depth.flatten()[ids].clamp_min(1.e-6).reciprocal()
    prior = None
    prior_slope = gt.new_zeros((len(u),2))
    if track_depth is not None:
        estimate = track_depth.interpolate(view, u.cpu().numpy(), v.cpu().numpy())
        if estimate is not None:
            prior = torch.as_tensor(estimate[0], device=gt.device)
            prior_slope = torch.as_tensor(estimate[1], device=gt.device)
    if prior is None:
        prior = torch.zeros_like(rendered_depth)
    keep = (reliable | (prior > 0)).nonzero().flatten()
    if not keep.numel():
        return None
    u, v = u[keep], v[keep]
    base_depth = torch.where(reliable[keep], rendered_depth[keep], prior[keep])
    anchor_depth = torch.where(prior[keep] > 0, prior[keep], base_depth)
    k = len(u)
    fx, fy = _focal(view)
    if stereo_match.lib and len(neighbors) <= 3:
        matched = stereo_match.match(view,neighbors,u,v,base_depth,prior[keep],prior_slope[keep],fx,fy)
        selected = (matched > 0).nonzero().flatten()
        if not selected.numel():
            return None
        depth = .998*matched[selected]
        rays = torch.stack(((u-(width-1)*.5)/fx,(v-(height-1)*.5)/fy,torch.ones_like(u)),1)
        rays = (rays @ matrix[:3,:3].T)[:,None,:]
    else:
        offset = gt.new_tensor([[0,0],[2,0],[-2,0],[0,2],[0,-2]], dtype=torch.long)
        px, py = u[:,None]+offset[:,0], v[:,None]+offset[:,1]
        reference = gt[:, py, px].permute(1, 2, 0)
        rays = torch.stack(((px-(width-1)*0.5)/fx, (py-(height-1)*0.5)/fy,
                            torch.ones_like(px)), dim=-1) @ matrix[:3,:3].T
        factors = gt.new_tensor([0.91,0.955,0.98,1.,1.02,1.045,1.09])
        depths = base_depth[:,None] * factors[None]
        if track_depth is not None:
            depths = torch.cat((depths, anchor_depth[:,None]*factors[None,1:6]), dim=1)
        hypotheses = depths.shape[1]
        points = view.camera_center + depths[:,:,None,None] * rays[:,None]
        costs = []
        for other in neighbors:
            h, w = other.image_height, other.image_width
            ofx, ofy = _focal(other)
            transform = other.world_view_transform
            projected = points @ transform[:3,:3] + transform[3,:3]
            depth = projected[..., 2]
            xy = projected[..., :2] / depth.clamp_min(1.e-6)[...,None]
            xy = xy * gt.new_tensor([2*ofx/w, 2*ofy/h])
            samples = F.grid_sample(other.original_image.cuda()[None], xy.reshape(1,k*hypotheses,-1,2),
                                    mode="bilinear", padding_mode="border", align_corners=False)
            samples = samples.reshape(3,k,hypotheses,-1).permute(1,2,3,0)
            error = (samples - reference[:,None]).abs().mean(dim=(2,3))
            visible = (depth[:,:,0] > 0.2) & (xy.abs().amax(dim=(2,3)) < 0.995)
            costs.append(torch.where(visible, error, 1.))
        cost = torch.stack(costs).topk(2, dim=0, largest=False).values.mean(0)
        best = (cost + 0.02 * (depths / base_depth[:,None] - 1).abs().clamp_max(0.5)).argmin(1, keepdim=True)
        accepted = cost.gather(1,best).squeeze(1) < 0.085
        selected = accepted.nonzero().flatten()
        if selected.numel() == 0:
            return None
        depth = depths.gather(1,best).flatten()[selected] * 0.998
    xyz = view.camera_center + depth[:,None] * rays[selected,0]
    color = gt[:,v[selected],u[selected]].T.contiguous()
    radius = (1.5 * depth / math.sqrt(fx*fy)).clamp_min(1.e-7)
    ref_x, ref_y = u[selected], v[selected]
    inv_map = moments[1] / moments[0].clamp_min(1.e-6)
    slope = torch.stack(((inv_map[ref_y,ref_x+2]-inv_map[ref_y,ref_x-2])*.25,
                         (inv_map[ref_y+2,ref_x]-inv_map[ref_y-2,ref_x])*.25), dim=1)
    anchored = (prior[keep][selected] > 0) & ((depth / anchor_depth[selected] - 1.0).abs() < .06)
    slope = torch.where(anchored[:,None], prior_slope[keep][selected], slope)
    inv = depth.reciprocal()
    nc = torch.stack((slope[:,0]*fx, slope[:,1]*fy,
                      inv-slope[:,0]*(ref_x-(width-1)*.5)-slope[:,1]*(ref_y-(height-1)*.5)),dim=1)
    normal = F.normalize(nc @ matrix[:3,:3].T, dim=1)
    ray = F.normalize(rays[selected,0], dim=1)
    cosine = (normal*ray).sum(1)
    steady = torch.isfinite(cosine) & (cosine > .32)
    normal = torch.where(steady[:,None], normal, matrix[:3,2])
    cosine = torch.where(steady, cosine, 1.)
    tangent = torch.cross(normal, ray, dim=1)
    right = matrix[:3,0] - normal*(normal*matrix[:3,0]).sum(1,keepdim=True)
    tangent = F.normalize(torch.where(tangent.square().sum(1,keepdim=True)>.01,tangent,right),dim=1)
    bitangent = torch.cross(normal,tangent,dim=1)
    basis = torch.stack((tangent,bitangent,normal),dim=2)
    a,b,c = basis[:,0].unbind(1)
    d,e,f = basis[:,1].unbind(1)
    g,h,i = basis[:,2].unbind(1)
    diagonal = torch.stack((1+a+e+i,1+a-e-i,1-a+e-i,1-a-e+i),dim=1).clamp_min(0)
    candidates = torch.stack((torch.stack((diagonal[:,0],h-f,c-g,d-b),1),
                              torch.stack((h-f,diagonal[:,1],b+d,c+g),1),
                              torch.stack((c-g,b+d,diagonal[:,2],f+h),1),
                              torch.stack((d-b,c+g,f+h,diagonal[:,3]),1)),1)
    quaternion = F.normalize(candidates[torch.arange(len(depth),device=gt.device),diagonal.argmax(1)],dim=1)
    scale = torch.stack((radius, radius/cosine.clamp_min(.42), .30*radius), dim=1).log()
    return xyz, color, scale, quaternion


@torch.no_grad()
def add_stereo_points(scene, views, model, pipe, background, mult, source=None):
    cameras = scene.getTrainCameras()
    if len(cameras) < 4:
        return
    if not hasattr(scene, "_stereo_neighbors"):
        scene._stereo_neighbors = _neighbors(cameras)
    if source is not None and not hasattr(scene, "_track_depth"):
        from utils.track_depth import TrackDepth
        scene._track_depth = TrackDepth(source, cameras)
    if not hasattr(scene, "_stereo_sampler"):
        scene._stereo_sampler = TrainingViews(cameras)
    views = [scene._stereo_sampler.next() for _ in range(min(12,len(cameras)))]
    count = min(6800, max(800, int(0.45 * len(model.get_xyz) / len(views))))
    additions = []
    for view in views:
        points = _stereo_seeds(view, scene._stereo_neighbors[view.uid], model, pipe, background, mult, count, getattr(scene, "_track_depth", None))
        if points is not None:
            additions.append(points)
    if not additions:
        return
    xyz, colors, scale, rotation = [torch.cat(parts) for parts in zip(*additions)]
    f_dc = RGB2SH(colors)[:,None,:]
    f_rest = xyz.new_zeros((len(xyz), model._features_rest.shape[1], 3))
    opacity = xyz.new_full((len(xyz),1), math.log(0.25/0.75))
    model.densification_postfix(xyz, f_dc, f_rest, opacity, scale, rotation, None)
