import math
import torch
from gaussian_renderer import render_fastgs
from .loss_utils import l1_loss
from fused_ssim import fused_ssim as fast_ssim
from utils import fastgs_ext
import random


def sampling_cameras(my_viewpoint_stack):
    ''' Randomly sample a given number of cameras from the viewpoint stack'''

    num_cams = 10
    camlist = []
    for _ in range(num_cams):
        loc = random.randint(0, len(my_viewpoint_stack) - 1)
        camlist.append(my_viewpoint_stack.pop(loc))
    
    return camlist

def get_loss(reconstructed_image, original_image):
    l1_loss = torch.mean(torch.abs(reconstructed_image - original_image), 0).detach()
    l1_loss_norm = (l1_loss - torch.min(l1_loss)) / (torch.max(l1_loss) - torch.min(l1_loss))

    return l1_loss_norm

def compute_photometric_loss(viewpoint_cam, image, gt_image=None):
    if gt_image is None:
        gt_image = viewpoint_cam.original_image
    Ll1 = l1_loss(image, gt_image)
    loss = (1.0 - 0.2) * Ll1 + 0.2 * (1.0 - fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0), train=False))
    return loss

def normalize(config_value, value_tensor):
    multiplier = config_value
    value_tensor[value_tensor.isnan()] = 0

    valid_indices = (value_tensor > 0)
    valid_value = value_tensor[valid_indices].to(torch.float32)

    ret_value = torch.zeros_like(value_tensor, dtype=torch.float32)
    ret_value[valid_indices] = multiplier * (valid_value / torch.median(valid_value))

    return ret_value

def compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, args, DENSIFY = False):
    """Single-pass CUDA multi-view consistency scoring for FastGS densification and pruning."""
    P = gaussians._xyz.shape[0]
    full_metric_counts = torch.zeros((P,), dtype=torch.int32, device="cuda") if DENSIFY else None
    full_metric_score = torch.zeros((P,), dtype=torch.float32, device="cuda")
    accum_counts = torch.zeros((P,), dtype=torch.int32, device="cuda")

    xyz = gaussians._xyz.data
    dc = gaussians._features_dc.data
    shs = gaussians._features_rest.data
    opa = gaussians._opacity.data
    scl = gaussians._scaling.data
    rot = gaussians._rotation.data
    sh_deg = gaussians.active_sh_degree
    mult = float(args.mult)
    loss_thresh = float(args.loss_thresh)

    bg_nonzero = bool(bg.abs().sum().item() > 0.0)
    for my_viewpoint_cam in camlist:
        accum_counts.zero_()
        gt_image = my_viewpoint_cam.original_image
        tanfovx = getattr(my_viewpoint_cam, "tanfovx", None)
        if tanfovx is None:
            tanfovx = math.tan(my_viewpoint_cam.FoVx * 0.5)
        tanfovy = getattr(my_viewpoint_cam, "tanfovy", None)
        if tanfovy is None:
            tanfovy = math.tan(my_viewpoint_cam.FoVy * 0.5)
        photometric_loss = fastgs_ext.single_pass_metric_score(
            bg, int(my_viewpoint_cam.image_width), int(my_viewpoint_cam.image_height),
            xyz, dc, shs, opa, scl, 1.0, rot,
            my_viewpoint_cam.world_view_transform, my_viewpoint_cam.full_proj_transform, my_viewpoint_cam.camera_center,
            sh_deg, mult, tanfovx, tanfovy, gt_image, loss_thresh, accum_counts,
            bg_nonzero=bg_nonzero,
        )
        if DENSIFY:
            full_metric_counts.add_(accum_counts)
        full_metric_score.add_(accum_counts, alpha=photometric_loss)

    mn = torch.min(full_metric_score)
    mx = torch.max(full_metric_score)
    pruning_score = (full_metric_score - mn) / (mx - mn)

    if DENSIFY:
        importance_score = torch.div(full_metric_counts, len(camlist), rounding_mode='floor')
    else:
        importance_score = None
    return importance_score, pruning_score
