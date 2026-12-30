import torch
from PIL import ImageFilter
from gaussian_renderer import render_fastgs
from .loss_utils import l1_loss
from fused_ssim import fused_ssim as fast_ssim
import torchvision.transforms as transforms
import random
from fastgs_opt import is_available as _fast_avail, fused_score_loss as _fast_score_loss, accum_metric_cached as _fast_accum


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

def compute_photometric_loss(viewpoint_cam, image):
    gt_image = viewpoint_cam.original_image
    if not gt_image.is_cuda:
        gt_image = gt_image.cuda()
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
    full_metric_counts = None
    full_metric_score = None
    use_fast = (
        _fast_avail()
        and gaussians.sh_soa
        and gaussians._features_rest.ndim == 2
        and not pipe.compute_cov3D_python
        and not pipe.convert_SHs_python
        and not pipe.debug
    )
    P = gaussians.get_xyz.shape[0]

    for view in range(len(camlist)):
        my_viewpoint_cam = camlist[view]
        render_image = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult)["render"]
        gt_image = my_viewpoint_cam.original_image
        if not gt_image.is_cuda:
            gt_image = gt_image.cuda()

        if use_fast:
            sums, l1_pix = _fast_score_loss(render_image, gt_image)
            inv_n = 1.0 / float(3 * l1_pix.numel())
            photometric_loss = 0.8 * (sums[0] * inv_n) + 0.2 * (1.0 - sums[1] * inv_n)
            mn_l = torch.min(l1_pix)
            metric_map = ((l1_pix - mn_l) > (args.loss_thresh * (torch.max(l1_pix) - mn_l))).int()
            accum_loss_counts = _fast_accum(metric_map.view(-1), P)
        else:
            Ll1 = l1_loss(render_image, gt_image)
            photometric_loss = (1.0 - 0.2) * Ll1 + 0.2 * (1.0 - fast_ssim(render_image.unsqueeze(0), gt_image.unsqueeze(0), train=False))
            l1_loss_norm = get_loss(render_image, gt_image)
            metric_map = (l1_loss_norm > args.loss_thresh).int()
            render_pkg = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult, get_flag = True, metric_map = metric_map)
            accum_loss_counts = render_pkg["accum_metric_counts"]

        if DENSIFY:
            if full_metric_counts is None:
                full_metric_counts = accum_loss_counts.clone()
            else:
                full_metric_counts.add_(accum_loss_counts)

        if full_metric_score is None:
            full_metric_score = accum_loss_counts.float().mul_(photometric_loss)
        else:
            full_metric_score.add_(accum_loss_counts, alpha=photometric_loss)

    mn = torch.min(full_metric_score)
    pruning_score = (full_metric_score - mn) / (torch.max(full_metric_score) - mn)
    
    if DENSIFY:
        importance_score = torch.div(full_metric_counts, len(camlist), rounding_mode='floor')
    else:
        importance_score = None
    return importance_score, pruning_score
