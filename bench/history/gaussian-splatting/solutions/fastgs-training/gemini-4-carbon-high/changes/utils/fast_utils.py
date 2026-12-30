import torch
from gaussian_renderer import render_fastgs
from .loss_utils import l1_loss
from fused_ssim import fused_ssim as fast_ssim
from .cuda_ext import fastgs_ext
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

def compute_photometric_loss(viewpoint_cam, image):
    gt_image = viewpoint_cam.original_image.cuda()
    Ll1 = l1_loss(image, gt_image)
    loss = (1.0 - 0.2) * Ll1 + 0.2 * (1.0 - fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0)))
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
    """Compute multi-view consistency scores for Gaussians to guide densification.

    For each camera in `camlist` the function renders the scene and computes a
    photometric loss and a binary metric map of high-error pixels. It accumulates
    per-Gaussian counts of views that flagged the Gaussian and a weighted
    photometric score across views.

    Args:
        camlist (list): list of viewpoint camera objects to render from.
        gaussians: current Gaussian representation (model/state) used for rendering.
        pipe: rendering pipeline/context required by `render`.
        bg: background used for rendering.
        args: runtime config containing thresholds (e.g. `loss_thresh`).
        DENSIFY (bool): whether to compute and return the importance score
            used for densification. If False, only the pruning score is computed.

    Returns:
        importance_score (Tensor): per-Gaussian integer counts of how many views
            marked the Gaussian as high-error (floor-averaged across views).
            This output is only returned if `DENSIFY` is True.
        pruning_score (Tensor): normalized (0..1) per-Gaussian score used to
            prioritize densification (higher means worse reconstruction consistency).
    """

    full_metric_counts = None
    full_metric_score = None
    use_fast_ext = (
        not pipe.debug
        and not pipe.compute_cov3D_python
        and not pipe.convert_SHs_python
        and gaussians.opacity_activation is torch.sigmoid
    )
    max_sh_rest = (gaussians.max_sh_degree + 1) ** 2 - 1
    stream_ptr = torch.cuda.current_stream().cuda_stream if use_fast_ext else 0
    render_buf = None
    ssim_buf = None

    for view in range(len(camlist)):
        my_viewpoint_cam = camlist[view]
        if use_fast_ext:
            gt_image = my_viewpoint_cam.original_image
            H_v = my_viewpoint_cam.image_height
            W_v = my_viewpoint_cam.image_width
            if render_buf is None or render_buf.shape[1] != H_v or render_buf.shape[2] != W_v:
                render_buf = torch.empty((3, H_v, W_v), dtype=torch.float32, device=gt_image.device)
                ssim_buf = torch.empty((3, H_v, W_v), dtype=torch.float32, device=gt_image.device)
            render_image = fastgs_ext.render_infer(
                W_v,
                H_v,
                my_viewpoint_cam.tanfovx,
                my_viewpoint_cam.tanfovy,
                1.0,
                args.mult,
                gaussians.active_sh_degree,
                max_sh_rest,
                bg,
                my_viewpoint_cam.world_view_transform,
                my_viewpoint_cam.full_proj_transform,
                my_viewpoint_cam.camera_center,
                gaussians._xyz,
                gaussians._features_dc,
                gaussians._features_rest,
                gaussians._opacity,
                gaussians._scaling,
                gaussians._rotation,
                out_color=render_buf,
                stream_ptr=stream_ptr,
            )
            l1_map = torch.abs(render_image - gt_image).mean(0)
            Ll1 = l1_map.mean()
            ssim_val = fastgs_ext.fused_ssim_infer(render_image, gt_image, ssim_map=ssim_buf, stream_ptr=stream_ptr)
            photometric_loss = 0.8 * Ll1 + 0.2 * (1.0 - ssim_val)

            l1_min, l1_max = torch.aminmax(l1_map)
            thresh = l1_min + args.loss_thresh * (l1_max - l1_min)
            metric_map = (l1_map > thresh).to(torch.int32)
            accum_loss_counts = fastgs_ext.count_metric_cached(metric_map, gaussians._xyz.shape[0], stream_ptr=stream_ptr)
        else:
            render_image = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult)["render"]
            photometric_loss = compute_photometric_loss(my_viewpoint_cam, render_image)

            gt_image = my_viewpoint_cam.original_image.cuda()
            get_flag = True
            l1_loss_norm = get_loss(render_image, gt_image)
            
            metric_map = (l1_loss_norm > args.loss_thresh).int()

            render_pkg = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult, get_flag = get_flag, metric_map = metric_map)

            accum_loss_counts = render_pkg["accum_metric_counts"]

        if DENSIFY:
            if full_metric_counts is None:
                full_metric_counts = accum_loss_counts.clone()
            else:
                full_metric_counts += accum_loss_counts

        if full_metric_score is None:
            full_metric_score = photometric_loss * accum_loss_counts.clone()
        else:
            full_metric_score += photometric_loss * accum_loss_counts

    pruning_score = (full_metric_score - torch.min(full_metric_score)) / (torch.max(full_metric_score) - torch.min(full_metric_score))
    
    if DENSIFY:
        importance_score = torch.div(full_metric_counts, len(camlist), rounding_mode='floor')
    else:
        importance_score = None
    return importance_score, pruning_score
