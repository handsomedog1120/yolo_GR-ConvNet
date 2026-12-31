import numpy as np
from skimage.filters import gaussian


def post_process_output(q_img, cos_img, sin_img, width_img):
    """
    Post-process the raw output of the network, convert to numpy arrays, apply filtering.

    Fixes two critical angle bugs in the original implementation:
      1. Smooths (cos 2*theta, sin 2*theta) BEFORE atan2 instead of blurring ang_img
         after atan2, eliminating the +-90 deg branch-cut discontinuity that pulled
         vertical grasps toward 0 deg.
      2. Weights cos/sin smoothing by grasp quality so background pixels (trained with
         ang=0 -> cos=1, sin=0) do not bleed a 0-deg horizontal bias into small objects.
      3. Scales width by output_size / 2 (112 for 224x224, 150 for 300x300) to match
         GraspDatasetBase training normalization.

    :param q_img: Q output of network (as torch Tensors)
    :param cos_img: cos(2*theta) output of network
    :param sin_img: sin(2*theta) output of network
    :param width_img: Width output of network
    :return: Filtered Q output, Filtered Angle output, Filtered Width output
    """
    q_raw = q_img.detach().cpu().numpy().squeeze()
    cos_raw = cos_img.detach().cpu().numpy().squeeze()
    sin_raw = sin_img.detach().cpu().numpy().squeeze()
    width_scale = 0.5 * float(q_raw.shape[-1]) if q_raw.ndim >= 2 else 112.0
    width_raw = width_img.detach().cpu().numpy().squeeze() * width_scale

    q_out = gaussian(q_raw, 2.0, preserve_range=True)
    weights = np.clip(q_raw, 0.05, None)
    w_smooth = gaussian(weights, 2.0, preserve_range=True) + 1e-6
    cos_out = gaussian(cos_raw * weights, 2.0, preserve_range=True) / w_smooth
    sin_out = gaussian(sin_raw * weights, 2.0, preserve_range=True) / w_smooth
    ang_out = 0.5 * np.arctan2(sin_out, cos_out)
    width_out = gaussian(width_raw, 1.0, preserve_range=True)

    return q_out, ang_out, width_out
