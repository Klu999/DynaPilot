import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import torch
from torch import nn

from utils_comma2k19.camera import img_from_device, denormalize, view_frame_from_device_frame
from cycler import cycler
matplotlib.rcParams['axes.prop_cycle'] = cycler('color',
    ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'])


def draw_trajectory_on_ax(ax: Axes, trajectories, confs, line_type='o-', transparent=True, xlim=(-30, 30), ylim=(0, 100)):
    '''
    ax: matplotlib.axes.Axes, the axis to draw trajectories on
    trajectories: List of numpy arrays of shape (num_points, 2 or 3)
    confs: List of numbers, 1 means gt
    '''


    max_conf = max([conf for conf in confs if conf != 1])

    for idx, (trajectory, conf) in enumerate(zip(trajectories, confs)):
        label = 'gt' if conf == 1 else 'pred%d (%.3f)' % (idx, conf)
        alpha = 1.0
        if transparent:
            alpha = 1.0 if conf == max_conf else np.clip(conf, 0.1, None)
        plot_args = dict(label=label, alpha=alpha, linewidth=2 if alpha == 1.0 else 1)
        if label == 'gt':
            plot_args['color'] = '#d62728'
        ax.plot(trajectory[:, 1],
                trajectory[:, 0],
                line_type, **plot_args)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend()

    return ax


T_ANCHORS = torch.tensor(
    [0.0, 0.00976562, 0.0390625, 0.08789062, 0.15625,
     0.24414062, 0.3515625, 0.47851562, 0.625, 0.79101562,
     0.9765625, 1.18164062, 1.40625, 1.65039062, 1.9140625,
     2.19726562, 2.5, 2.82226562, 3.1640625, 3.52539062,
     3.90625, 4.30664062, 4.7265625, 5.16601562, 5.625,
     6.10351562, 6.6015625, 7.11914062, 7.65625, 8.21289062,
     8.7890625, 9.38476562, 10.0],
    dtype=torch.float32,
)


def compute_planning_metrics(pred_cls, pred_trajectory, gt_trajectory, horizon_s=6.0, xy_only=True):
    """Compute standard multi-modal trajectory metrics.

    Args:
        pred_cls: (B, M) mode logits.
        pred_trajectory: (B, M, P, 2/3) predicted trajectories.
        gt_trajectory: (B, P, 2/3) ground-truth trajectory.

    Returns:
        Dict[str, Tensor]: batch-mean minADE/minFDE/top1ADE/top1FDE.
    """
    gt = gt_trajectory[:, None, :, :]
    pred = pred_trajectory
    if horizon_s is not None:
        horizon_mask = T_ANCHORS.to(device=gt_trajectory.device) <= float(horizon_s) + 1e-6
        pred = pred[:, :, horizon_mask, :]
        gt = gt[:, :, horizon_mask, :]
    if xy_only:
        pred = pred[..., :2]
        gt = gt[..., :2]
    point_l2 = torch.norm(pred - gt, dim=-1)
    ade_per_mode = point_l2.mean(dim=-1)
    fde_per_mode = point_l2[..., -1]

    minade = ade_per_mode.min(dim=1).values
    minfde = fde_per_mode.min(dim=1).values

    top1_idx = pred_cls.argmax(dim=-1)
    batch_idx = torch.arange(pred_cls.size(0), device=pred_cls.device)
    top1ade = ade_per_mode[batch_idx, top1_idx]
    top1fde = fde_per_mode[batch_idx, top1_idx]

    return {
        'minADE': minade.mean(),
        'minFDE': minfde.mean(),
        'top1ADE': top1ade.mean(),
        'top1FDE': top1fde.mean(),
    }


def get_val_metric(pred_cls, pred_trajectory, labels, namespace='val'):
    rtn_dict = dict()
    bs, M, num_pts, _ = pred_trajectory.shape


    pred_label = torch.argmax(pred_cls, -1)
    pred_trajectory_single = pred_trajectory[torch.tensor(range(bs), device=pred_cls.device), pred_label, ...]
    l2_dists = (pred_trajectory_single - labels).square()


    gt_trajectory_M = labels[:, None, ...].expand(-1, M, -1, -1)
    l2_distances = (pred_trajectory - gt_trajectory_M).square().sum(dim=(2, 3))
    best_match = torch.argmin(l2_distances, -1)
    rtn_dict.update({'l2_dist': l2_dists.mean(dim=(1, 2)), 'cls_acc': best_match == pred_label})


    distance_splits = ((0, 10), (10, 20), (20, 30), (30, 50), (50, 1000))
    AP_thresholds = (0.5, 1, 2)
    euclidean_distances = l2_dists.sum(-1).sqrt()
    x_distances = labels[..., 0]

    for min_dst, max_dst in distance_splits:
        points_mask = (x_distances >= min_dst) & (x_distances < max_dst)
        if points_mask.sum() == 0:
            continue
        rtn_dict.update({'eucliden_%d_%d' % (min_dst, max_dst): euclidean_distances[points_mask]})
        rtn_dict.update({'eucliden_x_%d_%d' % (min_dst, max_dst): l2_dists[..., 0][points_mask].sqrt()})
        rtn_dict.update({'eucliden_y_%d_%d' % (min_dst, max_dst): l2_dists[..., 1][points_mask].sqrt()})

        for AP_threshold in AP_thresholds:
            hit_mask = (euclidean_distances < AP_threshold) & points_mask
            rtn_dict.update({'AP_%d_%d_%s' % (min_dst, max_dst, AP_threshold): hit_mask[points_mask]})


    if namespace is not None:
        for k in list(rtn_dict.keys()):
            rtn_dict['%s/%s' % (namespace, k)] = rtn_dict.pop(k)
    return rtn_dict


def get_val_metric_keys(namespace='val'):
    rtn_dict = dict()
    rtn_dict.update({'l2_dist': [], 'cls_acc': []})


    distance_splits = ((0, 10), (10, 20), (20, 30), (30, 50), (50, 1000))
    AP_thresholds = (0.5, 1, 2)

    for min_dst, max_dst in distance_splits:
        rtn_dict.update({'eucliden_%d_%d' % (min_dst, max_dst): []})
        rtn_dict.update({'eucliden_x_%d_%d' % (min_dst, max_dst): []})
        rtn_dict.update({'eucliden_y_%d_%d' % (min_dst, max_dst): []})
        for AP_threshold in AP_thresholds:
            rtn_dict.update({'AP_%d_%d_%s' % (min_dst, max_dst, AP_threshold): []})


    if namespace is not None:
        for k in list(rtn_dict.keys()):
            rtn_dict['%s/%s' % (namespace, k)] = rtn_dict.pop(k)
    return rtn_dict


def generate_random_params_for_warp(img, random_rate=0.1):
    h, w = img.shape[:2]

    width_max = random_rate * w
    height_max = random_rate * h


    w_offsets = list(np.random.uniform(0, width_max) for _ in range(4))
    h_offsets = list(np.random.uniform(0, height_max) for _ in range(4))

    return w_offsets, h_offsets


def warp(img, w_offsets, h_offsets):
    h, w = img.shape[:2]

    original_corner_pts = np.array(
        (
            (w_offsets[0], h_offsets[0]),
            (w - w_offsets[1], h_offsets[1]),
            (w_offsets[2], h - h_offsets[2]),
            (w - w_offsets[3], h - h_offsets[3]),
        ), dtype=np.float32
    )

    target_corner_pts = np.array(
        (
            (0, 0),
            (w, 0),
            (0, h),
            (w, h),
        ), dtype=np.float32
    )

    transform_matrix = cv2.getPerspectiveTransform(original_corner_pts, target_corner_pts)

    transformed_image = cv2.warpPerspective(img, transform_matrix, (w, h))

    return transformed_image


def draw_path(device_path, img, width=1, height=1.2, fill_color=(128,0,255), line_color=(0,255,0)):

    device_path_l = device_path + np.array([0, 0, height])
    device_path_r = device_path + np.array([0, 0, height])
    device_path_l[:,1] -= width
    device_path_r[:,1] += width

    img_points_norm_l = img_from_device(device_path_l)
    img_points_norm_r = img_from_device(device_path_r)

    img_pts_l = denormalize(img_points_norm_l)
    img_pts_r = denormalize(img_points_norm_r)

    valid = np.logical_and(np.isfinite(img_pts_l).all(axis=1), np.isfinite(img_pts_r).all(axis=1))
    img_pts_l = img_pts_l[valid].astype(int)
    img_pts_r = img_pts_r[valid].astype(int)

    for i in range(1, len(img_pts_l)):
        u1,v1,u2,v2 = np.append(img_pts_l[i-1], img_pts_r[i-1])
        u3,v3,u4,v4 = np.append(img_pts_l[i], img_pts_r[i])
        pts = np.array([[u1,v1],[u2,v2],[u4,v4],[u3,v3]], np.int32).reshape((-1,1,2))
        if fill_color:
            cv2.fillPoly(img,[pts],fill_color)
        if line_color:
            cv2.polylines(img,[pts],True,line_color)
