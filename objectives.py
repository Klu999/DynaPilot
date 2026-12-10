"""Candidate trajectory evaluation metrics."""
import numpy as np
import torch
from dynapilot_model import interpolate_trajectory_at_time, trajectory_time_anchors


def candidate_labels(trajectories, gt):
    # Exact interpolation at endpoints; time-weighted trapezoid ADE on the
    # physical trajectory knots, with an interpolated endpoint at 6 seconds.
    fde = torch.stack([torch.linalg.vector_norm(
        interpolate_trajectory_at_time(trajectories, t)
        - interpolate_trajectory_at_time(gt[..., :2], t)[:, None], dim=-1)
        for t in (1., 3., 6.)], -1)
    times = trajectory_time_anchors(trajectories.size(-2)).tolist()
    times = [t for t in times if t < 6.] + [6.]
    distances = torch.stack([torch.linalg.vector_norm(
        interpolate_trajectory_at_time(trajectories, t)
        - interpolate_trajectory_at_time(gt[..., :2], t)[:, None], dim=-1)
        for t in times], -1)
    dt = trajectories.new_tensor(np.diff(times))
    ade = ((distances[..., 1:] + distances[..., :-1]) * .5 * dt).sum(-1) / 6.
    return fde, ade
