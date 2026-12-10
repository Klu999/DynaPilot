"""Image-only planning with a fixed trust region around a frozen reference."""
import torch
from torch import nn
from dynapilot_model import interpolate_trajectory_at_time


def bounded_update(candidate, reference, radius3=1.5, radius6=3.):
    if radius3 <= 0 or radius6 <= 0:
        raise ValueError('Trust-region radii must be positive')
    delta = candidate - reference
    displacement3 = interpolate_trajectory_at_time(delta, 3.).norm(dim=-1)
    displacement6 = interpolate_trajectory_at_time(delta, 6.).norm(dim=-1)
    alpha = torch.minimum(torch.ones_like(displacement3), torch.minimum(
        radius3 / displacement3.clamp_min(1e-6), radius6 / displacement6.clamp_min(1e-6)))
    # One factor per trajectory preserves its temporal shape and origin.
    return reference + alpha[:, None, None] * delta, alpha


class ConservativePlanner(nn.Module):
    def __init__(self, primary, reference, radius3=1.5, radius6=3.):
        super().__init__()
        self.primary, self.reference = primary, reference
        self.radius3, self.radius6 = float(radius3), float(radius6)
        self.reference.requires_grad_(False).eval()

    @property
    def parent(self):return self.primary.parent

    @property
    def selector(self):return self.primary.selector

    @property
    def residual(self):return self.primary.residual

    @property
    def traj_head(self):return self.primary.traj_head

    def train(self, mode=True):
        super().train(mode)
        self.reference.eval()
        return self

    def forward(self, image, hidden=None, route_cmd=None, calib=None, **kwargs):
        with torch.no_grad():
            old = self.reference(image, hidden=hidden, route_cmd=route_cmd, calib=calib, **kwargs)
        new = self.primary(image, hidden=hidden, route_cmd=route_cmd, calib=calib, **kwargs)
        rows = torch.arange(len(image), device=image.device)
        old_index, new_index = old[0].argmax(1), new[0].argmax(1)
        old_path = old[-1]['v10_refined_trajectories'][rows, old_index]
        candidates = new[-1]['v10_refined_trajectories']
        selected, alpha = bounded_update(candidates[rows, new_index], old_path,
                                         self.radius3, self.radius6)
        candidates = candidates.clone()
        candidates[rows, new_index] = selected
        pred_mu = new[1].clone()
        pred_mu[..., :2] = candidates
        dynamics = dict(new[-1])
        dynamics['v10_refined_trajectories'] = candidates
        dynamics['trust_region_alpha'] = alpha
        dynamics['reference_selected_index'] = old_index
        dynamics['reference_selected_trajectory'] = old_path
        dynamics['raw_selected_trajectory'] = new[-1]['v10_refined_trajectories'][rows, new_index]
        return (new[0], pred_mu, *new[2:-1], dynamics)
