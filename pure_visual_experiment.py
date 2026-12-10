"""Visual trajectory scoring and deployment wrapper."""
import torch
from torch import nn
from torch.nn import functional as F
from dynapilot_model import interpolate_trajectory_at_time


def candidate_geometry(trajectories):
    points = torch.stack([interpolate_trajectory_at_time(trajectories, t)
                          for t in (1., 2., 3., 4., 5., 6.)], -2)
    relative = points - points[:, :1]
    velocity = torch.diff(points, dim=-2, prepend=torch.zeros_like(points[..., :1, :]))
    return torch.cat([points / 30., relative / 15., velocity / 10.], -1).flatten(-2)


class ControlledVisualSelector(nn.Module):
    def __init__(self, evidence_mode="path", width=128, bev_channels=512):
        super().__init__()
        if evidence_mode not in ("path", "scene"):
            raise ValueError(evidence_mode)
        self.evidence_mode = evidence_mode
        self.width = width
        self.bev_channels = bev_channels
        self.geometry = nn.Sequential(nn.Linear(36 + 5, width), nn.GELU(),
                                      nn.Linear(width, width), nn.GELU())
        self.evidence = nn.Linear(bev_channels, width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.frame = nn.Embedding(5, width)
        self.predictor = nn.Sequential(nn.LayerNorm(width * 3),
            nn.Linear(width * 3, width), nn.GELU(), nn.Linear(width, 2))
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)

    def sample_path(self, bev, points):
        """BEV bounds and align_corners match the parent Future-Tube sampler."""
        b, m, t, _ = points.shape
        grid = torch.stack([points[..., 1] / 15., 1. - points[..., 0] / 40.], -1)
        return F.grid_sample(bev, grid.reshape(b, m * t, 1, 2),
                             align_corners=False).squeeze(-1).transpose(1, 2).reshape(
                                 b, m, t, self.bev_channels)

    def forward(self, trajectories, bev, visual, route, geometry=None):
        if geometry is None:
            geometry = candidate_geometry(trajectories)
        route = F.one_hot(route.long().clamp(0, 4), 5).to(geometry)
        query = self.geometry(torch.cat([
            geometry, route[:, None].expand(-1, trajectories.size(1), -1)], -1))
        if self.evidence_mode == "path":
            points = torch.stack([interpolate_trajectory_at_time(trajectories, t)
                                  for t in (1., 2., 3., 4., 5., 6.)], -2)
            evidence = self.sample_path(bev, points)
        else:
            evidence = bev.mean((-2, -1))[:, None, None].expand(
                -1, trajectories.size(1), 6, -1)
        evidence = self.evidence(evidence).mean(-2)

        memory = self.evidence(visual) + self.frame.weight[None]
        attended, _ = self.attention(query, memory, memory, need_weights=False)
        return 5. * F.softplus(self.predictor(torch.cat([query, evidence, attended], -1)))


class PureVisualDeployment(nn.Module):
    """Wrap a frozen parent, preserving its candidates bit for bit."""
    def __init__(self, parent, selector, weight6=.1, scale=.5, residual=True):
        super().__init__()
        self.parent, self.selector = parent, selector
        self.weight6, self.scale, self.residual = weight6, scale, residual
        if not residual:
            parent.traj_head.proposal_future_tube.candidate_only = True

    @property
    def traj_head(self):
        return self.parent.traj_head

    def forward(self, image, hidden=None, route_cmd=None, calib=None, **kwargs):
        if calib and any(k in calib for k in ("history_ego_pose", "history_time_s")):
            raise ValueError("Pure visual deployment forbids historical ego odometry")
        output = self.parent(image, hidden=hidden, route_cmd=route_cmd, calib=calib, **kwargs)
        dynamics = output[-1]
        trajectories = dynamics["v10_refined_trajectories"]
        geometry = candidate_geometry(trajectories)
        visual = self.parent._experiment_visual
        bev = F.adaptive_avg_pool2d(dynamics["bev_feat"], (16, 16))
        costs = self.selector(trajectories, bev, visual, route_cmd, geometry)
        joint = costs[..., 0] + self.weight6 * costs[..., 1]
        logits = self.scale * (joint[:, :1] - joint)
        if self.residual:
            logits = logits + dynamics["v11_selection_logits"]
        dynamics["v11_selection_logits"] = logits
        dynamics["v11_selection_score"] = logits
        dynamics["experiment_costs"] = costs
        return (logits, *output[1:])


def install_visual_capture(parent):

    def hook(module, inputs, output):
        parent._experiment_visual = output.mean((-2, -1)).reshape(-1, 5, 512)
    return parent.temporal_fusion.register_forward_hook(hook)
