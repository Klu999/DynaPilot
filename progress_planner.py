"""Camera-only progress correction of a frozen visual trajectory planner."""
import math
import weakref
import torch
from torch import nn
from torch.nn import functional as F
from dynapilot_model import trajectory_time_anchors, interpolate_trajectory_at_time
from conservative_planner import bounded_update


def progress_times(delta, points=33):
    times = trajectory_time_anchors(points, delta.device, delta.dtype)
    # Freeze both stored knots that bracket 6s, so interpolation at 6s is exact.
    cutoff = times[times < 6.][-1]
    bump = torch.sin(math.pi * times / cutoff).square()
    bump = bump / math.sin(math.pi * 3. / float(cutoff)) ** 2
    bump = torch.where(times < cutoff, bump, torch.zeros_like(bump))
    return times[None] + delta[:, None] * bump[None]


def warp_progress(path, delta):
    if path.shape[-2:] != (33, 2) or delta.shape != path.shape[:1]:
        raise ValueError('Expected [B,33,2] path and [B] delta')
    times = trajectory_time_anchors(33, path.device, path.dtype)
    query = progress_times(delta)
    right = torch.searchsorted(times.contiguous(), query.contiguous(), right=True).clamp(1, 32)
    left = right - 1
    fraction = ((query - times[left]) / (times[right] - times[left])).clamp(0., 1.)
    before = path.gather(1, left[..., None].expand(-1, -1, 2))
    after = path.gather(1, right[..., None].expand(-1, -1, 2))
    return before + fraction[..., None] * (after - before)


def deploy_progress(raw_path, reference, delta, radii=(1.5, 3.)):
    adjusted = warp_progress(raw_path, delta)
    selected, alpha = bounded_update(adjusted, reference, *radii)
    return selected, adjusted, alpha


class ProgressHead(nn.Module):
    def __init__(self, mode='global', max_shift_s=1.):
        super().__init__()
        if mode not in ('global', 'local') or not 0 < max_shift_s <= 1.:
            raise ValueError('Invalid progress configuration')
        self.mode, self.max_shift_s = mode, float(max_shift_s)
        self.context = nn.Sequential(nn.LayerNorm(2560), nn.Linear(2560, 128), nn.GELU(),
                                     nn.Linear(128, 128), nn.GELU())
        # Shared channel projection, followed by adjacent-frame local matching.
        self.motion_projection = nn.Conv2d(512, 64, 1, bias=False)
        self.motion_encoder = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.GELU(), nn.Flatten(),
            nn.LayerNorm(1024), nn.Linear(1024, 128), nn.GELU())
        offsets = torch.stack(torch.meshgrid(torch.arange(-2, 3), torch.arange(-2, 3), indexing='ij'), -1)
        self.register_buffer('offsets', offsets.reshape(25, 2).float())
        self.register_buffer('matching_valid', F.unfold(torch.ones(1, 1, 8, 16), 5, padding=2).reshape(1, 25, 128).bool())
        self.predictor = nn.Sequential(nn.LayerNorm(285), nn.Linear(285, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)

    def motion_features(self, history):
        if history.shape[1:] != (5, 512, 8, 16):
            raise ValueError('Expected camera feature history [B,5,512,8,16]')
        batch = len(history)
        features = self.motion_projection(history.float().reshape(-1, 512, 8, 16))
        features = F.normalize(features, dim=1, eps=1e-6).reshape(batch, 5, 64, 8, 16)
        previous = features[:, :-1].reshape(-1, 64, 128)
        following = features[:, 1:].reshape(-1, 64, 8, 16)
        patches = F.unfold(following, 5, padding=2).reshape(-1, 64, 25, 128)
        correlation = (previous[:, :, None] * patches).sum(1)
        scores = (correlation / .1).masked_fill(~self.matching_valid, -1e4)
        probability = scores.softmax(1)
        displacement = torch.einsum('bkn,kd->bdn', probability, self.offsets)
        confidence = correlation.masked_fill(~self.matching_valid, -1e4).max(1).values[:, None]
        entropy = -(probability * probability.clamp_min(1e-8).log()).sum(1, keepdim=True) / math.log(25.)
        local = torch.cat([displacement / 2., confidence, entropy], 1)
        return self.motion_encoder(local.reshape(batch, 16, 8, 16))

    def forward(self, visual, obs_enc, route, raw_path, spatial_history=None):
        # Only explicitly named visual features and model-predicted paths enter here.
        visual, obs_enc = visual.float(), obs_enc.float()
        context = torch.cat([visual[:, -1], visual.mean(1), visual[:, -1] - visual[:, 0],
                             obs_enc[:, -1], obs_enc[:, -1] - obs_enc[:, 0]], -1)
        context = self.context(context)
        if self.mode == 'local':
            if spatial_history is None:
                raise ValueError('Local progress requires camera feature history')
            motion = self.motion_features(spatial_history)
        else:
            motion = torch.zeros_like(context)
        points = torch.stack([interpolate_trajectory_at_time(raw_path, t) for t in (1., 2., 3., 4., 5., 6.)], 1)
        displacement = torch.diff(points, dim=1, prepend=torch.zeros_like(points[:, :1]))
        geometry = torch.cat([points / 30., displacement / 10.], -1).flatten(1)
        command = F.one_hot(route.long().clamp(0, 4), 5).to(context)
        encoded = torch.cat([context, motion, geometry, command], -1)
        return self.max_shift_s * self.predictor(encoded).squeeze(-1).tanh()


class ProgressPlanner(nn.Module):
    def __init__(self, base, head):
        super().__init__()
        self.base, self.head = base, head
        self.base.requires_grad_(False).eval()
        self._history = None
        owner = weakref.ref(self)
        def capture(module, inputs, kwargs):
            target = owner()
            if target is not None:
                target._history = kwargs.get('selector_spatial_history')
        self._handle = self.base.parent.traj_head.register_forward_pre_hook(capture, with_kwargs=True)

    @property
    def parent(self): return self.base.parent

    @property
    def selector(self): return self.base.selector

    @property
    def traj_head(self): return self.base.traj_head

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, image, hidden=None, route_cmd=None, calib=None, **kwargs):
        self._history = None
        with torch.no_grad():
            old = self.base(image, hidden=hidden, route_cmd=route_cmd, calib=calib, **kwargs)
        dyn = old[-1]
        rows = torch.arange(len(image), device=image.device)
        choice = old[0].argmax(1)
        baseline = dyn['v10_refined_trajectories'][rows, choice]
        route = route_cmd if route_cmd is not None else torch.full((len(image),), 4, device=image.device)
        delta = self.head(self.parent._experiment_visual, dyn['obs_enc'], route,
                          dyn['raw_selected_trajectory'], self._history)
        selected, raw, alpha = deploy_progress(dyn['raw_selected_trajectory'],
            dyn['reference_selected_trajectory'], delta, (self.base.radius3, self.base.radius6))
        candidates = dyn['v10_refined_trajectories'].clone()
        candidates[rows, choice] = selected
        pred_mu = old[1].clone()
        pred_mu[..., :2] = candidates
        updated = dict(dyn, v10_refined_trajectories=candidates, raw_selected_trajectory=raw,
            trust_region_alpha=alpha, progress_delta_seconds=delta, baseline_selected_trajectory=baseline)
        self._history = None
        return (old[0], pred_mu, *old[2:-1], updated)
