"""Pure-camera progress, hard ranking, speed candidates, and latent futures."""
import weakref
import torch
from torch import nn
from torch.nn import functional as F
from dynapilot_model import trajectory_time_anchors, interpolate_trajectory_at_time as at
from conservative_planner import bounded_update
from progress_planner import ProgressHead, warp_progress


def endpoint_progress(raw, reference, delta):
    baseline, _ = bounded_update(raw, reference)
    proposed, alpha = bounded_update(warp_progress(raw, delta), reference)
    times = trajectory_time_anchors(33, raw.device, raw.dtype)
    low, high = times[times < 3.][-1], times[times >= 3.][0]
    end = times[times < 6.][-1]
    up = (times / low).clamp(0., 1.)
    down = ((end - times) / (end - high)).clamp(0., 1.)
    smooth_up = up.square() * (3. - 2. * up)
    smooth_down = down.square() * (3. - 2. * down)
    weight = torch.where(times <= low, smooth_up,
                         torch.where(times >= high, smooth_down, torch.ones_like(times)))
    # Both knots bracketing 3s use the proposed bounded point; both knots at
    # 6s use the baseline. Thus the final deployment endpoint, not just raw6,
    # is fixed while the original 3s/6s reference radii remain respected.
    result = baseline + weight[None, :, None] * (proposed - baseline)
    return result, alpha


def geometry(paths):
    points = torch.stack([at(paths, t) for t in (1., 2., 3., 4., 5., 6.)], -2)
    differences = torch.diff(points, dim=-2, prepend=torch.zeros_like(points[..., :1, :]))
    return torch.cat([points / 30., differences / 10.], -1).flatten(-2)


def context_input(data):
    visual, obs = data['visual'].float(), data['obs_enc'].float()
    return torch.cat([visual[:, -1], visual.mean(1), visual[:, -1] - visual[:, 0],
                      obs[:, -1], obs[:, -1] - obs[:, 0]], -1)


def encode_progress(head, data):
    context = head.context(context_input(data))
    motion = head.motion_features(data['spatial_history']) if head.mode == 'local' else torch.zeros_like(context)
    return torch.cat([context, motion], -1)


def progress_all(head, data, paths):
    batch, count = paths.shape[:2]
    visual = encode_progress(head, data)[:, None].expand(-1, count, -1)
    route = F.one_hot(data['route'].long().clamp(0, 4), 5).to(paths)[:, None].expand(-1, count, -1)
    query = torch.cat([visual, geometry(paths), route], -1)
    return head.max_shift_s * head.predictor(query).squeeze(-1).tanh()


def queried_points(paths, query):
    """Per-row physical-time interpolation, for factual training actions too."""
    batch, count = paths.shape[:2]
    times = trajectory_time_anchors(33, paths.device, paths.dtype)
    query = query[:, None].expand(-1, count, -1)
    right = torch.searchsorted(times.contiguous(), query.contiguous(), right=True).clamp(1, 32)
    left = right - 1
    fraction = (query - times[left]) / (times[right] - times[left])
    a = paths.gather(2, left[..., None].expand(-1, -1, -1, 2))
    b = paths.gather(2, right[..., None].expand(-1, -1, -1, 2))
    return a + fraction[..., None] * (b - a)


def current_tokens(history):
    frame = F.adaptive_avg_pool2d(history[:, -1].float(), (2, 4))
    frame = frame.reshape(len(frame), 64, 8, 2, 4).mean(2)
    return F.normalize(frame.flatten(2).transpose(1, 2), dim=-1, eps=1e-6)


class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = ProgressHead('local')

    def forward(self, data):
        return encode_progress(self.visual, data)


class WorldCore(nn.Module):
    def __init__(self, conditioned=True):
        super().__init__()
        self.conditioned = conditioned
        self.encoder = VisualEncoder()
        self.transition = nn.Sequential(nn.LayerNorm(262), nn.Linear(262, 256), nn.GELU(),
                                        nn.Linear(256, 1024))
        nn.init.zeros_(self.transition[-1].weight)
        nn.init.zeros_(self.transition[-1].bias)

    def predict(self, encoded, paths, dt, current):
        batch, count = paths.shape[:2]
        action = queried_points(paths, dt).flatten(-2) / 10.
        if not self.conditioned:
            action = torch.zeros_like(action)
        state = encoded[:, None].expand(-1, count, -1)
        intervals = dt[:, None].expand(-1, count, -1)
        residual = self.transition(torch.cat([state, action, intervals], -1)).reshape(batch, count, 2, 8, 64)
        return current[:, None, None] + residual


class RankHead(nn.Module):
    def __init__(self, kind='hard'):
        super().__init__()
        self.kind = kind
        self.has_world = kind in ('latent_control', 'world_uncond', 'world_action')
        if self.has_world:
            self.core = WorldCore(conditioned=kind != 'world_uncond')
            self.future_readout = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 128), nn.GELU())
            if kind != 'latent_control':
                self.core.requires_grad_(False)
        else:
            self.encoder = VisualEncoder()
        width = 286 + (128 if self.has_world else 0)
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        if self.has_world and self.kind != 'latent_control':
            self.core.eval()
        return self

    def forward(self, data, paths, parent_logits):
        batch, count = paths.shape[:2]
        if self.has_world:
            encoded = self.core.encoder(data)
        else:
            encoded = self.encoder(data)
        route = F.one_hot(data['route'].long().clamp(0, 4), 5).to(paths)[:, None].expand(-1, count, -1)
        items = [encoded[:, None].expand(-1, count, -1), geometry(paths), route,
                 parent_logits[..., None] / 5.]
        if self.has_world:
            dt = paths.new_tensor([.5, 1.])[None].expand(batch, -1)
            current = current_tokens(data['spatial_history'])
            future = self.core.predict(encoded, paths, dt, current)
            items.append(self.future_readout((future - current[:, None, None]).flatten(-3)))
        raw = self.score(torch.cat(items, -1)).squeeze(-1)
        return 4. * (raw / 4.).tanh()


class RankGroup(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.members = nn.ModuleList([RankHead(config['kind']) for _ in range(config.get('members', 1))])

    def forward(self, data, paths, logits):
        return torch.stack([m(data, paths, logits) for m in self.members]).mean(0)


class AdaptiveModule(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.progress = nn.ModuleList([ProgressHead(config['progress_mode'])
                                      for _ in range(config.get('progress_count', 0))])
        self.ranks = nn.ModuleList([RankGroup(c) for c in config.get('ranks', [])])

    def bank(self, data):
        raw = data['trajectories'].float()
        if self.config.get('speed'):
            batch, count = raw.shape[:2]
            negative = warp_progress(raw.reshape(-1, 33, 2), raw.new_full((batch * count,), -.5)).reshape_as(raw)
            positive = warp_progress(raw.reshape(-1, 33, 2), raw.new_full((batch * count,), .5)).reshape_as(raw)
            raw = torch.cat([raw, negative, positive], 1)
        batch, count = raw.shape[:2]
        reference = data['reference'][:, None].expand(-1, count, -1, -1).reshape(-1, 33, 2)
        if len(self.progress):
            shifts = torch.stack([progress_all(h, data, raw) for h in self.progress]).mean(0)
            paths, _ = endpoint_progress(raw.reshape(-1, 33, 2), reference, shifts.reshape(-1))
        else:
            paths, _ = bounded_update(raw.reshape(-1, 33, 2), reference)
        return paths.reshape_as(raw), raw

    def score(self, data, paths):
        logits = data['logits'].float().repeat(1, paths.shape[1] // 6)
        for head, cfg in zip(self.ranks, self.config.get('ranks', [])):
            if paths.shape[1] == 18 and not cfg.get('speed'):
                correction = head(data, paths[:, :6], logits[:, :6]).repeat(1, 3)
            else:
                correction = head(data, paths, logits)
            logits = logits + correction
        return logits

    def forward(self, data):
        paths, raw = self.bank(data)
        return self.score(data, paths), paths, raw


class AdaptivePlanner(nn.Module):
    def __init__(self, base, module):
        super().__init__()
        self.base, self.module = base, module
        self.base.requires_grad_(False).eval()
        self._history = None
        owner = weakref.ref(self)
        def capture(mod, args, kwargs):
            obj = owner()
            if obj is not None:
                obj._history = kwargs.get('selector_spatial_history')
        self._handle = base.parent.traj_head.register_forward_pre_hook(capture, with_kwargs=True)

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
        rows = torch.arange(len(image), device=image.device)
        old_choice = old[0].argmax(1)
        raw = old[-1]['v10_refined_trajectories'].clone()
        raw[rows, old_choice] = old[-1]['raw_selected_trajectory']
        route = route_cmd if route_cmd is not None else torch.full((len(image),), 4, device=image.device)
        data = dict(visual=self.parent._experiment_visual, obs_enc=old[-1]['obs_enc'],
            route=route, spatial_history=self._history, trajectories=raw, logits=old[0],
            reference=old[-1]['reference_selected_trajectory'])
        logits, paths, raw_bank = self.module(data)
        choice = logits.argmax(1)
        pred_mu = old[1].repeat(1, paths.shape[1] // 6, 1, 1)
        pred_mu[..., :2] = paths
        dyn = dict(old[-1], v10_refined_trajectories=paths, v11_selection_logits=logits,
            raw_selected_trajectory=raw_bank[rows, choice],
            baseline_selected_trajectory=old[-1]['v10_refined_trajectories'][rows, old_choice])
        _, initial_alpha = bounded_update(raw_bank[rows, choice], data['reference'])
        dyn['baseline_trust_region_alpha'] = old[-1]['trust_region_alpha']
        dyn['trust_region_alpha'] = initial_alpha
        delta = paths[rows, choice] - data['reference']
        # For diagnostics only; the endpoint-preserving blend is not represented
        # as a new global scalar. Keep the original scalar under its old name.
        dyn['adaptive_reference_displacement3'] = at(delta, 3.).norm(dim=-1)
        self._history = None
        pred_logvar = old[2].repeat(1, paths.shape[1] // 6, 1, 1)
        return (logits, pred_mu, pred_logvar, *old[3:-1], dyn)
