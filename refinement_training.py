"""Frozen-frontend candidate/decoder refinement used by the short runs."""

import os,random,json,hashlib,time,gc

from pathlib import Path

import numpy as np

import torch

from torch.nn import functional as F


from pure_visual_experiment import candidate_geometry


SPATIAL_KEYS=('spatial_feat','spatial_feat_l2','bev_feat','bev_logits','selector_spatial_history')

def digest(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(c)
    return h.hexdigest()

def write(p, v):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(p)

def log(v):
    print(json.dumps(v, ensure_ascii=False), flush=True)

def seed_all(seed, training=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(not training)

def configure(model, config):
    model.requires_grad_(False)
    prefixes = []
    if config.get('tube'):
        prefixes += ['parent.traj_head.proposal_tube.']
    if config.get('decoder'):
        prefixes += ['parent.traj_head.coord_mu_head.', 'parent.traj_head.anchor_endpoint_head.', 'parent.traj_head.intention_residual_head.', 'parent.traj_head.layers.2.']
    if config.get('rank'):
        prefixes += ['selector.', 'parent.traj_head.proposal_future_tube.candidate_pair_rank_head.']
    names = []
    for n, p in model.named_parameters():
        if any((n.startswith(k) for k in prefixes)):
            p.requires_grad_(True)
            names.append(n)
    model.eval()
    return names

def cached_forward(model, data, config):
    p = model.parent
    obs = data['obs_enc'].float()
    z = p.idm(obs)
    raw = p.z_head(z)
    controls = torch.cat([F.softplus(raw[..., :1]), raw[..., 1:2].clamp(-2, 2), raw[..., 2:3].clamp(-1, 1)], -1)
    initial = p.fdm(obs[:, :-1], z)
    pred = torch.cat([obs[:, :1], initial], 1)
    temp = p.temporal(torch.cat([obs, pred], -1))
    feedback = p.feedback(temp)
    refined = p.fdm(obs[:, :-1], z, feedback)
    refined = torch.cat([obs[:, :1], refined], 1)
    final = p.temporal(torch.cat([obs, refined], -1))
    kw = {k: data[k].float() for k in SPATIAL_KEYS if k in data}
    kw.update(temporal_feat=final, z_feat=z.mean(1), route_cmd=data['route'])
    for k in ['route_probs', 'visual_route_probs']:
        if k in data:
            kw[k] = data[k].float()
    output = p.traj_head(**kw)
    dyn = output[-1]
    trajectories = dyn['v10_refined_trajectories']
    costs = model.selector(trajectories, F.adaptive_avg_pool2d(kw['bev_feat'], (16, 16)), data['visual'].float(), data['route'], candidate_geometry(trajectories))
    joint = costs[..., 0] + model.weight6 * costs[..., 1]
    logits = dyn['v11_selection_logits'] + model.scale * (joint[:, :1] - joint)
    dynamics = dict(z=z, controls=controls, obs=obs, refined=refined, z_reconstructed=p.idm(refined))
    if 'legacy_pred_mu' in dyn:
        dynamics['decoder_trajectories'] = dyn['legacy_pred_mu'][..., :2]
    return (logits, trajectories, dynamics)

class FeatureDataset(torch.utils.data.Dataset):

    def __init__(self, path, indices=None):
        self.path = Path(path)
        meta = json.loads((self.path / 'manifest.json').read_text())
        self.meta = meta
        self.shards = [torch.load(self.path / r['file'], map_location='cpu', weights_only=True, mmap=True) for r in meta['shards']]
        self.ends = np.cumsum([r['n'] for r in meta['shards']])
        self.ids = np.arange(meta['n']) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        row = int(self.ids[index])
        shard = int(np.searchsorted(self.ends, row, side='right'))
        offset = row - (int(self.ends[shard - 1]) if shard else 0)
        return {k: v[offset] for k, v in self.shards[shard].items()}

def loader(dataset, batch=16, shuffle=False, seed=2026, workers=2):
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=True, generator=g, persistent_workers=bool(workers))

def move(data, device):
    return {k: v.to(device, non_blocking=True) for k, v in data.items()}



def train(model, dataset, config, args, destination, phase, objective=None):
    if not callable(objective):
        raise RuntimeError("A training objective callable is required.")
    seed_all(args.seed, training=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=config['lr'], weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, config['epochs'], eta_min=config['lr'] * 0.2)
    history = []
    start = time.monotonic()
    dl = loader(dataset, args.batch, True, args.seed, args.workers)
    for epoch in range(1, config['epochs'] + 1):
        model.eval()
        total = 0.0
        seen = 0
        parts = {}
        epoch_start = time.monotonic()
        for step, data in enumerate(dl):
            data = move(data, 'cuda')
            opt.zero_grad(set_to_none=True)
            output = cached_forward(model, data, config)
            loss, components = objective(output, data, config)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            n = len(data['gt'])
            seen += n
            total += float(loss.detach()) * n
            for k, v in components.items():
                parts[k] = parts.get(k, 0.0) + v * n
            if step % 100 == 0:
                log(dict(trial=config['name'], phase=phase, epoch=epoch, batch=step, samples=seen, loss=total / seen))
        schedule.step()
        row = dict(epoch=epoch, n=seen, loss=total / seen, components={k: v / seen for k, v in parts.items()}, seconds=time.monotonic() - epoch_start)
        history.append(row)
        write(destination / (phase + '_history.json'), history)
        log(dict(trial=config['name'], phase=phase, **row))
    del dl
    gc.collect()
    return history
