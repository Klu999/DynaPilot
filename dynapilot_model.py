import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet18, ResNet18_Weights, resnet50, ResNet50_Weights


TRAJECTORY_TIME_ANCHORS = torch.tensor(
    [0.0, 0.00976562, 0.0390625, 0.08789062, 0.15625,
     0.24414062, 0.3515625, 0.47851562, 0.625, 0.79101562,
     0.9765625, 1.18164062, 1.40625, 1.65039062, 1.9140625,
     2.19726562, 2.5, 2.82226562, 3.1640625, 3.52539062,
     3.90625, 4.30664062, 4.7265625, 5.16601562, 5.625,
     6.10351562, 6.6015625, 7.11914062, 7.65625, 8.21289062,
     8.7890625, 9.38476562, 10.0],
    dtype=torch.float32,
)


def trajectory_time_anchors(num_pts, device=None, dtype=None):
    """Return the physical time attached to each trajectory point."""
    if num_pts == TRAJECTORY_TIME_ANCHORS.numel():
        anchors = TRAJECTORY_TIME_ANCHORS
    else:
        anchors = torch.linspace(0.0, 10.0, steps=num_pts)
    return anchors.to(device=device, dtype=dtype)


def interpolate_trajectory_at_time(trajectory, target_time=6.0):
    """Linearly interpolate ``[..., N, D]`` trajectories at a physical time."""
    if trajectory.ndim < 2:
        raise ValueError("trajectory must have shape [..., num_points, dimensions]")
    times = trajectory_time_anchors(
        trajectory.size(-2), device=trajectory.device, dtype=trajectory.dtype
    )
    target = float(target_time)
    if target < float(times[0]) or target > float(times[-1]):
        raise ValueError(
            f"target_time={target} is outside [{float(times[0])}, {float(times[-1])}]"
        )
    upper = int(torch.searchsorted(times.detach().float(), target).item())
    if upper == 0:
        return trajectory[..., 0, :]
    if upper >= times.numel():
        return trajectory[..., -1, :]
    if abs(float(times[upper]) - target) <= 1e-7:
        return trajectory[..., upper, :]
    lower = upper - 1
    weight = (trajectory.new_tensor(target) - times[lower]) / (
        times[upper] - times[lower]
    ).clamp_min(trajectory.new_tensor(1e-8))
    return trajectory[..., lower, :] + weight * (
        trajectory[..., upper, :] - trajectory[..., lower, :]
    )


class CausalConv1d(nn.Module):
    """因果1D卷积：仅使用当前及过去帧信息，避免未来信息泄漏"""
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, stride=1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=self.padding, dilation=dilation
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        out = self.conv(x)
        if self.padding > 0:
            out = out[..., :-self.padding]
        return out.transpose(1, 2)


class MultiScaleCausalConvBlock(nn.Module):
    """多尺度因果卷积块：同时捕捉短期突发动力学和长期趋势动力学"""
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.short_conv = CausalConv1d(
            in_channels=input_dim, out_channels=hidden_dim,
            kernel_size=2, dilation=1
        )
        self.long_conv = CausalConv1d(
            in_channels=input_dim, out_channels=hidden_dim,
            kernel_size=3, dilation=2
        )
        self.fusion_conv = nn.Conv1d(
            in_channels=hidden_dim * 2 + input_dim,
            out_channels=input_dim, kernel_size=1
        )
        self.norm = nn.LayerNorm(input_dim)
        self.activation = nn.ReLU()

    def forward(self, x):
        short_feat = self.short_conv(x)
        long_feat = self.long_conv(x)
        concat_feat = torch.cat([x, short_feat, long_feat], dim=-1)
        concat_feat = concat_feat.transpose(1, 2)
        fused_feat = self.fusion_conv(concat_feat).transpose(1, 2)
        out = self.norm(fused_feat + x)
        out = self.activation(out)
        return out


class TemporalFeatureFusion(nn.Module):
    """跨帧时序融合：用因果 1D 卷积在 backbone 特征图上逐位置融合 5 帧信息。

    输入 (B, 5, C, H, W)，逐 spatial location 应用 CausalConv1d，
    输出 (B, 5, out_dim, H, W)。kernel_size=1 退化为逐帧 1×1 降维。
    """
    def __init__(self, in_dim, out_dim=512, kernel_size=3):
        super().__init__()
        self.conv = CausalConv1d(in_dim, out_dim, kernel_size)

    def forward(self, feat_5d):
        B, T, C, H, W = feat_5d.shape

        feat = feat_5d.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)
        feat = self.conv(feat)
        feat = feat.reshape(B, H, W, T, -1).permute(0, 3, 4, 1, 2)
        return feat


class TemporalEncoder(nn.Module):
    """双向 Transformer Encoder：编码 5 帧观测序列，允许所有帧互相注意。

    与旧版 CausalTransformer 的区别：去掉因果 mask。
    原因：这里的输入是已观测的 5 帧图像特征，不存在"未来信息泄漏"问题。
    双向注意力让帧 0 也能看到帧 4 的上下文，生成更丰富的时序表示。
    """
    def __init__(self, d_model=1024, nhead=8, num_layers=2,
                 dim_feedforward=2048, dropout=0.1, max_len=16):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))

        nn.init.trunc_normal_(self.pos_embed, std=0.2)

    def forward(self, x):
        T = x.size(1)
        x = x + self.pos_embed[:, :T, :]

        y = self.encoder(x)
        return self.norm(y)


class InverseDynamicsModel(nn.Module):
    def __init__(self, input_dim=512, z_dim=32, hidden_dim=256, n_layer=2, dropout=0.1):
        super().__init__()
        self.z_dim = z_dim
        self.conv_blocks = nn.Sequential(
            *[MultiScaleCausalConvBlock(input_dim, hidden_dim) for _ in range(n_layer)]
        )
        self.mlp_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, z_dim)
        )

    def forward(self, obs_enc):
        conv_feat = self.conv_blocks(obs_enc)
        z = self.mlp_head(conv_feat[:, :-1, :])
        return z


class ForwardDynamicsModel(nn.Module):
    def __init__(self, input_dim=512, z_dim=32, hidden_dim=256, n_layer=2, feedback_dim=128, dropout=0.1):
        super().__init__()
        self.input_feat_dim = input_dim + z_dim
        self.feedback_dim = feedback_dim
        self.input_with_feedback_dim = self.input_feat_dim + feedback_dim

        self.conv_blocks = nn.Sequential(
            *[MultiScaleCausalConvBlock(self.input_feat_dim, hidden_dim) for _ in range(n_layer)]
        )

        self.feedback_proj = nn.Sequential(
            nn.Linear(self.input_with_feedback_dim, self.input_feat_dim),
            nn.LayerNorm(self.input_feat_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.mlp_head = nn.Sequential(
            nn.Linear(self.input_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, obs_enc, z, feedback_feat=None):
        base_input = torch.cat([obs_enc, z], dim=-1)
        if feedback_feat is not None:
            input_with_feedback = torch.cat([base_input, feedback_feat], dim=-1)
            base_input = self.feedback_proj(input_with_feedback)
        conv_feat = self.conv_blocks(base_input)
        pred_obs_enc = self.mlp_head(conv_feat)
        return pred_obs_enc


class FeedbackModule(nn.Module):
    def __init__(self, lstm_output_dim=1024, feedback_dim=128):
        super().__init__()
        self.feedback_dim = feedback_dim
        self.proj = nn.Sequential(
            nn.Linear(lstm_output_dim, feedback_dim),
            nn.ReLU(),
            nn.LayerNorm(feedback_dim)
        )

    def forward(self, lstm_feat):
        lstm_feat_truncated = lstm_feat[:, :-1, :]
        feedback_feat = self.proj(lstm_feat_truncated)
        return feedback_feat


class TrajectoryDecoderLayer(nn.Module):
    """轻量级轨迹解码层：点内自注意力 + temporal/spatial cross-attention"""
    def __init__(self, d_model=256, nhead=8, dropout=0.1,
                 separate_spatial_attention=False, modality_dropout_prob=0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.temporal_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.spatial_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.separate_spatial_attention = separate_spatial_attention
        self.modality_dropout_prob = float(modality_dropout_prob)
        self.bev_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        ) if separate_spatial_attention else None
        self.spatial_reliability_gate = nn.Linear(d_model, 2) if separate_spatial_attention else None
        if self.spatial_reliability_gate is not None:
            nn.init.zeros_(self.spatial_reliability_gate.weight)
            nn.init.zeros_(self.spatial_reliability_gate.bias)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )

    def _cross_attention(self, module, q, memory, intervention="full",
                         drop_fraction=0.2, return_attn=False):
        """Run one spatial branch, optionally masking the most-used tokens.

        The first pass is only needed for token-drop interventions.  The normal
        path is byte-for-byte equivalent to the original single MHA call.
        """
        if intervention in {"uniform_image", "uniform_bev"} and memory is not None:
            memory = memory.mean(dim=1, keepdim=True).expand_as(memory)
        drop_mode = intervention in {"drop_top_image", "drop_random_image",
                                      "drop_top_bev", "drop_random_bev"}
        if not drop_mode or memory is None or drop_fraction <= 0:
            return module(q, memory, memory, need_weights=return_attn,
                          average_attn_weights=False)
        _, weights = module(q, memory, memory, need_weights=True,
                            average_attn_weights=False)

        importance = weights.detach().mean(dim=1).mean(dim=1)
        n_drop = min(memory.size(1) - 1, max(1, int(round(memory.size(1) * drop_fraction))))
        if intervention.startswith("drop_top"):
            idx = importance.topk(n_drop, dim=-1).indices
        else:
            idx = torch.rand(memory.size(0), memory.size(1), device=memory.device).topk(
                n_drop, dim=-1
            ).indices
        key_padding_mask = torch.zeros(
            memory.size(0), memory.size(1), dtype=torch.bool, device=memory.device
        )
        key_padding_mask.scatter_(1, idx, True)
        return module(q, memory, memory, key_padding_mask=key_padding_mask,
                      need_weights=return_attn, average_attn_weights=False)

    def forward(self, q, temporal_mem, spatial_mem=None, bev_mem=None,
                causal_mask=None, return_attn=False, attention_intervention="full",
                attention_drop_fraction=0.2):
        q2, self_w = self.self_attn(q, q, q, attn_mask=causal_mask, need_weights=return_attn, average_attn_weights=False)
        q = self.norm1(q + self.dropout(q2))

        q2, temporal_w = self.temporal_attn(q, temporal_mem, temporal_mem, need_weights=return_attn, average_attn_weights=False)
        q = self.norm2(q + self.dropout(q2))

        spatial_w = None
        bev_w = None
        spatial_gate = None
        if attention_intervention == "no_spatial":
            spatial_mem = None
            bev_mem = None
        paired_spatial = (
            spatial_mem is not None and bev_mem is not None
            and self.separate_spatial_attention
        )
        if not paired_spatial and attention_intervention == "image_only":
            bev_mem = None
        elif not paired_spatial and attention_intervention == "bev_only":
            spatial_mem = None

        if spatial_mem is not None and bev_mem is not None and self.separate_spatial_attention:
            image_intervention = attention_intervention if attention_intervention.endswith("image") else "full"
            bev_intervention = attention_intervention if attention_intervention.endswith("bev") else "full"
            image_q, spatial_w = self._cross_attention(
                self.spatial_attn, q, spatial_mem, image_intervention,
                attention_drop_fraction, return_attn
            )
            bev_q, bev_w = self._cross_attention(
                self.bev_attn, q, bev_mem, bev_intervention,
                attention_drop_fraction, return_attn
            )
            gate_logits = self.spatial_reliability_gate(q)
            if self.training and self.modality_dropout_prob > 0:


                drop = torch.rand(q.size(0), 1, 1, device=q.device)
                gate_logits = gate_logits.clone()
                gate_logits[..., 0:1] = gate_logits[..., 0:1].masked_fill(
                    drop < self.modality_dropout_prob * 0.5, -1e4
                )
                gate_logits[..., 1:2] = gate_logits[..., 1:2].masked_fill(
                    (drop >= self.modality_dropout_prob * 0.5)
                    & (drop < self.modality_dropout_prob), -1e4
                )
            spatial_gate = torch.softmax(gate_logits, dim=-1)
            image_gate = spatial_gate[..., 0:1]
            bev_gate = spatial_gate[..., 1:2]
            if attention_intervention == "image_only":
                q2 = image_gate * image_q
            elif attention_intervention == "bev_only":
                q2 = bev_gate * bev_q
            else:
                q2 = image_gate * image_q + bev_gate * bev_q
            q = self.norm3(q + self.dropout(q2))
        elif spatial_mem is not None:
            q2, spatial_w = self._cross_attention(
                self.spatial_attn, q, spatial_mem, attention_intervention,
                attention_drop_fraction, return_attn
            )
            q = self.norm3(q + self.dropout(q2))
        elif bev_mem is not None:
            q2, bev_w = self._cross_attention(
                self.bev_attn, q, bev_mem, attention_intervention,
                attention_drop_fraction, return_attn
            )
            q = self.norm3(q + self.dropout(q2))

        q2 = self.ffn(q)
        q = self.norm4(q + self.dropout(q2))

        if return_attn:
            return q, {
                "self": self_w, "temporal": temporal_w, "spatial": spatial_w,
                "bev": bev_w, "spatial_gate": spatial_gate,
            }
        return q


class LightweightLSSBEV(nn.Module):
    """单目轻量 Lift-Splat BEV：从最后一帧图像特征 lift 到 ego BEV 网格。"""
    def __init__(self, in_channels=512, bev_channels=512, depth_bins=32,
                 bev_h=64, bev_w=64, xbound=(-15.0, 15.0), ybound=(0.0, 80.0),
                 density_normalization=False):
        super().__init__()
        self.depth_bins = depth_bins
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.xmin, self.xmax = xbound
        self.ymin, self.ymax = ybound
        self.depth_min = 1.0
        self.depth_max = 80.0
        self.density_normalization = bool(density_normalization)
        feat_channels = max(64, bev_channels // 2)
        self.depth_head = nn.Conv2d(in_channels, depth_bins, kernel_size=1)
        self.feat_head = nn.Conv2d(in_channels, feat_channels, kernel_size=1)
        self.bev_encoder = nn.Sequential(
            nn.Conv2d(feat_channels, bev_channels, kernel_size=3, padding=1),
            nn.GroupNorm(16, bev_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(bev_channels, bev_channels, kernel_size=3, padding=1),
            nn.GroupNorm(16, bev_channels),
            nn.ReLU(inplace=True),
        )
        self.bev_head = nn.Conv2d(bev_channels, 3, kernel_size=1)

    def _camera_rays(self, K, Hf, Wf, device):

        dtype = torch.float32
        xs = (torch.arange(Wf, device=device, dtype=dtype) + 0.5) * (1600.0 / Wf)
        ys = (torch.arange(Hf, device=device, dtype=dtype) + 0.5) * (900.0 / Hf)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        ones = torch.ones_like(xx)
        pix = torch.stack([xx, yy, ones], dim=-1).reshape(-1, 3)
        invK = torch.inverse(K.to(device=device, dtype=dtype))
        return pix @ invK.transpose(0, 1)

    def forward(self, image_feat, calib=None):
        B, C, Hf, Wf = image_feat.shape
        device, dtype = image_feat.device, image_feat.dtype
        depth_prob = torch.softmax(self.depth_head(image_feat), dim=1)
        img_feat = self.feat_head(image_feat)
        feat_c = img_feat.size(1)
        depths_geom = torch.linspace(self.depth_min, self.depth_max, self.depth_bins, device=device, dtype=torch.float32)
        bev_accum = torch.zeros(B, feat_c, self.bev_h * self.bev_w, device=device, dtype=dtype)
        mass_accum = torch.zeros(B, 1, self.bev_h * self.bev_w, device=device, dtype=dtype)

        for b in range(B):
            if calib is not None and calib.get("camera_intrinsic", None) is not None:
                K = calib["camera_intrinsic"][b]
                R = calib["camera_to_ego_rotation"][b]
                t = calib["camera_to_ego_translation"][b]
            else:
                K = torch.tensor(
                    [[1266.0, 0.0, 800.0], [0.0, 1266.0, 450.0], [0.0, 0.0, 1.0]],
                    device=device,
                    dtype=torch.float32,
                )
                R = torch.eye(3, device=device, dtype=torch.float32)
                t = torch.zeros(3, device=device, dtype=torch.float32)
            rays = self._camera_rays(K, Hf, Wf, device)
            pts_cam = rays[None, :, :] * depths_geom[:, None, None]
            pts_ego = (
                torch.einsum("ij,dnj->dni", R.to(device=device, dtype=torch.float32), pts_cam)
                + t.to(device=device, dtype=torch.float32)
            )
            forward = pts_ego[..., 0]
            lateral = pts_ego[..., 1]
            cols = ((lateral - self.xmin) / max(1e-6, self.xmax - self.xmin) * (self.bev_w - 1)).long()
            rows = ((1.0 - (forward - self.ymin) / max(1e-6, self.ymax - self.ymin)) * (self.bev_h - 1)).long()
            valid = (rows >= 0) & (rows < self.bev_h) & (cols >= 0) & (cols < self.bev_w)
            lin = (rows.clamp(0, self.bev_h - 1) * self.bev_w + cols.clamp(0, self.bev_w - 1)).reshape(-1)
            weights = depth_prob[b].reshape(self.depth_bins, -1).reshape(-1).to(dtype=dtype)
            valid_flat = valid.reshape(-1)
            feat_flat = img_feat[b].reshape(feat_c, -1)
            lifted = (feat_flat[:, None, :].expand(feat_c, self.depth_bins, Hf * Wf).reshape(feat_c, -1)
                      * weights[None, :])
            lifted = lifted * valid_flat[None, :].to(dtype=dtype)
            lifted = lifted.to(device=device, dtype=bev_accum.dtype)
            bev_accum[b].scatter_add_(1, lin[None, :].expand(feat_c, -1), lifted)
            if self.density_normalization:
                valid_weights = weights * valid_flat.to(dtype=dtype)
                mass_accum[b].scatter_add_(1, lin[None, :], valid_weights[None, :])

        if self.density_normalization:
            nonempty = mass_accum > 0
            bev_accum = torch.where(
                nonempty,
                bev_accum / mass_accum.clamp_min(1e-6),
                torch.zeros_like(bev_accum),
            )

        bev_feat = bev_accum.view(B, feat_c, self.bev_h, self.bev_w)
        bev_feat = self.bev_encoder(bev_feat)
        bev_logits = self.bev_head(bev_feat)
        return bev_feat, bev_logits, depth_prob


def _clamped_cubic_bspline_basis(times, num_control=6):
    """Build a clamped cubic B-spline basis for normalized times."""
    degree = 3
    interior = torch.linspace(0.0, 1.0, num_control - degree + 1)[1:-1]
    knots = torch.cat([
        torch.zeros(degree + 1), interior, torch.ones(degree + 1),
    ])
    t = times.clamp(0.0, 1.0)
    basis = []
    for index in range(knots.numel() - 1):
        active = (t >= knots[index]) & (t < knots[index + 1])
        basis.append(active.to(t.dtype))
    basis = torch.stack(basis, dim=-1)
    for order in range(1, degree + 1):
        refined = []
        for index in range(knots.numel() - order - 1):
            left_den = knots[index + order] - knots[index]
            right_den = knots[index + order + 1] - knots[index + 1]
            left = basis[..., index] * (t - knots[index]) / left_den.clamp_min(1e-8)
            right = basis[..., index + 1] * (
                knots[index + order + 1] - t
            ) / right_den.clamp_min(1e-8)
            if left_den <= 0:
                left = torch.zeros_like(left)
            if right_den <= 0:
                right = torch.zeros_like(right)
            refined.append(left + right)
        basis = torch.stack(refined, dim=-1)
    basis[t >= 1.0] = 0.0
    basis[t >= 1.0, -1] = 1.0
    if basis.size(-1) != num_control:
        raise RuntimeError("invalid B-spline basis size")
    return basis


class TrajectoryTubeCostModule(nn.Module):
    """Candidate-centric BEV tube encoder, sparse-token reader and refiner."""

    def __init__(self, num_modes=6, num_pts=33, bev_channels=512, dim=128,
                 path_samples=12, sparse_tokens=True, denoiser_mode="post",
                 denoiser_steps=2, factorized_costs=False,
                 switch_threshold=0.5, gain_quantile=0.1, dropout=0.2):
        super().__init__()
        if denoiser_mode not in {"none", "post", "replace"}:
            raise ValueError("tube denoiser mode must be none, post or replace")
        if not 0.0 < gain_quantile < 0.5:
            raise ValueError("gain quantile must be in (0, 0.5)")
        self.num_modes = int(num_modes)
        self.num_pts = int(num_pts)
        self.dim = int(dim)
        self.path_samples = int(path_samples)
        self.use_sparse_tokens = bool(sparse_tokens)
        self.denoiser_mode = denoiser_mode
        self.denoiser_steps = int(denoiser_steps)
        self.factorized_costs = bool(factorized_costs)
        self.ablation = "full"
        self.switch_threshold = float(switch_threshold)
        self.gain_quantile = float(gain_quantile)
        if self.path_samples < 3:
            raise ValueError("tube path_samples must be at least 3")
        if not 0 <= self.denoiser_steps <= 2:
            raise ValueError("tube denoiser_steps must be in [0, 2]")

        times = trajectory_time_anchors(num_pts)
        valid_ids = torch.nonzero(
            (times >= 1.0) & (times <= 6.0 + 1e-6), as_tuple=False,
        ).flatten()
        positions = torch.linspace(0, valid_ids.numel() - 1, path_samples).round().long()
        self.register_buffer("sample_ids", valid_ids[positions], persistent=True)
        self.register_buffer("sample_times", times[valid_ids[positions]], persistent=True)
        self.register_buffer(
            "bspline_basis",
            _clamped_cubic_bspline_basis((times / 6.0).clamp_max(1.0)),
            persistent=True,
        )

        value_dim = dim // 2
        self.bev_value_proj = nn.Conv2d(bev_channels, value_dim, kernel_size=1)

        self.tube_input = nn.Sequential(
            nn.LayerNorm(value_dim * 2 * 5 + 13),
            nn.Linear(value_dim * 2 * 5 + 13, dim), nn.GELU(),
        )
        temporal_layer = nn.TransformerEncoderLayer(
            dim, 4, dim_feedforward=dim * 2, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=2)
        self.temporal_norm = nn.LayerNorm(dim)
        self.temporal_score = nn.Linear(dim, 1)

        self.token_type_embed = nn.Embedding(3, dim)
        self.token_pos = nn.Sequential(
            nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim),
        )
        self.token_value = nn.Linear(value_dim, dim)
        self.token_relative = nn.Sequential(
            nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim),
        )
        self.token_attention = nn.MultiheadAttention(
            dim, 4, dropout=dropout, batch_first=True,
        )
        self.token_norm = nn.LayerNorm(dim)
        mode_layer = nn.TransformerEncoderLayer(
            dim, 4, dim_feedforward=dim * 2, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.cross_mode = nn.TransformerEncoder(mode_layer, num_layers=1)

        self.step_embed = nn.Embedding(2, dim)
        self.denoiser_head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 6 * 2),
        )
        self.gain_head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2),
        )
        self.offroad_head = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1),
        )
        self.lane_head = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1),
        )
        self.offroad_penalty_raw = nn.Parameter(torch.tensor(-4.600166))
        self.lane_penalty_raw = nn.Parameter(torch.tensor(-4.600166))

        nn.init.zeros_(self.denoiser_head[-1].weight)
        nn.init.zeros_(self.denoiser_head[-1].bias)
        nn.init.zeros_(self.gain_head[-1].weight)
        nn.init.zeros_(self.gain_head[-1].bias)

        self.gain_head[-1].bias.data[1] = -0.43275213

    @staticmethod
    def _metric_to_grid(points):
        grid_x = 2.0 * (points[..., 1] + 15.0) / 30.0 - 1.0
        grid_y = 2.0 * (1.0 - points[..., 0] / 80.0) - 1.0
        return torch.stack([grid_x, grid_y], dim=-1)

    def _trajectory_geometry(self, trajectories):
        ids = self.sample_ids
        points = trajectories[:, :, ids]
        previous = trajectories[:, :, (ids - 1).clamp_min(0)]
        following = trajectories[:, :, (ids + 1).clamp_max(self.num_pts - 1)]
        tangent_raw = following - previous
        tangent = F.normalize(tangent_raw, dim=-1, eps=1e-5)
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)
        times = trajectory_time_anchors(
            self.num_pts, trajectories.device, trajectories.dtype
        )
        dt = (times[(ids + 1).clamp_max(self.num_pts - 1)] - times[
            (ids - 1).clamp_min(0)
        ]).clamp_min(1e-3)
        speed = tangent_raw.norm(dim=-1) / dt.view(1, 1, -1)
        prior_tangent = F.normalize(points - previous, dim=-1, eps=1e-5)
        next_tangent = F.normalize(following - points, dim=-1, eps=1e-5)
        cross = prior_tangent[..., 0] * next_tangent[..., 1] - prior_tangent[..., 1] * next_tangent[..., 0]


        curvature = cross / (
            0.5 * tangent_raw.norm(dim=-1).clamp_min(0.25)
        )
        offsets = trajectories.new_tensor([
            [0.0, 0.0], [2.25, 0.9], [2.25, -0.9],
            [-2.25, 0.9], [-2.25, -0.9],
        ])
        footprint = (
            points[:, :, :, None]
            + offsets[None, None, None, :, 0:1] * tangent[:, :, :, None]
            + offsets[None, None, None, :, 1:2] * normal[:, :, :, None]
        )
        return points, footprint, tangent, speed, curvature

    def _sample_tube(self, trajectories, bev_feature):
        B, M = trajectories.shape[:2]
        points, footprint, tangent, speed, curvature = self._trajectory_geometry(
            trajectories
        )
        grid = self._metric_to_grid(footprint)
        valid = grid.abs().le(1.0).all(dim=-1)
        values = self.bev_value_proj(bev_feature.detach())
        pooled_values = F.avg_pool2d(values, kernel_size=2, stride=2)
        flat_grid = grid.reshape(B, M * self.path_samples * 5, 1, 2)

        def sample(source):
            result = F.grid_sample(
                source, flat_grid, mode="bilinear", padding_mode="zeros",
                align_corners=False,
            )
            return result.squeeze(-1).transpose(1, 2).reshape(
                B, M, self.path_samples, 5, -1
            )

        fine = sample(values)
        coarse = sample(pooled_values)
        time = (self.sample_times.to(points) / 6.0).view(1, 1, -1, 1)
        geometry = torch.cat([
            points / points.new_tensor([80.0, 30.0]),
            time.expand(B, M, -1, -1),
            (speed / 30.0).unsqueeze(-1), tangent,
            curvature.clamp(-1.0, 1.0).unsqueeze(-1),
            valid.to(points.dtype),
            (1.0 - valid.to(points.dtype).mean(dim=-1, keepdim=True)),
        ], dim=-1)
        encoded = self.tube_input(torch.cat([
            fine.flatten(-2), coarse.flatten(-2), geometry,
        ], dim=-1))
        sequence = encoded.reshape(B * M, self.path_samples, self.dim)
        sequence = self.temporal_encoder(sequence)
        sequence = self.temporal_norm(sequence)
        sequence_valid = valid.any(dim=-1).reshape(B * M, self.path_samples)
        scores = self.temporal_score(sequence).squeeze(-1)
        scores = scores.masked_fill(~sequence_valid, -1e4)
        all_invalid = ~sequence_valid.any(dim=1)
        if all_invalid.any():
            scores[all_invalid] = 0.0
        weights = torch.softmax(scores, dim=-1)
        pooled = (sequence * weights[..., None]).sum(dim=1).reshape(B, M, self.dim)
        if self.ablation == "tube_zero":
            pooled = torch.zeros_like(pooled)
        elif self.ablation == "tube_shuffle":
            pooled = pooled.roll(shifts=max(1, B // 2), dims=0)
        return pooled, sequence.reshape(B, M, self.path_samples, self.dim), {
            "tube_points": points,
            "tube_footprint": footprint,
            "tube_sample_times": self.sample_times.to(points),
            "tube_valid_mask": valid,
            "tube_out_of_bounds": 1.0 - valid.to(points.dtype).mean(dim=(-1, -2)),
        }

    @staticmethod
    def _topk_nms(scores, count=8, threshold=0.05):
        B, _, H, W = scores.shape
        maxima = scores.eq(F.max_pool2d(scores, 3, stride=1, padding=1))
        ranked = scores.masked_fill(~maxima, -1.0).flatten(1)
        values, indices = ranked.topk(min(count, H * W), dim=1)
        if values.size(1) < count:
            pad = count - values.size(1)
            values = F.pad(values, (0, pad), value=-1.0)
            indices = F.pad(indices, (0, pad), value=0)
        valid = values >= threshold
        return values.clamp_min(0.0), indices, valid

    def _sparse_scene_tokens(self, bev_feature, bev_logits):
        B, _, H, W = bev_logits.shape
        probability = torch.sigmoid(bev_logits.detach().float())
        occupancy = probability[:, 0:1]
        drivable = probability[:, 1:2]
        lane = probability[:, 2:3]
        sobel_x = drivable.new_tensor([
            [-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0],
        ]).view(1, 1, 3, 3) / 8.0
        sobel_y = sobel_x.transpose(-1, -2)
        boundary = torch.sqrt(
            F.conv2d(drivable, sobel_x, padding=1).square()
            + F.conv2d(drivable, sobel_y, padding=1).square()
            + 1e-8
        )
        value_map = self.bev_value_proj(bev_feature.detach())
        features, positions, confidences, masks, types = [], [], [], [], []
        for type_id, score_map in enumerate((lane, boundary, occupancy)):
            score, index, valid = self._topk_nms(score_map, count=8)
            row = torch.div(index, W, rounding_mode="floor")
            col = index.remainder(W)
            forward = (1.0 - (row.to(score.dtype) + 0.5) / H) * 80.0
            lateral = (col.to(score.dtype) + 0.5) / W * 30.0 - 15.0
            xy = torch.stack([forward, lateral], dim=-1)
            flat_value = value_map.flatten(2).transpose(1, 2)
            gathered = flat_value.gather(
                1, index[..., None].expand(-1, -1, flat_value.size(-1))
            )
            type_tensor = torch.full_like(index, type_id)
            token = (
                self.token_value(gathered)
                + self.token_type_embed(type_tensor)
                + self.token_pos(torch.cat([
                    xy / xy.new_tensor([80.0, 30.0]), score[..., None],
                ], dim=-1))
            )
            type_name = ("lane", "boundary", "occupancy")[type_id]
            if self.ablation == f"{type_name}_zero":
                token = torch.zeros_like(token)
            elif self.ablation == f"{type_name}_shuffle":
                token = token.roll(shifts=max(1, B // 2), dims=0)
            features.append(token)
            positions.append(xy)
            confidences.append(score)
            masks.append(valid)
            types.append(type_tensor)
        return {
            "features": torch.cat(features, dim=1),
            "positions": torch.cat(positions, dim=1),
            "confidence": torch.cat(confidences, dim=1),
            "valid": torch.cat(masks, dim=1),
            "types": torch.cat(types, dim=1),
        }

    def _read_sparse_tokens(self, candidate, tube_points, tokens):
        B, M, _ = candidate.shape
        K = tokens["positions"].size(1)
        displacement = (
            tokens["positions"][:, None, :, None]
            - tube_points[:, :, None]
        )
        distance_by_time = displacement.norm(dim=-1)
        distance, nearest = distance_by_time.min(dim=-1)
        gather_index = nearest[..., None, None].expand(-1, -1, -1, 1, 2)
        nearest_delta = displacement.gather(3, gather_index).squeeze(3)
        nearest_time = self.sample_times.to(candidate)[nearest]
        relative = torch.cat([
            nearest_delta / nearest_delta.new_tensor([80.0, 30.0]),
            (distance / 12.0).unsqueeze(-1),
            (nearest_time / 6.0).unsqueeze(-1),
        ], dim=-1)
        key = tokens["features"][:, None].expand(-1, M, -1, -1)
        key = key + self.token_relative(relative)
        key = key.reshape(B * M, K, self.dim)
        query = candidate.reshape(B * M, 1, self.dim)
        key_padding = (
            ~tokens["valid"][:, None].expand(-1, M, -1)
            | distance.gt(12.0)
        ).reshape(B * M, K)
        all_masked = key_padding.all(dim=1)
        if all_masked.any():
            key_padding = key_padding.clone()
            key = key.clone()
            key_padding[all_masked, 0] = False
            key[all_masked, 0] = 0.0
        attended, _ = self.token_attention(
            query, key, key, key_padding_mask=key_padding, need_weights=False,
        )
        return self.token_norm(candidate + attended.reshape(B, M, self.dim)), distance

    def _encode_candidates(self, trajectories, bev_feature, tokens):
        candidate, _, diagnostics = self._sample_tube(trajectories, bev_feature)
        token_distance = None
        if self.use_sparse_tokens and tokens is not None:
            candidate, token_distance = self._read_sparse_tokens(
                candidate, diagnostics["tube_points"], tokens
            )
        candidate = self.cross_mode(candidate)
        diagnostics["sparse_token_distance"] = token_distance
        return candidate, diagnostics

    def _denoise(self, anchor, bev_feature, tokens):
        current = anchor
        total_delta = torch.zeros_like(anchor)
        step_deltas = []
        features, diagnostics = self._encode_candidates(current, bev_feature, tokens)
        for step in range(self.denoiser_steps):
            conditioned = features + self.step_embed.weight[step].view(1, 1, -1)
            controls = torch.tanh(self.denoiser_head(conditioned)).reshape(
                anchor.size(0), anchor.size(1), 6, 2
            )
            endpoint_scale = anchor.new_tensor(
                [4.0, 3.0] if step == 0 else [2.0, 1.5]
            )
            delta = torch.einsum("nc,bmcd->bmnd", self.bspline_basis.to(anchor), controls)
            progress = (
                trajectory_time_anchors(self.num_pts, anchor.device, anchor.dtype)
                / 6.0
            ).clamp(0.0, 1.0).view(1, 1, -1, 1)
            delta = delta * endpoint_scale.view(1, 1, 1, 2) * progress
            delta[:, 0] = 0.0
            current = current + delta
            current[:, :, 0] = 0.0
            current[:, 0] = anchor[:, 0]
            total_delta = total_delta + delta
            step_deltas.append(delta)
            features, diagnostics = self._encode_candidates(current, bev_feature, tokens)
        return current, total_delta, step_deltas, features, diagnostics

    def forward(self, legacy_trajectories, seed_trajectories, bev_feature,
                bev_logits, maneuver_ids=None):
        if bev_feature is None or bev_logits is None:
            raise ValueError("tube cost module requires BEV features and logits")





        legacy_input = legacy_trajectories
        legacy = legacy_input.detach().clone()
        legacy[:, 0] = legacy_input[:, 0]
        seed = seed_trajectories.detach()
        if self.denoiser_mode == "replace":
            anchor = seed.clone()
            anchor[:, 0] = legacy[:, 0]
        else:
            anchor = legacy
        tokens = self._sparse_scene_tokens(bev_feature, bev_logits) if self.use_sparse_tokens else None
        if self.denoiser_mode == "none" or self.denoiser_steps == 0:
            refined = anchor
            delta = torch.zeros_like(anchor)
            step_deltas = []
            features, diagnostics = self._encode_candidates(refined, bev_feature, tokens)
        else:
            refined, delta, step_deltas, features, diagnostics = self._denoise(
                anchor, bev_feature, tokens
            )
        refined = refined.clone()
        refined[:, 0] = legacy[:, 0]

        gain_raw = self.gain_head(features)
        gain_mean = gain_raw[..., 0]
        gain_q10 = gain_mean - F.softplus(gain_raw[..., 1])
        gain_mean = gain_mean.clone()
        gain_q10 = gain_q10.clone()
        gain_mean[:, 0] = 0.0
        gain_q10[:, 0] = 0.0
        offroad_cost = torch.sigmoid(self.offroad_head(features).squeeze(-1))
        lane_cost = torch.sigmoid(self.lane_head(features).squeeze(-1))
        score = gain_q10
        if self.factorized_costs:
            score = (
                score
                - F.softplus(self.offroad_penalty_raw) * offroad_cost
                - F.softplus(self.lane_penalty_raw) * lane_cost
            )
        threshold = torch.full_like(score, self.switch_threshold)
        stop = legacy[:, 0, 24].norm(dim=-1) < 2.0
        threshold[stop] = torch.maximum(
            threshold[stop], threshold.new_tensor(2.0)
        )
        selection_logits = score - threshold
        selection_logits = selection_logits.clone()
        selection_logits[:, 0] = 0.0
        return {
            "refined_trajectories": refined,
            "legacy_trajectories": legacy,
            "anchor_trajectories": anchor,
            "trajectory_delta": delta,
            "step_deltas": step_deltas,
            "gain_mean": gain_mean,
            "gain_q10": gain_q10,
            "selection_score": score,
            "selection_logits": selection_logits,
            "offroad_cost": offroad_cost,
            "lane_cost": lane_cost,
            "features": features,
            "tokens": tokens,
            **diagnostics,
        }


class JointHorizonCostHead(nn.Module):
    """Predict both endpoint errors using only deployable frozen features.

    Raw path features bypass LayerNorm so distance/speed magnitude is retained.
    The final layer starts at a constant: anchor-relative scores are then zero.
    """

    def __init__(self, dim, scene_dim, temporal_dim=1024):
        super().__init__()
        self.context = nn.Sequential(
            nn.LayerNorm(scene_dim), nn.Linear(scene_dim, 64), nn.GELU(),
        )
        self.motion = nn.Sequential(
            nn.LayerNorm(temporal_dim), nn.Linear(temporal_dim, 32), nn.GELU(),
        )
        self.candidate = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64), nn.GELU())
        self.predictor = nn.Sequential(
            nn.Linear(64 + 64 + 32 + 8 + 36, 128), nn.GELU(), nn.Dropout(.2),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(.2), nn.Linear(64, 2),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)

    def forward(self, candidates, geometry, scene, temporal, trajectories):
        path = torch.stack([
            interpolate_trajectory_at_time(trajectories.float(), float(t))
            for t in (1, 2, 3, 4, 5, 6)
        ], dim=-2)[..., :2]
        relative = path - path[:, :1]
        velocity = torch.cat([path[..., :1, :], path[..., 1:, :] - path[..., :-1, :]], dim=-2)
        paths = torch.cat([path / 30., relative / 15., velocity / 10.], dim=-1).flatten(-2)
        context = self.context(scene.float())[:, None].expand(-1, candidates.size(1), -1)
        if temporal is None:
            motion = torch.zeros_like(context[..., :32])
        else:
            motion = self.motion(temporal[:, -1].float() - temporal[:, 0].float())
            motion = motion[:, None].expand(-1, candidates.size(1), -1)
        features = torch.cat([
            self.candidate(candidates.float()), context, motion, geometry.float(), paths,
        ], dim=-1)
        return 5. * F.softplus(self.predictor(features))


class SpatialCandidateCostHead(nn.Module):
    """Candidate-conditioned attention over compact 5-frame image grids.

    The grids are pooled, pretrained layer3 projection features (512 channels
    x 8 x 16
    per frame).  Keeping this branch separate from the legacy tube scorer lets
    us train a selector without changing candidate generation or the anchor.
    """

    def __init__(self, dim, in_channels=512, frames=5, grid_h=8, grid_w=16,
                 width=128, use_delta=True, scene_dim=1551, temporal_dim=1024,
                 use_context=True, use_context_residual=True,
                 use_token_encoder=True):
        super().__init__()
        self.width = width
        self.grid_hw = (grid_h, grid_w)
        self.token_proj = nn.Sequential(
            nn.LayerNorm(in_channels), nn.Linear(in_channels, width), nn.GELU(),
        )
        self.delta_proj = (nn.Sequential(
            nn.LayerNorm(in_channels), nn.Linear(in_channels, width), nn.GELU(),
        ) if use_delta else None)






        self.token_encoder = (nn.Sequential(
            nn.Conv3d(
                width, width, kernel_size=3, padding=1,
                groups=width, bias=False,
            ),
            nn.GroupNorm(8 if width % 8 == 0 else 1, width),
            nn.GELU(),
            nn.Conv3d(width, width, kernel_size=1),
        ) if use_token_encoder else None)
        if self.token_encoder is not None:
            nn.init.zeros_(self.token_encoder[-1].weight)
            nn.init.zeros_(self.token_encoder[-1].bias)
        self.query_proj = nn.Sequential(
            nn.LayerNorm(dim + 8 + 36), nn.Linear(dim + 8 + 36, width), nn.GELU(),
        )





        self.scene_context = (nn.Sequential(
            nn.LayerNorm(scene_dim), nn.Linear(scene_dim, width), nn.GELU(),
        ) if use_context else None)
        self.temporal_context = (nn.Sequential(
            nn.LayerNorm(temporal_dim * 2), nn.Linear(temporal_dim * 2, width), nn.GELU(),
        ) if use_context else None)
        if use_context:
            nn.init.zeros_(self.scene_context[1].weight)
            nn.init.zeros_(self.scene_context[1].bias)
            nn.init.zeros_(self.temporal_context[1].weight)
            nn.init.zeros_(self.temporal_context[1].bias)
        self.frame_embed = nn.Embedding(frames, width)
        self.spatial_embed = nn.Parameter(torch.zeros(grid_h * grid_w, width))
        nn.init.normal_(self.spatial_embed, std=0.02)
        self.attention = nn.MultiheadAttention(width, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        hidden = 64 if width == 64 else 96
        self.predictor = nn.Sequential(
            nn.LayerNorm(width * 2), nn.Linear(width * 2, hidden), nn.GELU(),
            nn.Linear(hidden, 2),
        )
        self.context_predictor = (nn.Sequential(
            nn.LayerNorm(width * 7), nn.Linear(width * 7, width * 2), nn.GELU(),
            nn.Dropout(.2), nn.Linear(width * 2, width), nn.GELU(),
            nn.Linear(width, 2),
        ) if use_context and use_context_residual else None)

        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)
        if self.context_predictor is not None:
            nn.init.zeros_(self.context_predictor[-1].weight)
            nn.init.zeros_(self.context_predictor[-1].bias)

    def forward(self, candidates, geometry, trajectories, spatial_tokens,
                scene=None, temporal=None):
        B, M, _ = candidates.shape
        path = torch.stack([
            interpolate_trajectory_at_time(trajectories.float(), float(t))
            for t in (1, 2, 3, 4, 5, 6)
        ], dim=-2)[..., :2]
        relative = path - path[:, :1]
        velocity = torch.cat([
            path[..., :1, :], path[..., 1:, :] - path[..., :-1, :]
        ], dim=-2)
        path_features = torch.cat([
            path / 30., relative / 15., velocity / 10.,
        ], dim=-1).flatten(-2)
        candidate_query = self.query_proj(torch.cat([
            candidates.float(), geometry.float(), path_features,
        ], dim=-1))
        query = candidate_query
        scene_context = query.new_zeros(B, self.width)
        if self.scene_context is not None and scene is not None:
            scene_context = self.scene_context(scene.float())
            query = query + scene_context[:, None]
        temporal_context = query.new_zeros(B, self.width)
        if self.temporal_context is not None and temporal is not None:
            ordered_motion = torch.cat([
                temporal[:, -1].float(),
                temporal[:, -1].float() - temporal[:, 0].float(),
            ], dim=-1)
            temporal_context = self.temporal_context(ordered_motion)
            query = query + temporal_context[:, None]
        if (spatial_tokens.ndim != 5 or spatial_tokens.shape[1] != 5
                or spatial_tokens.size(2) != self.token_proj[1].in_features
                or tuple(spatial_tokens.shape[-2:]) != self.grid_hw):
            raise ValueError(
                "selector spatial history shape does not match its checkpoint: "
                f"{tuple(spatial_tokens.shape)}"
            )
        tokens = spatial_tokens.float().flatten(3).transpose(2, 3)

        raw_tokens = tokens
        tokens = self.token_proj(raw_tokens)
        if self.delta_proj is not None:
            delta = torch.cat([torch.zeros_like(raw_tokens[:, :1]), raw_tokens[:, 1:] - raw_tokens[:, :-1]], dim=1)
            tokens = tokens + self.delta_proj(delta)
        if self.token_encoder is not None:
            grid_h, grid_w = self.grid_hw
            grid = tokens.reshape(B, tokens.size(1), grid_h, grid_w, self.width)
            grid = grid.permute(0, 4, 1, 2, 3).contiguous()
            update = self.token_encoder(grid).permute(0, 2, 3, 4, 1)
            tokens = tokens + update.reshape_as(tokens)
        HxW = tokens.size(2)
        pos = self.spatial_embed[:HxW].view(1, 1, HxW, -1)
        frame = self.frame_embed.weight[:tokens.size(1)].view(1, -1, 1, self.width)
        tokens = (tokens + pos + frame).reshape(B, -1, self.width)
        attended, _ = self.attention(
            query, tokens, tokens, need_weights=False
        )
        attended = self.norm(attended)
        result = 5. * F.softplus(self.predictor(torch.cat([query, attended], dim=-1)))
        if self.context_predictor is not None:
            scene_context = scene_context[:, None].expand(-1, M, -1)
            temporal_context = temporal_context[:, None].expand(-1, M, -1)
            interaction = torch.cat([
                candidate_query, attended, scene_context, temporal_context,
                candidate_query * scene_context,
                candidate_query * temporal_context,
                attended * scene_context,
            ], dim=-1)
            result = result + self.context_predictor(interaction)
        return result

    @classmethod
    def from_saved_state(cls, dim, state, prefix):
        weight = state[prefix + "token_proj.1.weight"]
        points = state[prefix + "spatial_embed"].size(0)
        grid_h, grid_w = {32: (4, 8), 128: (8, 16)}[points]
        use_context = prefix + "scene_context.1.weight" in state
        use_context_residual = prefix + "context_predictor.1.weight" in state
        use_token_encoder = prefix + "token_encoder.0.weight" in state
        return cls(dim, in_channels=weight.size(1), width=weight.size(0),
                   grid_h=grid_h, grid_w=grid_w,
                   use_delta=prefix + "delta_proj.1.weight" in state,
                   use_context=use_context,
                   use_context_residual=use_context_residual,
                   use_token_encoder=use_token_encoder,
                   scene_dim=(state[prefix + "scene_context.1.weight"].size(1)
                              if use_context else 1551),
                   temporal_dim=(state[prefix + "temporal_context.1.weight"].size(1) // 2
                                 if use_context else 1024))


class OdometryCandidateCostHead(nn.Module):
    """Predict endpoint costs from causal ego odometry and candidate motion.

    The five poses/timestamps end at the planning frame.  Future trajectory
    labels never enter this module; they are only used by the training script
    as detached ranking targets.
    """

    def __init__(self, width=64, feature_version=1):
        super().__init__()
        if feature_version not in (1, 2):
            raise ValueError("Unsupported odometry feature version")
        self.feature_version = feature_version
        self.history = nn.Sequential(

            nn.Identity(), nn.Linear(27 if feature_version == 1 else 40, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
        )
        self.candidate = nn.Sequential(
            nn.Identity(), nn.Linear(48 if feature_version == 1 else 90, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
        )
        self.predictor = nn.Sequential(
            nn.LayerNorm(width * 4), nn.Linear(width * 4, width * 2), nn.GELU(),
            nn.Dropout(.1), nn.Linear(width * 2, width), nn.GELU(),
            nn.Linear(width, 2),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)

    @classmethod
    def from_saved_state(cls, state, prefix):
        weight = state[prefix + "history.1.weight"]
        version = {27: 1, 40: 2}.get(weight.size(1))
        if version is None:
            raise ValueError("Unknown odometry history feature dimension")
        return cls(width=weight.size(0), feature_version=version)

    @staticmethod
    def _history_features(poses, times):
        if poses.ndim != 4 or tuple(poses.shape[1:]) != (5, 4, 4):
            raise ValueError("history_ego_pose must have shape [B,5,4,4]")
        if times.ndim != 2 or times.shape[1] != 5:
            raise ValueError("history_time_s must have shape [B,5]")
        if poses.shape[0] != times.shape[0]:
            raise ValueError("history pose/time batch sizes must match")
        poses, times = poses.float(), times.float()
        dt = times[:, 1:] - times[:, :-1]
        if (not bool(torch.isfinite(poses).all() & torch.isfinite(times).all())
                or bool((dt <= 0).any()) or bool((times[:, -1].abs() > 1e-5).any())):
            raise ValueError("history must be finite, ordered, and end at planning time zero")
        position = poses[:, :, :2, 3]
        yaw = torch.atan2(poses[:, :, 1, 0], poses[:, :, 0, 0])


        dyaw = torch.atan2(
            torch.sin(yaw[:, 1:] - yaw[:, :-1]),
            torch.cos(yaw[:, 1:] - yaw[:, :-1]),
        )
        velocity = (position[:, 1:] - position[:, :-1]) / dt[..., None]
        yaw_rate = dyaw / dt
        return torch.cat([
            (position / 10.).flatten(1), yaw.flatten(1),
            (velocity / 10.).flatten(1), yaw_rate.flatten(1),
        ], dim=-1), velocity[:, -1], yaw_rate[:, -1]

    @staticmethod
    def _candidate_features(trajectories, last_velocity, last_yaw_rate):
        path = torch.stack([
            interpolate_trajectory_at_time(trajectories.float(), float(t))
            for t in (1, 2, 3, 4, 5, 6)
        ], dim=-2)[..., :2]
        velocity = torch.cat([path[..., :1, :], path[..., 1:, :] - path[..., :-1, :]], -2)
        acceleration = torch.cat([
            torch.zeros_like(velocity[..., :1, :]),
            velocity[..., 1:, :] - velocity[..., :-1, :],
        ], -2)
        horizon = torch.arange(1., 7., device=path.device, dtype=path.dtype)[None, :, None]
        angle = last_yaw_rate[:, None] * horizon[..., 0]
        forward = horizon[..., 0] * torch.sinc(angle / torch.pi)
        sideways = (horizon[..., 0] * .5 * angle
                    * torch.sinc(angle / (2 * torch.pi)).square())
        physics = torch.stack([
            forward * last_velocity[:, None, 0] - sideways * last_velocity[:, None, 1],
            sideways * last_velocity[:, None, 0] + forward * last_velocity[:, None, 1],
        ], -1)
        physics_delta = path - physics[:, None]
        return torch.cat([
            path / 30., velocity / 10., acceleration / 5., physics_delta / 15.,
        ], dim=-1).flatten(-2)

    def forward(self, trajectories, history_pose, history_time_s):
        history, velocity, yaw_rate = self._history_features(history_pose, history_time_s)
        if self.feature_version == 1:
            candidate = self._candidate_features(trajectories, velocity, yaw_rate)
        else:


            times = history_time_s.float()
            dt = times[:, 1:] - times[:, :-1]
            mid_dt = .5 * (dt[:, 1:] + dt[:, :-1])
            positions = history_pose.float()[:, :, :2, 3]
            velocities = (positions[:, 1:] - positions[:, :-1]) / dt[..., None]
            acceleration = (velocities[:, 1:] - velocities[:, :-1]) / mid_dt[..., None]
            yaw = torch.atan2(history_pose[:, :, 1, 0], history_pose[:, :, 0, 0])
            dyaw = torch.atan2(torch.sin(yaw[:, 1:] - yaw[:, :-1]),
                              torch.cos(yaw[:, 1:] - yaw[:, :-1]))
            omega = dyaw / dt
            yaw_acceleration = (omega[:, 1:] - omega[:, :-1]) / mid_dt
            history = torch.cat([history, (acceleration / 5.).flatten(1),
                                 yaw_acceleration, dt], -1)



            horizons = trajectories.new_tensor([.5, 1., 1.5, 2., 2.5, 3., 4., 5., 6.]).float()
            path = torch.stack([interpolate_trajectory_at_time(trajectories.float(), t)
                                for t in (.5, 1., 1.5, 2., 2.5, 3., 4., 5., 6.)], -2)[..., :2]
            step_dt = torch.diff(torch.cat([horizons.new_zeros(1), horizons]))
            path_velocity = torch.diff(torch.cat([torch.zeros_like(path[..., :1, :]), path], -2), dim=-2)
            path_velocity = path_velocity / step_dt[:, None]
            candidate_mid_dt = .5 * (step_dt[1:] + step_dt[:-1])
            path_acceleration = torch.cat([torch.zeros_like(path_velocity[..., :1, :]),
                torch.diff(path_velocity, dim=-2) / candidate_mid_dt[:, None]], -2)
            angle = yaw_rate[:, None] * horizons
            forward = horizons * torch.sinc(angle / torch.pi)
            sideways = horizons * .5 * angle * torch.sinc(angle / (2 * torch.pi)).square()
            turn_path = torch.stack([
                forward * velocity[:, None, 0] - sideways * velocity[:, None, 1],
                sideways * velocity[:, None, 0] + forward * velocity[:, None, 1]], -1)
            acc_path = (velocity[:, None] * horizons[:, None]
                        + .5 * acceleration[:, -1:].clamp(-8., 8.) * horizons[:, None].square())
            candidate = torch.cat([path / 30., path_velocity / 10., path_acceleration / 5.,
                (path - turn_path[:, None]) / 15., (path - acc_path[:, None]) / 15.], -1).flatten(-2)
        candidate_encoded = self.candidate(candidate)
        history_encoded = self.history(history)[:, None].expand_as(candidate_encoded)
        fused = torch.cat([
            candidate_encoded, history_encoded,
            candidate_encoded * history_encoded,
            candidate_encoded - history_encoded,
        ], dim=-1)
        return 5. * F.softplus(self.predictor(fused))


class CandidatePairRankHead(nn.Module):
    """Scene-conditioned pair comparisons with an anchor-relative residual."""

    def __init__(self, dim, scene_dim, temporal_dim=1024):
        super().__init__()
        self.scene_proj = nn.Sequential(
            nn.LayerNorm(scene_dim), nn.Linear(scene_dim, dim), nn.GELU(),
        )
        self.candidate_norm = nn.LayerNorm(dim)





        self.temporal_proj = nn.Sequential(
            nn.LayerNorm(temporal_dim), nn.Linear(temporal_dim, dim), nn.GELU(),
        )
        self.motion_proj = nn.Sequential(
            nn.LayerNorm(temporal_dim), nn.Linear(temporal_dim, dim), nn.GELU(),
        )
        self.time_proj = nn.Linear(1, dim, bias=False)
        self.temporal_attention = nn.MultiheadAttention(
            dim, num_heads=4, dropout=0.0, batch_first=True,
        )
        self.temporal_norm = nn.LayerNorm(dim)
        self.temporal_residual_scale = nn.Parameter(torch.tensor(0.0))


        self.path_proj = nn.Sequential(
            nn.LayerNorm(24), nn.Linear(24, dim), nn.GELU(), nn.Linear(dim, dim),
        )
        self.path_residual_scale = nn.Parameter(torch.tensor(0.0))
        self.horizon_cost_head = JointHorizonCostHead(dim, scene_dim, temporal_dim)

        self.register_buffer("horizon_cost_scale", torch.tensor(0.0))
        self.register_buffer("horizon_cost_weights", torch.tensor([1.0, .4]))
        self.spatial_cost_head = SpatialCandidateCostHead(
            dim, scene_dim=scene_dim, temporal_dim=temporal_dim,
        )
        self.register_buffer("spatial_cost_scale", torch.tensor(0.0))
        self.register_buffer("spatial_cost_weights", torch.tensor([1.0, .4]))
        self.motion_cost_head = OdometryCandidateCostHead()
        self.register_buffer("motion_cost_scale", torch.tensor(0.0))
        self.register_buffer("motion_cost_weights", torch.tensor([1.0, .4]))
        self.pair_head = nn.Sequential(
            nn.Linear(dim * 4 + 8, dim), nn.GELU(), nn.Linear(dim, 1),
        )

        nn.init.zeros_(self.pair_head[-1].weight)
        nn.init.zeros_(self.pair_head[-1].bias)

    def forward(self, candidates, geometry, scene, temporal=None, trajectories=None,
                spatial_tokens=None, history_pose=None, history_time_s=None):
        batch, modes, dim = candidates.shape
        tokens = self.candidate_norm(candidates.float())
        if trajectories is not None:
            path = torch.stack([
                interpolate_trajectory_at_time(trajectories.float(), float(t))
                for t in (1, 2, 3, 4, 5, 6)
            ], dim=-2)[..., :2]
            relative = path - path[:, :1]
            path_features = torch.cat([path / 30., relative / 15.], dim=-1)
            tokens = tokens + self.path_residual_scale * self.path_proj(
                path_features.flatten(-2),
            )
        if temporal is not None:
            temporal = temporal.float()
            delta = torch.cat([
                torch.zeros_like(temporal[:, :1]), temporal[:, 1:] - temporal[:, :-1],
            ], dim=1)
            time = torch.linspace(-1., 0., temporal.size(1), device=temporal.device)
            memory = (self.temporal_proj(temporal) + self.motion_proj(delta)
                      + self.time_proj(time[None, :, None]))
            query = tokens.reshape(batch * modes, 1, dim)
            key_value = memory[:, None].expand(
                -1, modes, -1, -1,
            ).reshape(batch * modes, temporal.size(1), dim)
            attended, _ = self.temporal_attention(
                query, key_value, key_value, need_weights=False,
            )
            temporal_update = self.temporal_norm(
                attended.reshape(batch, modes, dim),
            )
            tokens = tokens + self.temporal_residual_scale * temporal_update
        left = tokens[:, :, None].expand(-1, -1, modes, -1)
        right = tokens[:, None, :].expand(-1, modes, -1, -1)
        context = self.scene_proj(scene.float())[:, None, None].expand(
            batch, modes, modes, dim,
        )
        relative_geometry = geometry[:, :, None] - geometry[:, None, :]
        pairs = torch.cat([
            left, right, left - right, context, relative_geometry.float(),
        ], dim=-1)
        raw = self.pair_head(pairs).squeeze(-1)


        preference = 0.5 * (raw - raw.transpose(1, 2))
        utility = preference.sum(dim=-1) / max(modes - 1, 1)
        result = utility - utility[:, :1]
        if trajectories is not None and bool(self.horizon_cost_scale.detach().ne(0)):
            errors = self.horizon_cost_head(candidates, geometry, scene, temporal, trajectories)
            cost = (errors * self.horizon_cost_weights).sum(-1)
            result = result + self.horizon_cost_scale * (cost[:, :1] - cost)
        if (trajectories is not None and spatial_tokens is not None
                and bool(self.spatial_cost_scale.detach().ne(0))):
            spatial_errors = self.spatial_cost_head(
                candidates, geometry, trajectories, spatial_tokens,
                scene=scene, temporal=temporal,
            )
            spatial_cost = (spatial_errors * self.spatial_cost_weights).sum(-1)
            result = result + self.spatial_cost_scale * (
                spatial_cost[:, :1] - spatial_cost
            )
        if bool(self.motion_cost_scale.detach().ne(0)):
            if trajectories is None or history_pose is None or history_time_s is None:
                raise ValueError("motion selector requires trajectories, history_ego_pose and history_time_s")
            motion_errors = self.motion_cost_head(
                trajectories, history_pose, history_time_s,
            )
            motion_cost = (motion_errors * self.motion_cost_weights).sum(-1)
            result = result + self.motion_cost_scale * (
                motion_cost[:, :1] - motion_cost
            )
        return result


class AnchorDecisionGate(nn.Module):
    """A shared alternative-score offset that cannot change alternative order."""

    def __init__(self, dim, scene_dim):
        super().__init__()
        self.scene_proj = nn.Sequential(
            nn.LayerNorm(scene_dim), nn.Linear(scene_dim, dim), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(dim * 4 + 20, dim), nn.GELU(), nn.Linear(dim, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, tokens, geometry, scene, scores, stop_anchor):
        rows = torch.arange(len(tokens), device=tokens.device)
        best = scores[:, 1:].argmax(dim=1) + 1
        anchor, alternative = tokens[:, 0].float(), tokens[rows, best].float()
        best_score = scores[rows, best].float()
        statistics = torch.stack([
            best_score, scores[:, 1:].float().mean(dim=1),
            scores[:, 1:].float().std(dim=1, unbiased=False), stop_anchor.float(),
        ], dim=-1)
        features = torch.cat([
            anchor, alternative, alternative - anchor,
            self.scene_proj(scene.float()), geometry[:, 0].float(),
            geometry[rows, best].float(), statistics,
        ], dim=-1)
        return self.head(features).squeeze(-1)


class CounterfactualFutureTubeModule(TrajectoryTubeCostModule):
    """Frozen-candidate future affordance scorer used by DynaPilot v11.

    This module intentionally does not modify candidate geometry.  It predicts
    candidate-conditioned future costs and exposes a conservative switch score;
    candidate zero is always the exact legacy anchor.
    """

    def __init__(self, num_modes=6, num_pts=33, bev_channels=512,
                 temporal_dim=1024, dim=128, path_samples=12,
                 switch_threshold=0.0, gain_quantile=0.1, dropout=0.2,
                 alpha=0.05, use_bev_history=False,
                 selector_blend=0.0, scene_goal_blend=0.0):
        super().__init__(
            num_modes=num_modes, num_pts=num_pts, bev_channels=bev_channels,
            dim=dim, path_samples=path_samples, sparse_tokens=False,
            denoiser_mode="none", denoiser_steps=0, factorized_costs=False,
            switch_threshold=switch_threshold, gain_quantile=gain_quantile,
            dropout=dropout,
        )
        self.alpha = float(alpha)
        self.use_bev_history = bool(use_bev_history)





        self.selector_blend = float(max(0.0, min(1.0, selector_blend)))



        self.scene_goal_blend = float(max(0.0, min(1.0, scene_goal_blend)))
        self.temporal_proj = nn.Sequential(
            nn.LayerNorm(temporal_dim), nn.Linear(temporal_dim, dim), nn.GELU()
        )
        self.temporal_attention = nn.MultiheadAttention(
            dim, num_heads=4, dropout=dropout, batch_first=True
        )
        self.temporal_norm = nn.LayerNorm(dim)
        if self.use_bev_history:
            self.history_frame_embed = nn.Embedding(5, dim)
            self.history_attention = nn.MultiheadAttention(
                dim, num_heads=4, dropout=dropout, batch_first=True
            )
            self.history_norm = nn.LayerNorm(dim)
        self.route_proj = nn.Sequential(
            nn.LayerNorm(6), nn.Linear(6, dim), nn.GELU()
        )
        self.maneuver_embed = nn.Embedding(4, dim)
        self.future_head = nn.Sequential(
            nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim, 4)
        )
        self.future_pool = nn.Sequential(
            nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim), nn.GELU()
        )
        self.current_bev_logit_proj = nn.Sequential(
            nn.LayerNorm(15), nn.Linear(15, dim), nn.GELU()
        )
        self.counterfactual_gain_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim, 2)
        )




        self.candidate_fde_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),


            nn.Identity(), nn.Linear(dim, 1)
        )






        self.candidate_geometry_proj = nn.Sequential(
            nn.Identity(), nn.Linear(8, dim), nn.GELU()
        )






        self.candidate_fde_geometry_head = nn.Sequential(
            nn.Identity(), nn.Linear(8, dim // 2), nn.GELU(),
            nn.Identity(), nn.Linear(dim // 2, 1),
        )


        self.candidate_gate_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim // 2), nn.GELU(),
            nn.Linear(dim // 2, 1),
        )




        self.register_buffer(
            "candidate_geometry_scale",
            torch.tensor([50.0, 25.0, 50.0, 25.0, 50.0, 25.0, 50.0, 50.0]),
            persistent=True,
        )
        self.scene_endpoint_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
            nn.Linear(dim, 2),
        )







        scene_context_dim = dim * 5 + 1024







        self.scene_route_proj = nn.Sequential(
            nn.LayerNorm(15), nn.Linear(15, dim), nn.GELU(),
        )
        self.scene_context_proj = nn.Sequential(
            nn.LayerNorm(scene_context_dim), nn.Linear(scene_context_dim, dim),
            nn.GELU(),
        )
        self.hazard_scale_raw = nn.Parameter(torch.tensor(-2.2521685))
        self.drive_scale_raw = nn.Parameter(torch.tensor(-2.2521685))
        self.lane_scale_raw = nn.Parameter(torch.tensor(-2.2521685))
        self.occupancy_scale_raw = nn.Parameter(torch.tensor(-2.2521685))
        self.register_buffer(
            "risk_time_weights", torch.linspace(0.5, 1.5, path_samples),
            persistent=True,
        )
        self.register_buffer(
            "perturbation_bank",
            torch.tensor([
                [-0.50, 0.0, 0.0], [-0.25, 0.0, 0.0],
                [0.25, 0.0, 0.0], [0.50, 0.0, 0.0],
                [0.0, -0.50, 0.0], [0.0, 0.50, 0.0],
                [0.0, 0.0, -0.35], [0.0, 0.0, 0.35],
            ], dtype=torch.float32),
            persistent=True,
        )
        self.ablation = "full"
        self._zero_last_layers()




        nn.init.zeros_(self.candidate_fde_head[-1].weight)
        nn.init.constant_(
            self.candidate_fde_head[-1].bias,
            float(math.log(math.expm1(7.0))),
        )
        nn.init.zeros_(self.candidate_fde_geometry_head[-1].weight)
        nn.init.zeros_(self.candidate_fde_geometry_head[-1].bias)
        nn.init.zeros_(self.candidate_gate_head[-1].weight)
        nn.init.zeros_(self.candidate_gate_head[-1].bias)
        nn.init.zeros_(self.scene_endpoint_head[-1].weight)
        nn.init.zeros_(self.scene_endpoint_head[-1].bias)
        self.candidate_pair_rank_head = CandidatePairRankHead(
            dim, dim * 4 + bev_channels * 2 + 15, temporal_dim=temporal_dim,
        )
        self.anchor_decision_gate = AnchorDecisionGate(
            dim, dim * 4 + bev_channels * 2 + 15,
        )

    def _zero_last_layers(self):

        nn.init.zeros_(self.counterfactual_gain_head[-1].weight)
        nn.init.zeros_(self.counterfactual_gain_head[-1].bias)

    def _future_costs(self, future_logits):
        probability = torch.sigmoid(future_logits.float())
        drive = 1.0 - probability[..., 0]
        lane = 1.0 - probability[..., 1]
        occupancy = probability[..., 2]
        hazard = probability[..., 3]
        weights = self.risk_time_weights.to(probability).view(1, 1, -1)
        normalizer = weights.sum().clamp_min(1e-6)
        return torch.stack([
            (drive * weights).sum(dim=-1) / normalizer,
            (lane * weights).sum(dim=-1) / normalizer,
            (occupancy * weights).sum(dim=-1) / normalizer,
            (hazard * weights).sum(dim=-1) / normalizer,
        ], dim=-1)

    def _candidate_route_context(self, trajectories, route_probs, maneuver_ids):
        B, M = trajectories.shape[:2]
        if route_probs is None:
            route_probs = trajectories.new_zeros(B, 5)
        endpoint = interpolate_trajectory_at_time(trajectories, 6.0)
        lateral = endpoint[..., 1]
        distance = endpoint.norm(dim=-1)
        compatibility_by_route = torch.stack([
            torch.exp(-lateral.abs() / 3.0),
            torch.sigmoid(lateral / 2.0),
            torch.sigmoid(-lateral / 2.0),
            torch.exp(-distance / 5.0),
            torch.ones_like(lateral),
        ], dim=-1)
        compatibility = (
            route_probs[:, None].to(compatibility_by_route)
            * compatibility_by_route
        ).sum(dim=-1, keepdim=True)
        route_input = torch.cat([
            route_probs[:, None].expand(-1, M, -1).to(trajectories),
            compatibility,
        ], dim=-1)
        context = self.route_proj(route_input.float()).to(trajectories)
        if maneuver_ids is not None:
            context = context + self.maneuver_embed(maneuver_ids.clamp(0, 3))
        return context

    def _candidate_endpoint_geometry(self, trajectories):
        endpoint = interpolate_trajectory_at_time(trajectories, 6.0)
        anchor_endpoint = endpoint[:, :1]
        relative_endpoint = endpoint - anchor_endpoint
        geometry = torch.cat([
            endpoint,
            relative_endpoint,
            endpoint.norm(dim=-1, keepdim=True),
            endpoint[..., 1:2],
            relative_endpoint.norm(dim=-1, keepdim=True),
            endpoint[..., 0:1],
        ], dim=-1)
        return geometry / self.candidate_geometry_scale.to(geometry)

    def _score_trajectories(self, trajectories, bev_feature, bev_logits,
                            temporal, route_context, bev_history=None):
        candidate, sequence, diagnostics = self._sample_tube(
            trajectories, bev_feature
        )
        B, M, T, D = sequence.shape
        if self.ablation == "tube_zero":
            sequence = torch.zeros_like(sequence)
        elif self.ablation == "tube_shuffle":
            sequence = sequence.roll(shifts=max(1, B // 2), dims=0)
        footprint_grid = self._metric_to_grid(
            diagnostics["tube_footprint"]
        ).reshape(B, M * T * 5, 1, 2)
        current_logits = F.grid_sample(
            torch.sigmoid(bev_logits.detach().float()), footprint_grid,
            mode="bilinear", padding_mode="zeros", align_corners=False,
        ).squeeze(-1).transpose(1, 2).reshape(B, M, T, 5 * 3)
        sequence = sequence + self.current_bev_logit_proj(
            current_logits
        ).to(sequence)
        if self.use_bev_history and bev_history is not None:
            history_sequences = []
            for frame in range(bev_history.size(1)):
                _, frame_sequence, _ = self._sample_tube(
                    trajectories, bev_history[:, frame]
                )
                history_sequences.append(frame_sequence)
            history = torch.stack(history_sequences, dim=-2)
            frame_ids = torch.arange(
                history.size(-2), device=history.device
            ).clamp_max(self.history_frame_embed.num_embeddings - 1)
            history = history + self.history_frame_embed(frame_ids).view(
                1, 1, 1, history.size(-2), D
            )
            history_query = sequence.reshape(B * M * T, 1, D)
            history_kv = history.reshape(B * M * T, history.size(-2), D)
            if self.ablation == "history_zero":
                history_kv = torch.zeros_like(history_kv)
            elif self.ablation == "history_shuffle":
                shuffled = history.roll(shifts=max(1, B // 2), dims=0)
                history_kv = shuffled.reshape(B * M * T, history.size(-2), D)
            history_attended, _ = self.history_attention(
                history_query, history_kv, history_kv, need_weights=False
            )
            sequence = self.history_norm(
                sequence + history_attended.reshape(B, M, T, D)
            )
        query = sequence.reshape(B * M, T, D)
        key_value = temporal[:, None].expand(-1, M, -1, -1).reshape(
            B * M, temporal.size(1), D
        )
        attended, _ = self.temporal_attention(
            query, key_value, key_value, need_weights=False
        )
        sequence = self.temporal_norm(
            sequence + attended.reshape(B, M, T, D)
        )
        route = route_context[:, :, None].expand(-1, -1, T, -1)
        sequence_with_context = torch.cat([sequence, route], dim=-1)
        future_logits = self.future_head(sequence_with_context)
        pooled = self.future_pool(sequence_with_context.mean(dim=2))




        endpoint_geometry = self._candidate_endpoint_geometry(trajectories)




        pooled = self.cross_mode(pooled + candidate)
        geometry = self.candidate_geometry_proj(endpoint_geometry.float()).to(pooled)
        fde_pooled = pooled + geometry
        return future_logits, (pooled, fde_pooled), diagnostics

    def _perturb_trajectories(self, trajectories):
        B, M, N, _ = trajectories.shape
        previous = torch.cat([trajectories[:, :, :1], trajectories[:, :, :-1]], dim=2)
        following = torch.cat([trajectories[:, :, 1:], trajectories[:, :, -1:]], dim=2)
        tangent = F.normalize(following - previous, dim=-1, eps=1e-5)
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)
        choice = torch.randint(
            self.perturbation_bank.size(0), (B, M), device=trajectories.device
        )
        amount = self.perturbation_bank.to(trajectories)[choice]
        amount[:, 0] = 0.0
        progress = (
            trajectory_time_anchors(N, trajectories.device, trajectories.dtype)
            / 6.0
        ).clamp(0.0, 1.0).view(1, 1, N, 1)
        lateral = amount[..., 0, None, None] * normal * progress
        longitudinal = amount[..., 1, None, None] * tangent * progress
        curvature = amount[..., 2, None, None] * normal * progress.square()
        perturbed = trajectories + lateral + longitudinal + curvature
        perturbed[:, :, 0] = trajectories[:, :, 0]
        perturbed[:, 0] = trajectories[:, 0]
        return perturbed, amount.norm(dim=-1)

    def forward(self, legacy_trajectories, seed_trajectories, bev_feature,
                bev_logits, temporal_feat, route_probs=None,
                visual_route_probs=None,
                maneuver_ids=None, bev_history=None, selector_spatial_history=None,
                history_pose=None, history_time_s=None):
        del seed_trajectories
        if bev_feature is None or bev_logits is None:
            raise ValueError("future tube module requires BEV features and logits")






        legacy = torch.cat(
            [legacy_trajectories[:, :1], legacy_trajectories[:, 1:].detach()],
            dim=1,
        )
        B, M = legacy.shape[:2]
        if getattr(self, "candidate_only", False):



            zeros = legacy.new_zeros(B, M)
            return {
                "refined_trajectories": legacy,
                "legacy_trajectories": legacy,
                "anchor_trajectories": legacy,
                "selection_logits": zeros, "selection_score": zeros,
                "proxy_selection_score": zeros, "candidate_fde": zeros,
                "scene_distance": zeros, "gate_logits": zeros,
                "decision_gate_residual": legacy.new_zeros(B),
            }

        if temporal_feat is None:
            temporal_feat = legacy.new_zeros(
                B, 5, self.temporal_proj[1].in_features
            )
        temporal = self.temporal_proj(temporal_feat.float()).to(legacy.dtype)
        if self.ablation == "temporal_zero":
            temporal = torch.zeros_like(temporal)
        elif self.ablation == "temporal_shuffle":
            temporal = temporal.roll(shifts=max(1, B // 2), dims=0)




        map_route_probs = route_probs
        route_context = self._candidate_route_context(
            legacy, map_route_probs, maneuver_ids
        )
        if self.ablation == "route_zero":
            route_context = torch.zeros_like(route_context)
        elif self.ablation == "route_shuffle":
            route_context = route_context.roll(shifts=max(1, B // 2), dims=0)
        future_logits, pooled_features, diagnostics = self._score_trajectories(
            legacy, bev_feature, bev_logits, temporal, route_context,
            bev_history=bev_history,
        )
        pooled, fde_pooled = pooled_features
        gain_raw = self.counterfactual_gain_head(pooled)
        gain_mean = gain_raw[..., 0]
        gain_q10 = gain_mean - F.softplus(gain_raw[..., 1])




        candidate_fde_raw = self.candidate_fde_head(fde_pooled).squeeze(-1)
        endpoint = interpolate_trajectory_at_time(legacy, 6.0)
        anchor_endpoint = endpoint[:, :1]
        relative_endpoint = endpoint - anchor_endpoint
        endpoint_geometry = self._candidate_endpoint_geometry(legacy)
        candidate_fde_raw = candidate_fde_raw + self.candidate_fde_geometry_head(
            endpoint_geometry.float()
        ).squeeze(-1).to(candidate_fde_raw)
        candidate_fde = F.softplus(candidate_fde_raw)
        gate_logits = self.candidate_gate_head(fde_pooled).squeeze(-1).clone()
        gate_logits[:, 0] = 0.0








        temporal_mean = temporal.float().mean(dim=1)
        temporal_max = temporal.float().amax(dim=1)
        pooled_mean = pooled.float().mean(dim=1)
        pooled_max = pooled.float().amax(dim=1)
        map_route = (
            map_route_probs.float() if map_route_probs is not None
            else temporal.new_zeros(B, 5, dtype=torch.float32)
        )
        visual_route = (
            visual_route_probs.float() if visual_route_probs is not None
            else map_route
        )
        route_features = torch.cat([
            map_route, visual_route, (map_route - visual_route).abs(),
        ], dim=-1)
        route_scene = self.scene_route_proj(route_features)
        bev_scene = torch.cat([
            bev_feature.float().mean(dim=(-2, -1)),
            bev_feature.float().amax(dim=(-2, -1)),
        ], dim=-1)
        scene_context_raw = torch.cat([
            temporal_mean, temporal_max, pooled_mean, pooled_max,
            route_scene, bev_scene,
        ], dim=-1)
        pair_scene = torch.cat([
            temporal_mean, temporal_max, pooled_mean, pooled_max,
            bev_scene, route_features,
        ], dim=-1)
        pair_residual = self.candidate_pair_rank_head(
            fde_pooled, endpoint_geometry, pair_scene, temporal=temporal_feat,
            trajectories=legacy, spatial_tokens=selector_spatial_history,
            history_pose=history_pose, history_time_s=history_time_s,
        ).to(gate_logits)


        gate_logits = gate_logits + pair_residual
        scene_context = self.scene_context_proj(scene_context_raw).to(legacy)









        scene_endpoint = (
            anchor_endpoint.detach().squeeze(1)
            + self.scene_endpoint_head(scene_context.float()).to(legacy)
        )
        scene_distance = torch.linalg.vector_norm(
            endpoint - scene_endpoint[:, None, :], dim=-1
        )
        if scene_endpoint.shape != (B, 2) or scene_distance.shape != (B, M):
            raise RuntimeError(
                "scene selector shape contract violated: expected scene endpoint "
                f"[B,2] and distances [B,M], got {tuple(scene_endpoint.shape)} "
                f"and {tuple(scene_distance.shape)}"
            )
        costs = self._future_costs(future_logits)
        score_costs = costs
        cost_ablation_index = {
            "drive_zero": 0,
            "lane_zero": 1,
            "occupancy_zero": 2,
            "hazard_zero": 3,
        }.get(self.ablation)
        if cost_ablation_index is not None:
            score_costs = costs.clone()
            score_costs[..., cost_ablation_index] = 0.0
        elif self.ablation == "future_cost_zero":
            score_costs = torch.zeros_like(costs)
        scales = F.softplus(torch.stack([
            self.drive_scale_raw, self.lane_scale_raw,
            self.occupancy_scale_raw, self.hazard_scale_raw,
        ])).to(costs)
        proxy_score = gain_q10 - (score_costs * scales.view(1, 1, 4)).sum(dim=-1)




        direct_fde_score = candidate_fde[:, :1] - candidate_fde
        scene_goal_score = scene_distance[:, :1] - scene_distance








        scene_weight = self.scene_goal_blend
        direct_weight = (1.0 - scene_weight) * self.selector_blend
        proxy_weight = (1.0 - scene_weight) * (1.0 - self.selector_blend)
        score = (
            proxy_weight * proxy_score
            + direct_weight * direct_fde_score
            + scene_weight * scene_goal_score
            + gate_logits
        )
        gain_mean = gain_mean.clone()
        gain_q10 = gain_q10.clone()
        candidate_fde = candidate_fde.clone()
        proxy_score = proxy_score.clone()
        score = score.clone()
        gain_mean[:, 0] = 0.0
        gain_q10[:, 0] = 0.0
        score[:, 0] = 0.0
        threshold = score.new_full(score.shape, self.switch_threshold)
        stop = legacy[:, 0, 24].norm(dim=-1) < 2.0



        decision_residual = self.anchor_decision_gate(
            fde_pooled.detach(), endpoint_geometry.detach(), pair_scene.detach(),
            score.detach(), stop,
        ).to(score)
        decision_offset = torch.cat([
            torch.zeros_like(decision_residual[:, None]),
            decision_residual[:, None].expand(-1, M - 1),
        ], dim=1)
        score = score + decision_offset
        gate_logits = gate_logits + decision_offset
        threshold[stop] = torch.maximum(threshold[stop], score.new_tensor(2.0))
        selection_logits = score - threshold
        selection_logits[:, 0] = 0.0
        diagnostics.update({
            "future_tube_points": diagnostics["tube_points"],
            "future_affordance_logits": future_logits,
            "future_costs": costs,
            "future_risk_scales": scales,
        })
        if self.training:
            perturbed, perturbation_magnitude = self._perturb_trajectories(legacy)
            perturbed_route = self._candidate_route_context(
                perturbed, route_probs, maneuver_ids
            )
            perturbed_logits, _, perturbed_diagnostics = self._score_trajectories(
                perturbed, bev_feature, bev_logits, temporal, perturbed_route,
                bev_history=bev_history,
            )
            diagnostics.update({
                "perturbed_affordance_logits": perturbed_logits,
                "perturbed_future_tube_points": perturbed_diagnostics["tube_points"],
                "perturbed_tube_footprint": perturbed_diagnostics["tube_footprint"],
                "perturbed_tube_sample_times": perturbed_diagnostics["tube_sample_times"],
                "perturbation_magnitude": perturbation_magnitude,
            })
        return {
            "refined_trajectories": legacy,
            "legacy_trajectories": legacy,
            "anchor_trajectories": legacy,
            "trajectory_delta": torch.zeros_like(legacy),
            "step_deltas": [],
            "gain_mean": gain_mean,
            "gain_q10": gain_q10,
            "selection_score": score,
            "proxy_selection_score": proxy_score,
            "candidate_fde": candidate_fde,
            "gate_logits": gate_logits,
            "pair_rank_residual": pair_residual,
            "decision_gate_residual": decision_residual,
            "scene_endpoint": scene_endpoint,
            "scene_distance": scene_distance,
            "selection_logits": selection_logits,
            "offroad_cost": costs[..., 0],
            "lane_cost": costs[..., 1],
            "features": pooled,
            **diagnostics,
        }


class TrajectoryTransformerHead(nn.Module):
    """
    Transformer版轨迹规划头：
    1) mode query 建模多模态轨迹；
    2) point query 建模轨迹点间依赖；
    3) temporal/spatial cross-attention 读取时空上下文。
    该实现显式按 (B*M, num_pts, d) 解码，训练速度比直接对 M*num_pts 做大解码器更稳。
    """
    def __init__(self, memory_dim=1024, spatial_dim=512,
                 d_model=384, nhead=8, num_layers=6,
                 M=5, num_pts=33, z_dim=32, dropout=0.1,
                 layer2_dim=128, anchor_set="legacy", use_route_command=False,
                 use_lss_bev=False, time_aligned_trajectory=False,
                 separate_spatial_attention=False, scene_shortcut_scale=1.0,
                 spatial_shortcut_scale=1.0, modality_dropout_prob=0.0,
                 use_path_aware_scorer=False, scorer_num_layers=2,
                 use_risk_residual_scorer=False,
                 decoder_spatial_source="image_bev",
                 candidate_generator="fixed_anchor", intention_bank_path=None,
                 num_intentions=64, proposal_horizon_s=6.0, proposal_topk=6,
                 proposal_hierarchical_scoring=False,
                 proposal_factorized_context=False, proposal_dual_head=False,
                 proposal_dual_rank_slots=1,
                 use_proposal_reranker=False, proposal_reranker_dim=256,
                 proposal_reranker_layers=2,
                 proposal_reranker_variant="independent",
                 proposal_switcher_bev_path=False,
                 proposal_switcher_image_attention=False,
                 proposal_switch_threshold=0.5,
                 proposal_delta_scale=2.0,
                 proposal_path_samples=12,
                 proposal_tube_sparse_tokens=False,
                 proposal_tube_denoiser_mode="none",
                 proposal_tube_denoiser_steps=0,
                 proposal_tube_factorized_costs=False,
                 proposal_tube_gain_quantile=0.1,
                 proposal_tube_dim=128,
                 proposal_future_alpha=0.05,
                 proposal_future_bev_history=False,
                 v11_selector_blend=0.0, v11_scene_goal_blend=0.0):
        super().__init__()
        self.M = M
        self.num_pts = num_pts
        self.d_model = d_model
        self.anchor_set = anchor_set
        self.use_route_command = use_route_command
        self.use_lss_bev = use_lss_bev
        self.time_aligned_trajectory = time_aligned_trajectory
        self.separate_spatial_attention = separate_spatial_attention
        self.scene_shortcut_scale = float(scene_shortcut_scale)
        self.spatial_shortcut_scale = float(spatial_shortcut_scale)
        self.use_path_aware_scorer = bool(use_path_aware_scorer)
        self.use_risk_residual_scorer = bool(use_risk_residual_scorer)
        self.decoder_spatial_source = decoder_spatial_source
        self.candidate_generator = candidate_generator
        self.num_intentions = int(num_intentions)
        self.proposal_horizon_s = float(proposal_horizon_s)
        self.proposal_topk = int(proposal_topk)
        self.proposal_hierarchical_scoring = bool(proposal_hierarchical_scoring)
        self.proposal_factorized_context = bool(proposal_factorized_context)
        self.proposal_dual_head = bool(proposal_dual_head)
        self.proposal_dual_rank_slots = int(proposal_dual_rank_slots)
        self.use_proposal_reranker = bool(use_proposal_reranker)
        self.proposal_reranker_variant = str(proposal_reranker_variant)
        self.use_proposal_switcher_bev_path = bool(proposal_switcher_bev_path)
        self.use_proposal_switcher_image_attention = bool(
            proposal_switcher_image_attention
        )
        self.proposal_switch_threshold = float(proposal_switch_threshold)
        self.proposal_delta_scale = float(proposal_delta_scale)
        self.proposal_path_samples = int(proposal_path_samples)
        self.proposal_tube_sparse_tokens = bool(proposal_tube_sparse_tokens)
        self.proposal_tube_denoiser_mode = str(proposal_tube_denoiser_mode)
        self.proposal_tube_denoiser_steps = int(proposal_tube_denoiser_steps)
        self.proposal_tube_factorized_costs = bool(proposal_tube_factorized_costs)
        self.proposal_tube_gain_quantile = float(proposal_tube_gain_quantile)
        if self.proposal_reranker_variant not in {
            "independent", "switcher", "tube_cost", "counterfactual_future"
        }:
            raise ValueError(
                "proposal_reranker_variant must be independent, switcher, "
                "tube_cost or counterfactual_future"
            )
        if self.proposal_switch_threshold < 0.0 or (
            self.proposal_reranker_variant not in {"tube_cost", "counterfactual_future"}
            and self.proposal_switch_threshold > 1.0
        ):
            raise ValueError("proposal switch threshold is outside its valid range")
        if self.proposal_path_samples < 3:
            raise ValueError("proposal_path_samples must be at least 3")
        if self.proposal_dual_head and not self.proposal_factorized_context:
            raise ValueError("dual proposal head requires factorized visual context")
        if not 1 <= self.proposal_dual_rank_slots <= self.M:
            raise ValueError("proposal_dual_rank_slots must be in [1, M]")
        if self.candidate_generator == "intention_bank" and self.proposal_topk != self.M:
            raise ValueError("proposal_topk must equal the number of output modes M")

        self.temporal_proj = nn.Linear(memory_dim, d_model)
        self.spatial_proj = nn.Conv2d(spatial_dim, d_model, kernel_size=1)
        self.max_spatial_tokens = 32 * 32
        self.spatial_pos_embed = nn.Embedding(self.max_spatial_tokens, d_model)
        self.bev_proj = nn.Conv2d(512, d_model, kernel_size=1)
        self.bev_pool = nn.AdaptiveAvgPool2d((16, 16))
        self.bev_pos_embed = nn.Embedding(16 * 16, d_model)
        self.bev_ctx_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        self.mode_embed = nn.Embedding(M, d_model)
        self.point_embed = nn.Embedding(num_pts, d_model)
        self.route_embed = nn.Embedding(5, d_model)


        self.anchor_query_proj = nn.Sequential(
            nn.Linear(2, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, d_model)
        )

        self.layers = nn.ModuleList([
            TrajectoryDecoderLayer(
                d_model=d_model, nhead=nhead, dropout=dropout,
                separate_spatial_attention=separate_spatial_attention,
                modality_dropout_prob=modality_dropout_prob,
            )
            for _ in range(num_layers)
        ])

        self.query_norm = nn.LayerNorm(d_model)
        self.memory_norm = nn.LayerNorm(d_model)
        self.ctx_to_query = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )




        self.scene_input_proj = nn.Linear(d_model * 3, d_model * 2)

        self.z_proj = nn.Sequential(
            nn.Linear(z_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )
        self.scene_mode_scale = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, M * d_model)
        )
        self.scene_mode_bias = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, M * d_model)
        )

        nn.init.zeros_(self.scene_mode_scale[-1].weight)
        nn.init.zeros_(self.scene_mode_scale[-1].bias)
        nn.init.zeros_(self.scene_mode_bias[-1].weight)
        nn.init.zeros_(self.scene_mode_bias[-1].bias)

        self.scene_offset_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 2)
        )
        self.scene_traj_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, M * num_pts * 2)
        )

        self.coord_mu_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2)
        )
        self.coord_logvar_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2)
        )





        self.anchor_endpoint_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(d_model // 2, 2),
        )

        self.anchor_geometry_proj = nn.Sequential(
            nn.LayerNorm(4), nn.Linear(4, d_model), nn.GELU(),
        )
        nn.init.zeros_(self.anchor_geometry_proj[1].weight)
        nn.init.zeros_(self.anchor_geometry_proj[1].bias)
        nn.init.zeros_(self.anchor_endpoint_head[-1].weight)
        nn.init.zeros_(self.anchor_endpoint_head[-1].bias)
        self._init_coord_head()
        self._init_uncertainty_head()



        self.goal_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, M * 2)
        )

        self.goal_encoder = nn.Sequential(
            nn.Linear(2, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, d_model)
        )

        if self.candidate_generator == "intention_bank":
            if intention_bank_path:
                bank = np.load(intention_bank_path, allow_pickle=False)
                centers = torch.from_numpy(bank["centers"].astype(np.float32))
                prototypes = torch.from_numpy(bank["prototypes"].astype(np.float32))
                frequencies = torch.from_numpy(bank["frequencies"].astype(np.float32))
                residual_scales = torch.from_numpy(bank["residual_scales"].astype(np.float32))
                bank_horizon_index = int(np.asarray(bank["horizon_index"]).item())
            else:
                centers = torch.zeros(self.num_intentions, 2)
                prototypes = torch.zeros(self.num_intentions, num_pts, 2)
                frequencies = torch.ones(self.num_intentions)
                residual_scales = torch.ones(self.num_intentions, 1)
                times = trajectory_time_anchors(num_pts)
                bank_horizon_index = int((times <= self.proposal_horizon_s + 1e-6).sum().item() - 1)
            if tuple(centers.shape) != (self.num_intentions, 2):
                raise ValueError(f"Invalid intention centers shape: {tuple(centers.shape)}")
            if tuple(prototypes.shape) != (self.num_intentions, num_pts, 2):
                raise ValueError(f"Invalid intention prototypes shape: {tuple(prototypes.shape)}")
            if abs(self.proposal_horizon_s - 6.0) < 1e-6 and bank_horizon_index != 24:
                raise ValueError(f"6-second intention bank must use point 24, got {bank_horizon_index}")
            self.register_buffer("intention_centers", centers, persistent=True)
            self.register_buffer("intention_prototypes", prototypes, persistent=True)
            self.register_buffer("intention_frequencies", frequencies, persistent=True)
            self.register_buffer("intention_residual_scales", residual_scales, persistent=True)
            self.intention_horizon_index = bank_horizon_index
            self.intention_scene_proj = nn.Sequential(
                nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(),
                nn.Dropout(dropout),
            )
            if self.proposal_factorized_context:
                def context_projection(input_dim):
                    return nn.Sequential(
                        nn.LayerNorm(input_dim), nn.Linear(input_dim, d_model),
                        nn.GELU(), nn.Dropout(dropout),
                    )

                self.intention_image_proj = context_projection(spatial_dim)
                self.intention_bev_proj = context_projection(512)
                self.intention_context_gate = nn.Sequential(
                    nn.Linear(d_model * 2, d_model), nn.GELU(),
                    nn.Linear(d_model, 2),
                )

                nn.init.zeros_(self.intention_context_gate[-1].weight)
                nn.init.zeros_(self.intention_context_gate[-1].bias)
            self.intention_route_proj = nn.Linear(5, d_model, bias=False)
            self.intention_classifier = nn.Linear(d_model, self.num_intentions)
            if self.proposal_dual_head:
                self.intention_coverage_route_proj = nn.Linear(5, d_model, bias=False)
                self.intention_coverage_classifier = nn.Linear(d_model, self.num_intentions)
            self.intention_residual_head = nn.Linear(d_model, self.num_intentions * 2)
            if self.proposal_hierarchical_scoring:
                maneuver_ids = torch.zeros(self.num_intentions, dtype=torch.long)
                maneuver_ids[centers[:, 1] > 3.0] = 1
                maneuver_ids[centers[:, 1] < -3.0] = 2
                maneuver_ids[0] = 3
                self.register_buffer(
                    "intention_maneuver_ids", maneuver_ids, persistent=True
                )
                self.intention_maneuver_classifier = nn.Linear(d_model, 4)


                self.intention_maneuver_logit_scale = nn.Parameter(
                    torch.tensor(-0.43275213, dtype=torch.float32)
                )
                if self.proposal_dual_head:
                    self.intention_coverage_maneuver_classifier = nn.Linear(d_model, 4)
                    self.intention_coverage_maneuver_logit_scale = nn.Parameter(
                        torch.tensor(-0.43275213, dtype=torch.float32)
                    )
            self.intention_id_embed = nn.Embedding(self.num_intentions, d_model)
            self.proposal_rank_embed = nn.Embedding(self.M, d_model)
            self.intention_seed_encoder = nn.Sequential(
                nn.Linear(2, d_model // 4), nn.ReLU(), nn.Linear(d_model // 4, d_model),
            )
            if self.use_proposal_reranker:
                reranker_dim = int(proposal_reranker_dim)
                if self.proposal_reranker_variant == "counterfactual_future":
                    self.proposal_tube = TrajectoryTubeCostModule(
                        num_modes=M, num_pts=num_pts, bev_channels=512,
                        dim=int(proposal_tube_dim),
                        path_samples=self.proposal_path_samples,
                        sparse_tokens=self.proposal_tube_sparse_tokens,
                        denoiser_mode=self.proposal_tube_denoiser_mode,
                        denoiser_steps=self.proposal_tube_denoiser_steps,
                        factorized_costs=False,
                        switch_threshold=self.proposal_switch_threshold,
                        gain_quantile=self.proposal_tube_gain_quantile,
                        dropout=dropout,
                    )
                    self.proposal_future_tube = CounterfactualFutureTubeModule(
                        num_modes=M, num_pts=num_pts, bev_channels=512,
                        temporal_dim=memory_dim, dim=int(proposal_tube_dim),
                        path_samples=self.proposal_path_samples,
                        switch_threshold=self.proposal_switch_threshold,
                        gain_quantile=self.proposal_tube_gain_quantile,
                        dropout=dropout, alpha=proposal_future_alpha,
                        use_bev_history=proposal_future_bev_history,
                        selector_blend=v11_selector_blend,
                        scene_goal_blend=v11_scene_goal_blend,
                    )
                elif self.proposal_reranker_variant == "tube_cost":
                    self.proposal_tube = TrajectoryTubeCostModule(
                        num_modes=M,
                        num_pts=num_pts,
                        bev_channels=512,
                        dim=int(proposal_tube_dim),
                        path_samples=self.proposal_path_samples,
                        sparse_tokens=self.proposal_tube_sparse_tokens,
                        denoiser_mode=self.proposal_tube_denoiser_mode,
                        denoiser_steps=self.proposal_tube_denoiser_steps,
                        factorized_costs=self.proposal_tube_factorized_costs,
                        switch_threshold=self.proposal_switch_threshold,
                        gain_quantile=self.proposal_tube_gain_quantile,
                        dropout=dropout,
                    )
                elif self.proposal_reranker_variant == "switcher":
                    self.proposal_switcher_id_embed = nn.Embedding(
                        self.num_intentions, 32
                    )
                    self.proposal_switcher_candidate_encoder = nn.Sequential(
                        nn.Linear(21, 96), nn.LayerNorm(96), nn.GELU(),
                        nn.Dropout(dropout), nn.Linear(96, 96),
                    )
                    self.proposal_switcher_fusion = nn.Sequential(
                        nn.Linear(128, reranker_dim), nn.LayerNorm(reranker_dim),
                        nn.GELU(), nn.Dropout(dropout),
                    )
                    if self.use_proposal_switcher_bev_path:
                        self.proposal_switcher_path_encoder = nn.Sequential(
                            nn.LayerNorm(self.d_model * 4),
                            nn.Linear(self.d_model * 4, reranker_dim),
                            nn.GELU(), nn.Dropout(dropout),
                        )
                    if self.use_proposal_switcher_image_attention:
                        self.proposal_switcher_image_kv = nn.Sequential(
                            nn.LayerNorm(self.d_model),
                            nn.Linear(self.d_model, reranker_dim),
                        )
                        self.proposal_switcher_image_attention = nn.MultiheadAttention(
                            reranker_dim, num_heads=4, dropout=dropout,
                            batch_first=True,
                        )
                        self.proposal_switcher_image_norm = nn.LayerNorm(reranker_dim)
                else:
                    self.proposal_reranker_id_embed = nn.Embedding(
                        self.num_intentions, 32
                    )
                    self.proposal_reranker_candidate_encoder = nn.Sequential(
                        nn.Linear(21, 128), nn.LayerNorm(128), nn.GELU(),
                        nn.Dropout(dropout), nn.Linear(128, 128),
                    )
                    self.proposal_reranker_image_proj = nn.Sequential(
                        nn.LayerNorm(spatial_dim), nn.Linear(spatial_dim, 128), nn.GELU(),
                    )
                    self.proposal_reranker_bev_proj = nn.Sequential(
                        nn.LayerNorm(512), nn.Linear(512, 128), nn.GELU(),
                    )
                    self.proposal_reranker_route_proj = nn.Sequential(
                        nn.Linear(5, 32, bias=False), nn.GELU(),
                    )
                    self.proposal_reranker_fusion = nn.Sequential(
                        nn.Linear(128 + 32 + 128 + 128 + 32, reranker_dim),
                        nn.LayerNorm(reranker_dim), nn.GELU(), nn.Dropout(dropout),
                    )
                if self.proposal_reranker_variant != "tube_cost":
                    reranker_layer = nn.TransformerEncoderLayer(
                        d_model=reranker_dim, nhead=4,
                        dim_feedforward=reranker_dim * 2, dropout=dropout,
                        batch_first=True, norm_first=True, activation="gelu",
                    )
                    self.proposal_reranker = nn.TransformerEncoder(
                        reranker_layer, num_layers=max(1, int(proposal_reranker_layers))
                    )
                if self.proposal_reranker_variant == "switcher":
                    self.proposal_switcher_delta_head = nn.Sequential(
                        nn.LayerNorm(reranker_dim),
                        nn.Linear(reranker_dim, reranker_dim // 2), nn.GELU(),
                        nn.Dropout(dropout), nn.Linear(reranker_dim // 2, 1),
                    )
                    self.proposal_switcher_switch_head = nn.Sequential(
                        nn.LayerNorm(reranker_dim * 2),
                        nn.Linear(reranker_dim * 2, reranker_dim // 2), nn.GELU(),
                        nn.Dropout(dropout), nn.Linear(reranker_dim // 2, 1),
                    )
                    nn.init.zeros_(self.proposal_switcher_delta_head[-1].weight)
                    nn.init.zeros_(self.proposal_switcher_delta_head[-1].bias)
                    nn.init.zeros_(self.proposal_switcher_switch_head[-1].weight)
                    nn.init.constant_(self.proposal_switcher_switch_head[-1].bias, -2.1972246)
                elif self.proposal_reranker_variant == "independent":
                    self.proposal_reranker_head = nn.Sequential(
                        nn.LayerNorm(reranker_dim),
                        nn.Linear(reranker_dim, reranker_dim // 2), nn.GELU(),
                        nn.Dropout(dropout), nn.Linear(reranker_dim // 2, 1),
                    )
            nn.init.zeros_(self.intention_residual_head.weight)
            nn.init.zeros_(self.intention_residual_head.bias)
        elif self.candidate_generator != "fixed_anchor":
            raise ValueError(f"Unsupported candidate generator: {self.candidate_generator}")



        self.temporal_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.temporal_attn_pool = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)

        self.frame_diff_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )


        self.layer2_stem = nn.Sequential(
            nn.Conv2d(layer2_dim, d_model // 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, d_model // 2),
            nn.ReLU(),
            nn.Conv2d(d_model // 2, d_model, kernel_size=1),
        )

        self.spatial_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )


        self.traj_shape_encoder = nn.Sequential(
            nn.Linear(num_pts * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )
        self.scene_cls_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )

        self.cls_fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )
        if self.use_path_aware_scorer:


            self.path_feature_encoder = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
            )
            self.path_scorer_fusion = nn.Sequential(
                nn.Linear(d_model * 4, d_model),
                nn.LayerNorm(d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            scorer_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=dropout, batch_first=True, norm_first=True,
                activation="gelu",
            )
            self.cross_mode_scorer = nn.TransformerEncoder(
                scorer_layer, num_layers=max(1, int(scorer_num_layers))
            )
            self.quality_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1),
            )
        if self.use_risk_residual_scorer:
            if not self.use_path_aware_scorer:
                raise ValueError("risk residual scorer requires --use_path_aware_scorer")
            self.risk_feature_encoder = nn.Sequential(
                nn.Linear(34, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 64),
            )
            self.residual_path_proj = nn.Sequential(
                nn.Linear(d_model, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Linear(192, 128),
            )
            residual_layer = nn.TransformerEncoderLayer(
                d_model=192, nhead=6, dim_feedforward=768,
                dropout=dropout, batch_first=True, norm_first=True,
                activation="gelu",
            )
            self.residual_cross_mode = nn.TransformerEncoder(residual_layer, num_layers=1)
            self.residual_delta_head = nn.Sequential(
                nn.LayerNorm(192),
                nn.Linear(192, 96),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(96, 1),
            )
            nn.init.zeros_(self.residual_delta_head[-1].weight)
            nn.init.zeros_(self.residual_delta_head[-1].bias)


        nn.init.xavier_uniform_(self.scene_input_proj.weight)
        nn.init.zeros_(self.scene_input_proj.bias)

        nn.init.zeros_(self.scene_offset_head[-1].weight)
        nn.init.zeros_(self.scene_offset_head[-1].bias)
        nn.init.trunc_normal_(self.scene_traj_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.scene_traj_head[-1].bias)

        nn.init.zeros_(self.frame_diff_proj[-1].weight)
        nn.init.zeros_(self.frame_diff_proj[-1].bias)

        nn.init.zeros_(self.spatial_fusion[-1].weight)
        nn.init.zeros_(self.spatial_fusion[-1].bias)

        nn.init.zeros_(self.layer2_stem[-1].weight)
        nn.init.zeros_(self.layer2_stem[-1].bias)

        nn.init.zeros_(self.z_proj[-1].weight)
        nn.init.zeros_(self.z_proj[-1].bias)

        nn.init.zeros_(self.goal_head[-1].weight)
        nn.init.zeros_(self.goal_head[-1].bias)

        nn.init.zeros_(self.goal_encoder[-1].weight)
        nn.init.zeros_(self.goal_encoder[-1].bias)



        nn.init.xavier_uniform_(self.cls_fusion[0].weight)
        nn.init.zeros_(self.cls_fusion[0].bias)
        nn.init.zeros_(self.traj_shape_encoder[-1].weight)
        nn.init.zeros_(self.traj_shape_encoder[-1].bias)
        nn.init.zeros_(self.scene_cls_proj[-1].weight)
        nn.init.zeros_(self.scene_cls_proj[-1].bias)

        anchor_templates = self._build_anchor_templates(M, num_pts, anchor_set)
        self.register_buffer("mode_anchor_xy", anchor_templates, persistent=False)

    def _sample_switcher_bev_path(self, bev_memory, trajectories, bev_hw):
        """Encode 12 frozen BEV samples with progress-aware pooling."""
        B, M, N, _ = trajectories.shape
        Hb, Wb = bev_hw
        times = trajectory_time_anchors(N, trajectories.device, trajectories.dtype)
        valid = torch.nonzero(
            (times >= 1.0) & (times <= self.proposal_horizon_s + 1e-6),
            as_tuple=False,
        ).flatten()
        positions = torch.linspace(
            0, max(0, valid.numel() - 1), self.proposal_path_samples,
            device=trajectories.device,
        ).round().long()
        sample_ids = valid[positions]
        points = trajectories[:, :, sample_ids]
        bev_map = bev_memory.detach().transpose(1, 2).reshape(
            B, self.d_model, Hb, Wb
        )
        grid_x = 2.0 * (points[..., 1] + 15.0) / 30.0 - 1.0
        grid_y = 2.0 * (1.0 - points[..., 0] / 80.0) - 1.0
        grid = torch.stack([grid_x, grid_y], dim=-1).reshape(
            B, M * self.proposal_path_samples, 1, 2
        )
        sampled = F.grid_sample(
            bev_map, grid, mode="bilinear", padding_mode="zeros",
            align_corners=True,
        )
        sampled = sampled.squeeze(-1).transpose(1, 2).reshape(
            B, M, self.proposal_path_samples, self.d_model
        )
        chunks = torch.tensor_split(sampled, 3, dim=2)
        progress = [chunk.mean(dim=2) for chunk in chunks]
        pooled = torch.cat([*progress, sampled.max(dim=2).values], dim=-1)
        return self.proposal_switcher_path_encoder(pooled)

    def _rerank_intention_proposals(self, indices, goals, prototypes, route_probs,
                                    image_ctx, bev_ctx, rank_logits, coverage_logits,
                                    candidate_paths=None, image_memory=None,
                                    bev_memory=None, bev_hw=None):
        """Score a frozen six-candidate set without changing its membership."""
        B, M = indices.shape
        dtype = goals.dtype
        sample_ids = torch.tensor(
            [0, 8, 16, 20, self.intention_horizon_index],
            device=goals.device, dtype=torch.long,
        ).clamp_max(self.num_pts - 1)
        shape = prototypes[:, :, sample_ids, :].reshape(B, M, 10)
        goal_scale = goals.new_tensor([80.0, 30.0])
        shape_scale = shape.new_tensor([80.0, 30.0]).repeat(5)
        rank_score = rank_logits.gather(1, indices)
        if coverage_logits is None:
            coverage_score = rank_score
        else:
            coverage_score = coverage_logits.gather(1, indices)
        if self.proposal_hierarchical_scoring:
            maneuver_ids = self.intention_maneuver_ids[indices]
        else:
            lateral = goals[..., 1]
            displacement = torch.norm(goals, dim=-1)
            maneuver_ids = torch.zeros_like(indices)
            maneuver_ids = torch.where(lateral > 3.0, 1, maneuver_ids)
            maneuver_ids = torch.where(lateral < -3.0, 2, maneuver_ids)
            maneuver_ids = torch.where(displacement < 2.0, 3, maneuver_ids)
        maneuver = F.one_hot(maneuver_ids, num_classes=4).to(dtype=dtype)
        route_compat_by_class = torch.stack([
            torch.exp(-goals[..., 1].abs() / 3.0),
            torch.sigmoid(goals[..., 1] / 2.0),
            torch.sigmoid(-goals[..., 1] / 2.0),
            torch.exp(-torch.norm(goals, dim=-1) / 5.0),
            torch.ones_like(goals[..., 0]),
        ], dim=-1)
        route_compat = (route_probs[:, None] * route_compat_by_class).sum(dim=-1)
        source = torch.zeros(B, M, 2, device=goals.device, dtype=dtype)
        rank_slots = min(self.proposal_dual_rank_slots, M) if self.proposal_dual_head else M
        source[:, :rank_slots, 0] = 1.0
        source[:, rank_slots:, 1] = 1.0
        numerical = torch.cat([
            shape / shape_scale,
            goals / goal_scale,
            rank_score[..., None], coverage_score[..., None],
            maneuver, route_compat[..., None], source,
        ], dim=-1).detach()
        if self.proposal_reranker_variant == "independent":
            candidate = self.proposal_reranker_candidate_encoder(numerical)
            identity = self.proposal_reranker_id_embed(indices.detach())
            image_scene = self.proposal_reranker_image_proj(image_ctx.detach())
            bev_scene = self.proposal_reranker_bev_proj(bev_ctx.detach())
            route_scene = self.proposal_reranker_route_proj(route_probs.detach())
            fused = self.proposal_reranker_fusion(torch.cat([
                candidate, identity,
                image_scene[:, None].expand(-1, M, -1),
                bev_scene[:, None].expand(-1, M, -1),
                route_scene[:, None].expand(-1, M, -1),
            ], dim=-1))
            logits = self.proposal_reranker_head(
                self.proposal_reranker(fused)
            ).squeeze(-1)
            return {
                "rank_logits": logits,
                "selection_logits": logits,
                "rank_delta": None,
                "switch_logits": None,
                "base_rank_logits": rank_score,
            }

        candidate = self.proposal_switcher_candidate_encoder(numerical)
        identity = self.proposal_switcher_id_embed(indices.detach())
        fused = self.proposal_switcher_fusion(torch.cat([candidate, identity], dim=-1))
        if self.use_proposal_switcher_bev_path:
            if candidate_paths is None or bev_memory is None or bev_hw is None:
                raise ValueError("BEV path switcher requires trajectories and BEV memory")
            fused = fused + self._sample_switcher_bev_path(
                bev_memory, candidate_paths, bev_hw
            )
        if self.use_proposal_switcher_image_attention:
            if image_memory is None:
                raise ValueError("image switcher requires image memory")
            image_kv = self.proposal_switcher_image_kv(image_memory.detach())
            attended, _ = self.proposal_switcher_image_attention(
                fused, image_kv, image_kv, need_weights=False
            )
            fused = self.proposal_switcher_image_norm(fused + attended)
        compared = self.proposal_reranker(fused)
        raw_delta = self.proposal_switcher_delta_head(compared).squeeze(-1)
        rank_delta = self.proposal_delta_scale * torch.tanh(raw_delta)
        base_mean = rank_score.mean(dim=1, keepdim=True)
        base_std = rank_score.std(dim=1, keepdim=True).clamp_min(1e-4)
        base_rank = (rank_score - base_mean) / base_std
        rank_logits_out = base_rank + rank_delta
        baseline = compared[:, :1].expand(-1, M, -1)
        switch_logits = self.proposal_switcher_switch_head(
            torch.cat([baseline, compared], dim=-1)
        ).squeeze(-1)
        switch_logits = switch_logits.clone()
        switch_logits[:, 0] = 20.0
        gain = rank_logits_out - rank_logits_out[:, :1]
        eligible = torch.sigmoid(switch_logits) >= self.proposal_switch_threshold
        eligible[:, 0] = True
        selection_logits = gain.masked_fill(~eligible, -1e4)
        selection_logits[:, 0] = 0.0
        return {
            "rank_logits": rank_logits_out,
            "selection_logits": selection_logits,
            "rank_delta": rank_delta,
            "switch_logits": switch_logits,
            "base_rank_logits": base_rank,
        }

    def _build_anchor_templates(self, M, num_pts, anchor_set="legacy"):
        if self.time_aligned_trajectory:
            t = trajectory_time_anchors(num_pts) / 10.0
        else:
            t = torch.linspace(0.0, 1.0, steps=num_pts)
        x_fast = 50.0 * t
        x_mid = 40.0 * t
        x_slow = 15.0 * t
        y_gentle = 8.0 * (t ** 2)
        y_sharp = 14.0 * (t ** 2)

        if anchor_set == "turn":
            x_turn = 45.0 * t
            y_mid_turn = 14.0 * (t ** 2)
            y_big_turn = 28.0 * (t ** 2)
            base = [
                torch.stack([x_fast, torch.zeros_like(t)], dim=-1),
                torch.stack([x_turn, y_mid_turn], dim=-1),
                torch.stack([x_turn, -y_mid_turn], dim=-1),
                torch.stack([x_turn * 0.85, y_big_turn], dim=-1),
                torch.stack([x_turn * 0.85, -y_big_turn], dim=-1),
                torch.stack([torch.zeros_like(t), torch.zeros_like(t)], dim=-1),
                torch.stack([x_slow, torch.zeros_like(t)], dim=-1),
                torch.stack([x_fast, y_gentle], dim=-1),
                torch.stack([x_fast, -y_gentle], dim=-1),
            ]
        else:
            base = [
                torch.stack([x_mid, torch.zeros_like(t)], dim=-1),
                torch.stack([x_mid, y_gentle], dim=-1),
                torch.stack([x_mid, -y_gentle], dim=-1),
                torch.stack([x_slow, torch.zeros_like(t)], dim=-1),
                torch.stack([x_fast, torch.zeros_like(t)], dim=-1),
                torch.stack([x_mid, y_sharp], dim=-1),
                torch.stack([x_mid, -y_sharp], dim=-1),
            ]

        if M <= len(base):
            anchors = torch.stack(base[:M], dim=0)
        else:
            anchors = torch.stack(base, dim=0)
            extra = []
            for i in range(M - anchors.size(0)):
                offset = (i % 2 * 2 - 1) * (1.0 + 0.5 * (i // 2))
                extra.append(torch.stack([x_mid, torch.ones_like(t) * offset], dim=-1))
            anchors = torch.cat([anchors, torch.stack(extra, dim=0)], dim=0)

        anchors[:, 0, :] = 0.0
        return anchors

    def _get_mode_anchor_xy(self, device, dtype):
        return self.mode_anchor_xy.to(device=device, dtype=dtype)

    def _init_uncertainty_head(self):
        final = self.coord_logvar_head[-1]
        nn.init.zeros_(final.weight)
        nn.init.constant_(final.bias, 1.0)

    def _init_coord_head(self):
        """零初始化 coord_mu_head 末层，训练初期输出接近锚点轨迹"""
        final = self.coord_mu_head[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def _build_causal_mask(self, device):
        return torch.triu(
            torch.ones(self.num_pts, self.num_pts, dtype=torch.bool, device=device),
            diagonal=1
        )

    def _sample_bev_along_trajectories(self, bev_memory, pred_xy, bev_hw):
        """Sample decoder BEV tokens at every candidate trajectory point."""
        B, M, N, _ = pred_xy.shape
        Hb, Wb = bev_hw
        bev_map = bev_memory.transpose(1, 2).reshape(B, self.d_model, Hb, Wb)
        forward = pred_xy[..., 0]
        lateral = pred_xy[..., 1]
        grid_x = 2.0 * (lateral + 15.0) / 30.0 - 1.0
        grid_y = 2.0 * (1.0 - forward / 80.0) - 1.0
        grid = torch.stack([grid_x, grid_y], dim=-1).reshape(B, M * N, 1, 2)
        sampled = F.grid_sample(
            bev_map, grid, mode="bilinear", padding_mode="zeros",
            align_corners=True,
        )
        sampled = sampled.squeeze(-1).transpose(1, 2).reshape(B, M, N, self.d_model)
        times = trajectory_time_anchors(N, pred_xy.device, pred_xy.dtype)
        valid_horizon = (times >= 1.0) & (times <= 6.0 + 1e-6)
        if not valid_horizon.any():
            valid_horizon[:] = True
        path_tokens = sampled[:, :, valid_horizon]
        path_mean = path_tokens.mean(dim=2)
        path_max = path_tokens.max(dim=2).values
        return self.path_feature_encoder(torch.cat([path_mean, path_max], dim=-1))

    def _risk_scorer_features(self, pred_xy, pred_logvar, bev_logits,
                              route_cmd=None, route_probs=None):
        """Build fixed-size, inference-safe per-mode risk/geometry features.

        Only predicted BEV logits are used here.  Ground-truth BEV targets are
        consumed by the loss, never by this forward path.
        """
        B, M, N, _ = pred_xy.shape
        device, dtype = pred_xy.device, pred_xy.dtype
        times = trajectory_time_anchors(N, device=device, dtype=dtype)
        windows = (
            (times >= 1.0) & (times <= 2.0 + 1e-6),
            (times > 2.0) & (times <= 4.0 + 1e-6),
            (times > 4.0) & (times <= 6.0 + 1e-6),
        )
        valid_horizon = (times >= 1.0) & (times <= 6.0 + 1e-6)
        if not valid_horizon.any():
            valid_horizon = torch.ones_like(times, dtype=torch.bool)
        endpoint_idx = int(valid_horizon.nonzero(as_tuple=False)[-1].item())

        risk_parts = []
        if bev_logits is not None:
            bev_prob = torch.sigmoid(bev_logits.float()).to(dtype=dtype)
            Hb, Wb = bev_prob.shape[-2:]


            offsets = torch.tensor((-1.0, 0.0, 1.0), device=device, dtype=dtype)
            forward = pred_xy[..., 0:1]
            lateral = pred_xy[..., 1:2] + offsets.view(1, 1, 1, 3)
            grid_x = 2.0 * (lateral + 15.0) / 30.0 - 1.0
            grid_y = 2.0 * (1.0 - forward / 80.0) - 1.0
            grid = torch.stack(
                [grid_x.expand(-1, -1, -1, offsets.numel()),
                 grid_y.expand(-1, -1, -1, offsets.numel())], dim=-1
            )
            sampled = F.grid_sample(
                bev_prob, grid.reshape(B, M * N * offsets.numel(), 1, 2),
                mode="bilinear", padding_mode="zeros", align_corners=True,
            )
            sampled = sampled.squeeze(-1).reshape(
                B, bev_prob.size(1), M, N, offsets.numel()
            )
            occupancy = sampled[:, 0].max(dim=-1).values
            offroad = (1.0 - sampled[:, 1]).max(dim=-1).values
            lane = sampled[:, 2, :, :, 1]
            signals = (occupancy, offroad, lane)
            for signal in signals:
                for mask in windows:
                    if mask.any():
                        vals = signal[:, :, mask]
                        risk_parts.extend([vals.mean(dim=-1), vals.max(dim=-1).values])
                    else:
                        risk_parts.extend([torch.zeros(B, M, device=device, dtype=dtype)] * 2)
        else:
            risk_parts.extend([
                torch.zeros(B, M, device=device, dtype=dtype)
                for _ in range(18)
            ])

        logvar_xy = pred_logvar[..., :2].float().clamp(min=-2.0, max=5.0)
        radial_var = torch.log1p(torch.exp(logvar_xy).sum(dim=-1)).to(dtype=dtype)
        horizon_var = radial_var[:, :, valid_horizon]
        uncertainty = [
            horizon_var.mean(dim=-1),
            horizon_var.max(dim=-1).values,
            radial_var[:, :, endpoint_idx],
        ]

        xy = pred_xy[..., :2]
        segments = xy[:, :, 1:] - xy[:, :, :-1]
        segment_len = torch.linalg.norm(segments, dim=-1).clamp_min(1e-3)
        heading = torch.atan2(segments[..., 1], segments[..., 0])
        heading_delta = torch.atan2(
            torch.sin(heading[..., 1:] - heading[..., :-1]),
            torch.cos(heading[..., 1:] - heading[..., :-1]),
        )
        curvature = heading_delta.abs() / segment_len[..., 1:].clamp_min(1e-3)
        segment_mask = valid_horizon[1:]
        if not segment_mask.any():
            segment_mask = torch.ones_like(segment_len[0, 0], dtype=torch.bool)
        path_length = segment_len[:, :, segment_mask].sum(dim=-1)
        mean_curv = curvature[:, :, segment_mask[:-1] if segment_mask.numel() > 1 else segment_mask].mean(dim=-1)
        max_curv = curvature[:, :, segment_mask[:-1] if segment_mask.numel() > 1 else segment_mask].max(dim=-1).values
        geometry = [
            (xy[:, :, endpoint_idx, 0] / 80.0).clamp(-2.0, 2.0),
            (xy[:, :, endpoint_idx, 1] / 15.0).clamp(-2.0, 2.0),
            (path_length / 80.0).clamp(0.0, 3.0),
            (heading[:, :, endpoint_idx - 1] / math.pi).clamp(-1.0, 1.0),
            (mean_curv / 0.2).clamp(0.0, 5.0),
            (max_curv / 0.2).clamp(0.0, 5.0),
            ((xy[:, :, endpoint_idx, 0] - xy[:, :, 0, 0]) / 80.0).clamp(-2.0, 2.0),
        ]

        if route_probs is None:
            if route_cmd is None:
                route_probs = torch.zeros(B, 5, device=device, dtype=dtype)
                route_probs[:, 4] = 1.0
            else:
                route_probs = F.one_hot(
                    route_cmd.to(device=device, dtype=torch.long).clamp(0, 4),
                    num_classes=5,
                ).to(dtype=dtype)
        else:
            route_probs = route_probs.to(device=device, dtype=dtype)
        endpoint_lateral = xy[:, :, endpoint_idx, 1]
        progress = (xy[:, :, endpoint_idx, 0] - xy[:, :, 0, 0]).clamp_min(0.0)
        route_compat_by_class = torch.stack([
            torch.exp(-endpoint_lateral.abs() / 3.0),
            torch.sigmoid(endpoint_lateral / 2.0),
            torch.sigmoid(-endpoint_lateral / 2.0),
            torch.exp(-progress / 5.0),
            torch.ones_like(progress),
        ], dim=-1)
        route_compat = (route_probs[:, None, :] * route_compat_by_class).sum(dim=-1)
        route_features = [route_probs[:, None, :].expand(B, M, 5), route_compat.unsqueeze(-1)]

        features = torch.cat(
            [*(x.unsqueeze(-1) for x in risk_parts),
             *(x.unsqueeze(-1) for x in uncertainty),
             *(x.unsqueeze(-1) for x in geometry),
             route_features[0], route_features[1]], dim=-1,
        )
        return torch.nan_to_num(features, nan=0.0, posinf=5.0, neginf=-5.0)

    def _intention_proposals(self, scene_input, route_probs, route_cmd=None, gt_trajectory=None,
                             teacher_force_ratio=0.0, image_ctx=None, bev_ctx=None,
                             image_memory=None, bev_memory=None, bev_hw=None):
        """Select six scene-conditioned goals and warp their trajectory prototypes."""
        B = scene_input.size(0)
        dtype, device = scene_input.dtype, scene_input.device
        if route_probs is None:
            if route_cmd is None:
                route_probs = torch.zeros(B, 5, device=device, dtype=dtype)
                route_probs[:, 4] = 1.0
            else:
                route_probs = F.one_hot(
                    route_cmd.to(device=device, dtype=torch.long).clamp(0, 4), num_classes=5
                ).to(dtype=dtype)
        route_probs = route_probs.to(device=device, dtype=dtype)
        context_weights = None
        if self.proposal_factorized_context:
            if image_ctx is None or bev_ctx is None:
                raise ValueError("factorized proposal context requires image and BEV features")
            image_context = self.intention_image_proj(image_ctx)
            bev_context = self.intention_bev_proj(bev_ctx)
            context_input = torch.cat([image_context, bev_context], dim=-1)
            context_weights = torch.softmax(self.intention_context_gate(context_input), dim=-1)
            context_stack = torch.stack([image_context, bev_context], dim=1)
            visual_context = (context_stack * context_weights[..., None]).sum(dim=1)
            visual_route_proj = (
                self.intention_coverage_route_proj
                if self.proposal_dual_head else self.intention_route_proj
            )
            visual_context = visual_context + visual_route_proj(route_probs)
            if self.proposal_dual_head:
                proposal_context = self.intention_scene_proj(scene_input)
                proposal_context = proposal_context + self.intention_route_proj(route_probs)
                proposal_base_logits = self.intention_classifier(proposal_context)
                coverage_logits = self.intention_coverage_classifier(visual_context)
                residual_context = visual_context
            else:
                proposal_context = visual_context
                proposal_base_logits = self.intention_classifier(proposal_context)
                coverage_logits = proposal_base_logits
                residual_context = proposal_context
        else:
            proposal_context = self.intention_scene_proj(scene_input)
            proposal_context = proposal_context + self.intention_route_proj(route_probs)
            proposal_base_logits = self.intention_classifier(proposal_context)
            coverage_logits = proposal_base_logits
            residual_context = proposal_context
        maneuver_logits = None
        if self.proposal_hierarchical_scoring:
            maneuver_logits = self.intention_maneuver_classifier(proposal_context)
            maneuver_score = maneuver_logits.gather(
                1, self.intention_maneuver_ids[None].expand(B, -1)
            )
            hierarchy_scale = F.softplus(self.intention_maneuver_logit_scale)
            proposal_logits = proposal_base_logits + hierarchy_scale * maneuver_score
            if self.proposal_dual_head:
                coverage_maneuver = self.intention_coverage_maneuver_classifier(
                    visual_context
                )
                coverage_maneuver_score = coverage_maneuver.gather(
                    1, self.intention_maneuver_ids[None].expand(B, -1)
                )
                coverage_scale = F.softplus(
                    self.intention_coverage_maneuver_logit_scale
                )
                coverage_logits = (
                    coverage_logits + coverage_scale * coverage_maneuver_score
                )
        else:
            proposal_logits = proposal_base_logits
        raw_residual = self.intention_residual_head(residual_context).view(
            B, self.num_intentions, 2
        )
        scales = self.intention_residual_scales.to(device=device, dtype=dtype)
        bounded_residual = torch.tanh(raw_residual) * scales[None]
        all_goals = self.intention_centers.to(device=device, dtype=dtype)[None]
        all_goals = all_goals + bounded_residual
        if self.proposal_dual_head:
            rank_order = proposal_logits.argsort(dim=1, descending=True)
            rank_part = rank_order[:, :self.proposal_dual_rank_slots]
            coverage_order = coverage_logits.argsort(dim=1, descending=True)
            keep = coverage_order[..., None].ne(rank_part[:, None]).all(dim=-1)
            coverage_rest = coverage_order[keep].view(
                B, self.num_intentions - self.proposal_dual_rank_slots
            )[:, :self.M - self.proposal_dual_rank_slots]
            proposal_indices = torch.cat([rank_part, coverage_rest], dim=1)
        else:
            proposal_indices = proposal_logits.topk(self.M, dim=1).indices

        target_index = None
        teacher_forcing_mask = torch.zeros(B, device=device, dtype=torch.bool)
        if gt_trajectory is not None:
            gt_endpoint = gt_trajectory[:, self.intention_horizon_index, :2].to(dtype=dtype)
            center_distance = torch.norm(
                gt_endpoint[:, None] - self.intention_centers.to(device=device, dtype=dtype)[None],
                dim=-1,
            )
            target_index = center_distance.argmin(dim=1)
            target_index = torch.where(
                torch.norm(gt_endpoint, dim=-1) < 2.0,
                torch.zeros_like(target_index), target_index,
            )
            target_present = proposal_indices.eq(target_index[:, None]).any(dim=1)
            if teacher_force_ratio > 0.0:
                teacher_forcing_mask = (
                    torch.rand(B, device=device) < float(teacher_force_ratio)
                ) & ~target_present
                proposal_indices = proposal_indices.clone()
                proposal_indices[teacher_forcing_mask, -1] = target_index[teacher_forcing_mask]

        goal_index = proposal_indices[..., None].expand(-1, -1, 2)
        selected_goals = all_goals.gather(1, goal_index)
        prototype_index = proposal_indices[..., None, None].expand(
            -1, -1, self.num_pts, 2
        )
        prototypes = self.intention_prototypes.to(device=device, dtype=dtype)[None].expand(
            B, -1, -1, -1
        ).gather(1, prototype_index)
        proposal_indices_before_rerank = proposal_indices
        proposal_goals_before_rerank = selected_goals
        prototype_goals = prototypes[:, :, self.intention_horizon_index]
        times = trajectory_time_anchors(self.num_pts, device=device, dtype=dtype)
        time_weight = (times / max(self.proposal_horizon_s, 1e-6)).clamp(0.0, 1.0)
        seed_trajectories = prototypes + time_weight.view(1, 1, -1, 1) * (
            selected_goals - prototype_goals
        ).unsqueeze(2)
        seed_trajectories[:, :, 0] = 0.0
        proposal_rank_logits = None
        proposal_selection_logits = None
        proposal_rank_delta = None
        proposal_switch_logits = None
        proposal_base_rank_logits = None




        if self.use_proposal_reranker and self.proposal_reranker_variant not in {
            "tube_cost", "counterfactual_future"
        }:
            reranker_outputs = self._rerank_intention_proposals(
                proposal_indices, selected_goals, prototypes, route_probs,
                image_ctx, bev_ctx, proposal_logits,
                coverage_logits if self.proposal_dual_head else None,
                candidate_paths=seed_trajectories,
                image_memory=image_memory, bev_memory=bev_memory, bev_hw=bev_hw,
            )
            proposal_rank_logits = reranker_outputs["rank_logits"]
            proposal_selection_logits = reranker_outputs["selection_logits"]
            proposal_rank_delta = reranker_outputs["rank_delta"]
            proposal_switch_logits = reranker_outputs["switch_logits"]
            proposal_base_rank_logits = reranker_outputs["base_rank_logits"]
        return {
            "proposal_logits": proposal_logits,
            "proposal_base_logits": proposal_base_logits,
            "proposal_coverage_logits": coverage_logits if self.proposal_dual_head else None,
            "proposal_maneuver_logits": maneuver_logits,
            "proposal_maneuver_ids": (
                self.intention_maneuver_ids
                if self.proposal_hierarchical_scoring else None
            ),
            "proposal_residuals": bounded_residual,
            "proposal_raw_residuals": raw_residual,
            "proposal_all_goals": all_goals,
            "proposal_indices": proposal_indices,
            "proposal_goals": selected_goals,
            "proposal_indices_before_rerank": proposal_indices_before_rerank,
            "proposal_goals_before_rerank": proposal_goals_before_rerank,
            "proposal_rank_logits": proposal_rank_logits,
            "proposal_selection_logits": proposal_selection_logits,
            "proposal_rank_delta": proposal_rank_delta,
            "proposal_switch_logits": proposal_switch_logits,
            "proposal_base_rank_logits": proposal_base_rank_logits,
            "proposal_target_index": target_index,
            "proposal_centers": self.intention_centers,
            "proposal_frequencies": self.intention_frequencies,
            "seed_trajectories": seed_trajectories,
            "teacher_forcing_mask": teacher_forcing_mask,
            "proposal_context_weights": context_weights,
        }

    def forward(self, temporal_feat, spatial_feat=None, spatial_feat_l2=None, z_feat=None,
                route_cmd=None, route_probs=None, bev_feat=None, bev_logits=None,
                bev_history=None, selector_spatial_history=None,
                history_pose=None, history_time_s=None,
                gt_trajectory=None, proposal_teacher_force_ratio=0.0,
                return_attn=False,
                attention_intervention="full", attention_drop_fraction=0.2,
                visual_route_probs=None):
        B = temporal_feat.size(0)
        device = temporal_feat.device

        temporal_memory = self.memory_norm(self.temporal_proj(temporal_feat))

        if spatial_feat is not None:
            spatial_proj = self.spatial_proj(spatial_feat)
            Hf, Wf = spatial_proj.shape[-2:]
            spatial_memory = spatial_proj.flatten(2).transpose(1, 2)
            n_tokens = Hf * Wf
            if n_tokens > self.max_spatial_tokens:
                raise ValueError(f"spatial tokens {n_tokens} exceed max_spatial_tokens={self.max_spatial_tokens}")
            pos_ids = torch.arange(n_tokens, device=device)
            spatial_memory = spatial_memory + self.spatial_pos_embed(pos_ids)[None, :, :]
            spatial_memory = self.memory_norm(spatial_memory)
        else:
            spatial_memory = None


        if spatial_feat_l2 is not None and spatial_memory is not None:
            l2_proj = self.layer2_stem(spatial_feat_l2)
            l2_tokens = l2_proj.flatten(2).transpose(1, 2)
            l2_tokens = l2_tokens + self.spatial_pos_embed(pos_ids)[None, :, :]
            l2_tokens = self.memory_norm(l2_tokens)

            spatial_fused = torch.cat([spatial_memory, l2_tokens], dim=-1)
            delta = self.spatial_fusion(spatial_fused)
            spatial_memory = self.memory_norm(spatial_memory + delta)

        image_memory = spatial_memory
        bev_memory = None
        proposal_bev_hw = None
        if bev_feat is not None:
            bev_proj = self.bev_pool(self.bev_proj(bev_feat))
            Hb, Wb = bev_proj.shape[-2:]
            bev_memory = bev_proj.flatten(2).transpose(1, 2)
            bev_ids = torch.arange(Hb * Wb, device=device)
            bev_memory = self.memory_norm(bev_memory + self.bev_pos_embed(bev_ids)[None, :, :])
            proposal_bev_hw = (Hb, Wb)
            if spatial_memory is not None and not self.separate_spatial_attention:
                spatial_memory = torch.cat([spatial_memory, bev_memory], dim=1)
            elif spatial_memory is None and not self.separate_spatial_attention:
                spatial_memory = bev_memory

        proposal_image_ctx = (
            spatial_feat.mean(dim=(-2, -1)) if spatial_feat is not None else None
        )
        proposal_bev_ctx = (
            bev_feat.mean(dim=(-2, -1)) if bev_feat is not None else None
        )

        if self.decoder_spatial_source == "bev":


            image_memory = None
            spatial_memory = None

        mode_ids = torch.arange(self.M, device=device)
        point_ids = torch.arange(self.num_pts, device=device)

        mode_q = self.mode_embed(mode_ids)[None, :, None, :]
        point_q = self.point_embed(point_ids)[None, None, :, :]
        route_vec = None
        if self.use_route_command:
            if route_probs is not None:
                route_probs = route_probs.to(device=device, dtype=temporal_feat.dtype)
                route_vec = route_probs @ self.route_embed.weight.to(dtype=temporal_feat.dtype)
            else:
                if route_cmd is None:
                    route_cmd = torch.full((B,), 4, device=device, dtype=torch.long)
                route_vec = self.route_embed(route_cmd.to(device=device, dtype=torch.long).clamp(0, 4))
            mode_q = mode_q + route_vec[:, None, None, :]



        if self.candidate_generator == "fixed_anchor":
            anchor_xy = self._get_mode_anchor_xy(device, temporal_feat.dtype)
            anchor_q = self.anchor_query_proj(anchor_xy)[None]
        else:
            anchor_xy = None
            anchor_q = None


        t_query = self.temporal_query.expand(B, -1, -1)
        temporal_ctx, _ = self.temporal_attn_pool(t_query, temporal_memory, temporal_memory)
        temporal_ctx = temporal_ctx.squeeze(1)


        frame_diffs = temporal_memory[:, 1:, :] - temporal_memory[:, :-1, :]
        if frame_diffs.size(1) > 0:
            frame_diff_feat = self.frame_diff_proj(frame_diffs.reshape(B, -1))
        else:
            frame_diff_feat = torch.zeros(B, self.d_model, device=temporal_memory.device, dtype=temporal_memory.dtype)

        if z_feat is not None:
            temporal_ctx = temporal_ctx + self.z_proj(z_feat)
        if route_vec is not None:
            temporal_ctx = temporal_ctx + route_vec

        context_memory = image_memory if self.separate_spatial_attention else spatial_memory
        if context_memory is not None:
            spatial_ctx = context_memory.mean(dim=1)
        else:
            spatial_ctx = torch.zeros_like(temporal_ctx)
        if bev_memory is not None:
            bev_ctx = bev_memory.mean(dim=1)
            spatial_ctx = self.bev_ctx_proj(torch.cat([spatial_ctx, bev_ctx], dim=-1))
        shortcut_spatial_ctx = spatial_ctx * self.spatial_shortcut_scale
        scene_ctx = self.ctx_to_query(
            torch.cat([temporal_ctx, shortcut_spatial_ctx], dim=-1)
        )
        global_ctx = scene_ctx[:, None, None, :]




        scene_input_raw = torch.cat(
            [temporal_ctx, shortcut_spatial_ctx, frame_diff_feat], dim=-1
        )
        scene_input = self.scene_input_proj(scene_input_raw)
        scene_scale = torch.sigmoid(self.scene_mode_scale(scene_input))
        scene_scale = scene_scale.view(B, self.M, 1, self.d_model)
        scene_bias = self.scene_mode_bias(scene_input)
        scene_bias = scene_bias.view(B, self.M, 1, self.d_model)

        intention_outputs = None
        if self.candidate_generator == "intention_bank":
            intention_outputs = self._intention_proposals(
                scene_input, route_probs, route_cmd=route_cmd, gt_trajectory=gt_trajectory,
                teacher_force_ratio=proposal_teacher_force_ratio,
                image_ctx=proposal_image_ctx, bev_ctx=proposal_bev_ctx,
                image_memory=image_memory, bev_memory=bev_memory,
                bev_hw=proposal_bev_hw,
            )
            anchor_xy = intention_outputs["seed_trajectories"]
            anchor_q = self.intention_seed_encoder(anchor_xy)
            proposal_ids = intention_outputs["proposal_indices"]
            rank_ids = torch.arange(self.M, device=device)[None].expand(B, -1)
            proposal_q = self.intention_id_embed(proposal_ids)[:, :, None, :]
            proposal_q = proposal_q + self.proposal_rank_embed(rank_ids)[:, :, None, :]
            if route_vec is not None:
                proposal_q = proposal_q + route_vec[:, None, None, :]
            predicted_goals = intention_outputs["proposal_goals"]
            goal_q = self.goal_encoder(predicted_goals)[:, :, None, :]
            scene_traj_delta = torch.zeros_like(anchor_xy)


            queries = point_q + anchor_q + proposal_q + global_ctx + goal_q
        else:
            goal_output = self.goal_head(scene_input).view(B, self.M, 2)
            if self.time_aligned_trajectory:
                predicted_goals = anchor_xy[None, :, -1, :] + torch.tanh(goal_output) * 10.0
            else:
                predicted_goals = goal_output
            goal_q = self.goal_encoder(predicted_goals)[:, :, None, :]
            scene_traj_delta = torch.tanh(self.scene_traj_head(scene_input)).view(
                B, self.M, self.num_pts, 2
            ) * (6.0 * self.scene_shortcut_scale)
            base_queries = mode_q + point_q + anchor_q
            queries = base_queries * (1.0 + scene_scale) + scene_bias + global_ctx + goal_q
        queries = queries.expand(B, self.M, self.num_pts, self.d_model)
        queries = self.query_norm(queries)

        q = queries.reshape(B * self.M, self.num_pts, self.d_model)

        temporal_mem = temporal_memory[:, None, :, :].expand(B, self.M, -1, -1)
        temporal_mem = temporal_mem.reshape(B * self.M, temporal_memory.size(1), self.d_model)

        if spatial_memory is not None:
            if attention_intervention in {"shuffle_image", "shuffle_both"}:


                spatial_memory = spatial_memory.roll(shifts=max(1, B // 2), dims=0)
            spatial_mem = spatial_memory[:, None, :, :].expand(B, self.M, -1, -1)
            spatial_mem = spatial_mem.reshape(B * self.M, spatial_memory.size(1), self.d_model)
        else:
            spatial_mem = None
        if bev_memory is not None and (
            self.separate_spatial_attention or self.decoder_spatial_source == "bev"
        ):
            if attention_intervention in {"shuffle_bev", "shuffle_both"}:
                bev_memory = bev_memory.roll(shifts=max(1, B // 2), dims=0)
            bev_mem = bev_memory[:, None, :, :].expand(B, self.M, -1, -1)
            bev_mem = bev_mem.reshape(B * self.M, bev_memory.size(1), self.d_model)
        else:
            bev_mem = None



        spatial_attn_layers = []
        bev_attn_layers = []
        spatial_gate_layers = []
        for layer in self.layers:
            if return_attn:
                q, attn = layer(
                    q, temporal_mem, spatial_mem, bev_mem=bev_mem, return_attn=True,
                    attention_intervention=attention_intervention,
                    attention_drop_fraction=attention_drop_fraction,
                )
                spatial_attn_layers.append(attn.get("spatial", None))
                bev_attn_layers.append(attn.get("bev", None))
                spatial_gate_layers.append(attn.get("spatial_gate", None))
            else:
                q = layer(
                    q, temporal_mem, spatial_mem, bev_mem=bev_mem,
                    attention_intervention=attention_intervention,
                    attention_drop_fraction=attention_drop_fraction,
                )

        q = q.reshape(B, self.M, self.num_pts, self.d_model)




        decoder_delta = self.coord_mu_head(q)
        if self.candidate_generator == "intention_bank":
            times = trajectory_time_anchors(self.num_pts, device=device, dtype=decoder_delta.dtype)
            residual_limit = (
                6.0 * (times / max(self.proposal_horizon_s, 1e-6)).clamp(0.0, 1.0)
                + 2.0 * ((times - self.proposal_horizon_s) / 4.0).clamp(0.0, 1.0)
            ).view(1, 1, -1, 1)
            bounded_delta = torch.tanh(decoder_delta) * residual_limit
            pred_xy = anchor_xy + bounded_delta
            scene_offset = torch.zeros(B, 1, 1, 2, device=device, dtype=decoder_delta.dtype)
        else:
            scene_offset = torch.tanh(self.scene_offset_head(scene_input))
            scene_offset = scene_offset[:, None, None, :] * (3.0 * self.scene_shortcut_scale)
            if self.time_aligned_trajectory:
                residual_gate = trajectory_time_anchors(
                    self.num_pts, device=device, dtype=decoder_delta.dtype
                )
                residual_gate = (
                    residual_gate / residual_gate[-1].clamp_min(1e-6)
                ).view(1, 1, -1, 1)
            else:
                residual_gate = 1.0
            pred_xy = anchor_xy[None, :, :, :] + residual_gate * (
                decoder_delta + scene_traj_delta + scene_offset
            )
        if self.candidate_generator == "intention_bank":



            anchor_context = q[:, 0].mean(dim=1)
            base_endpoint = interpolate_trajectory_at_time(pred_xy[:, 0], 6.0)
            base_geometry = torch.cat([
                base_endpoint,
                base_endpoint.norm(dim=-1, keepdim=True),
                base_endpoint[..., 1:2],
            ], dim=-1)
            anchor_context = anchor_context + self.anchor_geometry_proj(
                base_geometry.float()
            ).to(anchor_context)
            anchor_offset = 3.5 * torch.tanh(
                self.anchor_endpoint_head(anchor_context)
            )
            anchor_times = trajectory_time_anchors(
                self.num_pts, device=device, dtype=pred_xy.dtype
            )
            anchor_progress = (anchor_times / 6.0).clamp(0.0, 1.0)
            pred_xy = pred_xy.clone()
            pred_xy[:, 0] = pred_xy[:, 0] + (
                anchor_progress.view(1, -1, 1) * anchor_offset[:, None, :]
            )
        pred_z = torch.zeros_like(pred_xy[..., :1])
        pred_mu = torch.cat([pred_xy, pred_z], dim=-1)

        pred_logvar_xy = torch.clamp(self.coord_logvar_head(q), min=-2.0, max=5.0)
        pred_logvar_z = torch.zeros_like(pred_logvar_xy[..., :1])
        pred_logvar = torch.cat([pred_logvar_xy, pred_logvar_z], dim=-1)



        mode_feat = q.mean(dim=2)
        traj_flat = pred_xy.reshape(B, self.M, self.num_pts * 2)
        traj_shape_feat = self.traj_shape_encoder(traj_flat)
        scene_cls_feat = self.scene_cls_proj(scene_ctx).unsqueeze(1)
        base_quality_logits = None
        score_delta = None
        risk_features = None
        if self.use_path_aware_scorer and bev_memory is not None:
            if attention_intervention in {"no_spatial", "image_only"}:
                path_feat = torch.zeros_like(mode_feat)
            else:
                path_feat = self._sample_bev_along_trajectories(
                    bev_memory, pred_xy, (Hb, Wb)
                )
            scorer_input = torch.cat([
                mode_feat, traj_shape_feat, path_feat,
                scene_cls_feat.expand(-1, self.M, -1),
            ], dim=-1)
            scorer_input = self.path_scorer_fusion(scorer_input)
            scorer_output = self.cross_mode_scorer(scorer_input)
            base_quality_logits = self.quality_head(scorer_output).squeeze(-1)
            pred_cls = base_quality_logits
            if self.use_risk_residual_scorer:
                risk_features = self._risk_scorer_features(
                    pred_xy, pred_logvar, bev_logits,
                    route_cmd=route_cmd, route_probs=route_probs,
                ).detach()
                residual_input = torch.cat([
                    self.risk_feature_encoder(risk_features),
                    self.residual_path_proj(path_feat.detach()),
                ], dim=-1)
                residual_output = self.residual_cross_mode(residual_input)
                raw_delta = self.residual_delta_head(residual_output).squeeze(-1)
                raw_delta = raw_delta - raw_delta.mean(dim=1, keepdim=True)
                score_delta = 2.0 * torch.tanh(raw_delta)
                pred_cls = base_quality_logits + score_delta
        else:
            cls_input = torch.cat([
                mode_feat, traj_shape_feat,
                scene_cls_feat.expand(-1, self.M, -1),
            ], dim=-1)
            cls_input = self.cls_fusion(cls_input)
            pred_cls = self.cls_head(cls_input).squeeze(-1)
        tube_outputs = None
        v10_tube_outputs = None
        v11_tube_outputs = None
        legacy_pred_xy = pred_xy
        legacy_pred_mu = pred_mu
        if (
            intention_outputs is not None
            and self.use_proposal_reranker
            and self.proposal_reranker_variant in {
                "tube_cost", "counterfactual_future"
            }
        ):
            tube_kwargs = dict(
                legacy_trajectories=legacy_pred_xy,
                seed_trajectories=intention_outputs["seed_trajectories"],
                bev_feature=bev_feat,
                bev_logits=bev_logits,
                maneuver_ids=(
                    self.intention_maneuver_ids[
                        intention_outputs["proposal_indices"]
                    ]
                    if self.proposal_hierarchical_scoring else None
                ),
            )
            if self.proposal_reranker_variant == "counterfactual_future":



                v10_tube_outputs = self.proposal_tube(**tube_kwargs)
                v11_tube_outputs = self.proposal_future_tube(
                    legacy_trajectories=v10_tube_outputs["refined_trajectories"],
                    seed_trajectories=intention_outputs["seed_trajectories"],
                    bev_feature=bev_feat,
                    bev_logits=bev_logits,
                    temporal_feat=temporal_feat,
                    route_probs=route_probs,
                    visual_route_probs=visual_route_probs,
                    bev_history=bev_history,
                    selector_spatial_history=selector_spatial_history,
                    history_pose=history_pose,
                    history_time_s=history_time_s,
                    maneuver_ids=tube_kwargs["maneuver_ids"],
                )
                tube_outputs = v11_tube_outputs
            else:
                v10_tube_outputs = self.proposal_tube(**tube_kwargs)
                tube_outputs = v10_tube_outputs
            pred_xy = tube_outputs["refined_trajectories"]
            pred_mu = torch.cat([pred_xy, torch.zeros_like(pred_xy[..., :1])], dim=-1)
            pred_cls = tube_outputs["selection_logits"]
        elif intention_outputs is not None and intention_outputs.get(
            "proposal_selection_logits"
        ) is not None:
            pred_cls = intention_outputs["proposal_selection_logits"]
        elif intention_outputs is not None and intention_outputs.get(
            "proposal_rank_logits"
        ) is not None:
            pred_cls = intention_outputs["proposal_rank_logits"]

        if return_attn:
            attn_dict = {
                "spatial_attn_layers": spatial_attn_layers,
                "bev_attn_layers": bev_attn_layers,
                "spatial_gate_layers": spatial_gate_layers,
                "spatial_hw": spatial_feat.shape[-2:] if spatial_feat is not None else None,
                "image_spatial_tokens": spatial_feat.shape[-2] * spatial_feat.shape[-1] if spatial_feat is not None else None,
                "bev_hw": bev_feat.shape[-2:] if bev_feat is not None else None,
                "bev_memory_hw": (Hb, Wb) if bev_memory is not None else None,
                "anchor_xy": anchor_xy,
                "scene_offset": scene_offset,
                "predicted_goals": predicted_goals,
                "base_quality_logits": base_quality_logits,
                "score_delta": score_delta,
                "risk_features": risk_features,
                "legacy_pred_mu": legacy_pred_mu,
            }
            if intention_outputs is not None:
                attn_dict.update(intention_outputs)
            if v10_tube_outputs is not None:
                attn_dict.update({
                    f"v10_{key}": value
                    for key, value in v10_tube_outputs.items()
                })
            if v11_tube_outputs is not None:
                attn_dict.update({
                    f"v11_{key}": value
                    for key, value in v11_tube_outputs.items()
                })
            return pred_cls, pred_mu, pred_logvar, attn_dict
        output_dict = {
            "anchor_xy": anchor_xy,
            "scene_offset": scene_offset,
            "predicted_goals": predicted_goals,
            "base_quality_logits": base_quality_logits,
            "score_delta": score_delta,
            "risk_features": risk_features,
            "legacy_pred_mu": legacy_pred_mu,
        }
        if intention_outputs is not None:
            output_dict.update(intention_outputs)
        if v10_tube_outputs is not None:
            output_dict.update({f"v10_{key}": value for key, value in v10_tube_outputs.items()})
        if v11_tube_outputs is not None:
            output_dict.update({f"v11_{key}": value for key, value in v11_tube_outputs.items()})
        return pred_cls, pred_mu, pred_logvar, output_dict


class DynaPilotNetwork(nn.Module):
    def __init__(self, M=5, num_pts=33, z_dim=32, use_pretrained_backbone=True, freeze_backbone_bn=True,
                 dropout=0.1, use_dynamics=True, backbone_name="resnet50",
                 traj_d_model=384, traj_num_layers=6, traj_nhead=8, anchor_set="legacy",
                 use_route_command=False, use_lss_bev=False,
                 bev_h=64, bev_w=64, depth_bins=32,
                 time_aligned_trajectory=False,
                 use_route_predictor=False, route_dropout_prob=0.0,
                 marginalize_unknown_route=False,
                 hard_route_hypothesis=False,
                 separate_spatial_attention=False, scene_shortcut_scale=1.0,
                 spatial_shortcut_scale=1.0, modality_dropout_prob=0.0,
                 enable_attention_grounding=False,
                 use_path_aware_scorer=False, scorer_num_layers=2,
                 use_risk_residual_scorer=False,
                 lss_density_normalization=False,
                 decoder_spatial_source="image_bev",
                 candidate_generator="fixed_anchor", intention_bank_path=None,
                 num_intentions=64, proposal_horizon_s=6.0, proposal_topk=6,
                 proposal_hierarchical_scoring=False,
                 proposal_factorized_context=False,
                 proposal_route_gate=False, proposal_dual_head=False,
                 proposal_dual_rank_slots=1, use_proposal_reranker=False,
                 proposal_reranker_dim=256, proposal_reranker_layers=2,
                 proposal_reranker_variant="independent",
                 proposal_switcher_bev_path=False,
                 proposal_switcher_image_attention=False,
                 proposal_switch_threshold=0.5,
                 proposal_delta_scale=2.0,
                 proposal_path_samples=12,
                 proposal_tube_sparse_tokens=False,
                 proposal_tube_denoiser_mode="none",
                 proposal_tube_denoiser_steps=0,
                 proposal_tube_factorized_costs=False,
                 proposal_tube_gain_quantile=0.1,
                 proposal_tube_dim=128,
                 proposal_future_alpha=0.05,
                 proposal_future_bev_history=False,
                 v11_selector_blend=0.0, v11_scene_goal_blend=0.0):
        super().__init__()
        self.M = M
        self.num_pts = num_pts
        self.z_dim = z_dim
        self.use_dynamics = use_dynamics
        self.use_route_command = use_route_command
        self.use_lss_bev = use_lss_bev
        self.use_route_predictor = use_route_predictor
        self.route_dropout_prob = float(route_dropout_prob)
        self.marginalize_unknown_route = marginalize_unknown_route
        self.hard_route_hypothesis = hard_route_hypothesis
        self.proposal_route_gate = bool(proposal_route_gate)
        self.proposal_future_bev_history = bool(proposal_future_bev_history)
        self.enable_attention_grounding = bool(enable_attention_grounding)
        self.freeze_backbone_bn = freeze_backbone_bn
        self.backbone_name = backbone_name


        if backbone_name == "resnet50":
            backbone_dim = 2048
            layer3_dim = 1024
            layer2_dim = 512
            if use_pretrained_backbone:
                try:
                    self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
                except Exception:
                    self.backbone = resnet50(weights=None)
            else:
                self.backbone = resnet50(weights=None)
        else:
            backbone_dim = 512
            layer3_dim = 256
            layer2_dim = 128
            if use_pretrained_backbone:
                try:
                    self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
                except Exception:
                    self.backbone = resnet18(weights=None)
            else:
                self.backbone = resnet18(weights=None)

        self.backbone_dim = backbone_dim

        self.backbone.avgpool = nn.Identity()
        self.backbone.fc = nn.Identity()



        self.temporal_fusion = TemporalFeatureFusion(
            in_dim=backbone_dim, out_dim=512,
            kernel_size=3,
        )

        self.embed_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.LayerNorm(512),
            nn.ReLU()
        )

        self.idm = InverseDynamicsModel(input_dim=512, z_dim=z_dim, dropout=dropout)
        self.fdm = ForwardDynamicsModel(input_dim=512, z_dim=z_dim, feedback_dim=128, dropout=dropout)
        self.world_predictor = nn.Sequential(
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 512)
        )

        self.z_head = nn.Sequential(
            nn.Linear(self.z_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )

        self.temporal = TemporalEncoder(
            d_model=512 * 2,
            nhead=8,
            num_layers=2,
            dim_feedforward=2048,
            dropout=dropout,
            max_len=16
        )
        self.feedback = FeedbackModule(lstm_output_dim=512 * 2, feedback_dim=128)

        self.spatial_layer3_proj = nn.Conv2d(layer3_dim, 512, kernel_size=1)





        self.selector_layer3 = None
        self.selector_spatial_proj = None

        self.traj_head = TrajectoryTransformerHead(
            memory_dim=1024,
            spatial_dim=512,
            d_model=traj_d_model,
            nhead=traj_nhead,
            num_layers=traj_num_layers,
            M=M,
            num_pts=num_pts,
            z_dim=z_dim,
            dropout=dropout,
            layer2_dim=layer2_dim,
            anchor_set=anchor_set,
            use_route_command=use_route_command,
            use_lss_bev=use_lss_bev,
            time_aligned_trajectory=time_aligned_trajectory,
            separate_spatial_attention=separate_spatial_attention,
            scene_shortcut_scale=scene_shortcut_scale,
            spatial_shortcut_scale=spatial_shortcut_scale,
            modality_dropout_prob=modality_dropout_prob,
            use_path_aware_scorer=use_path_aware_scorer,
            scorer_num_layers=scorer_num_layers,
            use_risk_residual_scorer=use_risk_residual_scorer,
            decoder_spatial_source=decoder_spatial_source,
            candidate_generator=candidate_generator,
            intention_bank_path=intention_bank_path,
            num_intentions=num_intentions,
            proposal_horizon_s=proposal_horizon_s,
            proposal_topk=proposal_topk,
            proposal_hierarchical_scoring=proposal_hierarchical_scoring,
            proposal_factorized_context=proposal_factorized_context,
            proposal_dual_head=proposal_dual_head,
            proposal_dual_rank_slots=proposal_dual_rank_slots,
            use_proposal_reranker=use_proposal_reranker,
            proposal_reranker_dim=proposal_reranker_dim,
            proposal_reranker_layers=proposal_reranker_layers,
            proposal_reranker_variant=proposal_reranker_variant,
            proposal_switcher_bev_path=proposal_switcher_bev_path,
            proposal_switcher_image_attention=proposal_switcher_image_attention,
            proposal_switch_threshold=proposal_switch_threshold,
            proposal_delta_scale=proposal_delta_scale,
            proposal_path_samples=proposal_path_samples,
            proposal_tube_sparse_tokens=proposal_tube_sparse_tokens,
            proposal_tube_denoiser_mode=proposal_tube_denoiser_mode,
            proposal_tube_denoiser_steps=proposal_tube_denoiser_steps,
            proposal_tube_factorized_costs=proposal_tube_factorized_costs,
            proposal_tube_gain_quantile=proposal_tube_gain_quantile,
            proposal_tube_dim=proposal_tube_dim,
            proposal_future_alpha=proposal_future_alpha,
            proposal_future_bev_history=proposal_future_bev_history,
            v11_selector_blend=v11_selector_blend,
            v11_scene_goal_blend=v11_scene_goal_blend,
        )

        self.lss_bev = LightweightLSSBEV(
            in_channels=512,
            bev_channels=512,
            depth_bins=depth_bins,
            bev_h=bev_h,
            bev_w=bev_w,
            density_normalization=lss_density_normalization,
        ) if use_lss_bev else None

        self.route_predictor = nn.Sequential(
            nn.Linear(512 * 3, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 4),
        ) if use_route_predictor else None
        if self.proposal_route_gate:
            if self.route_predictor is None:
                raise ValueError("proposal route gate requires use_route_predictor=True")
            self.route_reliability_gate = nn.Sequential(
                nn.Linear(512 * 3, 128), nn.LayerNorm(128), nn.GELU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.route_reliability_gate[-1].weight)
            nn.init.constant_(self.route_reliability_gate[-1].bias, -1.38629436)

        self.occupancy_head = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1)
        )



        if self.freeze_backbone_bn:
            self._freeze_backbone_bn()

    def _freeze_backbone_bn(self):
        """冻结 backbone 中所有 BatchNorm2d。

        为什么这样改：
        1) 你的 backbone 是 ResNet18，内部大量使用 BN；
        2) 自动驾驶轨迹任务 batch 往往不大，BN 统计容易不稳定；
        3) 训练时 BN 抖动会让验证集回归损失尤其是 mtp_reg_loss 更早反弹。
        """
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                if m.weight is not None:
                    m.weight.requires_grad_(False)
                if m.bias is not None:
                    m.bias.requires_grad_(False)

    def train(self, mode: bool = True):
        """重载 train()：即使外部调用 model.train()，也继续保持 backbone BN 冻结。

        有啥用：
        避免每个 epoch 开头调用 model.train() 后，backbone BN 又被切回训练态。
        """
        super().train(mode)
        if mode and self.freeze_backbone_bn:
            self._freeze_backbone_bn()
        return self

    def _extract_backbone_features(self, x, return_layer3=False, return_layer2=False):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x2 = self.backbone.layer2(x)
        x3 = self.backbone.layer3(x2)
        x4 = self.backbone.layer4(x3)
        if return_layer2:
            return x4, x3, x2
        if return_layer3:
            return x4, x3
        return x4

    def enable_selector_visual_branch(self):
        """Fork layer3 for selector-only adaptation, preserving base outputs."""
        if self.selector_layer3 is None:
            self.selector_layer3 = copy.deepcopy(self.backbone.layer3)
            self.selector_spatial_proj = copy.deepcopy(self.spatial_layer3_proj)
        return self.selector_layer3, self.selector_spatial_proj

    @staticmethod
    def _warp_bev_history(bev_history, current_from_history):
        """Warp five ego-centric BEVs into the current ego frame."""
        B, T, C, H, W = bev_history.shape
        if current_from_history is None:
            return bev_history
        transform = current_from_history.to(bev_history)
        if transform.shape[:2] != (B, T) or transform.shape[-2:] != (4, 4):
            raise ValueError("history_ego_pose must have shape [B,5,4,4]")
        current_x = torch.linspace(80.0, 0.0, H, device=bev_history.device, dtype=bev_history.dtype)
        current_y = torch.linspace(-15.0, 15.0, W, device=bev_history.device, dtype=bev_history.dtype)
        x, y = torch.meshgrid(current_x, current_y, indexing="ij")
        points = torch.stack([
            x, y, torch.zeros_like(x), torch.ones_like(x)
        ], dim=-1).reshape(1, 1, H * W, 4, 1)
        history_from_current = torch.linalg.inv(transform).reshape(B, T, 1, 4, 4)
        source = (history_from_current @ points).squeeze(-1)
        source_x, source_y = source[..., 0], source[..., 1]
        grid_x = 2.0 * (source_y + 15.0) / 30.0 - 1.0
        grid_y = 2.0 * (1.0 - source_x / 80.0) - 1.0
        grid = torch.stack([grid_x, grid_y], dim=-1).reshape(B * T, H, W, 2)
        warped = F.grid_sample(
            bev_history.reshape(B * T, C, H, W), grid,
            mode="bilinear", padding_mode="zeros", align_corners=True,
        )
        return warped.reshape(B, T, C, H, W)

    def forward(self, x, hidden=None, route_cmd=None, calib=None, return_attn=False,
                gt_trajectory=None, proposal_teacher_force_ratio=0.0,
                attention_intervention="full", attention_drop_fraction=0.2):
        B, C, H, W = x.shape
        assert C == 15, f'Expected 15-channel input (5 RGB frames), got {C}'

        x_unfold = x.reshape(B, 5, 3, H, W).reshape(B * 5, 3, H, W)

        backbone_feat, backbone_feat_l3, backbone_feat_l2 = self._extract_backbone_features(
            x_unfold, return_layer2=True
        )

        B5, Cf, Hf, Wf = backbone_feat.shape
        backbone_feat_seq = backbone_feat.reshape(B, 5, Cf, Hf, Wf)

        backbone_feat_fused = self.temporal_fusion(backbone_feat_seq)
        backbone_feat_fused_flat = backbone_feat_fused.reshape(B * 5, 512, Hf, Wf)
        obs_enc = self.embed_proj(backbone_feat_fused_flat).reshape(B, 5, 512)


        B5_l3, Cf3, Hf3, Wf3 = backbone_feat_l3.shape
        backbone_feat_l3_seq = backbone_feat_l3.reshape(B, 5, Cf3, Hf3, Wf3)



        selector_spatial_history = None
        future_tube = getattr(self.traj_head, "proposal_future_tube", None)
        if future_tube is not None and (
            getattr(self, "export_selector_spatial", False)
            or bool(future_tube.candidate_pair_rank_head.spatial_cost_scale.detach().ne(0))
        ):
            spatial_head = future_tube.candidate_pair_rank_head.spatial_cost_head
            channels = spatial_head.token_proj[1].in_features
            grid_h, grid_w = spatial_head.grid_hw
            if channels == 512:
                selector_l3 = backbone_feat_l3_seq
                selector_proj = self.spatial_layer3_proj
                if self.selector_layer3 is not None:
                    selector_l3 = self.selector_layer3(
                        backbone_feat_l2.detach()
                    ).reshape(B, 5, Cf3, Hf3, Wf3)
                    selector_proj = self.selector_spatial_proj
                selector_spatial_history = F.adaptive_avg_pool2d(
                    selector_proj(
                        selector_l3.reshape(B * 5, Cf3, Hf3, Wf3)
                    ), (grid_h, grid_w),
                ).reshape(B, 5, 512, grid_h, grid_w)
            elif channels in (32, 64) and Cf % channels == 0:
                selector_spatial_history = F.adaptive_avg_pool2d(
                    backbone_feat_seq.reshape(B * 5, Cf, Hf, Wf), (grid_h, grid_w),
                ).reshape(B, 5, channels, Cf // channels, grid_h, grid_w).mean(3)
            else:
                raise ValueError(f"Unsupported selector feature channels: {channels}")
        if self.proposal_future_bev_history:
            spatial_feat_seq = self.spatial_layer3_proj(
                backbone_feat_l3_seq.reshape(B * 5, Cf3, Hf3, Wf3)
            ).reshape(B, 5, -1, Hf3, Wf3)
            spatial_feat = spatial_feat_seq[:, -1]
        else:
            spatial_feat_seq = None
            spatial_feat = self.spatial_layer3_proj(backbone_feat_l3_seq[:, -1, :, :, :])


        B5_l2, Cf2, Hf2, Wf2 = backbone_feat_l2.shape
        backbone_feat_l2_seq = backbone_feat_l2.reshape(B, 5, Cf2, Hf2, Wf2)
        spatial_feat_l2 = backbone_feat_l2_seq[:, -1, :, :, :]
        bev_feat = None
        bev_logits = None
        bev_depth_prob = None
        bev_history = None
        if self.lss_bev is not None:
            bev_feat, bev_logits, bev_depth_prob = self.lss_bev(spatial_feat, calib=calib)
            if self.proposal_future_bev_history:
                history_frames = []
                for frame in range(5):
                    if frame == 4:
                        frame_bev = bev_feat
                    else:
                        frame_bev, _, _ = self.lss_bev(
                            spatial_feat_seq[:, frame], calib=calib
                        )
                    history_frames.append(frame_bev)
                bev_history = torch.stack(history_frames, dim=1)
                history_pose = (
                    calib.get("history_ego_pose")
                    if calib is not None else None
                )
                bev_history = self._warp_bev_history(bev_history, history_pose)

        route_logits = None
        route_probs = None
        predicted_route_probs = None
        route_reliability = None
        route_dropout_mask = torch.zeros(B, device=x.device, dtype=torch.bool)
        route_target = None
        if self.route_predictor is not None:
            image_ctx = F.adaptive_avg_pool2d(spatial_feat, 1).flatten(1)
            if bev_feat is not None:
                bev_route_ctx = F.adaptive_avg_pool2d(bev_feat, 1).flatten(1)
            else:
                bev_route_ctx = torch.zeros_like(image_ctx)
            route_context = torch.cat([obs_enc.mean(dim=1), image_ctx, bev_route_ctx], dim=-1)
            route_logits = self.route_predictor(route_context)
            predicted_action_probs = torch.softmax(route_logits, dim=-1)
            if self.hard_route_hypothesis:
                hard_index = predicted_action_probs.argmax(dim=-1)
                hard_probs = F.one_hot(hard_index, num_classes=4).to(predicted_action_probs.dtype)
                if self.training:
                    predicted_action_probs = (
                        hard_probs + predicted_action_probs - predicted_action_probs.detach()
                    )
                else:
                    predicted_action_probs = hard_probs
            predicted_route_probs = F.pad(predicted_action_probs, (0, 1), value=0.0)
            if route_cmd is None:
                route_target = torch.full((B,), 4, device=x.device, dtype=torch.long)
            else:
                route_target = route_cmd.to(device=x.device, dtype=torch.long).clamp(0, 4)
            route_probs = F.one_hot(route_target, num_classes=5).to(dtype=predicted_route_probs.dtype)
            use_prediction = torch.zeros_like(route_target, dtype=torch.bool)
            if self.proposal_route_gate:
                route_reliability = torch.sigmoid(self.route_reliability_gate(route_context))
                route_reliability = torch.where(
                    route_target.eq(4)[:, None], torch.ones_like(route_reliability),
                    route_reliability,
                )
                route_probs = (
                    (1.0 - route_reliability) * route_probs
                    + route_reliability * predicted_route_probs
                )
            if self.marginalize_unknown_route:
                use_prediction = route_target.eq(4)
            if self.training and self.route_dropout_prob > 0:
                route_dropout_mask = (
                    torch.rand(B, device=x.device) < self.route_dropout_prob
                ) & route_target.lt(4)
                use_prediction = use_prediction | route_dropout_mask
            route_probs = torch.where(
                use_prediction[:, None], predicted_route_probs, route_probs
            )

        if self.use_dynamics:
            z = self.idm(obs_enc)

            z_ctrl_raw = self.z_head(z)
            v_pred = F.softplus(z_ctrl_raw[..., 0:1])
            yaw_rate_pred = torch.clamp(z_ctrl_raw[..., 1:2], -2.0, 2.0)
            curvature_pred = torch.clamp(z_ctrl_raw[..., 2:3], -1.0, 1.0)
            z_ctrl_pred = torch.cat([v_pred, yaw_rate_pred, curvature_pred], dim=-1)

            pred_obs_enc_init = self.fdm(obs_enc[:, :-1, :], z)
            pred_obs_enc = torch.cat([obs_enc[:, :1, :], pred_obs_enc_init], dim=1)

            temporal_input = torch.cat([obs_enc, pred_obs_enc], dim=-1)
            temporal_feat = self.temporal(temporal_input)
            hidden = None

            feedback_feat = self.feedback(temporal_feat)
            pred_obs_enc_refined = self.fdm(obs_enc[:, :-1, :], z, feedback_feat)
            pred_obs_enc_refined = torch.cat([obs_enc[:, :1, :], pred_obs_enc_refined], dim=1)
            z_reconstructed = self.idm(pred_obs_enc_refined)

            rollout_states = []
            s = obs_enc[:, 0, :]
            for t in range(z.shape[1]):
                s_next = self.fdm(s.unsqueeze(1), z[:, t:t + 1, :]).squeeze(1)
                rollout_states.append(s_next)
                s = s_next
            rollout_states = torch.stack(rollout_states, dim=1)
            world_pred = self.world_predictor(rollout_states)
            if self.training:
                world_model_mask = torch.rand(
                    rollout_states.shape[:2],
                    device=rollout_states.device
                ) < 0.5
                if not world_model_mask.any():
                    world_model_mask[:, -1] = True
            else:
                world_model_mask = torch.ones(
                    rollout_states.shape[:2],
                    device=rollout_states.device,
                    dtype=torch.bool
                )

            final_temporal_input = torch.cat([obs_enc, pred_obs_enc_refined], dim=-1)

            z_agg = z.mean(dim=1)
        else:

            B0 = obs_enc.size(0)
            dev = obs_enc.device
            dt = obs_enc.dtype
            z = torch.zeros(B0, 4, self.z_dim, device=dev, dtype=dt)
            z_ctrl_pred = torch.zeros(B0, 4, 3, device=dev, dtype=dt)
            pred_obs_enc = obs_enc
            pred_obs_enc_refined = obs_enc
            feedback_feat = torch.zeros(B0, 5, 128, device=dev, dtype=dt)
            z_reconstructed = z
            rollout_states = obs_enc[:, 1:, :]
            world_pred = obs_enc[:, 1:, :].detach()
            world_model_mask = torch.ones(B0, 4, device=dev, dtype=torch.bool)
            hidden = None
            final_temporal_input = torch.cat([obs_enc, obs_enc], dim=-1)
            z_agg = None



        final_temporal_feat = self.temporal(final_temporal_input)

        need_traj_attn = return_attn or self.enable_attention_grounding
        traj_out = self.traj_head(
            temporal_feat=final_temporal_feat,
            spatial_feat=spatial_feat,
            spatial_feat_l2=spatial_feat_l2,
            z_feat=z_agg,
            route_cmd=route_cmd,
            route_probs=route_probs,
            visual_route_probs=predicted_route_probs,
            bev_feat=bev_feat,
            bev_logits=bev_logits,
            bev_history=bev_history,
            selector_spatial_history=selector_spatial_history,
            history_pose=(calib.get("history_ego_pose") if calib is not None else None),
            history_time_s=(calib.get("history_time_s") if calib is not None else None),
            gt_trajectory=gt_trajectory,
            proposal_teacher_force_ratio=proposal_teacher_force_ratio,
            return_attn=need_traj_attn,
            attention_intervention=attention_intervention,
            attention_drop_fraction=attention_drop_fraction,
        )
        if need_traj_attn:
            pred_cls, pred_mu, pred_logvar, attn_dict = traj_out
            anchor_xy = attn_dict.get("anchor_xy", None)
            scene_offset = attn_dict.get("scene_offset", None)
            predicted_goals = attn_dict.get("predicted_goals", None)
            base_quality_logits = attn_dict.get("base_quality_logits", None)
            score_delta = attn_dict.get("score_delta", None)
            risk_features = attn_dict.get("risk_features", None)
            proposal_outputs = attn_dict
        else:
            pred_cls, pred_mu, pred_logvar, traj_dict = traj_out
            attn_dict = None
            anchor_xy = traj_dict.get("anchor_xy", None)
            scene_offset = traj_dict.get("scene_offset", None)
            predicted_goals = traj_dict.get("predicted_goals", None)
            base_quality_logits = traj_dict.get("base_quality_logits", None)
            score_delta = traj_dict.get("score_delta", None)
            risk_features = traj_dict.get("risk_features", None)
            proposal_outputs = traj_dict

        occ_logits = self.occupancy_head(spatial_feat)

        dynamics_outputs = {
            'use_dynamics': self.use_dynamics,
            'obs_enc': obs_enc,
            'pred_obs_enc_refined': pred_obs_enc_refined,
            'z': z,
            'z_ctrl_pred': z_ctrl_pred,
            'feedback_feat': feedback_feat,
            'z_reconstructed': z_reconstructed,
            'rollout_states': rollout_states,
            'world_pred': world_pred,
            'world_model_mask': world_model_mask,
            'spatial_feat': spatial_feat,
            'occupancy_logits': occ_logits,
            'bev_feat': bev_feat,
            'bev_logits': bev_logits,
            'bev_depth_prob': bev_depth_prob,
            'final_temporal_feat': final_temporal_feat,
            'anchor_xy': anchor_xy,
            'scene_offset': scene_offset,
            'predicted_goals': predicted_goals,
            'route_logits': route_logits,
            'route_target': route_target,
            'route_probs': route_probs,
            'predicted_route_probs': predicted_route_probs,
            'route_dropout_mask': route_dropout_mask,
            'route_reliability': route_reliability,
            'base_quality_logits': base_quality_logits,
            'score_delta': score_delta,
            'risk_features': risk_features,
        }
        for key in (
            "proposal_logits", "proposal_base_logits", "proposal_maneuver_logits",
            "proposal_coverage_logits",
            "proposal_maneuver_ids", "proposal_residuals", "proposal_all_goals",
            "proposal_raw_residuals",
            "proposal_indices", "proposal_goals", "proposal_target_index",
            "proposal_indices_before_rerank", "proposal_goals_before_rerank",
            "proposal_rank_logits", "proposal_selection_logits",
            "proposal_rank_delta", "proposal_switch_logits",
            "proposal_base_rank_logits",
            "proposal_centers", "proposal_frequencies", "seed_trajectories",
            "teacher_forcing_mask", "proposal_context_weights",
            "legacy_pred_mu",
        ):
            if key in proposal_outputs:
                dynamics_outputs[key] = proposal_outputs[key]
        for key, value in proposal_outputs.items():
            if key.startswith("v10_") or key.startswith("v11_"):
                dynamics_outputs[key] = value
        if need_traj_attn:
            dynamics_outputs['traj_attn'] = attn_dict
        return pred_cls, pred_mu, pred_logvar, hidden, dynamics_outputs




if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DynaPilotNetwork(
        M=5, num_pts=33, z_dim=32,
        use_pretrained_backbone=False,
        freeze_backbone_bn=True,
        backbone_name="resnet18",
    ).to(device)

    batch_size = 2
    dummy_input = torch.randn(batch_size, 15, 224, 480, device=device)

    pred_cls, pred_mu, pred_logvar, hidden, dynamics_outputs = model(dummy_input)

    print('=' * 60)
    print('模型输出维度验证：')
    print(f'pred_cls: {pred_cls.shape}')
    print(f'pred_mu: {pred_mu.shape}')
    print(f'pred_logvar: {pred_logvar.shape}')
    print(f'hidden: {hidden}')
    print('=' * 60)
