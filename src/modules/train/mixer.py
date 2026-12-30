"""按配置窗长共享 Mixer，将重叠窗口的输出还原为每个观测的分数。"""
import torch
from torch import nn
from torch.nn import functional as F

from .segment_point_branches import DensityHead, JointPointFusion
from .point_kinematics import kinematic_point_features

VARIANT = 'dual'
JOINT = VARIANT == 'joint'
CHANNELS = 32
COMPONENT_ABLATIONS = ('none', 'no-density', 'no-pool', 'no-history', 'no-local', 'no-motion')


class Mixer(nn.Module):
    def __init__(self, steps, dropout, bidirectional):
        super().__init__()
        self.time_norm = nn.LayerNorm(CHANNELS)
        self.time = nn.Linear(steps, steps)
        self.drop = nn.Dropout(dropout)
        self.register_buffer('allowed', None if bidirectional else torch.ones(steps,steps).tril(), persistent=False)
        self.features = nn.Sequential(nn.LayerNorm(CHANNELS), nn.Linear(CHANNELS, 2*CHANNELS),
                                      nn.ReLU(), nn.Linear(2*CHANNELS, CHANNELS), nn.Dropout(dropout))

    def forward(self, x, masked):
        # Per-report normalization and triangular mixing preserve lower-band causality.
        z = self.time_norm(x).masked_fill(masked, 0.).transpose(-2,-1)
        weight = self.time.weight if self.allowed is None else self.time.weight * self.allowed
        update = self.drop(F.relu(F.linear(z, weight, self.time.bias))).transpose(-2,-1)
        h = x + update
        return (h + self.features(h)).masked_fill(masked, 0.)


class MixerHeads(nn.Module):
    def __init__(self, width: int, patch_size: int, span: int, dropout: float, bidirectional: bool,
                 dual_ablation: str = 'none') -> None:
        super().__init__()
        if dual_ablation not in COMPONENT_ABLATIONS or (JOINT and dual_ablation != 'none'):
            raise ValueError(f'无效的 Dual 组件消融：{dual_ablation}')
        self.dual_ablation = dual_ablation
        self.bidirectional = bidirectional
        self.density = DensityHead(width, patch_size)
        self.project = nn.Linear(16, CHANNELS)
        self.layers = nn.ModuleList([Mixer(span, dropout, bidirectional) for _ in range(2)])
        self.point_head = nn.Linear(CHANNELS, 1)
        self.window_head = nn.Linear(CHANNELS * span, 1) if JOINT else None
        self.fusion = None if JOINT else JointPointFusion()

    def forward(self, values, times, valid, errors, hidden, geometry, zeros, windows,
                physics=None, density_scores=None):
        if density_scores is None:
            with torch.no_grad():
                density_scores, _ = self.density(errors, hidden, times, zeros)
        nll = F.pad(density_scores.detach().masked_fill(~valid, 0.), (1, 0))
        gap = F.pad(times.diff(dim=1).clamp_min(0.).log1p(), (1, 0))
        if JOINT:
            # No incoming transition at the first point. Preserve signs, compress large errors.
            residual = F.pad(errors.detach().float().asinh(), (0, 0, 1, 0))
            features = torch.cat((values, gap[..., None], residual, nll.asinh()[..., None]), -1)
        else:
            if self.dual_ablation == 'no-motion':
                # 屏蔽七个衍生量和有效位，保留原观测及时间间隔。
                physics = values.new_zeros((*gap.shape, 8))
            elif physics is None:
                physics = kinematic_point_features(values, times, valid, geometry)
            features = torch.cat((values, gap[..., None], physics[..., :7], physics[..., -1:]), -1)
        rows, idx, padding, active, _ = windows
        masked = (padding | ~active[..., None])[..., None]
        # Project once per observation, gather only after projection.
        h = self.project(features)[rows, idx].masked_fill(masked, 0.)
        for layer in self.layers:
            h = layer(h, masked)
        local = self.point_head(h).squeeze(-1).float().masked_fill(masked.squeeze(-1), 0.)
        # Reduce overlapping predictions to a single logit before point BCE or inference.
        indices = idx.flatten(1)
        count = gap.new_zeros(gap.shape).scatter_add_(1, indices, (~masked.squeeze(-1)).float().flatten(1))
        points = gap.new_zeros(gap.shape).scatter_add_(1, indices, local.flatten(1)) / count.clamp_min(1)
        if JOINT:
            logits = self.window_head(h.flatten(-2)).squeeze(-1).float()
            return points, (logits, idx, padding, active), None
        observed = F.pad(valid, (1, 0), value=True)
        density_valid = F.pad(valid, (1, 0), value=False)
        # 单独屏蔽融合证据，保留局部 BCE、密度 NLL 及窗口分类的训练路径。
        if self.dual_ablation == 'no-density':
            density_valid = torch.zeros_like(density_valid)
        elif self.dual_ablation == 'no-local':
            observed = torch.zeros_like(observed)
        return torch.stack((points, nll), -1), torch.stack((observed, density_valid), -1), (h, windows)

