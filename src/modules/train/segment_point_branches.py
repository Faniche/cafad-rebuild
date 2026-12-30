"""segment_point_branches.py | 2026-12-01 | 整段时序判别分支和专家逐点融合 | Codex。"""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .drift_features import DRIFT_BLOCK, DRIFT_WIDTH
from .point_kinematics import kinematic_point_features


POINT_BRANCH_NAMES = ('mixer', 'density')
POINT_HEAD_WIDTH = 32


class DecoderBlock(nn.Module):
    """默认因果自注意力；仅离线判别传入双向有效键掩码。"""

    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.mix = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                nn.Linear(2 * width, width), nn.Dropout(dropout))

    def forward(self, hidden: Tensor, *, key_mask: Tensor | None = None) -> Tensor:
        batch, steps, width = hidden.shape
        q, k, v = self.qkv(self.norm(hidden)).reshape(
            batch, steps, 3, self.heads, width // self.heads,
        ).permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask, is_causal=key_mask is None)
        hidden = hidden + self.mix(context.transpose(1, 2).reshape(batch, steps, width))
        return hidden + self.ff(hidden)


def pack_patches(values: Tensor, times: Tensor, size: int) -> tuple[Tensor, Tensor]:
    """从段首分块，保留块内每点的实际相对时间。"""
    batch, steps, channels = values.shape
    start_times = times[:, ::size]
    offsets = times - start_times.repeat_interleave(size, dim=1)[:, :steps]
    features = torch.cat((values, offsets.clamp_min(0.).log1p().unsqueeze(-1)), dim=-1)
    return F.pad(features, (0, 0, 0, (-steps) % size)).reshape(batch, -1, size, channels + 1), start_times


def encode_times(embedded: Tensor, times: Tensor, frequencies: Tensor) -> Tensor:
    angles = times.unsqueeze(-1) * frequencies
    encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
    return embedded + encoding.to(embedded.dtype)


class JointPointFusion(nn.Module):
    """参考旧六路融合，学习标准化证据的非负加权、最大项与截距。"""

    def __init__(self) -> None:
        super().__init__()
        width = len(POINT_BRANCH_NAMES)
        self.register_buffer('center', torch.zeros(width))
        self.register_buffer('variance', torch.ones(width))
        self.weight_logits = nn.Parameter(torch.full((width + 1,), math.log(math.expm1(.2))))
        self.intercept = nn.Parameter(torch.zeros(()))

    @torch.no_grad()
    def observe_normal(self, scores: Tensor, normal: Tensor) -> None:
        count = normal.sum(dim=(0, 1))
        center = scores.masked_fill(~normal, 0.).sum(dim=(0, 1)) / count.clamp_min(1)
        variance = (scores - center).square().masked_fill(~normal, 0.).sum(dim=(0, 1)) / count.clamp_min(1)
        rate = .02 * count.gt(1).to(scores.dtype)
        self.center.lerp_(center, rate)
        self.variance.lerp_(variance, rate)

    def scale(self) -> Tensor:
        return self.variance.clamp_min(.25**2).sqrt()

    def forward(self, scores: Tensor, available: Tensor) -> Tensor:
        z = (scores - self.center) / self.scale()
        peak = z.masked_fill(~available, -torch.inf).amax(dim=-1)
        peak = peak.masked_fill(~available.any(dim=-1), 0.)
        weights = F.softplus(self.weight_logits)
        return (z.masked_fill(~available, 0.) * weights[:-1]).sum(dim=-1) + peak * weights[-1] + self.intercept

    @torch.no_grad()
    def configuration(self) -> dict[str, object]:
        # 导出与 CPU 重加载验收使用相同算术，避免跨设备 softplus 或 sqrt 的末位误差。
        scale = self.variance.cpu().clamp_min(.25**2).sqrt()
        weights = F.softplus(self.weight_logits.cpu())
        return {'input_names': list(POINT_BRANCH_NAMES), 'center': self.center.tolist(),
                'scale': scale.tolist(), 'weights': weights.tolist(),
                'intercept': float(self.intercept), 'peak': True}


class DensityHead(nn.Module):
    """条件独立高斯，建模地速和双高度的标准化预测残差。"""

    def __init__(self, width: int, patch_size: int) -> None:
        super().__init__()
        self.history = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 6 * patch_size))
        self.context = nn.Sequential(nn.Linear(2, POINT_HEAD_WIDTH), nn.GELU(), nn.Linear(POINT_HEAD_WIDTH, 6))

    def forward(self, errors: Tensor, hidden: Tensor, times: Tensor, zero_altitudes: Tensor
                ) -> tuple[Tensor, Tensor]:
        batch, steps, _ = errors.shape
        gap = times.diff(dim=1).clamp_min(0.).log1p()
        context = torch.stack((gap, zero_altitudes[:, 1:].to(gap.dtype)), dim=-1)
        history = self.history(hidden).reshape(batch, -1, 6)[:, :steps]
        mean, scale = (history.float() + self.context(context).float()).chunk(2, dim=-1)
        # 给极低误差的通道保留最小尺度，避免正常样本上方差收缩至零。
        sigma = F.softplus(scale) + .05
        delta = errors[..., [4, 2, 3]].detach().float() - mean
        terms = sigma.log() + .5 * (delta / sigma).square()
        return terms.sum(dim=-1), sigma


