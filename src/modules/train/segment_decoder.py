"""segment_decoder.py | 2026-11-29 | 整段因果预测及逐点残差 | Codex。"""
from __future__ import annotations

import math

import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .batching import collate_frames, raw_zero_altitudes
from .mixer import CHANNELS, MixerHeads, JOINT, VARIANT
from .point_kinematics import POINT_KINEMATIC_WIDTH, kinematic_point_features
from .segment_point_branches import (POINT_HEAD_WIDTH, DecoderBlock, encode_times, pack_patches)


SEGMENT_DECODER = 'segment-decoder'
SEGMENT_MEMORY = 'segment-memory'
DEFAULT_PATCH_SIZE = 10
SPIKE_HISTORY_SECONDS = 5.


class SegmentDecoder(nn.Module):
    """整段因果预测主干，融合局部 Mixer、条件密度与窗口分类证据。"""

    def __init__(self, width: int, heads: int, layers: int, dropout: float, patch_size: int = 1,
                 classifier: bool = False, point_classifier: bool = False, spike_classifier: bool = False,
                 point_kinematics: bool = False, parallel_points: bool = False, segment_evidence: bool = False,
                 bidirectional_points: bool = False, window_classifier: bool = False,
                 overlap_points: bool = False, window_fusion: bool = False,
                 v2_width: int = 16, v2_stride: int = 8, mixer_variant: str = VARIANT,
                 window_variant: str = 'none', dual_ablation: str = 'none') -> None:
        super().__init__()
        if mixer_variant != VARIANT or not (classifier and window_classifier and overlap_points and parallel_points and segment_evidence) or window_fusion or spike_classifier:
            raise ValueError('Expected matching V2 Mixer window architecture')
        if patch_size < 1:
            raise ValueError('每个 patch 的观测点数必须为正')
        if spike_classifier and not point_classifier:
            raise ValueError('独立单点头要求检查点启用逐点分类')
        if point_kinematics and not point_classifier:
            raise ValueError('运动学输入要求检查点启用逐点分类')
        if parallel_points and not point_kinematics:
            raise ValueError('六路融合要求检查点启用逐点运动学输入')
        if bidirectional_points and not parallel_points:
            raise ValueError('双向逐点判别要求启用六路融合')
        self.patch_size = patch_size
        if window_classifier and (not segment_evidence or patch_size not in (2,4,8,16,32)):
            raise ValueError('滑窗分类需要逐点融合证据和 2,4,8,16,32 点 Patch')
        if overlap_points and not window_classifier:
            raise ValueError('重叠判别块需要启用滑窗分类')
        if window_fusion and not overlap_points:
            raise ValueError('窗口融合要求重叠判别块')
        self.window_fusion = window_fusion
        self.overlap_points = overlap_points
        self.v2_width, self.v2_stride = v2_width, v2_stride
        self.window_classifier = window_classifier
        self.segment_evidence = segment_evidence
        self.classifier = classifier
        self.point_classifier = point_classifier
        self.spike_classifier = spike_classifier
        self.point_kinematics = point_kinematics
        self.embedding = nn.Linear(7 if patch_size == 1 else 8 * patch_size, width)
        self.blocks = nn.Sequential(*(DecoderBlock(width, heads, dropout) for _ in range(layers)))
        self.forecast = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7 * patch_size))
        if patch_size > 1:
            self.start_token = nn.Parameter(torch.zeros(1, 1, width))
            self.local_forecast = nn.Linear(16, 7)
        if classifier and not JOINT:
            if not window_classifier:
                self.class_token = nn.Parameter(torch.zeros(width))
            self.class_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.parallel_points = MixerHeads(width, patch_size, v2_width, dropout, bidirectional_points, dual_ablation)
        if point_classifier and not parallel_points:
            self.point_history = nn.Linear(width, POINT_HEAD_WIDTH, bias=False)
            local_width = 14 + (POINT_KINEMATIC_WIDTH if point_kinematics else 0)
            self.point_local = nn.Linear(local_width, POINT_HEAD_WIDTH)
            self.point_output = nn.Linear(POINT_HEAD_WIDTH, 1)
        if point_kinematics:
            self.register_buffer('point_geometry', torch.zeros(7))
        if spike_classifier:
            self.spike_head = nn.Sequential(nn.Linear(25, POINT_HEAD_WIDTH), nn.GELU(), nn.Linear(POINT_HEAD_WIDTH, 1))
        frequencies = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
        self.register_buffer('frequencies', frequencies, persistent=False)

        if segment_evidence and not JOINT:
            if not (classifier and parallel_points and point_classifier) or spike_classifier:
                raise ValueError('整段证据需要单一六路融合输出和整段分类头')
            self.pool_attention = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1, bias=False))
            self.pool_projection = nn.Linear(2, width, bias=False)

        self.window_variant = window_variant
        self.window_grad = window_variant in ('window-grad', 'window-flat-grad')
        self.use_segment_gate = window_variant in ('mixer-gate', 'mixer-gate-raw')
        self.use_mixer_hidden = window_variant == 'mixer-hidden' or self.use_segment_gate
        self.window_projection = None
        if self.use_mixer_hidden:
            if JOINT or not (window_classifier and segment_evidence):
                raise ValueError('第二层 Mixer 窗口投影要求 Dual 窗口分类头')
            # 保持其他参数的初始化和训练随机数流。每个位置的全部特征只投影一次。
            with torch.random.fork_rng(devices=[]):
                self.window_projection = nn.Linear(v2_width * CHANNELS, width)
                if self.use_segment_gate:
                    self.segment_gate = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
        if window_variant == 'mixer-gate-raw':
            # 原始观测旁路从零残差开始，保持其他层的随机初始化不变。
            with torch.random.fork_rng(devices=[]):
                self.raw_projection = nn.Linear(6 * v2_width, width, bias=False)
                nn.init.zeros_(self.raw_projection.weight)
            self.register_buffer('zero_pair', torch.zeros(2))
        if window_variant in ('window-flat','window-flat-grad'):
            if v2_width != 2 * patch_size or patch_size != 16:
                raise ValueError('本次窗口展开要求窗长 32，Patch 16')
            # 用基线均值等价初始化，不改变已有权重或后续随机数序列。两半自第一次更新起独立学习。
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                self.window_projection = nn.Linear(8 * v2_width, width)
                self.window_projection.weight.copy_(self.embedding.weight.repeat(1, 2) * .5)
                self.window_projection.bias.copy_(self.embedding.bias)

    def _encode(self, embedded: Tensor, times: Tensor) -> Tensor:
        return self.blocks(encode_times(embedded, times, self.frequencies))

    def _predict_patches(self, history: Tensor, times: Tensor) -> tuple[Tensor, Tensor]:
        batch, steps, _ = history.shape
        size = self.patch_size
        patches, start_times = pack_patches(history, times, size)
        # 将已完成的块右移一位，禁止 Transformer 在预测本块时看到块内的未来观测。
        completed = self.embedding(patches[:, :-1].flatten(start_dim=2))
        embedded = torch.cat((self.start_token.expand(batch, -1, -1).to(completed.dtype), completed), dim=1)
        hidden = self._encode(embedded, start_times)
        context = self.forecast(hidden).reshape(batch, -1, 7)[:, :steps]
        # 块内逐点补充最近观测与已知前缀，保留单点打分，也覆盖不足一块的尾部。
        prefix_size = torch.arange(1, size + 1, device=history.device).view(1, 1, size, 1)
        prefix_mean = patches.cumsum(dim=2) / prefix_size
        local = torch.cat((patches, prefix_mean), dim=-1).reshape(batch, -1, 16)[:, :steps]
        return context + self.local_forecast(local), hidden

    def forecast_outputs(self, values: Tensor, times: Tensor, step_scale: Tensor) -> tuple[Tensor, Tensor]:
        """返回下一点标准化残差和对应的历史 token 隐状态。"""
        history = values[:, :-1]
        if history.size(1) == 0:
            return history.float(), values.new_empty((len(values), 0, self.frequencies.numel() * 2))
        # Padding 仅在右侧。因果注意力禁止有效查询访问未来 Padding，损失和汇聚再按掩码剔除无效目标。
        history_times = times[:, :-1]
        if self.patch_size == 1:
            hidden = self._encode(self.embedding(history), history_times)
            predicted_step = self.forecast(hidden)
        else:
            predicted_step, hidden = self._predict_patches(history, history_times)
        return (values[:, 1:] - history) / step_scale - predicted_step.float(), hidden

    def errors(self, values: Tensor, times: Tensor, step_scale: Tensor) -> Tensor:
        """返回 [批次, 点数-1, 7] 的标准化残差。"""
        return self.forecast_outputs(values, times, step_scale)[0]

    def mixer_scores(self, values, times, valid, errors, hidden, zero_altitudes, *, physics=None,
                     density_scores=None):
        first, second, context = self.parallel_points(values, times, valid, errors, hidden,
                                self.point_geometry, zero_altitudes, self._windows(valid), physics, density_scores)
        if self.window_variant == 'mixer-gate-raw':
            context = (*context, zero_altitudes)
        return first, second, context

    def _windows(self, valid: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """分类头和逐点 Mixer 共用相同的片段内窗口边界。"""
        batch, steps = valid.size(0), valid.size(1) + 1
        stride, width = self.v2_stride, self.v2_width
        lengths = valid.sum(1) + 1
        # 末窗右对齐，短段仅一窗。补齐槽重复末窗以免注意力全被遮蔽，最终不计分。
        last = (lengths - width).clamp_min(0)
        offsets = torch.arange(0, max(0, steps - width) + stride, stride, device=valid.device)
        active = offsets[None] < last[:, None] + stride
        starts = torch.minimum(offsets[None], last[:, None])
        rows = torch.arange(batch, device=valid.device)[:, None, None]
        idx = starts[..., None] + torch.arange(width, device=valid.device)
        padding = idx >= lengths[:, None, None]
        idx = idx.clamp_max(steps - 1)

        return rows, idx, padding, active, starts

    def window_classification(self, values: Tensor, times: Tensor, valid: Tensor, hidden: Tensor,
                              evidence: Tensor | tuple, positive: Tensor | None = None) -> Tensor:
        """开启片段门控时增加片段 BCE，推理时返回门控融合 logit。"""
        batch = times.size(0)
        stride = self.patch_size
        if self.use_mixer_hidden:
            # 直接使用同一次前向的末层隐藏特征与窗口索引，保留窗口 BCE 到 Mixer 的梯度。
            evidence, context = evidence
            local_features, windows = context[:2]
            rows, idx, padding, active, starts = windows
            if self.training and torch.is_grad_enabled() and not local_features.requires_grad:
                raise RuntimeError('第二层 Mixer 隐状态梯度未连接')
            embedded = self.window_projection(local_features.flatten(-2))
            if self.window_variant == 'mixer-gate-raw':
                # 六个原始字段直接投影。只有这条旁路还原双高度为零时的观测。
                zero = context[2].bool()
                altitudes = torch.where(zero[..., None], self.zero_pair, values[..., 2:4])
                heading = torch.atan2(values[..., 5].float(), values[..., 6].float())
                heading = heading.remainder(2 * math.pi) / math.pi - 1.
                raw = torch.cat((values[..., :2], altitudes, values[..., 4:5], heading[..., None]), -1)
                field = raw[rows, idx].masked_fill(padding[..., None], 0.)
                embedded = embedded + self.raw_projection(field.flatten(-2))
        else:
            rows, idx, padding, active, starts = self._windows(valid)

            # 预测隐状态右移过一块，只取窗首所在块之前的历史。补充当前窗口的观测，
            # 避免遗漏最后一块，且不对重叠窗口重复执行 Transformer。
            local = values[rows, idx].masked_fill(padding[..., None], 0.)
            clock = times[rows, idx].masked_fill(padding, 0.)
            blocks, _ = pack_patches(local.flatten(0, 1), clock.flatten(0, 1), stride)
            # 保持块内时间编码完全相同，只改变窗口投影。预测主干仍按 16 点分块。
            if self.window_projection is None:
                embedded = self.embedding(blocks.flatten(2)).mean(1)
            else:
                embedded = self.window_projection(blocks.flatten(1))
            embedded = embedded.reshape(batch, starts.size(1), -1)
        if hidden.size(1) and self.parallel_points.dual_ablation != 'no-history':
            embedded = embedded + hidden[rows.squeeze(-1), starts // stride]
        if self.parallel_points.dual_ablation != 'no-pool':
            z = torch.asinh((evidence if self.window_grad else evidence.detach()).float())[rows, idx].masked_fill(padding, 0.)
            attention = self.pool_attention(z.unsqueeze(-1)).squeeze(-1).float()
            weights = attention.masked_fill(padding, -torch.inf).softmax(-1)
            peak = z.masked_fill(padding, -torch.inf).amax(-1)
            pooled = torch.stack(((weights * z).sum(-1), peak), dim=-1)
            embedded = embedded + self.pool_projection(pooled)
        logits = self.class_head(embedded).squeeze(-1).float()
        if self.use_segment_gate:
            win = logits.masked_fill(~active, -torch.inf).amax(1)
            valid_points = F.pad(valid, (1, 0), value=True)
            point = evidence.float().masked_fill(~valid_points, -torch.inf).amax(1)
            w, p = win.asinh(), point.asinh()
            features = torch.stack((w, p, (w - p).abs(), (valid_points.sum(1).float().log1p() - 6.) / 2.), dim=-1)
            weight = self.segment_gate(features).squeeze(-1).float().sigmoid()
            joint = weight * win + (1. - weight) * point
            if not self.training:
                return joint
            if torch.is_grad_enabled() and not (win.requires_grad and point.requires_grad and weight.requires_grad):
                raise RuntimeError('门控及两个分数均须连接计算图')
        elif not self.training:
            return logits.masked_fill(~active, -torch.inf).amax(1)
        target = (torch.zeros_like(logits) if positive is None
                  else (positive[rows, idx] & ~padding).any(-1).float())
        losses = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        result = (losses.masked_fill(~active, 0.).sum(1) / active.sum(1)).sum()
        if self.use_segment_gate:
            segment_target = (target.bool() & active).any(1).float()
            result = result + F.binary_cross_entropy_with_logits(joint, segment_target, reduction='sum')
        return result

def point_evidence(errors: Tensor) -> Tensor:
    """保留每点偏差最显著的预测维度，使用对数抑制极端值的影响。"""
    return torch.log1p(errors.abs()).amax(dim=-1)


def segment_scores(errors: Tensor, valid: Tensor) -> Tensor:
    """整段分数由有效预测残差的最大值给出，映射至评分契约的 [0,1]。"""
    peak = point_evidence(errors).masked_fill(~valid, 0.).amax(dim=1)
    return peak / (1. + peak)


def decoder_inputs(frames: list[pd.DataFrame], stats: dict[str, object],
                   device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """复用变长片段组批，返回七维观测、时间和有效预测目标掩码。"""
    space, motion, times, padding = collate_frames(frames, stats, device)
    return torch.cat((space, motion), dim=-1), times, ~padding[:, 1:]


def inference_logits(model: SegmentDecoder, values: Tensor, times: Tensor, valid: Tensor,
                     zeros: Tensor, step_scale: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """折外、验证和测试共用一次前向，返回预测残差、逐点分数与原始片段 logit。"""
    errors, hidden = model.forecast_outputs(values, times, step_scale)
    first, second, context = model.mixer_scores(values, times, valid, errors, hidden, zeros)
    points = first if JOINT else model.parallel_points.fusion(first, second)
    evidence = second if JOINT else points
    if model.use_mixer_hidden:
        evidence = (points, context)
    logits = model.window_classification(values, times, valid, hidden, evidence)
    return errors, points, logits


def score_segment_batch(model: SegmentDecoder, frames: list[pd.DataFrame], stats: dict[str, object],
                        device: torch.device, step_scale: Tensor, *,
                        mask_density_evidence: bool = False, density_gap_mask_seconds: float = 0.,
                        export_forecast_residuals: bool = False, joint_only: bool = False
                        ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
    """航班上下文直接取门控 logit，避免从饱和概率反推及传输逐点数组。"""
    values, times, valid = decoder_inputs(frames, stats, device)
    if mask_density_evidence or density_gap_mask_seconds:
        raise ValueError('No density masking in this comparison')
    zeros = nn.utils.rnn.pad_sequence(
        [torch.from_numpy(raw_zero_altitudes(frame)) for frame in frames], batch_first=True).to(device)
    errors, points, logits = inference_logits(model, values, times, valid, zeros, step_scale)
    if joint_only:
        if not model.use_segment_gate or export_forecast_residuals:
            raise ValueError('航班上下文评分需要门控专家，并且只返回片段 logit')
        return logits.float().cpu(), None, None, None
    residual = segment_scores(errors, valid) if valid.numel() else values.new_zeros(len(frames))
    classification = logits.sigmoid() if logits is not None else None
    if classification is not None:
        residual = (residual + classification) / 2
    forecasts = None
    if export_forecast_residuals:
        forecasts = F.pad(errors[..., [4, 2, 3]], (0, 0, 1, 0), value=float('nan')).float().cpu()
    return (residual.cpu(), points.cpu() if points is not None else None, forecasts,
            classification.cpu() if classification is not None else None)
