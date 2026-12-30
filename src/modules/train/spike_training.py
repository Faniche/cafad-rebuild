"""spike_training.py | 2026-11-30 | 单点高斯监督及同专家难负例排序 | Codex。"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .segment_decoder import SPIKE_HISTORY_SECONDS, SegmentDecoder

NORMAL_POINTS_PER_SEGMENT = 64
MAX_NEGATIVE_FLIGHTS = 3
RANK_BLOCK = 32
MATCH_VERTICAL_RATE_MPS = 5.


@dataclass(frozen=True)
class SpikeTraining:
    """专家组内的实际单点位置、可信正常片段及排序配置。"""

    positions: dict[str, int]
    normal_flights: dict[str, int]
    altitude_std: float
    margin: float
    rank: bool

    def losses(self, model: SegmentDecoder, ids: list[str], lengths: list[int],
               clean: tuple[Tensor, Tensor], injected: tuple[Tensor, Tensor], paired_rows: list[int],
               sampling_offset: float) -> tuple[Tensor, Tensor, Tensor]:
        """采样正常点，计算独立分类和同工况难负例损失。"""
        pos_rows = [row for row, source in enumerate(paired_rows) if ids[source] in self.positions]
        pos_indices = [self.positions[ids[paired_rows[row]]] for row in pos_rows]
        neg_rows, neg_indices, neg_flights = [], [], []
        for row, (segment_id, length) in enumerate(zip(ids, lengths)):
            if segment_id in self.normal_flights:
                count = min(NORMAL_POINTS_PER_SEGMENT, length)
                indices = ((np.arange(count) + sampling_offset) * length / count).astype(np.int64)
                neg_rows.extend([row] * count)
                neg_indices.extend(indices.tolist())
                neg_flights.extend([self.normal_flights[segment_id]] * count)
        device = clean[0].device
        pos = torch.as_tensor([pos_rows, pos_indices], dtype=torch.long, device=device)
        neg = torch.as_tensor([neg_rows, neg_indices], dtype=torch.long, device=device)
        positive = model.spike_logits(*injected, *pos)
        negative = model.spike_logits(*clean, *neg)
        bce = (F.softplus(-positive).sum() / max(positive.numel(), 1)
               + F.softplus(negative).sum() / max(negative.numel(), 1)) / 2
        if not (self.rank and positive.numel() and negative.numel()):
            return bce, bce.new_zeros(()), bce.new_zeros(())
        with torch.no_grad():
            pos_motion = _prior_motion(*injected, pos, self.altitude_std)
            neg_motion = _prior_motion(*clean, neg, self.altitude_std)
            flight_codes = torch.as_tensor(neg_flights, dtype=torch.long, device=device)
        ranking, matches = _rank_loss(positive, negative, pos_motion, neg_motion, flight_codes, self.margin)
        return bce, ranking / matches.clamp_min(1), matches


def _prior_motion(values: Tensor, times: Tensor, indices: Tensor, altitude_std: float) -> Tensor:
    """提取目标点之前的地速、几何高度变化率及相邻报文时间间隔。"""
    rows, positions = indices
    previous = (positions - 1).clamp_min(0)
    earlier = (positions - 2).clamp_min(0)
    span = times[rows, previous] - times[rows, earlier]
    valid = (positions >= 2) & (span > 0) & (span <= SPIKE_HISTORY_SECONDS)
    vertical_rate = (values[rows, previous, 2] - values[rows, earlier, 2]) * altitude_std / span.clamp_min(1e-3)
    return torch.stack((values[rows, previous, 4], vertical_rate, span.masked_fill(~valid, 0.)), dim=1)


def _rank_loss(positive: Tensor, negative: Tensor, pos_motion: Tensor, neg_motion: Tensor,
               flight_codes: Tensor, margin: float) -> tuple[Tensor, Tensor]:
    """按注入前工况筛选候选，每个正例至多比较三架不同正常航班。"""
    loss = positive.new_zeros(())
    matches = positive.new_zeros(())
    for start in range(0, len(positive), RANK_BLOCK):
        motion = pos_motion[start:start + RANK_BLOCK]
        scores = positive[start:start + RANK_BLOCK]
        with torch.no_grad():
            speed_close = (motion[:, None, 0] - neg_motion[None, :, 0]).abs() <= 1.
            vertical_close = (motion[:, None, 1] - neg_motion[None, :, 1]).abs() <= MATCH_VERTICAL_RATE_MPS
            spans, others = motion[:, None, 2], neg_motion[None, :, 2]
            available = speed_close & vertical_close & (spans > 0) & (others >= .5 * spans) & (others <= 2. * spans)
        for _ in range(MAX_NEGATIVE_FLIGHTS):
            with torch.no_grad():
                valid = available.any(dim=1)
                chosen = negative.detach().expand(len(scores), -1).masked_fill(~available, -torch.inf).argmax(dim=1)
                available &= flight_codes[chosen, None] != flight_codes
            loss = loss + (margin + negative[chosen] - scores).relu().masked_fill(~valid, 0.).sum()
            matches = matches + valid.sum()
    return loss, matches
