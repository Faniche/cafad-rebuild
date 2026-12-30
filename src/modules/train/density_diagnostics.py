"""density_diagnostics.py | 2026-12-03 | 聚合条件密度和逐点 Focal 训练诊断 | Codex。"""
from dataclasses import dataclass
import logging

import torch
from torch import Tensor
from torch.nn import functional as F


def focal_terms(bce: Tensor, gamma: float) -> Tensor:
    """用 BCE 计算稳定的 (1-p_t)^gamma 调制，gamma 为零时沿用 BCE。"""
    if gamma == 0:
        return bce
    factor = (-torch.expm1(-bce)).clamp_min(torch.finfo(bce.dtype).tiny)
    return bce * factor.pow(gamma)


@dataclass
class DensityDiagnostics:
    """每个有效更新窗口累加后再提交，显存回退丢弃未提交统计。"""

    window: Tensor
    weak_segments: set[str]

    @torch.no_grad()
    def scales(self, sigma: Tensor, nll: Tensor, times: Tensor, valid: Tensor) -> None:
        gaps = times.diff(dim=1)
        for row, eligible in enumerate((valid & gaps.gt(0) & gaps.le(5), valid & gaps.gt(5))):
            self.window[row, :3] += sigma.masked_fill(~eligible[..., None], 0.).sum(dim=(0, 1), dtype=torch.float64)
            self.window[row, 3] += nll.masked_fill(~eligible, 0.).sum(dtype=torch.float64)
            self.window[row, 4] += eligible.sum()

    @torch.no_grad()
    def positive_losses(self, logits: Tensor, positive: Tensor, ids: list[str], gamma: float) -> None:
        weak = positive.new_tensor([key in self.weak_segments for key in ids])[:, None]
        bce = F.softplus(-logits)
        focal = focal_terms(bce, gamma)
        for row, eligible in enumerate((positive & weak, positive & ~weak), 2):
            self.window[row, 0] += bce.masked_fill(~eligible, 0.).sum(dtype=torch.float64)
            self.window[row, 1] += focal.masked_fill(~eligible, 0.).sum(dtype=torch.float64)
            self.window[row, 4] += eligible.sum()

    @staticmethod
    def log(totals: Tensor, logger: logging.Logger, group: str, epoch: int) -> None:
        continuous, gap, weak, maneuver = totals.tolist()
        for context, (speed, geo, baro, nll, count) in zip(('0<gap<=5s', 'gap>5s'), (continuous, gap), strict=True):
            sigma = [round(value/count, 6) for value in (speed, geo, baro)] if count else []
            logger.info('条件密度诊断：组=%s；epoch=%d；间隔=%s；正常点=%d；sigma(地速/几何/气压)=%s；NLL=%s',
                        group, epoch, context, count, sigma, round(nll/count, 6) if count else None)
        for kind, (bce, focal, _, _, count) in zip(('弱事件', '局部机动'), (weak, maneuver), strict=True):
            logger.info('融合正例损失：组=%s；epoch=%d；类型=%s；实际改动点=%d；未调制BCE=%s；Focal=%s',
                        group, epoch, kind, count, round(bce/count, 6) if count else None,
                        round(focal/count, 6) if count else None)
