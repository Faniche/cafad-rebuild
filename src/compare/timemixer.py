"""timemixer.py | 2026-11-21 | 对比实验方法 | Codex。"""
import torch
from torch import nn
from torch.nn import functional as F


class PastMixing(nn.Module):
    def __init__(self, steps: int, width: int) -> None:
        super().__init__()
        self.season_down = nn.Sequential(nn.Linear(steps, steps // 2), nn.GELU(),
                                         nn.Linear(steps // 2, steps // 2))
        self.trend_up = nn.Sequential(nn.Linear(steps // 2, steps), nn.GELU(), nn.Linear(steps, steps))
        self.channel = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, fine: torch.Tensor, coarse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trend_f = F.avg_pool1d(F.pad(fine.transpose(1, 2), (2, 2), mode='replicate'), 5, stride=1)
        trend_c = F.avg_pool1d(F.pad(coarse.transpose(1, 2), (2, 2), mode='replicate'), 5, stride=1)
        season_f = fine.transpose(1, 2) - trend_f
        season_c = coarse.transpose(1, 2) - trend_c
        trend_f = trend_f + self.trend_up(trend_c)
        season_c = season_c + self.season_down(season_f)
        return (fine + self.channel((season_f + trend_f).transpose(1, 2)),
                coarse + self.channel((season_c + trend_c).transpose(1, 2)))


class Model(nn.Module):
    """TimeMixer 的双尺度 PDM 二分类适配。"""

    def __init__(self, features: int, steps: int, width: int) -> None:
        super().__init__()
        self.embed = nn.Linear(features, width)
        self.blocks = nn.ModuleList(PastMixing(steps, width) for _ in range(2))
        self.head = nn.Linear((steps + steps // 2) * width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fine = self.embed(x)
        coarse = F.avg_pool1d(fine.transpose(1, 2), 2).transpose(1, 2)
        for block in self.blocks:
            fine, coarse = block(fine, coarse)
        return self.head(torch.cat((fine, coarse), dim=1).flatten(1)).squeeze(-1)
