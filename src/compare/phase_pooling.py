"""phase_pooling.py | 2026-11-21 | 对比实验方法 | Codex。"""
import torch
from torch import nn

from src.compare.attention import SharedEncoder


class Model(nn.Module):
    """以同一航班内的窗口为实例做 max-MIL。"""

    def __init__(self, features: int, steps: int, width: int) -> None:
        super().__init__()
        self.encoder = SharedEncoder(features, width)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).squeeze(-1)


def pool(scores: torch.Tensor, bags: torch.Tensor, count: int) -> torch.Tensor:
    return scores.new_full((count,), -torch.inf).scatter_reduce(0, bags, scores, reduce='amax')
