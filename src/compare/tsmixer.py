"""tsmixer.py | 2026-11-21 | 对比实验方法 | Codex。"""
import torch
from torch import nn


class Mixer(nn.Module):
    def __init__(self, steps: int, width: int) -> None:
        super().__init__()
        self.norm_time = nn.LayerNorm((steps, width))
        self.norm_feature = nn.LayerNorm((steps, width))
        self.time = nn.Sequential(nn.Linear(steps, steps), nn.ReLU(), nn.Dropout(.1))
        self.feature = nn.Sequential(nn.Linear(width, width * 2), nn.ReLU(),
                                     nn.Linear(width * 2, width), nn.Dropout(.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.time(self.norm_time(x).transpose(1, 2)).transpose(1, 2)
        return h + self.feature(self.norm_feature(h))


class Model(nn.Module):
    def __init__(self, features: int, steps: int, width: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(features, width), Mixer(steps, width), Mixer(steps, width))
        self.head = nn.Linear(steps * width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x).flatten(1)).squeeze(-1)
