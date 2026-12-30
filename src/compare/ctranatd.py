"""ctranatd.py | 2026-11-21 | 对比实验方法 | Codex。"""
import torch
from torch import nn


class Model(nn.Module):
    """CTranATD 的 ADS-B 二分类适配，保留卷积、池化、自注意力和 MLP。"""

    def __init__(self, features: int, steps: int, width: int) -> None:
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(features, width, 3, padding=1), nn.ReLU(),
                                 nn.MaxPool1d(2), nn.Dropout(.1))
        self.position = nn.Parameter(torch.zeros(1, steps // 2, width))
        self.encoder = nn.TransformerEncoderLayer(width, 2, 64, batch_first=True)
        self.head = nn.Sequential(nn.Linear((steps // 2) * width, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        return self.head(self.encoder(h + self.position).flatten(1)).squeeze(-1)
