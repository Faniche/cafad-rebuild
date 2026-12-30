"""cnn_lstm.py | 2026-11-21 | 对比实验方法 | Codex。"""
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self, features: int, steps: int, width: int) -> None:
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(features, width, 3, padding=1), nn.ReLU())
        self.encoder = nn.LSTM(width, width, batch_first=True)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        return self.head(self.encoder(h)[0][:, -1]).squeeze(-1)
