"""lstm.py | 2026-11-21 | 对比实验方法 | Codex。"""
import torch
from torch import nn

from src.compare.window_features import RAW_COLUMNS


class Model(nn.Module):
    def __init__(self, features: int, steps: int, width: int) -> None:
        super().__init__()
        if features != len(RAW_COLUMNS):
            raise ValueError(f'LSTM 仅使用原始观测字段 {RAW_COLUMNS}，收到 {features} 维输入')
        self.encoder = nn.LSTM(features, width, batch_first=True)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)[0][:, -1]).squeeze(-1)
