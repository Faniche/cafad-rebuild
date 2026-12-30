"""attention.py | 2026-11-21 | 对比实验方法 | Codex。"""
import torch
from torch import nn

from src.compare.context_data import SLOTS
from src.compare.attention_encoder import AttentionEncoder


class SharedEncoder(nn.Module):
    """Window pooling 的时序卷积编码器。"""

    def __init__(self, features: int, width: int) -> None:
        super().__init__()
        self.local = nn.Sequential(nn.Conv1d(features, width, 3, padding=1), nn.GELU(),
                                   nn.Conv1d(width, width, 3, padding=1), nn.GELU())
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.local(x.transpose(1, 2)).mean(-1))



class AttentionModel(AttentionEncoder):
    """复用项目两路 Transformer、序号位置编码、轨迹间编码及可学习槽位。"""

    def __init__(self, features: int, width: int) -> None:
        super().__init__(d_model=width, branch_layers=2, branch_heads=4, group_layers=1,
                         group_heads=4, pool_heads=4, slots=SLOTS, dropout=.1)
        self.classifier = nn.Sequential(nn.LayerNorm(self.width), nn.Linear(self.width, 1))

    def embeddings(self, x: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        padding = torch.arange(x.shape[1], device=x.device)[None, :] >= length[:, None]
        # 原始列依次为地速、双高度、航向角、经纬度。
        return self.encode(x[:, :, [4, 5, 1, 2]], x[:, :, [0, 3]], padding)

    def bank(self, refs: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        shape = refs.shape
        z = self.embeddings(refs.flatten(0, -3), length.flatten())
        return self.memory(z.reshape(-1, shape[-3], self.width)).reshape(*shape[:-3], SLOTS, self.width)
