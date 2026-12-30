"""standard_cross_attention.py | 2026-11-21 | 对比实验方法 | Codex。"""
import torch

from src.compare.attention import AttentionModel


class Model(AttentionModel):
    """单次标准交叉注意力，所有候选槽位合并后作同一次 softmax。"""

    def __init__(self, features: int, steps: int, width: int) -> None:
        super().__init__(features, width)

    def forward(self, q: torch.Tensor, memory: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
        memory = memory.flatten(1, 2)
        readout = self.context_attention(q[:, None], memory, memory, need_weights=False)[0][:, 0]
        return self.classifier(q + readout).squeeze(-1)
