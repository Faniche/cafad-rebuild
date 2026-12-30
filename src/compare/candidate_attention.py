"""candidate_attention.py | 2026-11-21 | 对比实验方法 | Codex。"""
import torch

from src.compare.attention import AttentionModel


class Model(AttentionModel):
    """逐候选读槽，使用非学习的距离权重融合。"""

    def __init__(self, features: int, steps: int, width: int) -> None:
        super().__init__(features, width)

    def forward(self, q: torch.Tensor, memory: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
        b, c, _, width = memory.shape
        query = q[:, None, None, :].expand(-1, c, 1, -1).reshape(b*c, 1, width)
        slots = memory.flatten(0, 1)
        readout = self.context_attention(query, slots, slots, need_weights=False)[0].reshape(b, c, width)
        weights = torch.softmax(-distances, dim=1)
        return self.classifier(q + (readout * weights[:, :, None]).sum(1)).squeeze(-1)
