"""nearest_context.py | 2026-11-21 | 对比实验方法 | Codex。"""
import numpy as np


def score(distances: np.ndarray) -> np.ndarray:
    """六维窗口均值到最近正常训练簇的欧氏距离。"""
    return distances[:, 0]
