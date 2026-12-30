"""training.py | 2026-11-21 | 对比实验公共训练与评价 | Codex。"""
from __future__ import annotations

import importlib
import logging
import random
import time

import numpy as np
import pandas as pd
import torch
from typing import cast
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from src.compare.attention import AttentionModel
from src.compare.context_data import Context
from src.compare.data import Data
from src.compare.window_features import RAW_COLUMNS
from src.compare.phase_pooling import pool

ATTENTION = ('standard_cross_attention', 'candidate_attention')

# 对应论文保留的两组结果。列名指向窗口元数据，权重只按训练分区的目标计数。
TABLE_3 = {
    'nearest_context': ('none', 'none'),
    'phase_pooling': ('flight_label', 'weighted_bce'),
    'lstm': ('last_label', 'weighted_bce'),
    'cnn_lstm': ('last_label', 'weighted_bce'),
    'timesnet': ('last_label', 'weighted_bce'),
    'timemixer': ('window_label', 'weighted_bce'),
    'tsmixer': ('last_label', 'weighted_bce'),
    'ctranatd': ('window_label', 'weighted_bce'),
    'standard_cross_attention': ('window_label', 'weighted_bce'),
    'candidate_attention': ('window_label', 'weighted_bce'),
}
FIG_B2 = {
    **TABLE_3,
    'lstm': ('last_label', 'bce'),
    'cnn_lstm': ('last_label', 'bce'),
    'timemixer': ('last_label', 'weighted_bce'),
    'tsmixer': ('last_label', 'bce'),
}
METHODS = tuple(TABLE_3)


def training_protocol(method: str, day: int) -> tuple[str, str]:
    """5 月 21 日使用主表设置，后六天使用附录逐日设置。"""
    if not 21 <= day <= 27:
        raise ValueError(f'未收录该日期的对照设置：day={day}')
    return (TABLE_3 if day == 21 else FIG_B2)[method]


def batches(rows: np.ndarray, size: int) -> list[np.ndarray]:
    return [rows[i:i+size] for i in range(0, len(rows), size)]


def full_mil_batches(meta: pd.DataFrame, rows: np.ndarray, batch_size: int,
                     rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """完整航班袋保持在同一批次，超长航班单独送入。"""
    bags = meta.loc[rows, 'bag'].groupby(meta.loc[rows, 'bag'], sort=False).groups
    targets = meta.flight_label.to_numpy()
    keys = rng.permutation(list(bags))
    buffer, packed = [], []
    count = 0
    for key in keys:
        members = bags[int(key)].to_numpy()
        if buffer and count + len(members) > batch_size:
            packed.append(buffer)
            buffer, count = [], 0
        buffer.append(members)
        count += len(members)
    if buffer:
        packed.append(buffer)
    return [(np.concatenate(part), np.repeat(np.arange(len(part)), [len(ids) for ids in part]),
             np.asarray([targets[ids[0]] for ids in part])) for part in packed]


def build_bank(model: AttentionModel, data: Data, context: Context, device: torch.device) -> torch.Tensor:
    ids = context.fit_rows
    return model.bank(torch.from_numpy(context.slots).to(device),
                      torch.from_numpy(data.meta.valid_points.to_numpy()[ids]).to(device))


def forward(model: nn.Module, method: str, data: Data, context: Context,
            ids: np.ndarray, device: torch.device, bank: torch.Tensor | None = None) -> torch.Tensor:
    target = torch.from_numpy(data.x[ids]).to(device)
    if method not in ATTENTION:
        return model(target)
    attention = cast(AttentionModel, model)
    query = attention.embeddings(target, torch.from_numpy(data.meta.valid_points.to_numpy()[ids]).to(device))
    if bank is None and context.fold_contexts:
        values = query.new_zeros(len(query))
        if context.folds is None:
            raise ValueError('航班参考分折信息缺失')
        folds = context.folds[ids]
        if (folds < 0).any():
            raise ValueError('非训练窗口不能使用训练参考分折')
        for fold, ref in enumerate(context.fold_contexts):
            take = np.flatnonzero(folds == fold)
            if len(take):
                index = torch.from_numpy(take).to(device)
                ref_bank = build_bank(attention, data, ref, device)
                values = values.index_copy(0, index, score_with_bank(model, query[index], ref, ids[take], ref_bank))
        return values
    if bank is None:
        bank = build_bank(attention, data, context, device)
    return score_with_bank(model, query, context, ids, bank)


def score_with_bank(model: nn.Module, query: torch.Tensor, context: Context,
                    ids: np.ndarray, bank: torch.Tensor) -> torch.Tensor:
    routes = torch.from_numpy(context.routes[ids]).to(query.device)
    distances = torch.from_numpy(context.distances[ids]).to(query.device)
    return model(query, bank[routes], distances)


@torch.inference_mode()
def score(model: nn.Module, method: str, data: Data, context: Context, ids: np.ndarray,
          size: int, device: torch.device) -> np.ndarray:
    model.eval()
    bank = build_bank(cast(AttentionModel, model), data, context, device) if method in ATTENTION else None
    values = np.concatenate([forward(model, method, data, context, batch, device, bank).cpu().numpy()
                             for batch in batches(ids, size)])
    if not np.isfinite(values).all():
        raise ValueError(f'{method} 评分包含非有限分数')
    return values


def fit(method: str, data: Data, context: Context, seed: int, epochs: int, width: int,
        batch_size: int, device: torch.device, logger: logging.Logger
        ) -> tuple[nn.Module | None, dict[str, np.ndarray], list[float]]:
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    module = importlib.import_module(f'src.compare.{method}')
    tests = {split: np.flatnonzero(data.meta.split.eq(split)) for split in ('val', 'test')}
    if method == 'nearest_context':
        return None, {split: module.score(context.distances[ids]) for split, ids in tests.items()}, []
    fields = RAW_COLUMNS
    logger.info('构建对比模型：方法=%s；种子=%d；窗长=%d；输入维度=%d；字段=%s',
                method, seed, data.x.shape[1], len(fields), fields)
    model = module.Model(len(fields), data.x.shape[1], width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    label, loss_name = training_protocol(method, data.day)
    target = data.meta[label].to_numpy()
    train = context.training_rows
    # Window pooling 每个航班只贡献一个目标，不能按窗口数重复加权。
    units = train
    if label == 'flight_label':
        units = data.meta.loc[train, 'bag'].drop_duplicates().index.to_numpy()
    positive = int(target[units].sum())
    negative = len(units) - positive
    if not positive or not negative:
        raise ValueError(f'{method} 训练目标缺少一个类别，正={positive}，负={negative}')
    weight = negative / positive if loss_name == 'weighted_bce' else None
    positive_weight = None if weight is None else torch.tensor(weight, device=device, dtype=torch.float32)
    logger.info('训练目标 方法=%s 日期=05%d 标签=%s 损失=%s 正=%d 负=%d 正类权重=%s',
                method, data.day, label, loss_name, positive, negative, weight)
    history = []
    for epoch in range(epochs):
        started = time.monotonic()
        model.train()
        losses = []
        if method == 'phase_pooling':
            tasks = full_mil_batches(data.meta, train, batch_size, rng)
        else:
            tasks = [(ids, None, target[ids]) for ids in batches(rng.permutation(train), batch_size)]
        for step, (ids, bags, y) in enumerate(tasks, 1):
            optimizer.zero_grad(set_to_none=True)
            values = forward(model, method, data, context, ids, device)
            if bags is not None:
                values = pool(values, torch.from_numpy(bags).to(device), len(y))
            loss = binary_cross_entropy_with_logits(
                values, torch.as_tensor(y, device=device, dtype=values.dtype), pos_weight=positive_weight)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            if step == 1 or step % 10000 == 0:
                logger.debug('训练进度：方法=%s；轮次=%d/%d；批次=%d/%d；当前损失=%.6f；本轮耗时=%.1fs',
                             method, epoch+1, epochs, step, len(tasks), losses[-1], time.monotonic()-started)
        history.append(float(np.mean(losses)))
        logger.debug('训练：方法=%s；种子=%d；轮次=%d；窗口=%d；批次数=%d；损失=%.6f；本轮耗时=%.1fs', method, seed, epoch+1,
                     sum(len(ids) for ids, _, _ in tasks), len(losses), history[-1], time.monotonic()-started)
    return model, {split: score(model, method, data, context, ids, batch_size, device)
                   for split, ids in tests.items()}, history
