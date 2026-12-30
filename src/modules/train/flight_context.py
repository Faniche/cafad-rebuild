"""flight_context.py | 2026-12-24 | 同源五折分配及 CPU 航班上下文校正 | Codex."""
from __future__ import annotations

import logging
from time import perf_counter
from typing import TypedDict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


FOLD_COUNT = 5
CONTEXT_STEPS = 240


class FlightContextState(TypedDict):
    """沿用 B.pt 的字段和参数名称，统计量只由训练集的折外片段拟合。"""

    groups: list[str | int]
    mu: list[float]
    sd: list[float]
    params: dict[str, torch.Tensor]
    loss: float


def _check_ids(frame: pd.DataFrame, *columns: str) -> None:
    if frame.empty:
        raise ValueError('航班上下文输入为空')
    for name in columns:
        ids = frame[name]
        invalid = ids.isna() | ids.astype('string').str.strip().eq('')
        if pd.api.types.is_numeric_dtype(ids):
            invalid |= ~np.isfinite(ids)
        if invalid.any():
            raise ValueError(f'航班上下文的 {name} 无效，行索引示例 {frame.index[invalid][:3].tolist()}')


def assign_folds(splits: pd.DataFrame, seed: int) -> pd.DataFrame:
    """先查外层划分，再以原始航迹为单位平衡每折的正常和标疑航班数。"""
    started = perf_counter()
    _check_ids(splits, 'source_trajectory_id', 'flight_id')
    if not splits['split'].isin(('train', 'val', 'test')).all() or not splits['flight_id'].is_unique:
        raise ValueError('五折划分要求每个 flight_id 只有一行，分区须为 train、val 或 test')
    if not splits['flight_label'].isin((0, 1)).all():
        raise ValueError('五折划分要求 flight_label 为 0 或 1')
    partitions = splits.groupby('source_trajectory_id', observed=True)['split'].nunique()
    if partitions.gt(1).any():
        raise ValueError(f'原始航迹跨外层分区，示例 {partitions[partitions.gt(1)].index[:3].tolist()}')

    train = splits.loc[splits['split'].eq('train')].set_index('flight_id').sort_index()
    parents = train.groupby('source_trajectory_id', observed=True)['flight_label'].agg(['sum', 'size'])
    totals = np.bincount(train['flight_label'].to_numpy(dtype=np.int64), minlength=2)
    if len(parents) < FOLD_COUNT or not totals.all():
        raise ValueError(f'五折训练要求至少五条原始航迹且两类均有航班，来源数 {len(parents)}，分类数 {totals.tolist()}')

    rng = np.random.default_rng(seed)
    counts = np.zeros((FOLD_COUNT, 2))
    assignment = {}
    for (positive, size), cohort in parents.groupby(['sum', 'size'], sort=True):
        added = np.array([size - positive, positive])
        for source in rng.permutation(cohort.index):
            cost = (counts * added / totals).sum(axis=1)
            fold = int(rng.choice(np.flatnonzero(cost == cost.min())))
            counts[fold] += added
            assignment[source] = fold
    train['fold'] = train['source_trajectory_id'].map(assignment)
    if train['fold'].isna().any() or train['fold'].nunique() != FOLD_COUNT:
        raise ValueError(f'同源分配未覆盖全部五折，分类计数 {counts.tolist()}')
    logging.getLogger('cafad.train').info(
        '航班上下文五折划分完成，种子 %d，来源 %d，航班 %d，各折正常与标疑 %s，耗时 %.3fs',
        seed, len(parents), len(train), counts.astype(int).tolist(), perf_counter() - started)
    return train


class _FlightContext(nn.Module):
    """以片段原分数为基准，学习有界修正量及保持排序的全局缩放。"""

    def __init__(self, group_count: int) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.Linear(5 + group_count, 8, dtype=torch.float32), nn.Tanh(),
                                  nn.Linear(8, 1, dtype=torch.float32), nn.Tanh())
        nn.init.zeros_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)
        self.scale = nn.Parameter(torch.tensor(0.))
        self.bias = nn.Parameter(torch.tensor(0.))

    def forward(self, features: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        return (base + self.head(features).squeeze(-1)) * self.scale.exp() + self.bias


def _encode(frame: pd.DataFrame, groups: list[str | int], state: FlightContextState | None = None
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, pd.Index, np.ndarray, np.ndarray]:
    """每个片段只读取同一航班的其他片段作为上下文，不读取标签。"""
    _check_ids(frame, 'flight_id', 'group_id')
    if not groups or not pd.Index(groups).is_unique:
        raise ValueError('上下文模型专家列表为空或存在重复项')
    which = pd.Index(groups).get_indexer(frame['group_id'])
    if (which < 0).any():
        raise ValueError(f'航班上下文缺少专家，示例 {frame.loc[which < 0, "group_id"].unique()[:3].tolist()}')
    points = frame['points'].to_numpy(dtype=float, na_value=np.nan)
    joint = frame['joint'].to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(joint) & np.isfinite(points) & (points > 0) & (points == np.floor(points))
    if not valid.all():
        raise ValueError(f'片段分数或点数无效，航班示例 {frame.loc[~valid, "flight_id"].head(3).tolist()}')

    ids, flights = pd.factorize(frame['flight_id'], sort=True)
    counts = np.bincount(ids, minlength=len(flights))
    base = np.arcsinh(joint)
    peak = np.full(len(flights), -np.inf)
    np.maximum.at(peak, ids, base)
    top = base == peak[ids]
    ties = np.bincount(ids[top], minlength=len(flights))
    second = np.full(len(flights), -np.inf)
    np.maximum.at(second, ids[~top], base[~top])
    # 仅当当前片段独占峰值时才取次高分。单片段航班单独编码为没有上下文。
    other = np.where(top & (ties[ids] == 1), second[ids], peak[ids])
    have_other = counts[ids] > 1
    values = np.column_stack([base, np.log1p(points), np.log1p(counts[ids]), np.where(have_other, other, 0.)])
    if state is None:
        mu, sd = values.mean(axis=0), values.std(axis=0).clip(min=1.e-6)
    else:
        mu, sd = np.asarray(state['mu'], dtype=float), np.asarray(state['sd'], dtype=float)
        if (mu.shape != (4,) or sd.shape != (4,) or not np.isfinite(mu).all()
                or not np.isfinite(sd).all() or (sd <= 0).any()):
            raise ValueError('航班上下文标准化参数无效')
    features = np.column_stack([(values - mu) / sd, have_other, np.eye(len(groups))[which]])
    if not np.isfinite(features).all():
        raise ValueError('航班上下文编码出现非有限值')
    return torch.from_numpy(features), torch.from_numpy(base), torch.from_numpy(ids), flights, mu, sd


def fit_context(oof: pd.DataFrame, seed: int) -> FlightContextState:
    """用完整训练集的折外片段拟合上下文头，按航班取最大值后计算类别平衡 BCE。"""
    started = perf_counter()
    logger = logging.getLogger('cafad.train')
    if 'split' in oof and not oof['split'].eq('train').fillna(False).all():
        raise ValueError('上下文训练只能使用训练集折外片段')
    if not oof['segment_label'].isin((0, 1)).all():
        raise ValueError('上下文训练要求 segment_label 为 0 或 1')
    if 'segment_id' in oof:
        oof = oof.set_index('segment_id')
    if oof.index.name == 'segment_id':
        if not oof.index.is_unique or oof.index.hasnans:
            raise ValueError('折外片段 ID 缺失或重复')
        oof = oof.sort_index()
    if 'fold' in oof:
        if not oof['fold'].isin(range(FOLD_COUNT)).all() or oof['fold'].nunique() != FOLD_COUNT:
            raise ValueError('上下文训练需要五折完整的折外分数')
        for key in ('flight_id', 'source_trajectory_id'):
            if key in oof and (oof[key].isna().any() or oof.groupby(key, observed=True)['fold'].nunique().gt(1).any()):
                raise ValueError(f'折外评分的 {key} 缺失或跨折')
    groups = sorted(oof['group_id'].dropna().unique().tolist())
    x, base, ids, flights, mu, sd = _encode(oof, groups)
    labels = oof.groupby('flight_id', observed=True)['segment_label'].max().loc[flights]
    if 'flight_label' in oof and not oof['flight_label'].eq(oof['flight_id'].map(labels)).fillna(False).all():
        raise ValueError('航班标签与所属片段标签最大值不一致')
    y = torch.tensor(labels.to_numpy(dtype=float), dtype=torch.float64, device='cpu')
    positive = y.bool()
    if positive.all() or not positive.any():
        raise ValueError('航班上下文训练要求同时包含正常和标疑航班')

    logger.info('拟合航班上下文，种子 %d，专家 %d，航班 %d，片段 %d，CPU 更新 %d 步',
                seed, len(groups), len(flights), len(oof), CONTEXT_STEPS)
    # 对齐原训练的单精度随机初始化再转双精度，仅设置并还原 CPU 随机状态。
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        model = _FlightContext(len(groups)).double()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.015, weight_decay=.005)
    for step in range(1, CONTEXT_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        scores = model(x, base)
        logits = torch.full_like(y, -torch.inf).scatter_reduce(0, ids, scores, reduce='amax')
        losses = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
        loss = .5 * (losses[positive].mean() + losses[~positive].mean())
        if not torch.isfinite(loss):
            raise ValueError(f'航班上下文第 {step} 步损失非有限')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    logger.info('航班上下文完成，最终更新前损失 %.8f，耗时 %.3fs', loss.item(), perf_counter() - started)
    return dict(groups=groups, mu=mu.tolist(), sd=sd.tolist(), params=model.state_dict(), loss=loss.item())


@torch.no_grad()
def score_context(frame: pd.DataFrame, state: FlightContextState) -> np.ndarray:
    """一次提供各航班的全部片段。按输入行顺序返回校正后的片段 logit，航班取最大值。"""
    groups = state['groups']
    features, base, *_ = _encode(frame, groups, state)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        model = _FlightContext(len(groups)).double()
    model.load_state_dict(state['params'], strict=True)
    scores = model.eval()(features, base).numpy()
    if not np.isfinite(scores).all():
        raise ValueError('航班上下文评分出现非有限值')
    return scores
