"""context_data.py | 2026-11-21 | 对比实验方法 | Codex。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from src.compare.data import Data

CANDIDATES = 2
SLOTS = 4
CLUSTERS = 4
REFERENCE_WINDOWS = 512


@dataclass
class Context:
    slots: np.ndarray
    routes: np.ndarray
    distances: np.ndarray
    fit_rows: np.ndarray
    training_rows: np.ndarray
    folds: np.ndarray | None = None
    fold_contexts: tuple[Context, ...] = ()

    @classmethod
    def training_only(cls, rows: np.ndarray) -> Context:
        """不检索上下文的方法只用训练索引，无须拟合参考库和计算检索距离。"""
        return cls(slots=np.empty((0, 0, 0), dtype=np.float32), routes=np.empty((0, 0), dtype=np.int32),
                   distances=np.empty((0, 0), dtype=np.float32), fit_rows=np.empty((0, 0), dtype=np.int64),
                   training_rows=rows)


def build_context(data: Data, seed: int, excluded_flights: np.ndarray | None = None) -> Context:
    rng = np.random.default_rng(seed)
    meta = data.meta
    train = meta.split.eq('train')
    clean = train & meta.clean_reference
    if excluded_flights is not None:
        clean &= ~meta.flight_id.isin(excluded_flights)
    flights = np.sort(meta.loc[clean, 'flight_id'].unique())
    if len(flights) < 4:
        raise ValueError('正常训练航班不足，无法隔离参考库与训练目标')
    ref_flights = rng.choice(flights, max(2, len(flights)//3), replace=False)
    ref = clean & meta.flight_id.isin(ref_flights)
    train_rows = np.flatnonzero(train & ~ref)
    # 用同一窗口的粗粒度运动、空间摘要检索，原型只拟合正常训练参考。
    keys = data.x.mean(axis=1)
    available = np.flatnonzero(ref)
    ids = rng.choice(available, min(len(available), REFERENCE_WINDOWS), replace=False)
    values = keys[ids]
    n = min(CLUSTERS, len(np.unique(values, axis=0)))
    if n < CANDIDATES:
        raise ValueError('正常训练参考簇不足')
    clusters = KMeans(n_clusters=n, n_init=3, random_state=seed).fit(values)
    bank, reference_ids = [], []
    centers = clusters.cluster_centers_
    for code, center in enumerate(centers):
        members = ids[clusters.labels_ == code]
        order = members[np.argsort(((keys[members] - center)**2).sum(1), kind='stable')]
        distinct = meta.loc[order].drop_duplicates('flight_id').index.to_numpy()
        slots = np.resize(distinct[:SLOTS], SLOTS)
        bank.append(data.x[slots])
        reference_ids.append(slots)
    routes = np.empty((len(keys), CANDIDATES), dtype=np.int32)
    distances = np.empty((len(keys), CANDIDATES), dtype=np.float32)
    for start in range(0, len(keys), 8192):
        part = slice(start, start + 8192)
        d2 = np.square(keys[part, None, :] - centers[None, :, :]).sum(-1)
        order = np.argsort(d2, axis=1, kind='stable')[:, :CANDIDATES]
        routes[part] = order
        distances[part] = np.sqrt(np.take_along_axis(d2, order, axis=1))
    ref_ids = np.asarray(reference_ids)
    assert not set(meta.loc[ref_ids.ravel(), 'flight_id']).intersection(meta.loc[train_rows, 'flight_id'])
    return Context(np.stack(bank), routes, distances, ref_ids, train_rows)


def build_full_context(data: Data, seed: int, *, training_only: bool = False, with_folds: bool = True) -> Context:
    """对所有训练窗口拟合，目标航班始终从参考库排除。"""
    rows = np.flatnonzero(data.meta.split.eq('train'))
    if training_only:
        return Context.training_only(rows)
    context = build_context(data, seed)
    context.training_rows = rows
    if not with_folds:
        return context
    rng = np.random.default_rng(seed)
    train = data.meta.loc[rows, ['flight_id', 'clean_reference']]
    flight_info = train[['flight_id', 'clean_reference']].drop_duplicates().sort_values('flight_id')
    one_fold = np.concatenate([rng.permutation(rows.flight_id.to_numpy())[::2]
                               for _, rows in flight_info.groupby('clean_reference')])
    folds = train.flight_id.isin(one_fold).to_numpy(dtype=np.int8)
    fold_flights = [train.loc[folds == fold, 'flight_id'].unique() for fold in (0, 1)]
    context.folds = np.full(len(data.meta), -1, dtype=np.int8)
    context.folds[context.training_rows] = folds
    context.fold_contexts = tuple(build_context(data, seed, excluded) for excluded in fold_flights)
    for excluded, bank in zip(fold_flights, context.fold_contexts, strict=True):
        assert not data.meta.loc[bank.fit_rows.ravel(), 'flight_id'].isin(excluded).any()
    return context
