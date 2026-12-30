"""drift_features.py | 2026-11-25 | 多尺度持续漂移的时序特征 | Codex。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import Tensor

CHANNELS = ('speed_mps', 'geometric_altitude_m', 'barometric_altitude_m')
HORIZONS = (2, 5, 10, 25)
REFERENCE_SECONDS = 12
GAP_S = 5.
DRIFT_BLOCK = 10
DRIFT_WIDTH = len(HORIZONS) * DRIFT_BLOCK
FLOORS = np.array([.15, 1., 1.], np.float32)


def _median_bins(time: np.ndarray, values: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.bincount(bins)
    occupied = counts > 0
    offsets = np.r_[0, np.cumsum(counts)[:-1]][occupied]
    low = offsets + (counts[occupied] - 1) // 2
    high = offsets + counts[occupied] // 2
    stamps = np.zeros(len(counts))
    stamps[occupied] = (time[low] + time[high]) / 2.
    reduced = np.zeros((len(counts), values.shape[1]))
    for channel, column in enumerate(values.T):
        ordered = np.lexsort((column, bins))
        reduced[occupied, channel] = (column[ordered[low]] + column[ordered[high]]) / 2.
    return stamps, reduced, occupied


def _subwindow_medians(residual: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = present.sum(axis=1)
    data = np.sort(np.where(present[:, :, None], residual, np.inf), axis=1)
    rows = np.arange(len(n))
    mid = (data[rows, np.maximum(n - 1, 0) // 2] + data[rows, n // 2]) / 2.
    enough = n >= ((present.shape[1] + 1) // 2)
    mid[~enough] = 0.
    return mid, enough


def _drift_scale(stamps: np.ndarray, medians: np.ndarray, occupied: np.ndarray, current_bins: np.ndarray,
                 horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """以前一段时间箱中位数拟合直线，观察窗使用三个互不重叠的子窗。"""
    out = np.zeros((len(current_bins), DRIFT_BLOCK), np.float32)
    mask = np.zeros(len(current_bins), bool)
    candidates = np.flatnonzero(current_bins >= horizon + REFERENCE_SECONDS)
    if not len(candidates):
        return out, mask
    start = current_bins[candidates] - horizon
    ref = start[:, None] - np.arange(REFERENCE_SECONDS, 0, -1)
    m = occupied[ref]
    local_time = (stamps[ref] - start[:, None]) * m
    n = m.sum(axis=1).clip(min=1)
    mean_t = local_time.sum(axis=1) / n
    mean_x = medians[ref].sum(axis=1) / n[:, None]
    centered = (local_time - mean_t[:, None]) * m
    var = (centered**2).sum(axis=1)
    slope = (centered[:, :, None] * medians[ref]).sum(axis=1) / var.clip(min=1e-8)[:, None]
    reference_ok = (n >= REFERENCE_SECONDS // 2) & (var > 1.)
    observed = start[:, None] + np.arange(horizon)
    prediction = mean_x[:, None] + slope[:, None] * ((stamps[observed] - start[:, None]) - mean_t[:, None])[:, :, None]
    residual = medians[observed] - prediction
    if horizon == 2:
        first, last = residual[:, 0], residual[:, 1]
        ok = reference_ok & occupied[observed].all(axis=1)
        target = candidates[ok]
        out[target, :6] = np.column_stack((last, last - first))[ok]
        out[target, -1] = 1.
        mask[target] = True
        return out, mask
    sub = np.array_split(np.arange(horizon), 3)
    recent = [_subwindow_medians(residual[:, indexes], occupied[observed[:, indexes]]) for indexes in sub]
    first, middle, last = (part[0] for part in recent)
    a, b = middle - first, last - middle
    direction = np.maximum(0., np.maximum(np.minimum(a, b), np.minimum(-a, -b)))
    ok = reference_ok & recent[0][1] & recent[1][1] & recent[2][1]
    target = candidates[ok]
    out[target, :-1] = np.column_stack((last, last - first, direction))[ok]
    out[target, -1] = 1.
    mask[target] = True
    return out, mask


def _drift_bins(time: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bins = np.floor(time + 1e-10).astype(np.int64)
    current, inverse = np.unique(bins, return_inverse=True)
    result = np.zeros((len(current), DRIFT_WIDTH), np.float32)
    stamps, medians, occupied = _median_bins(time, values, bins)
    for index, horizon in enumerate(HORIZONS):
        local, _ = _drift_scale(stamps, medians, occupied, current, horizon)
        offset = index * DRIFT_BLOCK
        local[:, :-1] = np.arcsinh(local[:, :-1] / np.tile(FLOORS, 3))
        result[:, offset:offset + DRIFT_BLOCK] = local
    return result, inverse


def segment_drift(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """按连续区间保存秒箱特征，时间重置和短区间共用空特征。"""
    time_ns = frame.time_ns.to_numpy(dtype=np.int64)
    values = frame[list(CHANNELS)].to_numpy(dtype=np.float64)
    diff = np.diff(time_ns)
    edges = np.r_[0, np.flatnonzero((diff > GAP_S * 1e9) | (diff <= 0)) + 1, len(frame)]
    bins = [np.zeros((1, DRIFT_WIDTH), np.float32)]
    index = np.zeros(len(frame), dtype=np.int32)
    offset = 1
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        if time_ns[stop - 1] - time_ns[start] >= (REFERENCE_SECONDS + min(HORIZONS)) * 1e9:
            time = (time_ns[start:stop] - time_ns[start]) / 1e9
            features, inverse = _drift_bins(time, values[start:stop])
            index[start:stop] = inverse + offset
            bins.append(features)
            offset += len(features)
    return np.concatenate(bins), index


def collate_drift(frames: list[pd.DataFrame], device: torch.device) -> Tensor:
    """每段只观察已结束的秒箱，跨长间隔或重复时间重新积累历史。"""
    batch = np.zeros((len(frames), max(map(len, frames)), DRIFT_WIDTH), dtype=np.float32)
    for row, frame in enumerate(frames):
        features, index = segment_drift(frame)
        batch[row, :len(index)] = features[index]
    return torch.from_numpy(batch).to(device)
