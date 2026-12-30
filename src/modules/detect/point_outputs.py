"""point_outputs.py | 2026-11-30 | 逐点专家融合、流式评分导出和报警区间 | Codex。"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow import Table

from src.app.tables import write_table
from .fusion import POINT_LOGIT_CHANNELS


POINT_WRITE_ROWS = 100_000
FORECAST_RESIDUAL_FIELDS = ('residual_speed', 'residual_geo', 'residual_baro')
INTERVAL_COLUMNS = {
    'flight_id': 'string', 'start_index': 'int64', 'end_index_exclusive': 'int64',
    'start_record_id': 'string', 'end_record_id': 'string', 'start_time_ns': 'int64',
    'end_time_ns': 'int64', 'points': 'int64', 'peak_score': 'float64',
}


class PointScores:
    """汇总同一片段的专家 logit；只为多专家回退片段等待其他评分结果。"""

    def __init__(self, pairs: pd.DataFrame, lengths: dict[str, int],
                 publish: Callable[[str, np.ndarray, np.ndarray], None] | None, *,
                 channels: tuple[str, ...] = (),
                 publish_with_residuals: Callable[[str, np.ndarray, np.ndarray, np.ndarray], None] | None = None) -> None:
        self.segment_ids = pairs.segment_id.astype(str).to_dict()
        self.counts = pairs.groupby('segment_id').size().to_dict()
        self.lengths, self.publish = lengths, publish
        self.publish_with_residuals = publish_with_residuals
        self.channels = channels
        self.pending: dict[str, list[np.ndarray]] = {}
        self.peaks: dict[str, float] = {}
        self.logit_peaks: dict[str, tuple[float, ...]] = {}

    def accept(self, index: int, logits: np.ndarray, residuals: np.ndarray | None = None) -> None:
        segment_id = self.segment_ids[index]
        expected = (self.lengths[segment_id], 2) if len(self.channels) == 2 else (self.lengths[segment_id],)
        if (segment_id in self.peaks or segment_id in self.logit_peaks or logits.shape != expected
                or not np.isfinite(logits).all()):
            raise ValueError(f'逐点 logit 重复、长度不符或非有限：片段={segment_id}；评分对={index}；形状={logits.shape}')
        if residuals is not None:
            if (residuals.shape != (expected[0], len(FORECAST_RESIDUAL_FIELDS))
                    or not np.isnan(residuals[0]).all() or not np.isfinite(residuals[1:]).all()):
                raise ValueError(f'逐点预测残差形状或有效性错误：片段={segment_id}；评分对={index}')
            logits = np.column_stack((logits, residuals))
        count = self.counts[segment_id]
        if count > 1:
            pending = self.pending.setdefault(segment_id, [])
            pending.append(logits)
            if len(pending) < count:
                return
            logits = np.median(self.pending.pop(segment_id), axis=0)
        if residuals is not None:
            residuals, logits = logits[:, -len(FORECAST_RESIDUAL_FIELDS):], logits[:, :-len(FORECAST_RESIDUAL_FIELDS)].reshape(expected)
        if self.channels:
            self.logit_peaks[segment_id] = tuple(np.atleast_1d(logits.max(axis=0)).astype(float))
            scores = logits
        else:
            scores = np.exp(-np.logaddexp(0., -logits))
            self.peaks[segment_id] = float(scores.max())
        if self.publish_with_residuals is not None and residuals is not None:
            self.publish_with_residuals(segment_id, logits, scores, residuals)
        elif self.publish is not None:
            self.publish(segment_id, logits, scores)


class PointWriter:
    """按片段接收点分数，以有界缓冲落盘并保留紧凑报警区间。"""

    def __init__(self, targets: pd.DataFrame, sequences: dict[str, pd.DataFrame], positive_ids: pd.Index,
                 thresholds: pd.Series | pd.DataFrame, append: Callable[[Table], None]) -> None:
        columns = list(thresholds.columns) if isinstance(thresholds, pd.DataFrame) else ['threshold']
        values = thresholds if isinstance(thresholds, pd.DataFrame) else thresholds.rename('threshold')
        ordered = targets.join(values).sort_values(['flight_id', 'ordinal'], kind='stable')
        ordered['start_index'] = ordered.groupby('flight_id').points.cumsum() - ordered.points
        self.metadata = ordered.set_index('segment_id')[['flight_id', 'start_index', *columns]].to_dict('index')
        self.channels = columns if isinstance(thresholds, pd.DataFrame) else []
        self.sequences, self.positive_ids = sequences, positive_ids
        self.append = append
        self.frames: list[pd.DataFrame] = []
        self.runs: list[dict[str, object]] = []
        self.buffered = self.scored = self.positive = self.flagged = self.changed_alerts = 0

    def _flush(self) -> None:
        if self.frames:
            self.append(Table.from_pandas(pd.concat(self.frames, ignore_index=True), preserve_index=False))
            self.frames.clear()
            self.buffered = 0

    def publish(self, segment_id: str, logits: np.ndarray, scores: np.ndarray,
                residuals: np.ndarray | None = None) -> None:
        metadata = self.metadata[segment_id]
        frame = self.sequences[segment_id]
        record_ids = frame.record_id.to_numpy()
        time_ns = frame.time_ns.to_numpy(dtype=np.int64)
        start = int(metadata['start_index'])
        flight = str(metadata['flight_id'])
        fields = (dict(zip(FORECAST_RESIDUAL_FIELDS, residuals.T, strict=True)) if residuals is not None else {})
        if self.channels:
            matrix = logits.reshape(len(frame), len(self.channels)).astype(np.float64)
            cutoffs = np.array([metadata[channel] for channel in self.channels], dtype=np.float64)
            scores = (matrix - cutoffs).max(axis=1)
            flagged = scores >= 0.
            if POINT_LOGIT_CHANNELS[1] in self.channels:
                fields['spike_logit'] = logits[:, 1]
            logits = logits.reshape(len(frame), len(self.channels))[:, 0]
        else:
            # 与 make_predictions 一样使用 float64 的冻结阈值，避免 float32 隐式舍入越界。
            flagged = scores.astype(np.float64) >= float(metadata['threshold'])
        injected = self.positive_ids.get_indexer(record_ids) >= 0
        self.frames.append(pd.DataFrame({
            'flight_id': flight, 'segment_id': segment_id, 'record_id': record_ids, 'time_ns': time_ns,
            'point_index': start + np.arange(len(frame)), 'injected_label': injected.astype(np.int8),
            'logit': logits, 'score': scores, 'prediction': flagged.astype(np.int8), **fields,
        }))
        self.buffered += len(frame)
        self.scored += len(frame)
        self.positive += int(injected.sum())
        self.flagged += int(flagged.sum())
        self.changed_alerts += int((flagged & injected).sum())
        if self.buffered >= POINT_WRITE_ROWS:
            self._flush()
        edges = np.flatnonzero(np.diff(flagged, prepend=False, append=False))
        for lo, hi in zip(edges[::2], edges[1::2]):
            self.runs.append({'flight_id': flight, 'start_index': start + lo, 'end_index_exclusive': start + hi,
                              'start_record_id': record_ids[lo], 'end_record_id': record_ids[hi - 1],
                              'start_time_ns': time_ns[lo], 'end_time_ns': time_ns[hi - 1],
                              'points': hi - lo, 'peak_score': float(scores[lo:hi].max())})

    def finish(self, output: Path) -> dict[str, int]:
        self._flush()
        if self.positive != len(self.positive_ids):
            raise ValueError(f'逐点评分未对齐测试注入账本：应含={len(self.positive_ids)}；实际={self.positive}')
        runs = pd.DataFrame(self.runs, columns=list(INTERVAL_COLUMNS)).astype(INTERVAL_COLUMNS)
        runs = runs.sort_values(['flight_id', 'start_index'], kind='stable')
        # 评分返回顺序与轨迹无关；按航班内点序合并跨片段的相邻报警点。
        joins = (runs.flight_id.eq(runs.flight_id.shift()) & runs.start_index.eq(runs.end_index_exclusive.shift()))
        blocks = np.cumsum(~joins.to_numpy(dtype=bool, na_value=False))
        intervals = runs.groupby(blocks, sort=False).agg({
            'flight_id': 'first', 'start_index': 'first', 'end_index_exclusive': 'last',
            'start_record_id': 'first', 'end_record_id': 'last', 'start_time_ns': 'first',
            'end_time_ns': 'last', 'points': 'sum', 'peak_score': 'max',
        })
        write_table(intervals, output, 'point_anomaly_intervals')
        return {'points': self.scored, 'changed_points': self.positive, 'alarmed_points': self.flagged,
                'alarmed_changed_points': self.changed_alerts, 'intervals': len(intervals)}
