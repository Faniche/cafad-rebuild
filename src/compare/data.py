"""data.py | 2026-11-21 | 对比实验共享数据 | Codex。"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re

import duckdb
import numpy as np
import pandas as pd

from src.compare.window_features import RAW_COLUMNS, SPLITS
from src.app.artifacts import read_manifest, read_upstream
from src.modules.inject.provenance import LEDGER_FIELDS, changed_records
from src.app.tables import complete_flight_batches, read_table, table_path


@dataclass
class Data:
    x: np.ndarray
    meta: pd.DataFrame
    day: int
    provenance: dict[str, object]

    def __post_init__(self) -> None:
        if self.x.ndim != 3 or self.x.shape[-1] != len(RAW_COLUMNS):
            raise ValueError(f'对比方法需要六维原始窗口，收到 {self.x.shape}，请重新生成窗口缓存')


def ledger(source: Path, flights: pd.DataFrame) -> pd.Series:
    """核对修复标记、记录 ID 和分区，返回每个异常报文所属的航班。"""
    events = read_table(source, 'injection_events', columns=LEDGER_FIELDS)
    splits = flights.set_index('flight_id').split
    if not events.flight_id.map(splits).eq(events.split).all():
        raise ValueError('修复标记与原始航班分区不一致')
    records = changed_records(events, '对比实验')
    return pd.Series(events.loc[records.index, 'flight_id'].to_numpy(),
                     index=pd.Index(records.to_numpy(), name='record_id'))


def flight_windows(frame: pd.DataFrame, steps: int) -> tuple[np.ndarray, pd.DataFrame, int]:
    """时间戳只用于窗口定位及记录核对，不传入模型。"""
    times = frame.time_ns.to_numpy(dtype=np.int64)
    raw = frame[list(RAW_COLUMNS)].to_numpy(dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError(f'非有限输入：航班={frame.flight_id.iloc[0]}')
    duplicates = int(np.count_nonzero(np.diff(times) <= 0))
    stride = steps // 2
    last = max(0, len(frame) - steps)
    starts = np.arange(0, last + 1, stride)
    if starts[-1] != last:
        starts = np.append(starts, last)
    stops = np.minimum(starts + steps, len(frame))
    indexes = np.minimum(starts[:, None] + np.arange(steps), stops[:, None] - 1)
    labels = frame.injected_label.to_numpy(dtype=np.int8)
    prefix = np.r_[0, np.cumsum(labels, dtype=np.int64)]
    changed = prefix[stops] - prefix[starts]
    meta = pd.DataFrame(dict(
        flight_id=frame.flight_id.iloc[0], split=frame.split.iloc[0],
        start_index=starts, stop_index=stops,
        first_record_id=frame.record_id.to_numpy()[starts], last_record_id=frame.record_id.to_numpy()[stops-1],
        start_time_ns=times[starts], stop_time_ns=times[stops-1],
        changed_points=changed,
        last_label=labels[stops - 1], window_label=(changed > 0).astype(np.int8),
        flight_label=np.int8(prefix[-1] > 0), valid_points=stops-starts,
    ))
    return raw[indexes], meta, duplicates


def read_windows(source: Path, flights: pd.DataFrame, owners: pd.Series, workers: int,
                 steps: int, logger: logging.Logger) -> tuple[np.ndarray, pd.DataFrame, int]:
    arrays, frames = [], []
    covered = np.zeros(len(owners), dtype=bool)
    offset = duplicates = 0
    flight_meta = flights.set_index('flight_id', verify_integrity=True)
    observed = set()
    with duckdb.connect() as con:
        con.execute('SET threads = ?', [workers])
        con.execute("SET memory_limit='24GiB'; SET enable_progress_bar=false")
        con.register('chosen', flights[['flight_id']])
        columns = ','.join(f'o.{name}' for name in ('record_id', 'flight_id', 'time_ns', 'split',
                                                    'injected_label', *RAW_COLUMNS))
        query = f"""SELECT {columns} FROM read_parquet(?) o SEMI JOIN chosen USING (flight_id)
                    ORDER BY o.split,o.flight_id,o.time_ns,o.record_id"""
        reader = con.execute(query, [str(table_path(source, 'observations'))]).to_arrow_reader(262144)
        for batch in complete_flight_batches(reader):
            for fid, frame in batch.groupby('flight_id', sort=False):
                expected = flight_meta.loc[fid]
                indices = owners.index.get_indexer(frame.record_id)
                marked = indices >= 0
                labels = frame.injected_label
                if (fid in observed or not frame.split.eq(expected.split).all()
                        or not labels.isin([0, 1]).all() or not np.array_equal(marked, labels.eq(1))
                        or not owners.iloc[indices[marked]].eq(fid).all()
                        or not frame.record_id.is_unique):
                    logger.debug('输入校验失败 航班=%s 分区=%s 入口分区=%s 账本点=%d 标记点=%d',
                                 fid, frame.split.unique(), expected.split, marked.sum(), labels.eq(1).sum())
                    raise ValueError(f'航班覆盖、划分或修复标记错配：{fid}')
                covered[indices[marked]] = True
                array, meta, repeated = flight_windows(frame, steps)
                duplicates += repeated
                meta['clean_reference'] = not marked.any()
                meta['bag'] = offset
                arrays.append(array)
                frames.append(meta)
                observed.add(fid)
                offset += len(meta)
            logger.debug('共享输入进度：航班=%d/%d；窗口=%d', len(observed), len(flights), offset)
    if observed != set(flights.flight_id) or not covered.all():
        raise ValueError(f'观测未覆盖所有航班或修复标记，航班={len(observed)}/{len(flights)}，标记={covered.sum()}/{len(owners)}')
    return np.concatenate(arrays), pd.concat(frames, ignore_index=True), duplicates


def prepare(inject: Path, steps: int, workers: int, logger: logging.Logger) -> Data:
    manifest = read_manifest(inject, 'inject')
    match = re.fullmatch(r'adsbrawdata_05(2[1-7])_repair_labels_first_ms', manifest['dataset_id'])
    if (not match or manifest.get('synthetic_injection') is not False
            or manifest.get('label_origin') != 'repair_state_minus_one'):
        raise ValueError(f'需要 SJ-SA 5 月 21–27 日的修复状态输入：{inject}')
    day = int(match.group(1))
    # 同一 dataset_id 还有重复划分和飞机留出产物，不能用来重现日常对照。
    if inject.parent.name != f'observed-high3-{day}':
        raise ValueError(f'请使用 configs/oof24_inputs.json 中 m{day} 的逐日划分，收到 {inject}')
    group = read_upstream(inject, 'group', expected_module='inject')
    segment = read_upstream(group, 'segment', expected_module='group')
    split_path = read_upstream(segment, 'split', expected_module='segment')
    flights = read_table(split_path.parent / 'data', 'splits', columns=['flight_id', 'split'])
    if not flights.flight_id.is_unique or set(flights.split) != set(SPLITS):
        raise ValueError(f'航班划分有误：{split_path}')
    source = inject.parent / 'data'
    owners = ledger(source, flights)
    logger.info('准备全量航班窗口 来源=%s 字段=%s 修复标记=%d', source, RAW_COLUMNS, len(owners))
    x, meta, duplicates = read_windows(source, flights, owners, workers, steps, logger)
    # 只统计正常训练航班的有效位置。重复入窗的报文按出现次数计入。
    cohort = meta.split.eq('train') & meta.clean_reference
    normal = x[cohort]
    keep = np.arange(steps) < meta.loc[cohort, 'valid_points'].to_numpy()[:, None]
    valid = normal[keep]
    if not len(valid):
        raise ValueError('没有可用于归一化的正常训练航班')
    if day == 21:
        mean = valid.mean(0, dtype=np.float64)
        std = valid.std(0, dtype=np.float64)
        scale = np.where(std > 1e-12, std, 1.)
    else:
        # 后六天原始缓存按航班累计一阶、二阶矩，保持相同的浮点运算顺序。
        total = np.zeros(len(RAW_COLUMNS), dtype=np.float64)
        squares = np.zeros_like(total)
        offset = 0
        for length in meta.loc[cohort].groupby('bag', sort=False).valid_points.sum():
            block = valid[offset:offset + length].astype(np.float64)
            total += block.sum(0)
            squares += np.square(block).sum(0)
            offset += length
        mean = total / len(valid)
        scale = np.sqrt(squares / len(valid) - mean**2)
        scale[scale < 1e-12] = 1.
    del normal, valid
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError('正常训练数据无法拟合共享归一化')
    for start in range(0, len(x), 8192):
        chunk = x[start:start+8192]
        chunk[:] = ((chunk - mean) / scale).clip(-20., 20.)
    meta['window_id'] = np.arange(len(meta))
    counts = meta.groupby('split').agg(flights=('flight_id', 'nunique'), windows=('window_id', 'size'))
    counts['points'] = meta.groupby(['split', 'flight_id']).stop_index.max().groupby('split').sum()
    marked_splits = owners.map(flights.set_index('flight_id').split)
    counts['changed_points'] = marked_splits.value_counts().reindex(counts.index, fill_value=0)
    if not counts.changed_points.gt(0).all() or not counts.windows.gt(0).all():
        raise ValueError(f'有分区缺少实际标记或窗口：{counts.to_dict("index")}')
    logger.info('共享观测已准备：窗长=%d，步长=%d，归一化窗口观测数=%d，同航班重复时间点=%d，分区=%s',
                steps, steps // 2, keep.sum(), duplicates,
                counts.to_dict('index'))
    provenance = dict(inject_manifest=str(inject), dataset_id=manifest['dataset_id'], split_manifest=str(split_path),
                      feature_protocol='raw6', feature_names=RAW_COLUMNS, feature_mean=mean.tolist(), feature_scale=scale.tolist(),
                      counts=counts.to_dict('index'), day=day,
                      label_origin=manifest['label_origin'], synthetic_injection=False,
                      duplicate_timestamps=duplicates, window_scope="flight",
                      window_stride=steps // 2, points_per_window=steps)
    return Data(x, meta, day, provenance)
