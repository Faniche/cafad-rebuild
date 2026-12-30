"""data.py | 2026-11-18 | 按专家组读取冻结片段的最终观测 | Codex。"""
from __future__ import annotations

from pathlib import Path
from collections.abc import Iterator
import logging
import time

import duckdb
import pandas as pd

OBSERVATION_FIELDS = ('record_id', 'time_ns', 'longitude_deg', 'latitude_deg',
                      'geometric_altitude_m', 'barometric_altitude_m', 'heading_deg', 'speed_mps')
PHYSICAL_FIELDS = OBSERVATION_FIELDS[2:]
SEGMENT_FIELDS = ('segment_id', 'flight_id', 'start_index', 'end_index_exclusive', 'points')


def expert_parquet(experts: Path, group_id: str) -> Path:
    """定位 inject 发布的单个专家文件，并校验目录边界。"""
    directory = (experts / f'group_id={group_id}').resolve()
    if directory.parent != experts.resolve():
        raise ValueError(f'专家 {group_id} 的数据目录非法')
    files = list(directory.glob('*.parquet')) if directory.is_dir() else []
    if len(files) != 1:
        raise ValueError(f'专家 {group_id} 的独立 Parquet 不存在或不唯一：目录={directory}；文件数={len(files)}；请重跑 inject')
    return files[0]


def read_original_fields(source: Path, ids: pd.Index, threads: int, memory_gb: int,
                         scratch: Path) -> pd.DataFrame:
    """按实际改动记录 ID 只回读注入前的六个物理字段。"""
    if ids.empty:
        return pd.DataFrame(columns=PHYSICAL_FIELDS, index=ids, dtype=float)
    with duckdb.connect(':memory:') as db:
        db.execute('SET threads=?', [threads])
        db.execute('SET memory_limit=?', [f'{memory_gb}GiB'])
        db.execute('SET temp_directory=?', [str(scratch)])
        db.register('target', pd.DataFrame({'record_id': ids}))
        fields = ','.join(PHYSICAL_FIELDS)
        originals = db.execute(f'SELECT record_id,{fields} FROM read_parquet(?) SEMI JOIN target USING(record_id)',
                               [str(source)]).fetchdf().set_index('record_id', verify_integrity=True)
    if len(originals) != len(ids) or originals.isna().any().any():
        raise ValueError(f'注入账本与原始观测不一致：路径={source}；请求={len(ids)}；读到={len(originals)}；'
                         f'缺失记录示例={ids.difference(originals.index)[:5].tolist()}')
    return originals


def load_group_sequences(experts: Path, segments: pd.DataFrame, segment_ids: set[str],
                         threads: int, memory_gb: int, logger: logging.Logger, group_id: str, *,
                         include_precheck: bool = False) -> dict[str, pd.DataFrame]:
    """直接读取 inject 生成的当前专家文件，并核对片段点数。"""
    if not segment_ids:
        raise ValueError(f'专家 {group_id} 没有待加载片段')
    needed = segments.loc[segments['segment_id'].astype(str).isin(segment_ids), list(SEGMENT_FIELDS)]
    if needed['segment_id'].duplicated().any() or set(needed['segment_id'].astype(str)) != segment_ids:
        raise ValueError(f'专家 {group_id} 的片段元信息缺失或重复；请求={len(segment_ids)}；匹配={len(needed)}')
    observations = expert_parquet(experts, group_id)
    started = time.monotonic()
    logger.debug('按组加载开始：group=%s；片段=%d；航班=%d；预期点数=%d；观测=%s；DuckDB线程=%d；内存上限=%dGiB',
                 group_id, len(needed), needed['flight_id'].nunique(), int(needed['points'].sum()), observations, threads, memory_gb)
    sequences = read_segment_sequences(observations, needed, threads, memory_gb, expert_file=True,
                                       include_precheck=include_precheck, logger=logger)
    logger.info('按组加载完成：group=%s；片段=%d；航班=%d；点数=%d；耗时=%.2fs',
                group_id, len(sequences), needed['flight_id'].nunique(), int(needed['points'].sum()),
                time.monotonic() - started)
    return sequences


def _assemble_sequences(batches: Iterator[pd.DataFrame], needed: pd.DataFrame, observations: Path,
                        *, sort_segments: bool, logger: logging.Logger | None) -> dict[str, pd.DataFrame]:
    """跨 Arrow 批保留末段，逐段核对长度和顺序，避免整组转成 Pandas。"""
    expected = needed.set_index('segment_id').points.to_dict()
    sequences: dict[str, pd.DataFrame] = {}
    carry = None

    def commit(segment_id: str, frame: pd.DataFrame) -> None:
        if segment_id in sequences or len(frame) != expected.get(segment_id) or frame.isna().any().any():
            raise ValueError(f'片段覆盖或字段无效：文件={observations}；片段={segment_id}；点数={len(frame)}')
        if sort_segments and not pd.MultiIndex.from_frame(frame[['time_ns', 'record_id']]).is_monotonic_increasing:
            if logger is not None:
                logger.debug('专家历史片段未按键排序，执行局部排序：文件=%s；片段=%s', observations, segment_id)
            frame = frame.sort_values(['time_ns', 'record_id'], kind='stable')
        sequences[segment_id] = frame.drop(columns='segment_id').reset_index(drop=True)

    for frame in batches:
        if frame.empty:
            continue
        if carry is not None:
            frame = pd.concat([carry, frame], ignore_index=True)
        tail = frame.segment_id.iloc[-1]
        for segment_id, part in frame.groupby('segment_id', sort=False):
            if segment_id != tail:
                commit(segment_id, part)
            else:
                carry = part
    if carry is not None:
        commit(carry.segment_id.iloc[0], carry)
    if sequences.keys() != expected.keys():
        missing = list(expected.keys() - sequences.keys())[:5]
        raise ValueError(f'片段未完整读取：文件={observations}；缺失示例={missing}')
    return sequences


def read_segment_sequences(observations: Path, segments: pd.DataFrame, threads: int, memory_gb: int, *,
                           expert_file: bool = False, include_precheck: bool = False,
                           logger: logging.Logger | None = None) -> dict[str, pd.DataFrame]:
    """读取完整片段。无独立专家文件时，按航班内冻结观测索引恢复边界。"""
    needed = segments.loc[:, list(SEGMENT_FIELDS)]
    if needed.empty or needed.segment_id.duplicated().any() or needed.isna().any().any():
        raise ValueError(f'观测 {observations} 没有完整且唯一的片段元信息')
    if ((needed.start_index < 0) | (needed.end_index_exclusive <= needed.start_index)
            | (needed.points != needed.end_index_exclusive - needed.start_index)).any():
        raise ValueError(f'观测 {observations} 的片段索引或点数无效')
    fields = ','.join(f'o.{field}' for field in OBSERVATION_FIELDS)
    if expert_file:
        if include_precheck:
            fields += ',o.precheck_label'
        sql = f'SELECT o.segment_id,o.flight_id,{fields} FROM read_parquet(?) o'
    else:
        sql = f'''WITH ordered AS (
            SELECT flight_id,{','.join(OBSERVATION_FIELDS)},
                   row_number() OVER (PARTITION BY flight_id ORDER BY time_ns,record_id) - 1 AS point_index
            FROM read_parquet(?) SEMI JOIN (SELECT DISTINCT flight_id FROM requested_segments) USING(flight_id)
        )
        SELECT s.segment_id,{fields} FROM ordered o JOIN requested_segments s USING(flight_id)
        WHERE o.point_index >= s.start_index AND o.point_index < s.end_index_exclusive'''
    with duckdb.connect(':memory:') as db:
        db.execute('SET threads=?', [threads])
        db.execute('SET memory_limit=?', [f'{memory_gb}GiB'])
        db.register('requested_segments', needed)
        if expert_file:
            flights = needed.set_index('segment_id').flight_id.to_dict()
            reader = db.execute(sql, [str(observations)]).to_arrow_reader(262144)

            def selected_batches() -> Iterator[pd.DataFrame]:
                for batch in reader:
                    frame = batch.to_pandas()
                    selected = frame.loc[frame.segment_id.isin(flights)]
                    if not selected.segment_id.map(flights).eq(selected.flight_id).all():
                        raise ValueError(f'专家片段与航班不一致：文件={observations}')
                    yield selected.drop(columns='flight_id')

            return _assemble_sequences(selected_batches(), needed, observations, sort_segments=True, logger=logger)
        reader = db.execute(sql + ' ORDER BY s.segment_id,o.time_ns,o.record_id',
                            [str(observations)]).to_arrow_reader(262144)
        return _assemble_sequences((batch.to_pandas() for batch in reader), needed, observations,
                                   sort_segments=False, logger=logger)
