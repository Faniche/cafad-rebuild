"""oof24_cache.py | 2026-12-24 | 仅在 formal24 专家子进程复用原始 m21 分折固定输入。"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from src.app.artifacts import hash_file, read_upstream
from src.modules.train import parallel as worker
from src.modules.train.data import PHYSICAL_FIELDS, expert_parquet
from src.modules.train.prepared_sequences import PreparedEntry, PreparedSequences


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'work/formal24/inputs'
GIB = 1024 ** 3
LIMIT = 115 * GIB
_original = worker._run_segment_decoder
_prepare = worker.prepare_sequences


@dataclass
class _Frame:
    """固定输入已在 PreparedSequences 中，训练组批只需原长度和标签属性。"""
    length: int
    attrs: dict[str, bool | str]

    def __len__(self) -> int:
        return self.length


@dataclass
class _Partition:
    path: Path
    train: pd.DataFrame
    held: pd.DataFrame
    lengths: dict[str, int]
    reference_count: int


def _partition(state: worker.WorkerState, group: str, fold: int | None) -> _Partition | None:
    """由正式工作进程实际加载的上游、训练清单与留出映射确定唯一缓存。"""
    args = state.args
    if (not args.segment_evidence or args.point_architecture != 'parallel' or args.point_loss_weight <= 0
            or args.screen_artifact_policy != 'keep' or state.screen_artifact_ids or args.spike_loss_weight
            or args.normal_rank_weight or args.pair_weight or state.events is None or state.original_observations is None):
        return None
    config = json.loads((ROOT / 'configs/oof24_inputs.json').read_text('utf-8'))
    manifest = (state.experts.parent.parent / 'manifest.json').resolve()
    if manifest != (ROOT / config['m21']).resolve():
        return None
    rows = state.assignments.loc[state.assignments.group_id.eq(group)]
    metadata = state.segment_metadata.loc[state.segment_metadata.segment_id.isin(rows.segment_id)]
    events = state.events.loc[state.events.segment_id.isin(rows.segment_id)]
    if (len(metadata) != len(rows) or not metadata.points.ge(2).all() or events.empty
            or not events.event_type.eq('observed_repair_state').all()):
        return None
    key = hashlib.sha256(repr((group, fold, args.altitude_input_policy, args.screen_artifact_policy)).encode())
    held = rows.iloc[:0].copy()
    if fold is not None:
        if state.folds is None or not state.folds.index.is_unique:
            return None
        assigned = rows.flight_id.map(state.folds)
        if assigned.isna().any() or not assigned.eq(fold).any() or assigned.eq(fold).all():
            return None
        key.update(pd.util.hash_pandas_object(state.folds.sort_index()).values.tobytes())
        held = rows.loc[assigned.eq(fold)].copy()
    train = rows.loc[~rows.flight_id.isin(held.flight_id)].copy()
    refs = state.references.loc[state.references.group_id.eq(group)
                                & state.references.segment_id.isin(train.segment_id), 'segment_id']
    if refs.empty:
        return None
    for series in (rows[['segment_id', 'segment_label', 'flight_id']], refs,
                   train.flight_id.astype(str).isin(state.trusted_normal_flights)):
        key.update(pd.util.hash_pandas_object(series, index=False).values.tobytes())
    # 上游清单校验摘要，海量不可变输入只取文件版本；不把训练种子、网络宽度等纳入键。
    group_file = read_upstream(manifest, 'group', expected_module='inject')
    segment = read_upstream(group_file, 'segment', expected_module='group')
    split = read_upstream(segment, 'split', expected_module='segment')
    files = [expert_parquet(state.experts, group)]
    for source in (manifest, group_file, segment, split):
        key.update(hash_file(source).encode())
        files.extend(sorted((source.parent / 'data').glob('*.parquet')))
    for file in files:
        stat = file.stat()
        key.update(repr((str(file.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)).encode())
    for module in ('api', 'parallel', 'data', 'batching', 'prepared_sequences', 'point_kinematics',
                   'segment_decoder_training', 'flight_context', 'oof'):
        key.update(Path(worker.__file__).with_name(module + '.py').read_bytes())
    key.update(Path(__file__).read_bytes())
    path = CACHE / f'{worker.task_name(group, fold)}-{key.hexdigest()}'
    lengths = metadata.set_index('segment_id', verify_integrity=True).points.to_dict()
    return _Partition(path, train, held, lengths, len(refs))


def _publish(part: _Partition, sequences: dict[str, pd.DataFrame], stats: dict,
             prepared: PreparedSequences, logger: logging.Logger) -> None:
    """在正式临时缓存释放前用同盘硬链接保留分块，全局锁只覆盖容量核算和原子发布。"""
    if not prepared.physics or prepared.drift or prepared.entries.keys() != part.lengths.keys():
        raise ValueError('预计算特征或片段覆盖与当前缓存约定不一致')
    files = {}
    records = {}
    for key, (file, entry) in prepared.entries.items():
        if entry.has_originals or entry.bins or part.lengths[key] != entry.length:
            raise ValueError(f'片段包含注入、漂移或点数不一致：{key}')
        files[file.name] = file
        records[key] = (file.name, entry.offset, entry.length, entry.positives.tolist(), sequences[key].attrs)
    versions = {}
    for name, file in files.items():
        stat = file.stat()
        versions[name] = [stat.st_size, stat.st_mtime_ns, stat.st_ino]
    payload = json.dumps({'key': part.path.name, 'stats': stats, 'files': versions, 'records': records},
                         allow_nan=False, separators=(',', ':')).encode()
    size = sum(info[0] for info in versions.values()) + len(payload) + 64
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / '.publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if part.path.exists():
            return
        used = sum(p.stat().st_size for p in CACHE.rglob('*') if p.is_file())
        if used + size > LIMIT:
            logger.warning('固定输入缓存容量不足，继续使用临时输入：%s，已有=%.3fGiB，新增=%.3fGiB，上限=%dGiB',
                           part.path, used / GIB, size / GIB, LIMIT // GIB)
            return
        with TemporaryDirectory(dir=CACHE, prefix='.building-') as temp:
            staged = Path(temp) / 'ready'
            staged.mkdir()
            for name, file in files.items():
                os.link(file, staged / name)
            (staged / 'index.json').write_bytes(payload)
            (staged / 'index.sha256').write_text(hashlib.sha256(payload).hexdigest(), encoding='ascii')
            staged.rename(part.path)
        logger.info('固定输入已发布：%s，分块=%d，新增=%.3fGiB，总计=%.3f/%dGiB',
                    part.path, len(files), size / GIB, (used + size) / GIB, LIMIT // GIB)


def _load(part: _Partition, host_prefetch: bool) -> tuple[dict, PreparedSequences, dict[str, _Frame], int]:
    """命中时仅恢复固定张量索引，不恢复随机状态、组批、模型、留出分数或模型训练进度。"""
    root = part.path
    payload = (root / 'index.json').read_bytes()
    if hashlib.sha256(payload).hexdigest() != (root / 'index.sha256').read_text('ascii'):
        raise ValueError(f'固定输入索引摘要不一致：{root}')
    index = json.loads(payload)
    if index['key'] != root.name or index['records'].keys() != part.lengths.keys():
        raise ValueError(f'固定输入身份或片段覆盖不一致：{root}')
    size = 0
    for name, version in index['files'].items():
        if Path(name).name != name or not name.endswith('.bin'):
            raise ValueError(f'非法分块文件名：{name}')
        stat = (root / name).stat()
        if [stat.st_size, stat.st_mtime_ns, stat.st_ino] != version:
            raise ValueError(f'固定输入分块缺失或已变化：{root / name}')
        size += stat.st_size
    cache = PreparedSequences(physics=True, drift=False, host_prefetch=host_prefetch)
    frames = {}
    for key, (name, offset, length, positives, attrs) in index['records'].items():
        if length != part.lengths[key] or name not in index['files']:
            raise ValueError(f'片段点数或文件归属错误：{key}')
        entry = PreparedEntry(offset, length, False, 0, np.asarray(positives, dtype=np.int64))
        cache.entries[key] = (root / name, entry)
        frames[key] = _Frame(length, attrs)
    return index['stats'], cache, {k: frames[k] for k in part.train.segment_id}, size


def _run(state: worker.WorkerState, group: str, expert: int, seed: int,
         fold: int | None = None) -> dict[str, object]:
    """仅在训练开始之前允许回退，禁止重新执行已开始的模型更新或评分。"""
    started = perf_counter()
    task = worker.task_name(group, fold)
    try:
        part = _partition(state, group, fold)
        hit = part is not None and part.path.is_dir()
        if hit:
            stats, cache, frames, size = _load(part, state.args.host_prefetch)
    except Exception:
        state.logger.exception('固定输入不可用，回退正式预计算：任务=%s', task)
        part = None
    if part is None:
        return _original(state, group, expert, seed, fold)
    if not hit:
        @contextmanager
        def capture(sequences: dict[str, pd.DataFrame], originals: pd.DataFrame, stats: dict,
                    *args: object, **kwargs: object) -> Iterator[PreparedSequences]:
            with _prepare(sequences, originals, stats, *args, **kwargs) as prepared:
                try:
                    if originals.empty:
                        _publish(part, sequences, stats, prepared, state.logger)
                except Exception:
                    state.logger.exception('固定输入发布失败，仍使用本次临时输入：任务=%s', task)
                yield prepared

        state.logger.info('固定输入未命中，使用正式预计算：任务=%s，目录=%s', task, part.path)
        worker.prepare_sequences = capture
        try:
            return _original(state, group, expert, seed, fold)
        finally:
            worker.prepare_sequences = _prepare

    state.logger.info('固定输入命中：任务=%s，训练=%d，留出=%d，参考=%d，容量=%.3fGiB，耗时=%.3fs，目录=%s',
                      task, len(part.train), len(part.held), part.reference_count, size / GIB,
                      perf_counter() - started, part.path)
    output = state.output / group if fold is None else state.output.parent / 'oof' / f'fold{fold}' / group
    originals = pd.DataFrame(columns=PHYSICAL_FIELDS, dtype=float)
    result = worker.train_segment_decoder(group, expert, part.train, frames, originals, stats, state.args,
                                          seed, output, state.logger, state.device, None, cache, set(), progress_id=task)
    if fold is not None:
        part.held['points'] = part.held.segment_id.map(part.lengths)
        worker.score_held_out(output, part.held, cache, stats, state.device, state.logger)
        result.update(fold=fold, held_targets=len(part.held), reference_count=part.reference_count, seed=seed)
    result['screen_artifact_only_targets'] = 0
    return result


def install() -> None:
    """由 oof24_pool 的 __mp_main__ 显式调用，其他启动方式不受影响。"""
    worker._run_segment_decoder = _run
