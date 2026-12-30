"""prepared_sequences.py | 2026-12-03 | 整段训练的固定输入、标签和证据缓存 | Codex。"""
from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import io
import logging
from multiprocessing.queues import Queue
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import BinaryIO

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .batching import frame_inputs, raw_zero_altitudes
from .data import PHYSICAL_FIELDS
from .drift_features import DRIFT_WIDTH, segment_drift
from .point_kinematics import POINT_KINEMATIC_WIDTH, kinematic_point_features, point_geometry
from .timing import StageTimer


CHUNK_POINTS = 131_072
HOST_PREFETCH_BYTES = 32 * 1024 * 1024
OBSERVATION_WIDTH = 7
INPUT_WIDTH = OBSERVATION_WIDTH + 1
FLOAT_BYTES = np.dtype(np.float32).itemsize


@dataclass(frozen=True)
class PreparationClient:
    slot: int
    requests: Queue
    replies: Queue


@dataclass(frozen=True)
class SequenceSource:
    segment_id: str
    frame: pd.DataFrame
    positives: np.ndarray
    originals: np.ndarray | None


@dataclass(frozen=True)
class PreparationJob:
    path: Path
    sources: list[SequenceSource]
    stats: dict[str, object]
    physics: bool
    drift: bool


@dataclass(frozen=True)
class PreparedEntry:
    offset: int
    length: int
    has_originals: bool
    bins: int
    positives: np.ndarray


@dataclass(frozen=True)
class PreparedChunk:
    path: Path
    entries: dict[str, PreparedEntry]
    size_bytes: int
    seconds: float
    pid: int


def original_changes(frame: pd.DataFrame, originals: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """通过注入账本的原值索引对齐实际改动点。"""
    positions = originals.index.get_indexer(frame.record_id)
    changed = np.flatnonzero(positions >= 0)
    if not changed.size:
        return changed, None
    return changed, originals.iloc[positions[changed]][list(PHYSICAL_FIELDS)].to_numpy()


def restored_frame(frame: pd.DataFrame, changed: np.ndarray, originals: np.ndarray | None) -> pd.DataFrame:
    """只恢复原物理观测，保留当前位置、时间和片段边界。"""
    if originals is None:
        return frame
    clean = frame.copy()
    clean.iloc[changed, clean.columns.get_indexer(PHYSICAL_FIELDS)] = originals
    return clean


def _jobs(sequences: dict[str, pd.DataFrame], originals: pd.DataFrame, stats: dict[str, object],
          directory: Path, physics: bool, drift: bool) -> Iterator[PreparationJob]:
    """每个片段保持完整，任务只传需要的数值列和稀疏注入前原值。"""
    columns = ['time_ns', *PHYSICAL_FIELDS]
    sources: list[SequenceSource] = []
    points = chunk = 0
    for segment_id, frame in sequences.items():
        length = len(frame)
        if sources and points + length > CHUNK_POINTS:
            yield PreparationJob(directory / f'{chunk:06d}.bin', sources, stats, physics, drift)
            sources, points, chunk = [], 0, chunk + 1
        if frame.attrs.get('precheck_segment'):
            positives = np.flatnonzero((frame.precheck_label.eq(1) & ~frame.precheck_artifact).to_numpy())
            before = None
        else:
            positives, before = original_changes(frame, originals)
        sources.append(SequenceSource(segment_id, frame[columns], positives, before))
        points += length
    if sources:
        yield PreparationJob(directory / f'{chunk:06d}.bin', sources, stats, physics, drift)


def _write_sequence(stream: BinaryIO, source: SequenceSource, job: PreparationJob,
                    geometry: Tensor | None) -> PreparedEntry:
    frame, changed = source.frame, source.positives
    offset, length = stream.tell(), len(frame)
    space, motion, times = frame_inputs(frame, job.stats)
    values = np.column_stack((space, motion))
    times.tofile(stream)
    np.column_stack((values, raw_zero_altitudes(frame))).tofile(stream)
    if source.originals is not None:
        clean = restored_frame(frame, changed, source.originals)
        clean_space, clean_motion, _ = frame_inputs(clean, job.stats)
        np.column_stack((clean_space, clean_motion, raw_zero_altitudes(clean))).tofile(stream)
    if geometry is not None:
        valid = torch.ones((1, length - 1), dtype=torch.bool)
        features = kinematic_point_features(torch.from_numpy(values)[None], torch.from_numpy(times)[None], valid, geometry)
        features[0].numpy().tofile(stream)
    bins = 0
    if job.drift:
        seconds, index = segment_drift(frame)
        bins = len(seconds)
        seconds.tofile(stream)
        index.tofile(stream)
    return PreparedEntry(offset, length, source.originals is not None, bins, changed)


def write_preparation(job: PreparationJob) -> PreparedChunk:
    """计算一个分块，只把片段索引和统计返回训练进程。"""
    start = time.monotonic()
    geometry = point_geometry(job.stats['mean'], job.stats['std']) if job.physics else None
    entries = {}
    with job.path.open('xb', buffering=0) as stream:
        for index, source in enumerate(job.sources, 1):
            try:
                entries[source.segment_id] = _write_sequence(stream, source, job, geometry)
            except Exception as exc:
                raise RuntimeError(f'固定输入预计算失败：块={job.path}；片段={source.segment_id}；'
                                   f'位置={index}/{len(job.sources)}；点={len(source.frame)}') from exc
        size = stream.tell()
    return PreparedChunk(job.path, entries, size, time.monotonic() - start, os.getpid())


def _read_array(stream: BinaryIO, rows: int, width: int, dtype: type = np.float32) -> np.ndarray:
    if isinstance(stream, io.BytesIO):
        values = np.frombuffer(stream.read(rows * width * np.dtype(dtype).itemsize), dtype=dtype)
    else:
        values = np.fromfile(stream, dtype=dtype, count=rows * width)
    if values.size != rows * width:
        raise OSError(f'固定输入缓存读取不完整：文件={getattr(stream, "name", "微批缓存")}；预期={rows * width}；实际={values.size}')
    return values.reshape(rows, width)


class PreparedSequences:
    """只按微批读取缓存，动态补齐并沿用有效步掩码。"""

    def __init__(self, physics: bool, drift: bool, host_prefetch: bool = False) -> None:
        self.physics, self.drift = physics, drift
        self.host_prefetch = host_prefetch
        self.entries: dict[str, tuple[Path, PreparedEntry]] = {}
        self._host_batch: dict[str, bytes] = {}
        self._copy_stream: torch.cuda.Stream | None = None

    def _load_micro_batch(self, ids: list[str]) -> dict[str, bytes]:
        """最多预取一个微批的 32 MiB，同一块文件只打开一次。"""
        cached: dict[str, bytes] = {}
        remaining = HOST_PREFETCH_BYTES
        with ExitStack() as stack:
            files: dict[Path, BinaryIO] = {}
            for key in ids:
                path, entry = self.entries[key]
                width = 1 + INPUT_WIDTH * (1 + entry.has_originals)
                width += POINT_KINEMATIC_WIDTH if self.physics else 0
                width += int(self.drift)
                size = FLOAT_BYTES * (entry.length * width + entry.bins * DRIFT_WIDTH)
                if size > remaining:
                    break
                if path not in files:
                    files[path] = stack.enter_context(path.open('rb', buffering=0))
                stream = files[path]
                stream.seek(entry.offset)
                raw = stream.read(size)
                if len(raw) != size:
                    raise OSError(f'固定输入缓存读取不完整：文件={path}；片段={key}；预期={size}；实际={len(raw)}')
                cached[key] = raw
                remaining -= size
        return cached

    @contextmanager
    def _open_entry(self, key: str, path: Path, offset: int) -> Iterator[BinaryIO]:
        cached = self._host_batch.get(key)
        if cached is not None:
            with io.BytesIO(cached) as stream:
                stream.seek(offset - self.entries[key][1].offset)
                yield stream
        else:
            with path.open('rb', buffering=0) as stream:
                stream.seek(offset)
                yield stream

    def micro_batches(self, ids: Iterator[list[str]], executor: ThreadPoolExecutor,
                      timing: StageTimer) -> Iterator[list[str]]:
        """CPU 读取下一微批时，当前微批继续组批、前向和反向。"""
        current = next(ids, None)
        future = executor.submit(self._load_micro_batch, current) if current is not None else None
        try:
            while future is not None and current is not None:
                following = next(ids, None)
                with timing.stage('等待微批预取'):
                    self._host_batch = future.result()
                future = executor.submit(self._load_micro_batch, following) if following is not None else None
                yield current
                current = following
        finally:
            self._host_batch = {}
            if future is not None:
                future.cancel()
                if not future.cancelled():
                    future.result()

    def _transfer(self, arrays: tuple[np.ndarray | None, ...], device: torch.device) -> tuple:
        tensors = tuple(torch.from_numpy(array) if array is not None else None for array in arrays)
        size = sum(tensor.nbytes for tensor in tensors if tensor is not None)
        if not self.host_prefetch or device.type != 'cuda' or size > HOST_PREFETCH_BYTES:
            return tuple(tensor.to(device) if tensor is not None else None for tensor in tensors)
        current = torch.cuda.current_stream(device)
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(self._copy_stream):
            outputs = tuple(tensor.pin_memory().to(device, non_blocking=True) if tensor is not None else None
                            for tensor in tensors)
        current.wait_stream(self._copy_stream)
        for tensor in outputs:
            if tensor is not None:
                tensor.record_stream(current)
        return outputs

    def positives(self, segment_id: str) -> np.ndarray:
        return self.entries[segment_id][1].positives

    def inputs(self, ids: list[str], device: torch.device, *, original: bool = False, timing: StageTimer | None = None
               ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        timing = timing if timing is not None else StageTimer(device, enabled=False)
        with timing.stage('观测补齐'):
            batch = [self.entries[key] for key in ids]
            shape = (len(batch), max(entry.length for _, entry in batch))
            values = np.zeros((*shape, OBSERVATION_WIDTH), np.float32)
            times = np.empty(shape, np.float32)
            valid = np.zeros((shape[0], shape[1] - 1), bool)
            zeros = np.zeros(shape, bool)
        for row, (path, entry) in enumerate(batch):
            length = entry.length
            with timing.stage('观测缓存读取'), self._open_entry(ids[row], path, entry.offset) as stream:
                observed_times = _read_array(stream, length, 1)[:, 0]
                if original and entry.has_originals:
                    stream.seek(length * INPUT_WIDTH * FLOAT_BYTES, 1)
                data = _read_array(stream, length, INPUT_WIDTH)
            with timing.stage('观测补齐'):
                times[row, :length] = observed_times
                values[row, :length] = data[:, :OBSERVATION_WIDTH]
                zeros[row, :length] = data[:, OBSERVATION_WIDTH]
                times[row, length:] = times[row, length - 1]
                valid[row, :length - 1] = True
        with timing.stage('观测搬运', gpu=True):
            return self._transfer((values, times, valid, zeros), device)

    def evidence(self, ids: list[str], device: torch.device, *, timing: StageTimer | None = None
                 ) -> tuple[Tensor | None, Tensor | None]:
        timing = timing if timing is not None else StageTimer(device, enabled=False)
        with timing.stage('证据补齐与漂移展开'):
            batch = [self.entries[key] for key in ids]
            shape = (len(batch), max(entry.length for _, entry in batch))
            physics = np.zeros((*shape, POINT_KINEMATIC_WIDTH), np.float32) if self.physics else None
            drift = np.zeros((*shape, DRIFT_WIDTH), np.float32) if self.drift else None
        for row, (path, entry) in enumerate(batch):
            length = entry.length
            width = 1 + INPUT_WIDTH * (1 + entry.has_originals)
            offset = entry.offset + length * width * FLOAT_BYTES
            with timing.stage('证据缓存读取'), self._open_entry(ids[row], path, offset) as stream:
                features = _read_array(stream, length, POINT_KINEMATIC_WIDTH) if physics is not None else None
                if drift is not None:
                    seconds = _read_array(stream, entry.bins, DRIFT_WIDTH)
                    index = _read_array(stream, length, 1, np.int32)[:, 0]
            with timing.stage('证据补齐与漂移展开'):
                if physics is not None:
                    physics[row, :length] = features
                if drift is not None:
                    drift[row, :length] = seconds[index]
        with timing.stage('证据搬运', gpu=True):
            return self._transfer((physics, drift), device)


def _prepared_chunks(jobs: Iterator[PreparationJob], client: PreparationClient | None) -> Iterator[PreparedChunk]:
    if client is None:
        for job in jobs:
            yield write_preparation(job)
        return
    pending = 0
    try:
        for job in jobs:
            client.requests.put((client.slot, job))
            pending += 1
            if pending == 2:
                chunk = client.replies.get()
                pending -= 1
                if isinstance(chunk, str):
                    raise RuntimeError(chunk)
                yield chunk
        while pending:
            chunk = client.replies.get()
            pending -= 1
            if isinstance(chunk, str):
                raise RuntimeError(chunk)
            yield chunk
    finally:
        # 同一个设备进程还会领取下一专家，先排空本次尚未收到的回复。
        for _ in range(pending):
            client.replies.get()


@contextmanager
def prepare_sequences(sequences: dict[str, pd.DataFrame], originals: pd.DataFrame, stats: dict[str, object],
                      root: Path, group_id: str, logger: logging.Logger, client: PreparationClient | None,
                      *, physics: bool, drift: bool, host_prefetch: bool = False) -> Iterator[PreparedSequences]:
    """在专家生命周期内保存缓存，父进程另持有一次运行的清理边界。"""
    start = time.monotonic()
    with TemporaryDirectory(prefix=f'{group_id}#', dir=root) as scratch:
        cache = PreparedSequences(physics, drift, host_prefetch)
        jobs = _jobs(sequences, originals, stats, Path(scratch), physics, drift)
        size = 0
        pids: set[int] = set()
        logger.info('开始预计算固定输入：组=%s；片段=%d；CPU池=%s；运动学=%s；漂移=%s；微批预取=%s；预取上限MiB=%d；目录=%s',
                    group_id, len(sequences), client is not None, physics, drift, host_prefetch,
                    HOST_PREFETCH_BYTES // 2**20 if host_prefetch else 0, scratch)
        for chunk in _prepared_chunks(jobs, client):
            cache.entries.update((key, (chunk.path, item)) for key, item in chunk.entries.items())
            size += chunk.size_bytes
            pids.add(chunk.pid)
            logger.debug('固定输入预计算：组=%s；块=%s；CPU进程=%d；片段=%d/%d；块耗时=%.2fs；累计MiB=%.1f',
                         group_id, chunk.path.name, chunk.pid, len(cache.entries), len(sequences), chunk.seconds, size / 2**20)
        logger.info('固定输入预计算完成：组=%s；片段=%d；CPU进程=%s；缓存MiB=%.1f；耗时=%.2fs',
                    group_id, len(cache.entries), sorted(pids), size / 2**20, time.monotonic() - start)
        yield cache
    logger.debug('固定输入缓存已清理：组=%s；目录=%s', group_id, scratch)
