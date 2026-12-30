"""parallel.py | 2026-11-09 | 每设备常驻进程从公共专家池取任务 | Codex."""
from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future, as_completed
from contextlib import ExitStack
from src.utils.process_pool import InterruptibleProcessPoolExecutor as ProcessPoolExecutor, configure_worker_threads
from dataclasses import dataclass
import argparse
import logging
from src.utils.logging_utils import worker_logger
import multiprocessing as mp
from multiprocessing.queues import Queue
import os
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory
import time
import pandas as pd
from pyarrow.parquet import read_schema
import torch
from src.app.artifacts import read_upstream
from src.app.tables import read_table, table_path
from src.modules.inject.provenance import LEDGER_FIELDS, changed_records
from .data import load_group_sequences, read_original_fields
from .flight_context import FOLD_COUNT
from .oof import score_held_out, task_name
from .prepared_sequences import PreparationClient, PreparedChunk, prepare_sequences, write_preparation
from .progress import ProgressListener
from .segment_decoder import SEGMENT_DECODER
from .segment_decoder_training import fit_step_scale, train_segment_decoder


@dataclass
class WorkerState:
    """在子进程保存数据谱系和设备；新版观测按专家加载。"""
    device: torch.device
    assignments: pd.DataFrame
    validation: pd.DataFrame
    references: pd.DataFrame
    sequences: dict[str, pd.DataFrame] | None
    experts: Path
    segment_metadata: pd.DataFrame
    threads: int
    memory_gb: int
    original_observations: Path | None
    events: pd.DataFrame | None
    args: argparse.Namespace
    seed: int
    output: Path
    logger: logging.Logger
    trusted_normal_flights: set[str]
    screen_artifact_ids: set[str]
    cache_root: Path | None
    preparation: PreparationClient | None
    folds: pd.Series | None = None


_state: WorkerState | None = None


def apply_screen_artifact_policy(train: pd.DataFrame, sequences: dict[str, pd.DataFrame],
                                 flagged: pd.Series, artifact_ids: set[str], group_id: str) -> int:
    """只把完全由系统伪影点构成的初筛片段改为正常训练目标。"""
    artifact_only = 0
    for segment_id in flagged:
        frame = sequences[str(segment_id)]
        if not frame.precheck_label.eq(1).any():
            raise ValueError(f'初筛异常片段缺少原始标记点：专家={group_id}；片段={segment_id}')
        frame['precheck_artifact'] = frame.record_id.astype(str).isin(artifact_ids)
        if (frame.precheck_artifact & ~frame.precheck_label.eq(1)).any():
            raise ValueError(f'初筛伪影点未被原始初筛标记：专家={group_id}；片段={segment_id}')
        retained = frame.precheck_label.eq(1) & ~frame.precheck_artifact
        frame.attrs['precheck_segment'] = bool(retained.any())
        if not retained.any():
            train.loc[train.segment_id.eq(segment_id), 'segment_label'] = 0
            artifact_only += 1
    return artifact_only


def initialize_worker(binding: tuple[str, int], logs: object, group_manifest: Path, segment_manifest: Path, inject_manifest: Path,
                      args: argparse.Namespace, seed: int, output: Path, threads: int, memory_gb: int, level: int,
                      cache_root: Path | None, requests: Queue | None, replies: list[Queue],
                      host_prefetch: bool, folds: pd.Series | None = None) -> None:
    """spawn 后绑定独占 GPU，限制 CPU 线程并把日志交回主进程。"""
    from .api import _load_sequences, _with_injected_labels
    global _state
    from src.utils.precision import validate_precision
    device_name, slot = binding
    device = torch.device(device_name)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    validate_precision(args.precision, device)
    torch.set_num_threads(threads)
    args.host_prefetch = host_prefetch and device.type == 'cuda'
    logger = worker_logger('cafad.train.worker', logs, level)
    data = group_manifest.parent / 'data'
    assignments = read_table(data, 'train_assignments', keep_default_na=False)
    validation = read_table(data, 'validation_assignments', keep_default_na=False)
    references = read_table(data, 'references', keep_default_na=False)
    injected_segments = read_table(inject_manifest.parent / 'data', 'segments', keep_default_na=False)
    assignments = _with_injected_labels(assignments, injected_segments)
    validation = _with_injected_labels(validation, injected_segments)
    experts = inject_manifest.parent / 'data' / 'experts'
    sequences = None
    original_observations = events = None
    trusted_normal_flights: set[str] = set()
    screen_artifact_ids: set[str] = set()
    if experts.is_dir():
        reference_mask = injected_segments.injection_plan.eq('normal') & injected_segments.segment_label.eq(0)
        if args.method == SEGMENT_DECODER:
            reference_mask &= injected_segments.points.ge(2)
            split_manifest = read_upstream(segment_manifest, 'split', expected_module='segment')
            splits = read_table(split_manifest.parent / 'data', 'splits')
            # 继承标签时按整条训练轨迹的实际标签选参考，排除含标疑点的航班。
            observed_normal = splits.split.eq('train') & splits.injection_plan.eq('observed') & splits.flight_label.eq(0)
            observed_ids = splits.loc[observed_normal, 'flight_id']
            reference_mask |= (injected_segments.flight_id.isin(observed_ids)
                               & injected_segments.segment_label.eq(0) & injected_segments.points.ge(2))
            logger.info('参考筛选：继承标签的正常训练航班=%d，初筛前参考片段=%d', len(observed_ids), reference_mask.sum())
            if 'precheck_abnormal' in splits:
                suspect_flights = splits.loc[splits.precheck_abnormal.astype(bool), 'flight_id']
                reference_mask &= ~injected_segments.flight_id.isin(suspect_flights)
        clean = injected_segments.loc[reference_mask, ['segment_id', 'ordinal']]
        references = (assignments.merge(clean, on='segment_id', validate='one_to_one')
                      .sort_values(['group_id', 'flight_id', 'ordinal', 'segment_id'], kind='stable')
                      .drop_duplicates(['group_id', 'flight_id']))
        if args.method == SEGMENT_DECODER:
            preprocess_data = read_upstream(split_manifest, 'preprocess').parent / 'data'
            original_observations = table_path(preprocess_data, 'observations')
            if args.screen_artifact_policy == 'exclude':
                points_path = table_path(preprocess_data, 'precheck_points')
                if points_path.is_file() and 'artifact' in read_schema(points_path).names:
                    artifacts = read_table(preprocess_data, 'precheck_points', columns=['record_id', 'artifact'])
                    screen_artifact_ids = set(artifacts.loc[artifacts.artifact, 'record_id'].astype(str))
                    logger.info('初筛系统伪影训练排除：点=%d；来源=%s', len(screen_artifact_ids), points_path)
                else:
                    logger.debug('沿用旧初筛监督：缺少伪影字段；来源=%s', points_path)
            events = read_table(inject_manifest.parent / 'data', 'injection_events', columns=(*LEDGER_FIELDS, 'segment_id'))
            events = events.loc[events.split.eq('train')]
            if args.spike_loss_weight > 0 or (args.point_loss_weight > 0 and args.point_architecture == 'parallel'):
                trusted = splits.loc[(splits.split.eq('train') & splits.injection_plan.eq('normal')) | observed_normal]
                if 'precheck_abnormal' in trusted:
                    trusted = trusted.loc[~trusted.precheck_abnormal.astype(bool)]
                trusted_normal_flights = set(trusted.flight_id.astype(str)) - set(events.flight_id.astype(str))
    else:
        sequences, _ = _load_sequences(segment_manifest, inject_manifest)
        needed = set(assignments.segment_id) | set(validation.segment_id) | set(references.segment_id)
        sequences = {key: value for key, value in sequences.items() if key in needed}
    preparation = PreparationClient(slot, requests, replies[slot]) if requests is not None else None
    _state = WorkerState(device, assignments, validation, references, sequences, experts, injected_segments,
                         threads, memory_gb, original_observations, events, args, seed, output, logger,
                         trusted_normal_flights, screen_artifact_ids, cache_root, preparation, folds)
    logger.info('训练工作进程就绪：pid=%d；device=%s；CPU线程=%d', os.getpid(), device, threads)


def _run_segment_decoder(state: WorkerState, group_id: str, expert_id: int, seed: int,
                         fold: int | None = None) -> dict[str, object]:
    """从当前专家取训练片段，只回读这一组实际改动点的原值。"""
    from .api import _stats
    if state.events is None or state.original_observations is None:
        raise RuntimeError('整段 Decoder 工作进程缺少注入账本或原始观测谱系')
    training = state.assignments.loc[state.assignments.group_id.eq(group_id)]
    supported_mask = state.segment_metadata.points.ge(2)
    if not (state.args.classification_weight > 0 or state.args.point_loss_weight > 0):
        supported_mask &= state.segment_metadata.precheck_segment.eq(0)
    supported = state.segment_metadata.loc[supported_mask, 'segment_id']
    train = training.loc[training.segment_id.isin(supported)].copy()
    task = task_name(group_id, fold)
    output = state.output / group_id
    held = None
    if fold is not None:
        if state.folds is None:
            raise ValueError(f'任务 {task} 缺少航班折号')
        ids = train.flight_id.map(state.folds)
        if ids.isna().any() or not ids.eq(fold).any() or ids.eq(fold).all():
            raise ValueError(f'专家 {task} 分折缺失或无训练/留出片段，折分布={ids.value_counts(dropna=False).to_dict()}')
        held = train.loc[ids.eq(fold)].copy()
        output = state.output.parent / 'oof' / f'fold{fold}' / group_id
    flagged = state.segment_metadata.loc[state.segment_metadata.precheck_segment.eq(1)
                                         & state.segment_metadata.segment_id.isin(train.segment_id), 'segment_id']
    sequences = load_group_sequences(state.experts, state.segment_metadata, set(train.segment_id),
                                     state.threads, state.memory_gb, state.logger, group_id,
                                     include_precheck=not flagged.empty)
    artifact_only = apply_screen_artifact_policy(train, sequences, flagged, state.screen_artifact_ids, group_id)
    events = state.events.loc[state.events.segment_id.isin(train.segment_id)]
    naturally_labeled = events.event_type.eq('observed_repair_state')
    for segment_id in events.loc[naturally_labeled, 'segment_id'].unique():
        sequences[str(segment_id)].attrs['observed_point_labels'] = True
    events = events.loc[~naturally_labeled]
    if state.args.segment_evidence:
        if not naturally_labeled.any() or not events.empty:
            raise ValueError(f'整段证据仅支持继承修复标签且无合成注入的分组：{group_id}')
        mode = (f'滑窗分类，窗口{state.args.v2_width}点，步长{state.args.v2_stride}，尾窗右对齐，窗内任一标疑为正，段内平均BCE，推理取最大值'
                if state.args.window_classifier else '整段分类')
        state.logger.info('专家=%s；%s；读取有效点注意力汇总与峰值；窗口变体=%s', task, mode, state.args.ablation)
    changes = changed_records(events, f'整段 Decoder 训练组={group_id}')
    state.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='originals_', dir=state.output) as scratch:
        originals = read_original_fields(state.original_observations, pd.Index(changes.to_numpy()),
                                         state.threads, state.memory_gb, Path(scratch))
    observed = pd.DataFrame({'segment_id': events.segment_id.loc[changes.index].to_numpy(), 'record_id': changes.to_numpy()})
    for segment_id, items in observed.groupby('segment_id', sort=False):
        frame = sequences[str(segment_id)]
        if not items.record_id.isin(frame.record_id).all():
            raise ValueError(f'专家 {group_id} 的实际改动点与片段错位：片段={segment_id}')
    # 折内参考、运动尺度、归一化和梯度都只依赖本折训练航班。留出序列稍后按同一尺度变换。
    if held is not None:
        train = train.loc[~train.flight_id.isin(held.flight_id)].copy()
        state.logger.info('折内训练 %s，训练片段=%d，留出片段=%d，留出航班=%d',
                          task, len(train), len(held), held.flight_id.nunique())
    references = state.references.loc[state.references.group_id.eq(group_id), 'segment_id']
    reference_ids = references.loc[references.isin(train.segment_id)].astype(str).tolist()
    if not reference_ids:
        raise ValueError(f'专家 {task} 没有至少两点的正常参考片段')
    stats = _stats(reference_ids, sequences)
    stats['altitude_input_policy'] = state.args.altitude_input_policy
    stats['step_scale'] = fit_step_scale([sequences[item] for item in reference_ids], stats)
    first_only = sum(set(items.record_id) == {sequences[str(key)].record_id.iloc[0]}
                     for key, items in observed.groupby('segment_id', sort=False))
    state.logger.info('整段 Decoder 数据就绪：专家=%s；片段=%d；已排除=%d；参考=%d；初筛异常片段=%d；仅系统伪影片段=%d；注入事件=%d；实际修改点=%d；仅改首点片段=%d',
                      group_id, len(train), len(training) - len(train), len(reference_ids), len(flagged), artifact_only,
                      len(events), len(changes), first_only)
    if state.args.point_loss_weight > 0 and state.args.point_architecture == 'parallel':
        trusted = train.loc[train.segment_label.eq(0) & train.flight_id.astype(str).isin(state.trusted_normal_flights)]
        if trusted.empty:
            raise ValueError(f'逐点融合没有可信正常训练片段，无法拟合分数中心和尺度：专家={task}')
        if state.args.normal_rank_weight and not naturally_labeled.any():
            raise ValueError(f'正常航班排序需要继承标疑标签：专家={group_id}')
        for key, flight in zip(trusted.segment_id, trusted.flight_id, strict=True):
            sequences[str(key)].attrs.update(trusted_normal=True, normal_flight=str(flight))
        state.logger.debug('逐点融合正常样本：专家=%s；片段=%d；航班=%d', task, len(trusted), trusted.flight_id.nunique())
    spike = None
    if state.args.spike_loss_weight > 0:
        from .spike_training import SpikeTraining

        gaussian = events.loc[events.event_type.eq('gaussian_point')]
        positives = changed_records(gaussian, f'单点高斯训练组={group_id}')
        if not gaussian.n_changed_points.eq(1).all() or gaussian.segment_id.duplicated().any():
            raise ValueError(f'每个片段至多一个实际改单点的高斯事件：专家={group_id}')
        positions = {}
        for event_index, record_id in positives.items():
            segment_id = str(gaussian.at[event_index, 'segment_id'])
            positions[segment_id] = int(pd.Index(sequences[segment_id].record_id).get_loc(record_id))
        negatives = train.loc[train.segment_label.eq(0) & train.flight_id.astype(str).isin(state.trusted_normal_flights)]
        flight_codes = {key: code for code, key in enumerate(sorted(negatives.flight_id.unique()))}
        spike = SpikeTraining(positions, dict(zip(negatives.segment_id.astype(str), negatives.flight_id.map(flight_codes))),
                              float(stats['std'][2]), state.args.pair_margin, state.args.hard_negative_weight > 0)
        level = state.logger.info if positions and len(negatives) else state.logger.warning
        level('独立单点头训练样本：专家=%s；高斯实际点=%d；可信正常片段=%d；可信正常航班=%d；排序权重=%g',
              group_id, len(positions), len(negatives), len(flight_codes), state.args.hard_negative_weight)
    if state.cache_root is None:
        raise RuntimeError('整段 Decoder 工作进程缺少固定输入缓存目录')
    point_enabled = state.args.point_loss_weight > 0
    weak_segments = set(events.loc[~events.event_type.eq('true_local_maneuver'), 'segment_id'].astype(str))
    # Dual 的 Mixer 只消费逐点运动学特征，折内缓存独立，不读取全量模型生成的张量。
    with prepare_sequences(sequences, originals, stats, state.cache_root, task, state.logger, state.preparation,
                           physics=point_enabled, drift=False,
                           host_prefetch=state.args.host_prefetch) as prepared:
        training_frames = sequences if held is None else {key: sequences[key] for key in train.segment_id}
        summary = train_segment_decoder(group_id, expert_id, train, training_frames, originals, stats, state.args,
                                        seed, output, state.logger, state.device, spike, prepared, weak_segments,
                                        progress_id=task)
        if held is not None:
            held['points'] = [len(sequences[key]) for key in held.segment_id]
            score_held_out(output, held, prepared, stats, state.device, state.logger)
            summary.update(fold=fold, held_targets=len(held), reference_count=len(reference_ids), seed=seed)
    summary['screen_artifact_only_targets'] = artifact_only
    return summary


def train_task(group_id: str, expert_id: int, fold: int | None = None) -> dict[str, object]:
    """空闲进程领取一个专家，独立初始化随机状态与模型。"""
    from .api import _train_expert, _seed
    import random
    import numpy as np
    state = _state
    if state is None:
        raise RuntimeError('训练工作进程未初始化')
    seed = _seed(state.seed, group_id) % (2 ** 32)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    task = task_name(group_id, fold)
    state.logger.info('领取专家任务：pid=%d；device=%s；group=%s；seed=%d', os.getpid(), state.device, task, seed)
    try:
        if state.args.method == SEGMENT_DECODER:
            if fold is None:
                return _run_segment_decoder(state, group_id, expert_id, seed)
            return _run_segment_decoder(state, group_id, expert_id, seed, fold)
        sequences = state.sequences
        if sequences is None:
            train, val, references = (table.loc[table.group_id.eq(group_id)]
                                      for table in (state.assignments, state.validation, state.references))
            if references.empty:
                raise ValueError(f'专家 {group_id} 没有可用于正常记忆的未注入训练片段')
            needed = set(train.segment_id) | set(val.segment_id) | set(references.segment_id)
            sequences = load_group_sequences(state.experts, state.segment_metadata, needed, state.threads,
                                             state.memory_gb, state.logger, group_id)
        return _train_expert(group_id, expert_id, state.assignments, state.validation, state.references,
                             sequences, state.args, state.seed, state.output / group_id, state.logger, state.device)
    except Exception as exc:
        record = state.logger.makeRecord(state.logger.name, logging.ERROR, __file__, 0, '专家训练失败', (), None,
                    extra={'training_progress': {'group_id': task, 'state': 'failed', 'error': str(exc)}})
        state.logger.handle(record)
        state.logger.exception('专家任务失败，继续其他组：组=%s；设备=%s', task, state.device)
        return {'group_id': task, 'expert_id': expert_id, 'error': str(exc)}


def _initialize_preparation() -> None:
    configure_worker_threads()
    torch.set_num_threads(1)


def _wait_with_preparation(pending: set[Future], executor: ProcessPoolExecutor | None,
                           requests: Queue | None, replies: list[Queue], workers: int,
                           logger: logging.Logger) -> Iterator[Future]:
    """转交预计算请求，每完成一个专家就交回调度方补位或回收该卡。"""
    preparation: dict[Future[PreparedChunk], tuple[int, Path]] = {}
    while pending:
        if executor is None or requests is None:
            yield next(as_completed(tuple(pending)))
            continue
        while len(preparation) < workers:
            try:
                slot, job = requests.get(timeout=.05)
            except Empty:
                break
            preparation[executor.submit(write_preparation, job)] = (slot, job.path)
        done = [future for future in pending | preparation.keys() if future.done()]
        if not done and len(preparation) == workers:
            # 只查询单个 Future，避免中断发生于多个 Future 锁的批量获取过程中。
            time.sleep(.02)
        for future in done:
            if future in preparation:
                slot, path = preparation.pop(future)
                try:
                    chunk = future.result()
                except Exception as exc:
                    logger.exception('预计算分块失败：槽位=%d；缓存块=%s', slot, path)
                    replies[slot].put(f'预计算分块失败：缓存块={path}；{exc}')
                else:
                    replies[slot].put(chunk)
            else:
                yield future


def train_pool(tasks: list[tuple[str, int]], devices: list[torch.device], group_manifest: Path, segment_manifest: Path,
               inject_manifest: Path,
               args: argparse.Namespace, seed: int, output: Path, logger: logging.Logger, workers: int,
               cache_prefix: Path | None = None, *, folds: pd.Series | None = None,
               selected_fold: int | None = None) -> list[dict[str, object]]:
    """无折表时仅训练全量专家，有折表时可由外部队列单独领取某一折。"""
    context = mp.get_context('spawn')
    # 任务已按专家成本降序。同一专家的各折可独立领取，不设逐折屏障。
    variants: list[int | None] = [None]
    if folds is not None and selected_fold is not None:
        if selected_fold not in range(FOLD_COUNT):
            raise ValueError(f'指定的折号应在 [0, {FOLD_COUNT}) 内，收到 {selected_fold}')
        variants = [selected_fold]
    elif folds is not None:
        variants = list(range(FOLD_COUNT))
        if not args.expert_shards:
            variants.insert(0, None)
    jobs = [(group, expert, fold) for group, expert in tasks for fold in variants]
    count = min(len(devices), len(jobs), workers)
    if count < 1 or args.duckdb_memory_gb < count:
        raise ValueError(f'训练专家进程数或 DuckDB 总内存预算不足：进程={count}；内存={args.duckdb_memory_gb} GiB')
    # 每个 CUDA 专家至多一个 I/O 预取线程，共享同一资源预算。
    prefetch_count = (count if cache_prefix is not None and workers >= 2 * count
                      and any(device.type == 'cuda' for device in devices[:count]) else 0)
    preparation_count = min(2 * count, workers - count - prefetch_count) if cache_prefix is not None else 0
    threads = max(1, (workers - preparation_count - prefetch_count) // count)
    logger.info('训练进程配额：专家进程=%d；预计算进程=%d；专家CPU线程=%d；预取线程预留=%d；预算=%d',
                count, preparation_count, threads, prefetch_count, workers)
    logs = context.Queue()
    requests = context.Queue() if preparation_count else None
    replies = [context.Queue() for _ in range(count)] if preparation_count else []
    names = [(task_name(group, fold), expert) for group, expert, fold in jobs]
    listener = ProgressListener(logs, output.parent / 'training_progress.json', names, args.epochs, logger.handlers)
    listener.start()
    try:
        with ExitStack() as stack:
            cache_root = None
            if cache_prefix is not None:
                cache_prefix.parent.mkdir(parents=True, exist_ok=True)
                cache_root = Path(stack.enter_context(TemporaryDirectory(prefix=f'{cache_prefix.name}#', dir=cache_prefix.parent)))
            cpu_pool = (stack.enter_context(ProcessPoolExecutor(max_workers=preparation_count, mp_context=context,
                                                               initializer=_initialize_preparation))
                        if preparation_count else None)
            # 每卡独立管理生命周期，已无候选任务时立即回收刚空闲的设备。
            remaining = iter(jobs)
            active = {}
            results = []
            for slot, device in enumerate(devices[:count]):
                lifetime = stack.enter_context(ExitStack())
                pool = lifetime.enter_context(ProcessPoolExecutor(
                    max_workers=1, mp_context=context, initializer=initialize_worker,
                    initargs=((str(device), slot), logs, group_manifest, segment_manifest, inject_manifest,
                              args, seed, output, threads, args.duckdb_memory_gb // count, logger.level,
                              cache_root, requests, replies, bool(prefetch_count), folds),
                ))
                active[pool.submit(train_task, *next(remaining))] = (device, pool, lifetime)
            pending = set(active)
            for future in _wait_with_preparation(pending, cpu_pool, requests, replies, preparation_count, logger):
                pending.remove(future)
                device, pool, lifetime = active.pop(future)
                results.append(future.result())
                task = next(remaining, None)
                if task is None:
                    lifetime.close()
                    logger.info('无待派专家，训练进程已退出：设备=%s；剩余设备进程=%d', device, len(active))
                else:
                    successor = pool.submit(train_task, *task)
                    active[successor] = (device, pool, lifetime)
                    pending.add(successor)
            return results
    finally:
        listener.stop()
        listener.flush()
        logs.close()
        if requests is not None:
            for queue in [requests, *replies]:
                queue.cancel_join_thread()
                queue.close()
