"""api.py | 2026-11-06 | 基于航班级事件的异常注入 | Codex."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, wait
from src.utils.process_pool import InterruptibleProcessPoolExecutor as ProcessPoolExecutor
from contextlib import nullcontext
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.app.arguments import ProjectArgumentParser
from src.app.artifacts import hash_file, read_manifest, read_upstream
from src.app.contracts import ModuleResult, RunContext, ValidationReport
from src.app.tables import table_path, read_table, write_table
from src.utils.strings import PathUtils
from src.modules.preprocess.schema import CANONICAL_COLUMNS
from src.modules.segment.hard_rules import HardSegmentConfig, assign_cells, _flight_segments
from src.modules.split.api import SPLIT_NAMES, TRAJECTORY_KINDS
from src.utils.env import Env
from src.utils.process_pool import configure_worker_threads
from .rust_engine import run_inject

from .corruption import (EVENT_TYPES, CorruptionPlan, apply_corruption_plan, flight_seed, load_protocol,
                         minimum_required_points, prepare_corruption_plan)
from .provenance import (EVENT_COLUMNS, IMPACT_COLUMNS, LABEL_COLUMNS, event_rows, final_labels,
                         impact_rows, normal_record_labels, record_labels, validate_provenance)


OBSERVATION_COLUMNS = CANONICAL_COLUMNS + ('split', 'injection_plan', 'injection_outcome', 'injection_skip_reason')
OUTCOME_COLUMNS = ('flight_id', 'split', 'injection_plan', 'injection_outcome', 'injection_skip_reason')


def build_parser() -> argparse.ArgumentParser:
    """定义单副本合成异常注入所需的持久化输入。"""
    parser = ProjectArgumentParser(
        prog='main.py -m inject',
        description='在冻结干净分组后，按 split 计划和显式协议生成唯一最终观测版本。',
    )
    parser.add_argument('--input', required=True, type=Path, help='group 模块已发布的 manifest.json')
    parser.add_argument('--protocol', type=Path, default=Path('configs/injection_protocol_v3.yaml'),
                        help='注入协议 JSON/YAML，默认 configs/injection_protocol_v3.yaml。可显式指定历史 v2 配置')
    parser.add_argument('--event-types', nargs='+', choices=EVENT_TYPES,
                        default=[kind for kind in EVENT_TYPES if kind != 'motion_transfer'],
                        help='允许注入的异常类型；默认不包含运动片段迁移，按协议权重归一化')
    parser.add_argument('--duckdb-memory-gb', type=int, default=40, help='DuckDB 内存上限（GiB，默认 40）')
    return parser


def _selected_probabilities(weights: dict[str, float], selected: set[str]) -> dict[str, float]:
    """仅保留所选类型的协议权重并归一化，拒绝空选择或无正权重。"""
    if not selected or not selected.issubset(EVENT_TYPES):
        raise ValueError(f'异常类型选择为空或无效：{sorted(selected)}')
    effective = {name: float(weight) if name in selected else 0.0 for name, weight in weights.items()}
    total = sum(effective.values())
    if total <= 0:
        raise ValueError(f'所选异常类型在协议中的权重全部为零：{sorted(selected)}；请调整选择或协议')
    return {name: weight / total for name, weight in effective.items()}


def _training_impulse_counts(directory: Path) -> dict[str, dict[str, int]]:
    """按实际改动账本核对训练单点的分区与点数，汇总字段和幅度。"""
    events = read_table(directory, 'injection_events',
                        columns=('event_id', 'split', 'event_type', 'n_changed_points', 'parameters_json'))
    counts: dict[str, dict[str, int]] = {}
    for row in events.itertuples(index=False):
        parameters = json.loads(row.parameters_json)
        if parameters.get('variant') != 'training_point_impulse':
            continue
        if row.split != 'train' or row.event_type != 'gaussian_point' or row.n_changed_points != 1:
            raise ValueError(f'训练单点突变账本无效：事件={row.event_id}；分区={row.split}；'
                             f'类型={row.event_type}；实际改变点={row.n_changed_points}')
        field_counts = counts.setdefault(parameters['field'], {})
        amplitude = str(parameters['amplitude'])
        field_counts[amplitude] = field_counts.get(amplitude, 0) + 1
    return counts


def _read_inputs(context: RunContext, args: argparse.Namespace) -> tuple[Path, Path, Path, Path, Path, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """读取 group 的完整干净祖先链与显式注入协议。"""
    group_manifest = PathUtils.project_path(context.project_root, args.input).resolve()
    protocol_path = PathUtils.project_path(context.project_root, args.protocol).resolve()
    group_value = read_manifest(group_manifest, expected_module='group')
    segment_manifest = read_upstream(group_manifest, 'segment')
    split_manifest = read_upstream(segment_manifest, 'split')
    preprocess_manifest = read_upstream(split_manifest, 'preprocess')
    if any(read_manifest(path).get('dataset_id') != context.dataset_id
           for path in (group_manifest, segment_manifest, split_manifest, preprocess_manifest)):
        raise ValueError('group 的干净祖先链必须和本次运行的数据集身份一致')
    if not protocol_path.is_file():
        raise FileNotFoundError(f'找不到注入协议：{protocol_path}')
    observations = read_table(preprocess_manifest.parent / 'data', 'observations',
                              dtype={'record_id': 'string', 'flight_id': 'string', 'icao': 'string', 'call': 'string'})
    splits = read_table(split_manifest.parent / 'data', 'splits', dtype={'flight_id': 'string'})
    if tuple(observations.columns) != CANONICAL_COLUMNS or observations.empty:
        raise ValueError('preprocess 规范观测字段不符合约定或为空')
    required_split_columns = {'flight_id', 'split', 'injection_plan', 'injection_eligible', 'injection_skip_reason'}
    if splits.empty or splits['flight_id'].duplicated().any() or not required_split_columns.issubset(splits.columns):
        raise ValueError('split 表为空、航班 ID 重复或缺少注入资格字段')
    source_ids = set(observations['flight_id'])
    if source_ids != set(splits['flight_id']) or observations['flight_id'].isna().any():
        raise ValueError('split 表必须恰好覆盖 preprocess 的全部来源航班')
    if set(splits['split']) != set(SPLIT_NAMES) or set(splits['injection_plan']) - set(TRAJECTORY_KINDS):
        raise ValueError('split 表包含未知分区或注入计划')
    protocol = load_protocol(protocol_path)
    configured_minimum = Env.get_int('injection_minimum_trajectory_points')
    required_minimum = minimum_required_points(protocol)
    if configured_minimum < required_minimum:
        raise ValueError('injection_minimum_trajectory_points 小于协议最长事件及上下文所需点数')
    return (group_manifest, segment_manifest, split_manifest, preprocess_manifest, protocol_path,
            observations, splits, protocol)


def _write_labeled_clean_segments(segment_manifest: Path, labels: pd.DataFrame, data_dir: Path) -> dict[str, int]:
    """保留干净阶段边界及冻结路由 ID，仅以事件逐点标签覆盖 train/val 片段真值。"""
    source = segment_manifest.parent / 'data'
    segments = read_table(source, 'segments', dtype={'segment_id': 'string', 'flight_id': 'string'})
    mapping = read_table(source, 'point_segment_map', dtype={'segment_id': 'string', 'record_id': 'string', 'flight_id': 'string'})
    point_labels = mapping[['segment_id', 'record_id']].merge(labels[['record_id', 'injected_label']], on='record_id',
                                                                how='left', validate='one_to_one')
    if point_labels['injected_label'].isna().any():
        raise ValueError('干净片段映射无法匹配注入逐点标签')
    segment_labels = (point_labels.groupby('segment_id', sort=False)['injected_label'].max()
                      .astype(np.int8).rename('segment_label').reset_index())
    segments = segments.drop(columns=['segment_label']).merge(segment_labels, on='segment_id', how='left', validate='one_to_one')
    if segments['segment_label'].isna().any():
        raise ValueError('注入后训练／验证片段标签不完整')
    write_table(mapping, data_dir, 'point_segment_map')
    write_table(segments, data_dir, 'segments')
    return {'labeled_segments': int(len(segments)), 'anomalous_segments': int(segments['segment_label'].sum())}


def _clean_segment_map(segment_manifest: Path, observations: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """沿用训练/验证片段，为测试航班按冻结规则生成注入前片段。"""
    source = segment_manifest.parent / 'data'
    mapping = read_table(source, 'point_segment_map', dtype={'segment_id': 'string', 'record_id': 'string', 'flight_id': 'string'})
    summary = json.loads((segment_manifest.parent / 'summary.json').read_text(encoding='utf-8'))
    if summary.get('segmenter') != 'hard_grid' or not isinstance(summary.get('hard_rules'), dict):
        raise ValueError('注入需要硬规则分段产物')
    plans = splits.set_index('flight_id')
    test_ids = plans.index[plans['split'].eq('test')]
    test = observations.loc[observations['flight_id'].isin(test_ids)].copy()
    if not test.empty:
        test['split'] = 'test'
        test['injection_plan'] = test['flight_id'].map(plans['injection_plan'])
        config = HardSegmentConfig(**{'min_segment_points': 1, **summary['hard_rules']})
        assigned = assign_cells(test, config, int(summary['time_origin_ns']))
        frames = []
        for _, flight in assigned.groupby('flight_id', sort=False, observed=True):
            _, parts = _flight_segments(flight, config.min_segment_points)
            frames.extend(parts)
        mapping = pd.concat([mapping, *frames], ignore_index=True)
    if mapping['record_id'].duplicated().any() or set(mapping['record_id']) != set(observations['record_id']):
        raise ValueError('注入前片段必须一一覆盖全部观测记录')
    return mapping


def run(context: RunContext, args: argparse.Namespace) -> ModuleResult:
    """追溯上游并调用 Rust 分批注入；测试集按整航班注入。"""
    group_manifest = PathUtils.project_path(context.project_root, args.input).resolve()
    protocol_path = PathUtils.project_path(context.project_root, args.protocol).resolve()
    read_manifest(group_manifest, expected_module='group')
    segment_manifest = read_upstream(group_manifest, 'segment')
    split_manifest = read_upstream(segment_manifest, 'split')
    preprocess_manifest = read_upstream(split_manifest, 'preprocess')
    for manifest in (group_manifest, segment_manifest, split_manifest, preprocess_manifest):
        if read_manifest(manifest).get('dataset_id') != context.dataset_id:
            raise ValueError('注入祖先链的数据集身份不一致')
    protocol = load_protocol(protocol_path)
    maneuver = protocol['true_local_maneuver']
    context.logger.info('注入协议：版本=%s；文件=%s', protocol['schema_version'], protocol_path)
    context.logger.info('分段注入协议：训练／验证片段=%s；测试=每架计划航班单事件', protocol['segment_events'])
    physical_limits = {name: maneuver[name] for name in ('physical_limits', 'test_physical_limits') if name in maneuver}
    if physical_limits:
        context.logger.info('局部机动约束：%s', physical_limits)
    selected = set(args.event_types)
    protocol['event_type_probabilities'] = _selected_probabilities(protocol['event_type_probabilities'], selected)
    context.logger.info('异常类型选择：%s；有效权重=%s', sorted(selected), protocol['event_type_probabilities'])
    impulses = protocol.get('training_point_impulses')
    if impulses is not None:
        enabled = protocol['event_type_probabilities']['gaussian_point'] > 0
        context.logger.info('训练单点突变：启用=%s；分区=train；基类=gaussian_point；配置=%s', enabled, impulses)
    minimum = Env.get_int('injection_minimum_trajectory_points')
    if minimum < minimum_required_points(protocol):
        raise ValueError('injection_minimum_trajectory_points 小于协议事件及上下文所需点数')
    segment_summary = json.loads((segment_manifest.parent / 'summary.json').read_text(encoding='utf-8'))
    if segment_summary.get('time_mode') != 'utc_day':
        raise ValueError('Rust 注入要求 UTC 日内硬分段产物，请重新运行 segment 和 group')
    if context.seed < 0:
        raise ValueError('Rust 注入随机种子必须为非负整数')
    source = preprocess_manifest.parent / 'data'
    config = {'source': str(table_path(source, 'observations')), 'flights': str(table_path(source, 'flights')),
              'precheck_points': str(table_path(source, 'precheck_points')),
              'splits': str(table_path(split_manifest.parent / 'data', 'splits')),
              'segments': str(table_path(segment_manifest.parent / 'data', 'segments')),
              'train_assignments': str(table_path(group_manifest.parent / 'data', 'train_assignments')),
              'validation_assignments': str(table_path(group_manifest.parent / 'data', 'validation_assignments')),
              'protocol': protocol, 'minimum_points': minimum, 'seed': context.seed,
              'workers': context.workers, 'memory_gb': args.duckdb_memory_gb}
    output = context.staging_dir / 'data'
    result = run_inject(config, output, context.logger)
    summary = {**result, 'input_manifest': str(group_manifest), 'segment_manifest': str(segment_manifest),
               'split_manifest': str(split_manifest), 'preprocess_manifest': str(preprocess_manifest),
               'protocol': str(protocol_path), 'protocol_sha256': hash_file(protocol_path),
               'flight_gap_seconds': _flight_gap_seconds(preprocess_manifest),
               'injection_minimum_trajectory_points': minimum,
               'minimum_event_support_points': minimum_required_points(protocol),
               'protocol_schema_version': protocol['schema_version'], 'event_types': sorted(selected),
               'effective_event_type_probabilities': protocol['event_type_probabilities'],
               'segment_events': protocol['segment_events']}
    if physical_limits:
        summary['maneuver_limits'] = physical_limits
    if impulses is not None:
        summary['training_point_impulses'] = impulses
        summary['training_point_impulse_counts'] = _training_impulse_counts(output)
        context.logger.info('训练单点突变实际计数：%s', summary['training_point_impulse_counts'])
    context.logger.info('注入完成：航班=%d，异常航班=%d，异常记录=%d，事件=%d',
                        summary['flights'], summary['abnormal_flights'], summary['anomalous_records'], summary['events'])
    return ModuleResult(summary=summary, dependencies=(group_manifest,))


def _inject_observations(observations: pd.DataFrame, splits: pd.DataFrame, protocol: dict[str, object],
                         root_seed: int, workers: int, *, logger: logging.Logger | None = None,
                         clean_mapping: pd.DataFrame | None = None, minimum_segment_points: int | None = None
                         ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按固定计划构造单副本观测；主进程选供体，工作进程仅处理单条航班。"""
    plan_by_flight = splits.set_index('flight_id')[['split', 'injection_plan', 'injection_eligible', 'injection_skip_reason']]
    if clean_mapping is None and splits['injection_plan'].eq('abnormal').any():
        raise ValueError('片段级注入需要注入前的完整片段映射')
    segment_by_record = clean_mapping.set_index('record_id')['segment_id'] if clean_mapping is not None else pd.Series(dtype='string')
    minimum_segment_points = max(minimum_required_points(protocol), minimum_segment_points or 0)
    source_positions = observations.loc[:, ['record_id']].copy()
    source_positions['_inject_input_position'] = np.arange(len(observations), dtype=np.int64)
    donor_index, flight_positions = _build_flight_indexes(observations, plan_by_flight)
    if logger is not None:
        logger.debug('已建立供体轻量索引：split=%s；航班=%d；不复制完整观测表。',
                     sorted(donor_index), sum(len(rows) for rows in donor_index.values()))
    chunks: list[pd.DataFrame] = []
    labels: list[pd.DataFrame] = []
    all_event_rows: list[dict[str, object]] = []
    all_impacts: list[dict[str, object]] = []
    outcomes: list[dict[str, object]] = []
    passthrough, passthrough_labels, passthrough_outcomes, flights = _prepare_passthrough(
        observations, plan_by_flight, flight_positions,
    )
    chunks.append(passthrough)
    labels.append(passthrough_labels)
    outcomes.extend(passthrough_outcomes)
    if logger is not None:
        logger.debug('批量透传正常／跳过航班：flights=%d；observations=%d；待注入航班=%d。',
                     len(passthrough_outcomes), len(passthrough), len(flights))
    flights_iter = iter(flights)
    pending: dict[object, tuple[pd.DataFrame, str, str, str, int]] = {}
    worker_count = workers
    queue_limit = max(1, worker_count * 2)
    first_submission_logged = False
    completed_injections = 0

    def collect(original: pd.DataFrame, final: pd.DataFrame, events: list[dict[str, object]], *, flight_id: str,
                split: str, planned: str, outcome: str, reason: str, seed: int) -> None:
        _collect_flight_result(chunks, labels, all_event_rows, all_impacts, outcomes, original, final, events,
                               flight_id=flight_id, split=split, planned=planned, outcome=outcome,
                               reason=reason, seed=seed)

    executor_context = (ProcessPoolExecutor(max_workers=worker_count, mp_context=_process_context(),
                                            initializer=configure_worker_threads)
                        if worker_count else nullcontext(None))
    with executor_context as pool:
        if logger is not None:
            logger.debug('注入工作池已就绪：workers=%d；context=%s。', worker_count,
                         _process_context().get_start_method())
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < queue_limit:
                try:
                    flight_id, positions = next(flights_iter)
                except StopIteration:
                    exhausted = True
                    break
                plan = plan_by_flight.loc[flight_id]
                split = str(plan['split'])
                original_group = observations.iloc[positions]
                working = original_group.sort_values('time_ns', kind='stable').reset_index(drop=True)
                original = working.loc[:, CANONICAL_COLUMNS].copy()
                seed = flight_seed(root_seed, flight_id)
                input_frame = original.copy()
                input_frame['split'] = split
                planning_rng = np.random.default_rng(seed)
                segment_ids = input_frame['record_id'].map(segment_by_record)
                if segment_ids.isna().any():
                    raise ValueError(f'航班 {flight_id} 缺少注入前片段映射')
                boundaries = np.r_[0, np.flatnonzero(segment_ids.to_numpy()[1:] != segment_ids.to_numpy()[:-1]) + 1, len(input_frame)]
                available = [name for name in EVENT_TYPES if float(protocol['event_type_probabilities'][name]) > 0]
                remaining = available.copy()
                plans = []
                skipped = []
                for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
                    segment_id = str(segment_ids.iloc[start])
                    if end - start < minimum_segment_points:
                        skipped.append(segment_id)
                        continue
                    if not remaining:
                        remaining = available.copy()
                    has_transfer_donor = _has_indexed_donor(donor_index, split, flight_id, int(protocol['event_length_points'][1]))
                    candidates = [name for name in remaining if name != 'motion_transfer' or has_transfer_donor]
                    if not candidates and not has_transfer_donor:
                        remaining = available.copy()
                        candidates = [name for name in remaining if name != 'motion_transfer']
                    if not candidates:
                        raise ValueError(f'航班 {flight_id} 片段 {segment_id} 的剩余事件类型缺少供体')
                    weights = np.asarray([protocol['event_type_probabilities'][name] for name in candidates], dtype=float)
                    selected = str(planning_rng.choice(candidates, p=weights / weights.sum()))
                    remaining.remove(selected)
                    part = input_frame.iloc[start:end].reset_index(drop=True)
                    event_plan = prepare_corruption_plan(
                        part, protocol, planning_rng,
                        has_donor=lambda length: _has_indexed_donor(donor_index, split, flight_id, length),
                        select_donor=lambda length: _select_indexed_donor(observations, donor_index, split, flight_id, length, planning_rng),
                        event_type=selected,
                    )
                    plans.append((int(start), int(end), segment_id, event_plan))
                if not plans:
                    collect(original, input_frame, [], flight_id=flight_id, split=split, planned='abnormal',
                            outcome='skipped_no_eligible_segments', reason='所有片段点数不足', seed=seed)
                    continue
                if pool is None:
                    raise RuntimeError('存在合格异常航班，但未分配注入工作进程')
                apply_seed = flight_seed(root_seed, f'{flight_id}|apply')
                if logger is not None and not first_submission_logged:
                    logger.debug('首次提交异常航班：flight_id=%s；points=%d；event_type=%s。',
                                 flight_id, len(input_frame), [item[3].event_type for item in plans])
                if logger is not None and skipped:
                    logger.info('航班 %s 跳过点数不足的片段：%s', flight_id, ','.join(skipped))
                future = pool.submit(_apply_segment_tasks, input_frame, plans, protocol, apply_seed)
                if logger is not None and not first_submission_logged:
                    logger.debug('首次异常航班已提交至工作池。')
                    first_submission_logged = True
                pending[future] = original, flight_id, split, 'abnormal', seed
            if not pending:
                continue
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                original, flight_id, split, planned, seed = pending.pop(future)
                try:
                    final, events = future.result()
                except Exception as exc:
                    for queued in pending:
                        queued.cancel()
                    raise RuntimeError(f'航班 {flight_id} 注入失败：{exc}') from exc
                collect(original, final, events, flight_id=flight_id, split=split, planned=planned,
                        outcome='injected', reason='', seed=seed)
                completed_injections += 1
                if logger is not None and (completed_injections % 50 == 0 or completed_injections == len(flights)):
                    logger.debug('异常注入进度：completed=%d/%d；in_flight=%d。',
                                 completed_injections, len(flights), len(pending))
    if logger is not None:
        logger.debug('异常注入任务完成，开始合并观测、标签和事件账本。')
    final_observations = (pd.concat(chunks, ignore_index=True)
                          .merge(source_positions, on='record_id', how='left', validate='one_to_one')
                          .sort_values('_inject_input_position', kind='stable')
                          .drop(columns='_inject_input_position').reset_index(drop=True))
    if logger is not None:
        logger.debug('最终观测合并完成：rows=%d；开始对齐逐点标签。', len(final_observations))
    label_table = pd.concat(labels, ignore_index=True).set_index('record_id').loc[final_observations['record_id']].reset_index()
    event_table = pd.DataFrame(all_event_rows, columns=EVENT_COLUMNS)
    impact_table = pd.DataFrame(all_impacts, columns=IMPACT_COLUMNS)
    outcome_table = pd.DataFrame(outcomes, columns=OUTCOME_COLUMNS)
    validate_provenance(observations, final_observations, label_table, event_table, impact_table)
    return final_observations, label_table, event_table, impact_table, outcome_table


def _process_context() -> mp.context.BaseContext:
    """Windows 使用 spawn；Linux CLI 无活动线程时以 fork 避免逐 worker 重导入大数据栈。"""
    return mp.get_context('spawn' if os.name == 'nt' else 'fork')


def _prepare_passthrough(observations: pd.DataFrame, plan_by_flight: pd.DataFrame,
                         flight_positions: tuple[tuple[str, np.ndarray], ...]
                         ) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]], tuple[tuple[str, np.ndarray], ...]]:
    """一次透传所有不注入航班，仅将合格异常航班留给工作池，避免按正常航班重复生成差异账本。"""
    eligible_abnormal = (plan_by_flight['injection_plan'].eq('abnormal')
                         & plan_by_flight['injection_eligible'].astype(bool))
    injection_ids = frozenset(str(item) for item in plan_by_flight.index[eligible_abnormal])
    passthrough_plan = plan_by_flight.loc[~eligible_abnormal]
    passthrough = observations.loc[~observations['flight_id'].isin(injection_ids), CANONICAL_COLUMNS].copy()
    passthrough['split'] = passthrough['flight_id'].map(passthrough_plan['split'])
    passthrough['injection_plan'] = passthrough['flight_id'].map(passthrough_plan['injection_plan'])
    passthrough['injection_outcome'] = np.where(
        passthrough['injection_plan'].eq('abnormal'), 'skipped_points_below_minimum', 'normal_planned',
    )
    passthrough['injection_skip_reason'] = (
        passthrough['flight_id'].map(passthrough_plan['injection_skip_reason']).astype('string').fillna('')
    )
    if passthrough[['split', 'injection_plan']].isna().any().any() or passthrough['injected_label'].ne(0).any():
        raise ValueError('批量透传航班的 split、计划或正常标签不完整')
    outcomes = [
        {
            'flight_id': str(flight_id), 'split': str(row['split']), 'injection_plan': str(row['injection_plan']),
            'injection_outcome': 'skipped_points_below_minimum' if row['injection_plan'] == 'abnormal' else 'normal_planned',
            'injection_skip_reason': '' if pd.isna(row['injection_skip_reason']) else str(row['injection_skip_reason']),
        }
        for flight_id, row in passthrough_plan.iterrows()
    ]
    to_inject = tuple((flight_id, positions) for flight_id, positions in flight_positions if flight_id in injection_ids)
    return passthrough, normal_record_labels(passthrough), outcomes, to_inject


def _build_flight_indexes(source: pd.DataFrame, plan_by_flight: pd.DataFrame
                          ) -> tuple[dict[str, tuple[tuple[str, np.ndarray], ...]], tuple[tuple[str, np.ndarray], ...]]:
    """一次扫描轻量时间视图，同时建立供体及目标航班位置索引，避免第二次全表 groupby。"""
    candidates: dict[str, list[tuple[str, np.ndarray]]] = {}
    flight_positions: list[tuple[str, np.ndarray]] = []
    times = source.loc[:, ['flight_id', 'time_ns']].copy()
    times['_position'] = np.arange(len(source), dtype=np.int64)
    for flight_id, group in times.groupby('flight_id', sort=False, observed=True):
        identity = str(flight_id)
        positions = group['_position'].to_numpy(dtype=np.int64, copy=True)
        order = np.argsort(group['time_ns'].to_numpy(dtype=np.int64), kind='stable')
        ordered_positions = positions[order]
        split = str(plan_by_flight.loc[identity, 'split'])
        candidates.setdefault(split, []).append((identity, ordered_positions))
        flight_positions.append((identity, positions))
    return {split: tuple(rows) for split, rows in candidates.items()}, tuple(flight_positions)


def _has_indexed_donor(donor_index: dict[str, tuple[tuple[str, np.ndarray], ...]], split: str,
                      target_flight_id: str, length: int) -> bool:
    """判断同分区中是否存在长度足够且异源的连续供体。"""
    return any(flight_id != target_flight_id and len(positions) >= length
               for flight_id, positions in donor_index.get(split, ()))


def _select_indexed_donor(source: pd.DataFrame, donor_index: dict[str, tuple[tuple[str, np.ndarray], ...]],
                          split: str, target_flight_id: str, length: int,
                          rng: np.random.Generator) -> dict[str, object]:
    """主进程按轻量索引选择供体，仅把一个短窗口传给相应工作进程。"""
    candidates = [(flight_id, positions) for flight_id, positions in donor_index.get(split, ())
                  if flight_id != target_flight_id and len(positions) >= length]
    if not candidates:
        raise ValueError('不存在同分区且足够长的异源真实运动供体')
    flight_id, positions = candidates[int(rng.integers(len(candidates)))]
    start = int(rng.integers(0, len(positions) - length + 1))
    chosen = positions[start:start + length]
    rows = source.iloc[chosen].loc[:, CANONICAL_COLUMNS].copy().reset_index(drop=True)
    return {
        'flight_id': flight_id, 'start_index': start, 'end_index_exclusive': start + length,
        'start_record_id': str(rows['record_id'].iloc[0]),
        'end_record_id_exclusive': str(source.iloc[positions[start + length]]['record_id']) if start + length < len(positions) else None,
        'rows': rows,
    }


def _apply_corruption_task(frame: pd.DataFrame, plan: CorruptionPlan, protocol: dict[str, object],
                           seed: int) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """工作进程仅修改一条目标航班，不读取共享文件或全局供体库。"""
    final, events = apply_corruption_plan(frame, plan, protocol, np.random.default_rng(seed))
    return final.loc[:, CANONICAL_COLUMNS].copy(), events


def _apply_segment_tasks(frame: pd.DataFrame, plans: list, protocol: dict[str, object], seed: int
                         ) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """在单航班工作进程中分别注入各片段，并将位置还原为航班内索引。"""
    result = frame.copy()
    events = []
    rng = np.random.default_rng(seed)
    for start, end, segment_id, plan in plans:
        part, generated = apply_corruption_plan(result.iloc[start:end].reset_index(drop=True), plan, protocol, rng)
        for column in CANONICAL_COLUMNS:
            result.loc[result.index[start:end], column] = part[column].to_numpy()
        for event in generated:
            event['planned_positions'] = event['planned_positions'] + start
            event['changed_positions'] = event['changed_positions'] + start
            event['changed_fields_by_position'] = {position + start: fields for position, fields in event['changed_fields_by_position'].items()}
            event['support_scope'] = 'segment'
            event['segment_id'] = segment_id
            events.append(event)
    return result.loc[:, CANONICAL_COLUMNS].copy(), events


def _collect_flight_result(chunks: list[pd.DataFrame], labels: list[pd.DataFrame],
                           all_event_rows: list[dict[str, object]], all_impacts: list[dict[str, object]],
                           outcomes: list[dict[str, object]], original: pd.DataFrame, final: pd.DataFrame,
                           events: list[dict[str, object]], *, flight_id: str, split: str, planned: str,
                           outcome: str, reason: str, seed: int) -> None:
    """在主进程统一生成标签和账本，保持单写者及稳定产物顺序。"""
    final = final.loc[:, CANONICAL_COLUMNS].copy()
    labels_by_position = final_labels(original, final) if events else np.zeros(len(final), dtype=np.int8)
    final['injected_label'] = labels_by_position
    final['split'] = split
    final['injection_plan'] = planned
    final['injection_outcome'] = outcome
    final['injection_skip_reason'] = reason
    if events:
        all_event_rows.extend(event_rows(events, final, flight_id=flight_id, split=split, seed=seed))
        all_impacts.extend(impact_rows(events, flight_id=flight_id, flight_points=len(final)))
    chunks.append(final)
    labels.append(record_labels(original, final, events, labels=labels_by_position) if events else normal_record_labels(final))
    outcomes.append({'flight_id': flight_id, 'split': split, 'injection_plan': planned,
                     'injection_outcome': outcome, 'injection_skip_reason': reason})


def _flight_gap_seconds(input_manifest: Path) -> float:
    """从 preprocess 摘要复制航班断开阈值，供后续 segment 无歧义继承。"""
    summary = json.loads((input_manifest.parent / 'summary.json').read_text(encoding='utf-8'))
    if not isinstance(summary, dict):
        raise ValueError('preprocess 摘要格式无效')
    value = float(summary.get('flight_gap_seconds'))
    if not np.isfinite(value) or value <= 0:
        raise ValueError('preprocess 摘要中的 flight_gap_seconds 无效')
    return value


def validate_outputs(context: RunContext, args: argparse.Namespace, result: ModuleResult) -> ValidationReport:
    """读取 Rust 的产物验收摘要并确保所有正式表已生成。"""
    data = context.staging_dir / 'data'
    summary = json.loads((data / 'rust_summary.json').read_text(encoding='utf-8'))
    tables = ('observations', 'patches', 'record_labels', 'injection_events', 'injection_impacts',
              'injection_outcomes', 'segments', 'segment_injection_outcomes')
    if summary.get('checks_passed') is not True or any(not (data / (name + '.parquet')).is_file() for name in tables):
        raise ValueError('Rust 注入产物缺失或验收未通过')
    if any(summary.get(key) != result.summary.get(key) for key in ('observations', 'anomalous_records', 'events')):
        raise ValueError('Rust 注入摘要与模块结果不一致')
    expert_root = data / 'experts'
    expert_dirs = list(expert_root.glob('group_id=*')) if expert_root.is_dir() else []
    if not expert_dirs or len(expert_dirs) != summary.get('expert_files'):
        raise ValueError(f'专家数据目录数量与摘要不一致：实际={len(expert_dirs)}；摘要={summary.get("expert_files")}')
    for directory in expert_dirs:
        if not directory.is_dir() or len(list(directory.glob('*.parquet'))) != 1:
            raise ValueError(f'专家数据目录必须包含一个 Parquet 文件：{directory}')
    return ValidationReport(checks={'observations': summary['observations'], 'flights': summary['flights'],
                                    'anomalous_records': summary['anomalous_records'], 'events': summary['events'],
                                    'expert_files': len(expert_dirs), 'expert_points': summary['expert_points'],
                                    'single_final_variant_per_flight': True,
                                    'labels_verified_against_physical_difference': True,
                                    'event_boundaries_and_donors_verified': True})
