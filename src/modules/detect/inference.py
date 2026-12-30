"""inference.py | 2026-11-15 | 硬时空单元的专家路由和评分融合 | Codex."""
from __future__ import annotations

import logging
import json
from functools import cache
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.app.artifacts import hash_file, read_upstream
from src.app.tables import parquet_batch_writer, read_table, table_path
from src.modules.inject.provenance import changed_records
from src.modules.segment.hard_rules import HardSegmentConfig
from src.modules.train.api import _devices, _load_sequences, _load_sequences_from_data
from src.modules.train.flight_context import score_context

from .fusion import NEAREST_ROUTING, POINT_LOGIT_CHANNELS, ChannelThresholds, segment_thresholds
from .point_outputs import PointScores, PointWriter
from .scoring import score_pairs
from .score_cache import cache_path, cached_sequences


def _routing_pairs(targets: pd.DataFrame, groups: pd.DataFrame, cell_groups: pd.DataFrame,
                   rules: HardSegmentConfig, logger: logging.Logger) -> pd.DataFrame:
    """精确匹配优先；按高度层、日内时间和空间范围选择一个最近专家。"""
    if groups.empty:
        raise ValueError('没有已训练的硬时空专家可供评分')
    groups = groups.sort_values('group_id')
    names = groups.group_id.to_numpy(dtype=str)
    heights = groups.height_band.to_numpy(dtype=int)
    day = 86400
    time_widths, grid_widths = rules.time_bucket_widths(), rules.grid_widths()
    time_min = groups.min_time_bucket.to_numpy() * time_widths[heights]
    time_max = np.minimum((groups.max_time_bucket.to_numpy() + 1) * time_widths[heights], day)
    widths = grid_widths[heights]
    lon_min = np.clip(groups.min_longitude_cell.to_numpy() * widths - 180, -180, 180)
    lon_max = np.clip((groups.max_longitude_cell.to_numpy() + 1) * widths - 180, -180, 180)
    lat_min = np.clip(groups.min_latitude_cell.to_numpy() * widths - 90, -90, 90)
    lat_max = np.clip((groups.max_latitude_cell.to_numpy() + 1) * widths - 90, -90, 90)
    mapping = cell_groups.loc[cell_groups.group_id.isin(names)].set_index('cell_key', verify_integrity=True).group_id

    @cache
    def route(cell: str) -> tuple[str, str, float]:
        exact = mapping.get(cell)
        if exact is not None:
            return str(exact), 'hard_exact', 0.
        height, bucket, x, y = (int(part[1:]) for part in cell.split('_'))
        lower = bucket * time_widths[height]
        seconds = (lower + min(lower + time_widths[height], day)) / 2
        lon = np.clip((x + .5) * grid_widths[height] - 180, -180, 180)
        lat = np.clip((y + .5) * grid_widths[height] - 90, -90, 90)
        height_gap = np.abs(heights - height)
        time_gap = np.maximum(0., np.maximum(time_min - seconds, seconds - time_max))
        nearest_lon = np.clip(np.array([lon - 360, lon, lon + 360])[:, None], lon_min, lon_max)
        nearest_lat = np.clip(lat, lat_min, lat_max)
        dlon, dlat = np.radians(nearest_lon - lon), np.radians(nearest_lat - lat)
        haversine = np.sin(dlat / 2)**2 + np.cos(np.radians(lat)) * np.cos(np.radians(nearest_lat)) * np.sin(dlon / 2)**2
        ground_gap = (12_742_000. * np.arcsin(np.sqrt(np.clip(haversine, 0., 1.)))).min(axis=0)
        chosen = int(np.lexsort((names, ground_gap, time_gap, height_gap))[0])
        logger.debug('最近专家路由：基础单元=%s；专家=%s；高度层差=%d；时间差=%.3fs；地面距离=%.3fm',
                     cell, names[chosen], height_gap[chosen], time_gap[chosen], ground_gap[chosen])
        return str(names[chosen]), NEAREST_ROUTING, float(ground_gap[chosen])

    pairs = pd.DataFrame([route(str(cell)) for cell in targets.cell_key],
                         columns=['group_id', 'route_mode', 'distance'])
    pairs.insert(0, 'segment_id', targets.segment_id.astype(str).to_numpy())
    return pairs


def score_partition(trained: Path, split: str, gpus: str,
                    logger: logging.Logger, workers: int = 1, task_size: int = 32,
                    target_data: Path | None = None, *, point_threshold: float | dict[str, float] | None = None,
                    raw_point_logits: bool = False, channel_thresholds: ChannelThresholds | None = None,
                    mask_density_evidence: bool = False, density_gap_mask_seconds: float = 0.,
                    test_inject: Path | None = None, export_forecast_residuals: bool = False
                    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int] | None]:
    """评分训练期验证集或动态测试集；优先按硬单元路由，未命中时选择一个最近专家。"""
    injected = read_upstream(trained, 'inject', expected_module='train')
    grouped = read_upstream(injected, 'group', expected_module='inject')
    segmented = read_upstream(grouped, 'segment', expected_module='group')
    source_data = target_data or injected.parent / 'data'
    train_summary = json.loads((trained.parent / 'summary.json').read_text(encoding='utf-8'))
    oof = train_summary.get('flight_fusion') == 'oof'
    if oof and (point_threshold is not None or raw_point_logits or channel_thresholds is not None
                or export_forecast_residuals or mask_density_evidence or density_gap_mask_seconds):
        raise ValueError('五折航班上下文只输出片段和航班判决，不支持逐点导出或密度消融')
    point_enabled = not oof and bool(train_summary.get('point_loss_weight'))
    parallel_points = point_enabled and train_summary.get('point_architecture') == 'parallel'
    if (mask_density_evidence or density_gap_mask_seconds > 0) and not parallel_points:
        raise ValueError('密度证据消融需要六路并行训练产物')
    spike_enabled = not oof and bool(train_summary.get('spike_loss_weight'))
    channels = POINT_LOGIT_CHANNELS[:2 if spike_enabled else 1] if raw_point_logits and point_enabled else ()
    if spike_enabled and not channels:
        raise ValueError('独立单点头需要使用分组级 logit 联合校准')
    score_channels = channels if parallel_points else ('base_score', *channels)
    if parallel_points:
        logger.debug('使用训练冻结的六路融合评分：分区=%s；片段判警通道=%s', split, score_channels or ('point_score',))
    if channel_thresholds is not None and (not channels or set(channel_thresholds) != set(score_channels)):
        raise ValueError(f'校准通道与训练检查点不一致：阈值通道={list(channel_thresholds)}；逐点通道={channels}')
    export_points = point_threshold is not None or channel_thresholds is not None
    if export_points and (target_data is None or not point_enabled):
        raise ValueError('逐点报警导出需要逐点训练检查点和动态检测片段')
    if export_forecast_residuals and not export_points:
        raise ValueError('导出预测残差需要逐点评分产物')
    columns = ['segment_id', 'flight_id', 'cell_key', 'split', 'segment_label', 'points']
    if export_points:
        columns.append('ordinal')
    metadata = read_table(source_data, 'segments', columns=columns,
                          keep_default_na=False, dtype={'segment_id': 'string', 'flight_id': 'string'})
    targets = metadata.loc[metadata['split'].eq(split)].copy()
    expected_count = len(targets)
    if targets.empty:
        raise ValueError(f'{split} 分区没有片段')
    group_data = grouped.parent / 'data'
    groups = read_table(group_data, 'groups', keep_default_na=False)
    trained_ids = read_table(trained.parent, 'expert_summary', columns=['group_id']).group_id.astype(str)
    groups = groups.loc[groups.group_id.isin(trained_ids)].copy()
    if set(groups.group_id) != set(trained_ids):
        raise ValueError('已训练专家与冻结分组范围不一致')

    def prepare():
        sequences, _ = (_load_sequences_from_data(source_data) if target_data is not None
                        else _load_sequences(segmented, injected, split=split, threads=workers))
        segment_summary = json.loads((segmented.parent / 'summary.json').read_text(encoding='utf-8'))
        rules = HardSegmentConfig.from_summary(segment_summary)
        try:
            cell_groups = read_table(group_data, 'cell_group_map', columns=['cell_key', 'group_id'],
                                     keep_default_na=False, dtype={'cell_key': 'string', 'group_id': 'string'})
        except FileNotFoundError:
            # 旧硬分组产物尚未发布基础单元映射时，保留其 group_id=cell_key 的原有精确路由语义。
            cell_groups = read_table(group_data, 'groups', columns=['cell_key', 'group_id'],
                                     keep_default_na=False, dtype={'cell_key': 'string', 'group_id': 'string'})
        pairs = _routing_pairs(targets, groups, cell_groups, rules, logger)
        return sequences, pairs

    experts = trained_ids.tolist()
    if oof:
        checkpoint = trained.parent / 'flight_context.pt'
        expected_hash = (train_summary.get('oof') or {}).get('sha256')
        if expected_hash and hash_file(checkpoint) != expected_hash:
            raise ValueError(f'航班上下文权重与训练摘要不一致：{checkpoint}')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if sorted(state['groups']) != sorted(experts):
            raise ValueError(f'航班上下文专家与已训练专家不一致：{checkpoint}')
    stage = ('dynamic-' if target_data is not None else 'frozen-') + split
    path = cache_path(stage, (test_inject or injected, grouped, segmented), experts)
    sequences, pairs = cached_sequences(path, targets, experts, prepare, logger)
    if not export_points and not oof:
        targets = targets.drop(columns='points')
    targets = targets.merge(pairs[['segment_id', 'group_id']], on='segment_id', validate='one_to_one')
    counts = pairs.groupby(['group_id', 'route_mode']).size().unstack(fill_value=0)
    logger.info('专家路由：分区=%s；片段=%d；精确=%d；最近=%d；各专家=%s',
                split, len(pairs), int(pairs.route_mode.eq('hard_exact').sum()),
                int(pairs.route_mode.eq(NEAREST_ROUTING).sum()), counts.to_dict('index'))
    writer = point_scores = point_summary = None
    with ExitStack() as output:
        if export_points:
            ledger_source = test_inject if test_inject is not None else injected
            events = read_table(ledger_source.parent / 'data', 'injection_events',
                                columns=['event_id', 'split', 'n_changed_points', 'changed_record_ids_json'])
            positive_ids = pd.Index(changed_records(events.loc[events.split.eq(split)], f'逐点评分 {split}').to_numpy())
            append = output.enter_context(parquet_batch_writer(table_path(target_data.parent, 'point_scores')))
            cutoffs = (pd.DataFrame({channel: segment_thresholds(targets, channel_thresholds[channel])
                                    for channel in channels}) if channel_thresholds is not None
                       else segment_thresholds(targets, point_threshold))
            writer = PointWriter(targets, sequences, positive_ids, cutoffs, append)
        if point_enabled:
            point_scores = PointScores(pairs, {str(key): len(sequences[str(key)]) for key in targets.segment_id},
                                       writer.publish if writer is not None else None, channels=channels,
                                       publish_with_residuals=writer.publish if export_forecast_residuals else None)
        scores = score_pairs(pairs, sequences, trained, _devices(gpus), workers, task_size, logger,
                             point_sink=point_scores.accept if point_scores is not None else None,
                             mask_density_evidence=mask_density_evidence,
                             density_gap_mask_seconds=density_gap_mask_seconds,
                             forecast_sink=point_scores.accept if export_forecast_residuals else None,
                             joint_only=oof)
        if writer is not None:
            point_summary = writer.finish(target_data.parent)
    routed_scores = scores[['segment_id', 'score', 'route_mode'] + (['classifier_score'] if 'classifier_score' in scores else [])].assign(experts=1)
    result = targets.merge(routed_scores, on='segment_id', validate='one_to_one')
    if oof:
        # 等各设备全部回收、同一航班的不同专家片段合齐后，再一次性计算上下文。
        if len(result) != expected_count or len(pairs) != expected_count:
            raise ValueError(f'{split} 上下文缺少完整航班片段，输入={expected_count}，路由={len(pairs)}，评分={len(result)}')
        started = perf_counter()
        result['joint'] = result['score']
        result['score'] = score_context(result[['flight_id', 'group_id', 'points', 'joint']], state)
        logger.info('五折航班上下文评分完成：分区=%s；模型=%s；专家=%d；片段=%d；航班=%d；耗时=%.3fs',
                    split, checkpoint, len(experts), len(result), result.flight_id.nunique(), perf_counter() - started)
    if point_scores is not None:
        result['decoder_score' if parallel_points else 'base_score'] = result['score']
        peaks = point_scores.logit_peaks if channels else point_scores.peaks
        if len(peaks) != len(result) or point_scores.pending or not result.segment_id.isin(peaks).all():
            raise ValueError(f'{split} 逐点评分未覆盖全部路由片段')
        if channels:
            result[list(channels)] = [point_scores.logit_peaks[key] for key in result.segment_id]
        else:
            result['point_score'] = result.segment_id.map(point_scores.peaks)
            result['score'] = result['point_score'] if parallel_points else result[['base_score', 'point_score']].max(axis=1)
    return result, scores, point_summary
