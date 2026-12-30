"""api.py | 2026-11-09 | 消费校准清单，冻结阈值检测指定分区 | Codex."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
from src.app.arguments import ProjectArgumentParser
from src.app.artifacts import read_manifest, read_upstream
from src.app.contracts import RunContext, ModuleResult, ValidationReport
from src.app.tables import read_table, table_path, write_table
from .inference import score_partition
from .fusion import NEAREST_ROUTING, make_predictions, joint_scores
from .segmentation import segment_test
from .score_cache import cache_path, cached_segmentation
from src.modules.segment.hard_rules import HardSegmentConfig, segment_observations


def build_parser() -> argparse.ArgumentParser:
    parser = ProjectArgumentParser(prog='src/main.py -m detect', description='对测试集先动态分段，再使用固定系统生成异常判别。')
    parser.add_argument('--input', required=True, type=Path, help='calibrate 已发布的 manifest.json')
    parser.add_argument('--test-inject', type=Path, help='冻结模型和阈值，检测同一干净分组下的替代注入产物')
    parser.add_argument('--export-forecast-residuals', action='store_true',
                        help='逐点评分同时保存标准化预测残差：地速、几何高度、气压高度')
    parser.add_argument('--split', choices=('test',), default='test', help='测试集固定由 detect 动态分段；验证仅由 calibrate 使用')
    parser.add_argument('--gpus', default='0,1,2,3', help='参与评分的 GPU，例如 0,1,2,3；空闲设备领取任务')
    parser.add_argument('--score-task-size', type=int, default=32, help='每个专家评分任务的片段数，整段模型按此上限组批，设为 1 可逐段评分')
    parser.add_argument('--mask-density-evidence', action='store_true',
                        help='仅检测消融：冻结检查点评分时将密度路置为不可用，沿用输入校准阈值')
    parser.add_argument('--density-gap-mask-seconds', type=float,
                        help='前点间隔超过指定秒数时屏蔽密度证据；不填继承校准设置，0 表示关闭')
    return parser


def _test_segmentation(context: RunContext, injected: Path, segmented: Path, output: Path) -> dict[str, object]:
    """依据训练时冻结的硬规则，对从未参与 group 的测试观测动态生成片段。"""
    segment_summary = json.loads((segmented.parent / 'summary.json').read_text(encoding='utf-8'))
    rules = segment_summary.get('hard_rules')
    if str(segment_summary.get('segmenter')) != 'hard_grid' or not isinstance(rules, dict):
        raise ValueError('训练祖先不是 hard_grid 分段；请从 segment 重新运行后续模块')
    if segment_summary.get('time_mode') == 'utc_day':
        return segment_test(table_path(injected.parent / 'data', 'observations'), output,
                            HardSegmentConfig.from_summary(segment_summary), context.logger)
    source = read_table(injected.parent / 'data', 'observations',
                        dtype={'record_id': 'string', 'flight_id': 'string'})
    test = source.loc[source['split'].eq('test')].copy()
    if test.empty:
        raise ValueError('inject 产物没有测试集观测')
    rule_names = ('lower_height_m', 'upper_height_m', 'low_time_bucket_seconds', 'middle_time_bucket_seconds',
                  'high_time_bucket_seconds', 'low_grid_degrees', 'middle_grid_degrees', 'high_grid_degrees')
    if not all(name in rules for name in rule_names):
        raise ValueError('训练祖先缺少按高度层配置的硬分段规则；请从 segment 重新运行后续模块')
    runtime = HardSegmentConfig(**{name: float(rules[name]) for name in rule_names},
                                min_segment_points=rules.get('min_segment_points', 1))
    summary = segment_observations(test, output, runtime, int(segment_summary['time_origin_ns']), context.logger)
    context.logger.info('测试集动态硬分段完成：points=%d；segments=%d；cells=%d',
                        summary['points'], summary['segments'], summary['cells'])
    return summary


def run(context: RunContext, args: argparse.Namespace) -> ModuleResult:
    calibrated = (context.project_root / args.input).resolve()
    trained = read_upstream(calibrated, 'train', expected_module='calibrate')
    bundle = json.loads((calibrated.parent / 'system_bundle.json').read_text(encoding='utf-8'))
    if bundle.get('fallback') != NEAREST_ROUTING:
        raise ValueError('校准产物使用旧专家路由；请从原训练清单重新校准')
    mask_density = args.mask_density_evidence or bool(bundle.get('mask_density_evidence', False))
    gap_seconds = (float(bundle.get('density_gap_mask_seconds', 0.)) if args.density_gap_mask_seconds is None
                   else args.density_gap_mask_seconds)
    if not np.isfinite(gap_seconds) or gap_seconds < 0:
        raise ValueError('密度 gap 屏蔽秒数必须为非负有限数')
    if mask_density and gap_seconds > 0:
        raise ValueError('密度路全屏蔽与 gap 条件屏蔽不能同时启用')
    if trained.resolve() != Path(bundle['train_manifest']).resolve():
        raise ValueError('校准系统模型与依赖不一致')
    oof = bundle.get('decision') == 'oof'
    train_summary = json.loads((trained.parent / 'summary.json').read_text(encoding='utf-8'))
    if oof != (train_summary.get('flight_fusion') == 'oof'):
        raise ValueError('训练与校准的航班上下文配置不一致')
    if oof and (bundle.get('comparison') != '>' or bundle.get('point_classifier')
                or bundle.get('threshold') is None or not bundle.get('flight_scan')):
        raise ValueError('五折航班上下文需要已冻结的严格大于阈值，不输出独立逐点判决')
    injected = read_upstream(trained, 'inject', expected_module='train')
    grouped = read_upstream(injected, 'group', expected_module='inject')
    test_inject = getattr(args, 'test_inject', None)
    export_forecast_residuals = getattr(args, 'export_forecast_residuals', False)
    dependencies = (calibrated,)
    if test_inject is not None:
        injected = (context.project_root / test_inject).resolve()
        if (read_manifest(injected, 'inject').get('dataset_id') != context.dataset_id
                or read_upstream(injected, 'group', expected_module='inject') != grouped):
            raise ValueError('替代测试注入必须源自冻结模型的同一个干净分组')
        dependencies += (injected,)
        context.logger.info('冻结模型与阈值检测独立注入版本：模型=%s；校准=%s；注入=%s', trained, calibrated, injected)
    data = context.staging_dir / 'data'; data.mkdir()
    test_data = data / 'test_segmentation'
    segmented = read_upstream(grouped, 'segment', expected_module='group')
    segment_summary = cached_segmentation(
        cache_path('segmentation', (injected, grouped, segmented), []), test_data,
        lambda: _test_segmentation(context, injected, segmented, test_data), context.logger)
    clean_path = injected.parent / 'data' / 'clean_point_segment_map.parquet'
    if clean_path.is_file():
        clean = read_table(clean_path.parent, 'clean_point_segment_map', columns=['record_id', 'segment_id', 'split'])
        clean = clean.loc[clean['split'].eq('test'), ['record_id', 'segment_id']].rename(columns={'segment_id': 'clean_segment_id'})
        detected = read_table(test_data, 'point_segment_map', columns=['record_id', 'segment_id', 'injected_label'])
        detected = detected.rename(columns={'segment_id': 'detected_segment_id'})
        links = clean.merge(detected, on='record_id', how='outer', validate='one_to_one', indicator=True)
        if not links['_merge'].eq('both').all():
            raise ValueError('测试集注入前与检测时片段映射的记录不一致')
        links['clean_segment_label'] = links.groupby('clean_segment_id', observed=True)['injected_label'].transform('max')
        links['detected_segment_label'] = links.groupby('detected_segment_id', observed=True)['injected_label'].transform('max')
        links = (links.groupby(['clean_segment_id', 'detected_segment_id'], sort=False, observed=True)
                 .agg(points=('record_id', 'size'), abnormal_points=('injected_label', 'sum'),
                      clean_segment_label=('clean_segment_label', 'first'),
                      detected_segment_label=('detected_segment_label', 'first')).reset_index())
        write_table(links, data, 'clean_detect_segment_links')
    threshold = bundle.get('thresholds', bundle.get('threshold'))
    channels = bundle.get('channel_thresholds')
    point_channels = bundle.get('point_channel_thresholds', channels)
    point_threshold = threshold if bundle.get('point_classifier') and point_channels is None else None
    if mask_density:
        context.logger.info('密度路消融检测：冻结原检查点与校准阈值；仅在逐点融合时屏蔽密度证据')
    elif gap_seconds > 0:
        context.logger.info('密度路条件消融检测：前点 gap>%.3fs 时屏蔽密度证据；冻结原检查点与校准阈值',
                            gap_seconds)
    scores, pairs, point_summary = score_partition(trained, args.split, args.gpus,
                                                   context.logger, context.workers, args.score_task_size, test_data,
                                                   point_threshold=point_threshold, raw_point_logits=point_channels is not None,
                                                    channel_thresholds=point_channels,
                                                    mask_density_evidence=mask_density,
                                                    density_gap_mask_seconds=gap_seconds,
                                                    test_inject=injected if test_inject is not None else None,
                                                    export_forecast_residuals=export_forecast_residuals)
    if bundle.get('decision') == 'joint':
        reference = read_table(calibrated.parent / 'data', 'val_scores')
        scores = joint_scores(scores, reference, bundle['tail_multiplier'])
        scores['threshold'] = threshold
        context.logger.info('联合判决：分区=%s；验证参考片段=%d；冻结阈值=%.17g；逐点独立定位',
                            args.split, len(reference), threshold)
    segments, flights = make_predictions(scores, threshold, channel_thresholds=channels, strict=oof)
    write_table(pairs, data, 'expert_scores')
    write_table(segments, data, 'segment_predictions')
    write_table(flights, data, 'flight_predictions')
    context.logger.info('检测完成：segments=%d；flights=%d；异常片段=%d；异常航班=%d',
                        len(segments), len(flights), segments['prediction'].sum(), flights['prediction'].sum())
    if point_summary is not None:
        context.logger.info('逐点检测完成：点=%d；报警点=%d；实际改动点命中=%d/%d；报警区间=%d',
                            point_summary['points'], point_summary['alarmed_points'],
                            point_summary['alarmed_changed_points'], point_summary['changed_points'],
                            point_summary['intervals'])
    if channels is not None:
        cutoffs = {'channel_thresholds': channels}
    else:
        cutoffs = {'thresholds': threshold} if isinstance(threshold, dict) else {'threshold': threshold}
    if bundle.get('decision') == 'joint':
        cutoffs.update(decision='joint', point_channel_thresholds=point_channels,
                       tail_multiplier=bundle['tail_multiplier'])
    if oof:
        cutoffs.update(decision='oof', comparison='>', flight_fpr_cap=bundle['flight_fpr_cap'],
                       flight_scan=bundle['flight_scan'])
        context.logger.info('五折上下文判决：航班误报预算=%.4g；片段和航班均严格大于 %.17g 报警',
                            bundle['flight_fpr_cap'], threshold)
    return ModuleResult(summary={'segments': len(segments), 'flights': len(flights), **cutoffs,
                                 'split': args.split, 'abnormal_segments': int(segments['prediction'].sum()),
                                  'test_segmentation': segment_summary, 'point_outputs': point_summary,
                                  'mask_density_evidence': mask_density,
                                  'density_gap_mask_seconds': gap_seconds,
                                  'forecast_residuals_exported': export_forecast_residuals,
                                  'test_inject_manifest': str(injected) if test_inject is not None else None},
                        dependencies=dependencies)


def validate_outputs(context: RunContext, args: argparse.Namespace, result: ModuleResult) -> ValidationReport:
    segments = read_table(context.staging_dir / 'data', 'segment_predictions')
    flights = read_table(context.staging_dir / 'data', 'flight_predictions', dtype={'flight_id': str})
    if segments.empty or segments['segment_id'].duplicated().any() or not np.isfinite(segments['score']).all():
        raise ValueError('检测片段为空、重复或评分非有限')
    threshold = result.summary.get('thresholds', result.summary.get('threshold'))
    channels = result.summary.get('channel_thresholds')
    oof = result.summary.get('decision') == 'oof'
    predicted, expected = make_predictions(segments, threshold, channel_thresholds=channels, strict=oof)
    if oof and (result.summary.get('comparison') != '>' or not segments.threshold.eq(threshold).all()
                or not np.isfinite(segments.joint).all() or not expected.score.equals(flights.score)
                or not flights.prediction.eq(flights.score.gt(threshold)).all()):
        raise ValueError('五折上下文检测阈值、专家原始分数或航班峰值复算失败')
    if channels is not None:
        fields = ['score', 'threshold', *(f'{name}_threshold' for name in channels)]
        if not predicted[fields].equals(segments[fields]):
            raise ValueError('片段保存的联合分数或逐通道阈值与校准结果不一致')
    if isinstance(threshold, dict) and not predicted.threshold.equals(segments.threshold):
        raise ValueError('片段记录的专家阈值与校准结果不一致')
    if not predicted['prediction'].equals(segments['prediction']) or not expected['prediction'].equals(flights['prediction']):
        raise ValueError('片段阈值或轨迹 OR 复算失败')
    if len(segments) != result.summary['segments'] or not segments['split'].eq(args.split).all():
        raise ValueError('检测覆盖数量或分区不一致')
    point = result.summary.get('point_outputs')
    if point is not None:
        data = context.staging_dir / 'data'
        intervals = read_table(data, 'point_anomaly_intervals')
        with ParquetFile(table_path(data, 'point_scores')) as scores:
            if (scores.metadata.num_rows != point['points'] or point['points'] != result.summary['test_segmentation']['points']
                    or len(intervals) != point['intervals'] or int(intervals.points.sum()) != point['alarmed_points']):
                raise ValueError('逐点结果覆盖数量或报警区间与汇总不一致')
    return ValidationReport(checks={'segments': len(segments), 'flight_or_verified': True, 'finite_scores': True})
