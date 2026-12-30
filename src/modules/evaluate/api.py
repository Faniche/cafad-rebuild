"""api.py | 2026-11-09 | 从 detect 追溯标签，评价片段与航班检测 | Codex."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.app.arguments import ProjectArgumentParser
from src.app.artifacts import read_upstream, write_json
from src.app.contracts import RunContext, ModuleResult, ValidationReport
from src.app.tables import read_table, write_table
from src.modules.detect.fusion import OOF_FLIGHT_CAPS, make_predictions, joint_scores
from .metrics import binary_metrics, scored_metrics
from .point_diagnostics import diagnose_points


def build_parser() -> argparse.ArgumentParser:
    parser = ProjectArgumentParser(prog='main.py -m evaluate', description='对已保存预测计算片段与航班指标，不改变阈值。')
    parser.add_argument('--input', required=True, type=Path, help='detect 已发布的 manifest.json；自动追溯标签')
    return parser


def _calibration_bundle(detected: Path) -> dict:
    calibrated = read_upstream(detected, 'calibrate', expected_module='detect')
    return json.loads((calibrated.parent / 'system_bundle.json').read_text(encoding='utf-8'))


def read_evaluation(detected: Path, *, bundle: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """直接消费 detect 已保存的动态测试片段与标签，不回读训练期干净片段。"""
    if bundle is None:
        bundle = _calibration_bundle(detected)
    config = json.loads((detected.parent / 'resolved_config.json').read_text(encoding='utf-8'))
    split = config['module']['split']
    if split not in ('val', 'test'):
        raise ValueError('评价分区必须为 val 或 test')
    predictions = read_table(detected.parent / 'data', 'segment_predictions', keep_default_na=False,
                             dtype={'segment_id': str, 'flight_id': str})
    required = {'segment_id', 'flight_id', 'cell_key', 'split', 'segment_label', 'score', 'prediction'}
    if predictions.empty or predictions['segment_id'].duplicated().any() or not required.issubset(predictions.columns):
        raise ValueError('detect 片段预测缺少动态测试标签或关键字段')
    joined = predictions
    threshold = bundle.get('thresholds', bundle.get('threshold'))
    channels = bundle.get('channel_thresholds')
    oof = bundle.get('decision') == 'oof'
    if oof and (bundle.get('comparison') != '>' or not joined.threshold.eq(threshold).all()
                or not np.isfinite(joined.joint).all()):
        raise ValueError('五折上下文片段阈值或专家原始分数不一致')
    if bundle.get('decision') == 'joint':
        calibrated = read_upstream(detected, 'calibrate', expected_module='detect')
        reference = read_table(calibrated.parent / 'data', 'val_scores')
        check = joint_scores(joined, reference, bundle['tail_multiplier'])
        if not check.score.equals(joined.score) or not joined.threshold.eq(threshold).all():
            raise ValueError('联合判决分数或冻结阈值不一致')
    expected, flights = make_predictions(joined, threshold, channel_thresholds=channels, strict=oof)
    if channels is not None:
        fields = ['score', 'threshold', *(f'{name}_threshold' for name in channels)]
        if not expected[fields].equals(joined[fields]):
            raise ValueError('片段保存的联合分数或逐通道阈值与校准结果不一致')
    if isinstance(threshold, dict) and not expected.threshold.equals(joined.threshold):
        raise ValueError('片段记录的专家阈值与校准结果不一致')
    if not expected.prediction.equals(joined.prediction):
        raise ValueError('预测不符合校准的固定阈值')
    saved_flights = read_table(detected.parent / 'data', 'flight_predictions', dtype={'flight_id': str})
    if saved_flights.flight_id.duplicated().any() or set(saved_flights.flight_id) != set(flights.flight_id):
        raise ValueError('航班预测 ID 不完整或重复')
    check = flights.merge(saved_flights, on='flight_id', validate='one_to_one', suffixes=('', '_saved'))
    if not np.array_equal(check.prediction, check.prediction_saved) or not np.allclose(check.score, check.score_saved):
        raise ValueError('保存的航班预测不符合片段 OR')
    if oof and (not check.score.equals(check.score_saved) or not check.prediction.eq(check.score.gt(threshold)).all()):
        raise ValueError('保存的航班判决不符合上下文峰值和严格大于阈值')
    flight_truth = joined.groupby('flight_id').segment_label.max().rename('label').reset_index()
    return joined, flights.merge(flight_truth, on='flight_id', validate='one_to_one'), split


def _oof_metrics(frame: pd.DataFrame, label: str, primary: dict, bundle: dict) -> list[dict]:
    """只复用已冻结的验证阈值。各预算的分数排序、覆盖率和标签相同。"""
    rows = []
    values = frame.score.to_numpy(dtype=np.float64)
    labels = frame[label].to_numpy()
    for item in bundle['flight_scan']:
        cap, threshold = item['flight_fpr_cap'], item['threshold']
        if not 0 <= cap < 1 or not np.isfinite(threshold) or item['selected'] != (cap == bundle['flight_fpr_cap']):
            raise ValueError('五折上下文校准扫描缺少有效航班预算或阈值')
        counts = binary_metrics(labels, (values > threshold).astype(int))
        if item['selected'] and (threshold != bundle['threshold'] or any(primary[k] != v for k, v in counts.items())):
            raise ValueError('五折上下文主预算评价与检测不一致')
        rows.append({'flight_fpr_cap': cap, 'threshold': threshold, 'selected': item['selected'], **primary, **counts})
    caps = {row['flight_fpr_cap'] for row in rows}
    if caps != {*OOF_FLIGHT_CAPS, bundle['flight_fpr_cap']} or len(caps) != len(rows):
        raise ValueError('五折上下文校准预算缺失或重复')
    return rows


def run(context: RunContext, args: argparse.Namespace) -> ModuleResult:
    detected = (context.project_root / args.input).resolve()
    bundle = _calibration_bundle(detected)
    segments, flights, split = read_evaluation(detected, bundle=bundle)
    metrics = {'split': split, 'scope': 'detect 动态分段后成功识别的完整测试集；不含该次无法识别的航班',
               'segment': scored_metrics(segments, 'segment_label'),
               'trajectory': scored_metrics(flights, 'label')}
    data = context.staging_dir / 'data'; data.mkdir()
    for level in ('trajectory', 'segment'):
        context.logger.info('整体评价：level=%s；%s', level, metrics[level])
    write_table(segments, data, 'segment_results')
    write_table(flights, data, 'flight_results')
    breakdowns = {'cell_key': 'metrics_by_hard_cell', 'route_mode': 'metrics_by_route'}
    if 'group_id' in segments:
        breakdowns['group_id'] = 'metrics_by_group'
    for field, filename in breakdowns.items():
        keys = sorted(set(segments[field]))
        rows = []
        for key in keys:
            frame = segments.loc[segments[field].eq(key)]
            rows.append({field: key, **scored_metrics(frame, 'segment_label')})
        if field == 'group_id':
            for row in rows:
                context.logger.info('分组片段评价：%s', row)
        write_table(pd.DataFrame(rows), data, filename)
    false_flights = flights.loc[flights.label.eq(0) & flights.prediction.eq(1)].copy()
    false_segments = segments.loc[segments.segment_label.eq(0) & segments.prediction.eq(1)].copy()
    write_table(false_flights, data, 'false_positive_flights')
    write_table(false_segments, data, 'false_positive_segments')
    for row in false_segments.itertuples(index=False):
        context.logger.debug('片段误报：flight=%s；segment=%s；group=%s；score=%g；threshold=%s',
                             row.flight_id, row.segment_id, getattr(row, 'group_id', None), row.score,
                             getattr(row, 'threshold', None))
    if bundle.get('decision') == 'oof':
        metrics.update(decision='oof', comparison='>', flight_fpr_cap=bundle['flight_fpr_cap'],
                       threshold=bundle['threshold'], point={'available': False, 'reason': 'no_point_decision'})
        scan = []
        for level, frame, label in (('trajectory', flights, 'label'), ('segment', segments, 'segment_label')):
            rows = _oof_metrics(frame, label, metrics[level], bundle)
            for row in rows:
                context.logger.info('五折上下文评价：level=%s；%s', level, row)
                scan.append({'level': level, **row})
        metrics['flight_scan'] = scan
        write_table(pd.DataFrame(scan), data, 'metrics_by_flight_budget')
    else:
        metrics.update(diagnose_points(context, detected, segments, split, data))
    write_json(data / 'metrics.json', metrics)
    context.logger.info('评价完成：split=%s；片段F1=%.6f；航班F1=%.6f；segments=%d；flights=%d',
                        split, metrics['segment']['f1'], metrics['trajectory']['f1'], len(segments), len(flights))
    return ModuleResult(summary=metrics, dependencies=(detected,))


def validate_outputs(context: RunContext, args: argparse.Namespace, result: ModuleResult) -> ValidationReport:
    data = context.staging_dir / 'data'
    metrics = json.loads((data / 'metrics.json').read_text(encoding='utf-8'))
    if metrics.get('decision') == 'oof':
        bundle = _calibration_bundle(result.dependencies[0])
    for level, table, label in (('segment', 'segment_results', 'segment_label'), ('trajectory', 'flight_results', 'label')):
        frame = read_table(data, table)
        if scored_metrics(frame, label) != metrics[level]:
            raise ValueError('评价指标复算不一致')
        if metrics.get('decision') == 'oof':
            rows = _oof_metrics(frame, label, metrics[level], bundle)
            if [dict(level=level, **row) for row in rows] != [r for r in metrics['flight_scan'] if r['level'] == level]:
                raise ValueError(f'五折上下文各航班预算指标复算不一致：{level}')
    return ValidationReport(checks={'metrics_recomputed': True, 'segment_samples': metrics['segment']['samples'],
                                    'trajectory_samples': metrics['trajectory']['samples']})
