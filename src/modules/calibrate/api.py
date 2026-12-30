"""api.py | 2026-11-09 | 从 train 追溯完整验证集并冻结系统 | Codex."""
import argparse
import json
import math
from pathlib import Path
import pandas as pd
from src.app.arguments import ProjectArgumentParser
from src.app.artifacts import write_json
from src.app.contracts import RunContext, ModuleResult, ValidationReport
from src.app.tables import read_table, write_table
from src.modules.detect.fusion import NEAREST_ROUTING, ChannelThresholds, make_predictions, joint_scores, joint_cutoff
from src.modules.detect.inference import score_partition
from .threshold import THRESHOLD_METHODS, select_expert_thresholds, select_flight_threshold, select_segment_threshold


def build_parser() -> argparse.ArgumentParser:
    parser = ProjectArgumentParser(prog='src/main.py -m calibrate', description='用完整验证集固定检测阈值。')
    parser.add_argument('--input', required=True, type=Path, help='train 已发布的 manifest.json')
    parser.add_argument('--gpus', default='0,1,2,3', help='参与评分的 GPU，例如 0,1,2,3；空闲设备领取任务')
    parser.add_argument('--score-task-size', type=int, default=32, help='每个专家评分任务的片段数，整段模型按此上限组批，设为 1 可逐段评分')
    parser.add_argument('--mask-density-evidence', action='store_true',
                        help='冻结六路检查点，仅在校准评分时屏蔽密度证据')
    parser.add_argument('--density-gap-mask-seconds', type=float, default=0.,
                        help='仅在前点间隔超过指定秒数时屏蔽密度证据；0 表示关闭')
    caps = parser.add_mutually_exclusive_group()
    caps.add_argument('--group-fpr-cap', type=float,
                      help='每个专家的正常验证片段误报率上限，默认 0.01')
    caps.add_argument('--flight-fpr-cap', type=float, help='全局航班误报率上限。五折上下文默认 0.05，同时保存 0.01、0.05、0.10 阈值')
    parser.add_argument('--threshold-method', choices=THRESHOLD_METHODS, default='empirical',
                        help='阈值拟合方法。经验分位约束验证误报；POT 使用目标尾部概率；其余方法记录实测误报')
    parser.add_argument('--decision', choices=('auto', 'original', 'joint'), default='auto',
                        help='auto 继承五折航班上下文或六路联合判决，original 复现原规则')
    parser.add_argument('--joint-flight-cap', type=float, default=0.05, help='联合判决的验证航班误报率上限')
    return parser


def _expert_scan(trained: Path, scores: pd.DataFrame, cap: float,
                 method: str = 'empirical') -> pd.DataFrame:
    experts = read_table(trained.parent, 'expert_summary', columns=['group_id'])
    return select_expert_thresholds(scores, experts.group_id.astype(str).tolist(), cap, method)


def _channel_thresholds(scan: pd.DataFrame) -> ChannelThresholds:
    return {column.removesuffix('_threshold'): dict(zip(scan.group_id, scan[column]))
            for column in scan if column.endswith('_threshold')}


def run(context: RunContext, args: argparse.Namespace) -> ModuleResult:
    if not math.isfinite(args.density_gap_mask_seconds) or args.density_gap_mask_seconds < 0:
        raise ValueError('密度 gap 屏蔽秒数必须为非负有限数')
    if args.mask_density_evidence and args.density_gap_mask_seconds > 0:
        raise ValueError('密度路全屏蔽与 gap 条件屏蔽不能同时启用')
    trained = (context.project_root / args.input).resolve()
    oof = json.loads((trained.parent / 'summary.json').read_text(encoding='utf-8')).get('flight_fusion') == 'oof'
    flight_cap = args.flight_fpr_cap
    if oof:
        if args.group_fpr_cap is not None or args.decision != 'auto' or args.threshold_method != 'empirical':
            raise ValueError('五折上下文只支持 auto 和航班经验阈值，请用 --flight-fpr-cap 指定预算')
        if args.joint_flight_cap != .05:
            raise ValueError('五折上下文请用 --flight-fpr-cap 指定预算，不使用 --joint-flight-cap')
        flight_cap = .05 if flight_cap is None else flight_cap
        if not 0 <= flight_cap < 1:
            raise ValueError('航班误报率上限必须在 [0, 1) 内')
    scores, pairs, _ = score_partition(trained, 'val', args.gpus,
                                        context.logger, context.workers, args.score_task_size,
                                        raw_point_logits=flight_cap is None,
                                        mask_density_evidence=args.mask_density_evidence,
                                        density_gap_mask_seconds=args.density_gap_mask_seconds)
    point_classifier = 'point_score' in scores or 'point_logit' in scores
    bundle = {'schema_version': 1, 'train_manifest': str(trained), 'fusion': 'hard-cell-exact',
              'fallback': NEAREST_ROUTING, 'comparison': '>=', 'point_classifier': point_classifier,
              'mask_density_evidence': args.mask_density_evidence,
              'density_gap_mask_seconds': args.density_gap_mask_seconds,
              'threshold_method': args.threshold_method}
    summary = {'validation_segments': len(scores), 'mask_density_evidence': args.mask_density_evidence,
               'density_gap_mask_seconds': args.density_gap_mask_seconds,
               'threshold_method': args.threshold_method}
    eligible = (flight_cap is None and args.threshold_method == 'empirical'
                and 'classifier_score' in scores and 'decoder_score' in scores
                and 'point_logit' in scores and 'spike_logit' not in scores)
    if args.decision == 'joint' and not eligible:
        raise ValueError('联合判决需要六路并行、整段分类头、单一融合通道和分组经验阈值')
    if flight_cap is None:
        cap = args.group_fpr_cap if args.group_fpr_cap is not None else 0.01
        scan = _expert_scan(trained, scores, cap, args.threshold_method)
        channels = _channel_thresholds(scan)
        if channels:
            scores, _ = make_predictions(scores, None, channel_thresholds=channels)
            cutoffs = {'channel_thresholds': channels}
        else:
            cutoffs = {'thresholds': dict(zip(scan.group_id, scan.threshold))}
        bundle.update(schema_version=3 if channels else 2, group_fpr_cap=cap, **cutoffs)
        tp, fp, fn = (int(scan[name].sum()) for name in ('tp', 'fp', 'fn'))
        normal = int(scan.normal_segments.sum())
        summary.update(calibration_level='expert_segment', group_fpr_cap=cap, **cutoffs,
                       validation_f1=2 * tp / max(2 * tp + fp + fn, 1), validation_false_alarms=fp,
                       validation_normal_segments=normal, validation_segment_fpr=fp / normal)
        for row in scan.itertuples(index=False):
            level = context.logger.info if row.threshold_source == 'group_validation' else context.logger.warning
            thresholds = ({channel: mapping[row.group_id] for channel, mapping in channels.items()}
                          if channels else {'score': cutoffs['thresholds'][row.group_id]})
            level('分组阈值：group=%s；正常=%d；异常=%d；误报=%d；经验预算=%d；thresholds=%s；source=%s；method=%s；note=%s',
                  row.group_id, row.normal_segments, row.abnormal_segments, row.fp, row.fp_budget,
                  thresholds, row.threshold_source, row.threshold_method, row.threshold_note)
            if not channels:
                context.logger.debug('分组分数饱和：group=%s；正常分数为1=%d', row.group_id, row.normal_at_one)
    else:
        threshold, scan = select_flight_threshold(scores, flight_cap, args.threshold_method, oof=oof)
        if oof:
            row = scan.loc[scan.selected].iloc[0]
            scores, _ = make_predictions(scores, threshold, strict=True)
            bundle.update(schema_version=5, fusion='flight_context_max')
            flight_scan = scan.to_dict('records')
            for target in (bundle, summary):
                target.update(decision='oof', comparison='>', flight_scan=flight_scan)
            for item in scan.itertuples(index=False):
                context.logger.info('五折上下文校准：航班预算=%.4g；正常=%d；允许误报=%d；实际误报=%d；严格大于=%.17g；主预算=%s',
                                    item.flight_fpr_cap, item.normal_flights, item.fp_budget, item.fp,
                                    item.threshold, item.selected)
        else:
            row = scan.iloc[0]
        bundle.update(threshold=threshold, flight_fpr_cap=flight_cap)
        summary.update(calibration_level='flight', threshold=threshold, flight_fpr_cap=flight_cap,
                       validation_f1=float(row.f1), validation_normal_flights=int(row.normal_flights),
                       validation_false_alarms=int(row.fp), validation_flight_fpr=float(row.false_positive_rate))
        context.logger.info('航班阈值：method=%s；验证正常=%d；经验预算=%d；实际误报=%d；阈值=%.17g',
                            args.threshold_method, row.normal_flights, row.fp_budget, row.fp, threshold)
    if eligible and args.decision != 'original':
        # 原逐点阈值保留用于定位，联合规则只决定片段与航班报警。
        multiplier = 3.
        scores = joint_scores(scores, scores, multiplier)
        threshold = joint_cutoff(scores, cap, args.joint_flight_cap)
        scores, flights = make_predictions(scores, threshold)
        scores['threshold'] = threshold
        truth = scores.groupby('flight_id').segment_label.max()
        alarms = flights.set_index('flight_id').prediction
        fp = int(alarms[truth.eq(0)].sum())
        tp = int(alarms[truth.eq(1)].sum())
        joint = dict(decision='joint', threshold=threshold, tail_multiplier=multiplier,
                     flight_fpr_cap=args.joint_flight_cap, point_channel_thresholds=channels)
        for target in (bundle, summary):
            del target['channel_thresholds']
            target.update(joint)
        bundle['schema_version'] = 4
        summary.update(calibration_level='joint_flight', validation_normal_flights=int(truth.eq(0).sum()),
                       validation_false_alarms=fp, validation_flight_fpr=fp/int(truth.eq(0).sum()),
                       validation_segment_fpr=float(scores.loc[scores.segment_label.eq(0), 'prediction'].mean()),
                       validation_f1=2*tp/max(1, int(alarms.sum()+truth.sum())))
        context.logger.info('联合判决：验证航班=%d；正常=%d；误报=%d；阈值=%.17g；宽松倍数=%g',
                            len(truth), truth.eq(0).sum(), fp, threshold, multiplier)
    data = context.staging_dir / 'data'; data.mkdir()
    write_table(scores, data, 'val_scores')
    write_table(pairs, data, 'val_expert_scores')
    write_table(scan, data, 'threshold_scan')
    write_json(context.staging_dir / 'system_bundle.json', bundle)
    context.logger.info('校准完成：validation=%d；level=%s；误报=%d；F1=%.6f',
                        len(scores), summary['calibration_level'], summary['validation_false_alarms'],
                        summary['validation_f1'])
    return ModuleResult(summary=summary, dependencies=(trained,))


def validate_outputs(context: RunContext, args: argparse.Namespace, result: ModuleResult) -> ValidationReport:
    scores = read_table(context.staging_dir / 'data', 'val_scores')
    bundle = json.loads((context.staging_dir / 'system_bundle.json').read_text(encoding='utf-8'))
    method = bundle.get('threshold_method', 'empirical')
    if scores['segment_id'].duplicated().any() or not scores['split'].eq('val').all():
        raise ValueError('校准片段 ID 重复或分区不为 val')
    if bundle.get('decision') == 'oof':
        threshold, scan = select_flight_threshold(scores, bundle['flight_fpr_cap'], method, oof=True)
        saved = read_table(context.staging_dir / 'data', 'threshold_scan')
        if (bundle.get('comparison') != '>' or bundle['threshold'] != threshold
                or bundle['flight_scan'] != scan.to_dict('records') or bundle['flight_scan'] != saved.to_dict('records')
                or not scan.fp.le(scan.fp_budget).all()):
            raise ValueError('五折航班上下文阈值扫描或验证误报预算复算失败')
        if not scores.threshold.eq(threshold).all() or not scores.prediction.eq(scores.score.gt(threshold)).all():
            raise ValueError('五折航班上下文验证判决复算失败')
    elif bundle.get('decision') == 'joint':
        check = joint_scores(scores, scores, bundle['tail_multiplier'])
        cutoff = joint_cutoff(check, bundle['group_fpr_cap'], bundle['flight_fpr_cap'])
        if cutoff != bundle['threshold'] or not check.score.equals(scores.score):
            raise ValueError('联合判决验证分数或阈值复算失败')
        if not scores.prediction.eq(check.score.ge(cutoff)).all():
            raise ValueError('联合判决验证标签复算失败')
        scan = _expert_scan(Path(bundle['train_manifest']), scores, bundle['group_fpr_cap'], method)
        if _channel_thresholds(scan) != bundle['point_channel_thresholds']:
            raise ValueError('逐点定位阈值复算失败')
    elif 'channel_thresholds' in bundle:
        scan = _expert_scan(Path(bundle['train_manifest']), scores, bundle['group_fpr_cap'], method)
        expected = _channel_thresholds(scan)
        budget_ok = scan.loc[scan.threshold_method.eq('empirical'), ['fp', 'fp_budget']]
        if expected != bundle['channel_thresholds'] or not budget_ok.fp.le(budget_ok.fp_budget).all():
            raise ValueError(f'分组联合阈值复算失败：预期={expected}；保存={bundle["channel_thresholds"]}')
    elif 'thresholds' in bundle:
        scan = _expert_scan(Path(bundle['train_manifest']), scores, bundle['group_fpr_cap'], method)
        expected = dict(zip(scan.group_id, scan.threshold))
        if expected != bundle['thresholds']:
            raise ValueError(f'分组阈值复算不一致：预期={expected}；保存={bundle["thresholds"]}')
    else:
        cap = bundle.get('flight_fpr_cap')
        threshold, _ = (select_segment_threshold(scores['score'].to_numpy(), scores['segment_label'].to_numpy())
                        if cap is None else select_flight_threshold(scores, cap, method))
        if threshold != bundle['threshold']:
            raise ValueError(f'固定阈值复算不一致：预期={threshold}；保存={bundle["threshold"]}')
    return ValidationReport(checks={'val_only': True, 'threshold_recomputed': True, 'segments': len(scores)})
