"""oof24_report.py | 2026-12-24 | 五折融合测试指标与独立重复汇总 | Codex."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from oof24_stage import Candidate, LOG, ROOT
from src.app.artifacts import hash_file, read_upstream
from src.modules.detect.fusion import OOF_FLIGHT_CAPS
from src.modules.evaluate.metrics import binary_metrics


COUNTS = ['samples', 'normal', 'abnormal', 'tp', 'tn', 'fp', 'fn']
RATES = ['accuracy', 'precision', 'recall', 'f1', 'false_positive_rate', 'ap', 'auroc']
VALUES = ['threshold', 'cal_normal', 'cal_fp', *COUNTS, *RATES]
STAGES = ('train', 'calibrate', 'detect', 'evaluate')


def _legacy(source: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """历史 B 的校准和评分单独归档，不混入 #66 原始逐点检测结果。"""
    directory = ROOT / 'work/rawbc24'
    hashes = json.loads((directory / 'results/verified.json').read_text('utf-8'))['sha256']
    for name in ('identity.json', 'B_metrics.csv', 'B_scored.parquet', 'B_thresholds.json'):
        if hash_file(directory / name) != hashes[name]:
            raise ValueError(f'历史 B 验收摘要不符：{directory / name}')
    identity = json.loads((directory / 'identity.json').read_text('utf-8'))
    if identity['plan']['inputs'].get(str(source)) != hash_file(source):
        raise ValueError(f'#66 输入不匹配：{source}')
    train, = [r for r in identity['history'] if r['stage'] == 'trained' and r['variant'] == 'P0_RAW']
    paths = dict(train=Path(train['manifest']), calibrate=directory / 'B_thresholds.json',
                 detect=directory / 'B_scored.parquet', evaluate=directory / 'B_metrics.csv')
    metrics = pd.read_csv(paths['evaluate'], float_precision='round_trip')
    cutoffs = json.loads(paths['calibrate'].read_text('utf-8'))
    if not metrics.method.eq('B').all() or any(r.threshold != cutoffs[str(r.budget)] for r in metrics.itertuples()):
        raise ValueError('历史 B 方法或阈值不一致')
    scores = pd.read_parquet(paths['detect']).reset_index().rename(columns={'s': 'score'})
    return metrics, scores, paths


def _published(c: Candidate, source: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """沿正式发布清单核对输入、测试分区及每个航班预算的验证阈值。"""
    record = json.loads((c.root / 'evaluate.json').read_text('utf-8'))
    manifest = Path(record['manifest'])
    if record['meta']['config'] != asdict(c) or hash_file(manifest) != record['digest']:
        raise ValueError(f'评价记录身份不符：{c.key}')
    paths = {'evaluate': manifest}
    for downstream, upstream in zip(reversed(STAGES), ('detect', 'calibrate', 'train', 'inject'), strict=True):
        paths[upstream] = read_upstream(paths[downstream], upstream, expected_module=downstream)
    if paths.pop('inject').resolve() != source:
        raise ValueError(f'训练输入不符：{c.key}')
    data = manifest.parent / 'data'
    report = json.loads((data / 'metrics.json').read_text('utf-8'))
    if (report['split'], report['decision'], report['comparison']) != ('test', 'oof', '>'):
        raise ValueError(f'评价口径不符：{c.key}')
    metrics = pd.read_parquet(data / 'metrics_by_flight_budget.parquet').rename(
        columns={'flight_fpr_cap': 'budget', 'level': 'unit'})
    metrics['unit'] = metrics.unit.replace({'trajectory': 'flight'})
    bundle = json.loads((paths['calibrate'].parent / 'system_bundle.json').read_text('utf-8'))
    scan = pd.DataFrame(bundle['flight_scan']).rename(
        columns={'flight_fpr_cap': 'budget', 'normal_flights': 'cal_normal', 'fp': 'cal_fp'})
    metrics = metrics.merge(scan[['budget', 'threshold', 'cal_normal', 'cal_fp']],
                            on=['budget', 'threshold'], how='left', validate='many_to_one')
    scores = pd.read_parquet(data / 'segment_results.parquet',
                             columns=['segment_id', 'flight_id', 'segment_label', 'score', 'split'])
    if not metrics.unscored.eq(0).all() or not scores.split.eq('test').all():
        raise ValueError(f'测试评分不完整或混入其他分区：{c.key}')
    return metrics, scores, paths


def _sample_digest(c: Candidate, metrics: pd.DataFrame, scores: pd.DataFrame) -> str:
    """逐预算核对片段及航班 OR 计数。相同划分以同一批片段 ID、归属和标签为准。"""
    expected = {(cap, unit) for cap in OOF_FLIGHT_CAPS for unit in ('flight', 'segment')}
    if (len(metrics) != len(expected) or set(zip(metrics.budget, metrics.unit)) != expected
            or not np.isfinite(metrics[VALUES].to_numpy(dtype=float)).all()
            or not metrics.groupby('budget')[['threshold', 'cal_normal', 'cal_fp']].nunique().eq(1).all().all()
            or (metrics.cal_normal <= 0).any() or (metrics.cal_fp < 0).any()
            or (metrics.cal_fp > metrics.budget * metrics.cal_normal).any()):
        raise ValueError(f'预算、阈值、指标或验证误报数异常：{c.key}')
    truth = scores[['segment_id', 'flight_id', 'segment_label']]
    if (truth.isna().any().any() or not truth.segment_id.is_unique
            or not truth.segment_label.isin([0, 1]).all() or not np.isfinite(scores.score).all()):
        raise ValueError(f'片段标识、标签或分数异常：{c.key}')
    flights = scores.groupby('flight_id', observed=True)[['segment_label', 'score']].max()
    for row in metrics.itertuples():
        frame = flights if row.unit == 'flight' else scores
        actual = binary_metrics(frame.segment_label.to_numpy(), frame.score.gt(row.threshold).to_numpy())
        for field in (*COUNTS, *RATES[:-2]):
            if not np.isclose(actual[field], getattr(row, field), rtol=0, atol=1e-12):
                raise ValueError(f'测试指标不符：{c.key}，{row.budget=}，{row.unit=}，{field=}')
    canonical = truth.astype({'segment_id': str, 'flight_id': str, 'segment_label': 'int8'})
    ordered = canonical.sort_values('segment_id').to_csv(index=False, lineterminator='\n')
    return hashlib.sha256(ordered.encode('utf-8')).hexdigest()


def _summary(raw: pd.DataFrame, resplit: bool) -> pd.DataFrame:
    """先算各次指标再做等权平均。独立划分固定训练种子，其他实验固定数据划分。"""
    keys = [key for key in asdict(Candidate()) if key not in ('seed', 'data')]
    if resplit:
        if not (raw.data.eq('m21') | raw.data.str.fullmatch(r'split\d+')).all():
            raise ValueError('独立划分只允许 m21 及其重划分结果')
        keys.append('seed')
    else:
        keys.append('data')
    groups = raw.groupby([*keys, 'budget', 'unit'], sort=False, dropna=False)
    stats = groups[VALUES].agg(['mean', 'std'])
    stats.columns = [f'{field}_{stat}' for field, stat in stats.columns]
    stats['n'] = groups.size()
    for field, title in [('seed', 'train_seeds'), ('split_seed', 'split_seeds')]:
        stats[title] = groups[field].agg(lambda s: ','.join(map(str, sorted(s.unique()))))
    if resplit:
        if not groups.split_seed.nunique().eq(stats.n).all():
            raise ValueError('重划分种子重复')
        stats['data'] = 'm21'
    return stats.reset_index()


def export_results(work: Path, name: str, candidates: list[Candidate]) -> None:
    """导出各次原始测试指标、阶段路径和均值、样本标准差。单次组的标准差留空。"""
    if not candidates:
        raise ValueError(f'{name} 未提供测试结果')
    samples = {}
    runs = []
    for c in dict.fromkeys(candidates):
        source = c.source().resolve()
        metrics, scores, paths = _legacy(source) if c == Candidate() else _published(c, source)
        digest = _sample_digest(c, metrics, scores)
        if samples.setdefault(c.data, digest) != digest:
            raise ValueError(f'同一划分的测试片段、航班归属或真值不一致：{c.key}')
        split_seed = int(c.data.removeprefix('split')) if c.data.startswith('split') else 42
        info = dict(key=c.key, **asdict(c), split_seed=split_seed, sample_sha256=digest, source=str(source),
                    **{module: str(paths[module]) for module in STAGES})
        runs.append(metrics[['budget', 'unit', *VALUES]].assign(**info))
    raw = pd.concat(runs, ignore_index=True)
    summary = _summary(raw, name == 'resplit')
    work.mkdir(parents=True, exist_ok=True)
    for suffix, frame in [('raw', raw), ('summary', summary)]:
        path = work / f'{name}_{suffix}.csv'
        tmp = path.with_suffix('.csv.tmp')
        frame.to_csv(tmp, index=False)
        tmp.replace(path)
        LOG.info('测试指标已导出 %s，候选数=%d，行数=%d', path, len(runs), len(frame))
