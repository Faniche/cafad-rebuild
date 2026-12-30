"""oof24_cross.py | 2026-12-24 | 冻结源日专家、五折航班头与阈值，跨日全量评分 | Codex."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sys
from time import perf_counter

from filelock import FileLock
import numpy as np
import pandas as pd
import torch

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.app.artifacts import hash_file, read_manifest, read_upstream, write_json
from src.app.tables import read_table, write_table
from src.modules.calibrate.threshold import normal_score_threshold
from src.modules.detect.fusion import NEAREST_ROUTING, OOF_FLIGHT_CAPS
from src.modules.detect.inference import _routing_pairs
from src.modules.detect.scoring import score_pairs
from src.modules.evaluate.metrics import binary_metrics, ranking_metrics
from src.modules.segment.hard_rules import HardSegmentConfig, _segment_id
from src.modules.train.data import OBSERVATION_FIELDS
from src.modules.train.flight_context import FlightContextState, score_context
from src.utils.logging_utils import PROJECT_ROOT, setup_project_logging
from src.utils.strings import PathUtils

WORK = PROJECT_ROOT / 'work'
FEATURES = list(OBSERVATION_FIELDS[1:])
SEGMENTS = ['segment_id', 'flight_id', 'ordinal', 'cell_key', 'points']


@dataclass(frozen=True)
class FrozenSource:
    """每个源日只有一套训练专家、路由表、上下文和验证阈值。"""
    trained: Path
    rules: HardSegmentConfig
    groups: pd.DataFrame
    cells: pd.DataFrame
    state: FlightContextState
    budgets: list[dict]
    provenance: dict


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _input(day: int) -> Path:
    paths = _json(PROJECT_ROOT / 'configs/oof24_inputs.json')
    manifest = (PROJECT_ROOT / paths[f'm{day}']).resolve()
    info = read_manifest(manifest, 'inject')
    if (info['dataset_id'] != f'adsbrawdata_05{day}_repair_labels_first_ms'
            or info.get('synthetic_injection') is not False or info.get('label_origin') != 'repair_state_minus_one'):
        raise ValueError(f'日期或标签来源不一致：{manifest}')
    return manifest


def _source(day: int, calibration: str) -> FrozenSource:
    """复核源日验证集和阈值。历史 #66 的正式校准清单早于 B，须单独读取 B 的冻结产物。"""
    if calibration == 'legacy66':
        if day != 21:
            raise ValueError('legacy66 仅适用于 5 月 21 日')
        directory = WORK / 'rawbc24'
        audit = _json(directory / 'results/verified.json')
        for name in ('identity.json', 'B.pt', 'B_thresholds.json', 'B_val_fused.parquet'):
            if hash_file(directory / name) != audit['sha256'][name]:
                raise ValueError(f'历史 B 产物与验收记录不一致：{name}')
        identity = _json(directory / 'identity.json')
        record, = [r for r in identity['history'] if r['stage'] == 'trained' and r['variant'] == 'P0_RAW']
        trained = Path(record['manifest'])
        if not trained.parent.name.startswith('66#') or hash_file(trained) != record['sha256']:
            raise ValueError(f'历史专家不是冻结的 #66：{trained}')
        context = directory / 'B.pt'
        caps = {float(k): v for k, v in _json(directory / 'B_thresholds.json').items()}
        val = read_table(directory, 'B_val_fused', columns=['flight_id', 'segment_label', 's']).rename(columns={'s': 'score'})
    else:
        manifest = PathUtils.project_path(PROJECT_ROOT, Path(calibration)).resolve()
        trained = read_upstream(manifest, 'train', expected_module='calibrate')
        bundle = _json(manifest.parent / 'system_bundle.json')
        summary = _json(trained.parent / 'summary.json')
        context = trained.parent / 'flight_context.pt'
        if (bundle.get('decision') != 'oof' or bundle.get('comparison') != '>' or bundle.get('fallback') != NEAREST_ROUTING
                or Path(bundle['train_manifest']).resolve() != trained or summary.get('flight_fusion') != 'oof'
                or hash_file(context) != summary['oof']['sha256']):
            raise ValueError(f'正式校准与五折模型不匹配：{manifest}')
        caps = {r['flight_fpr_cap']: r['threshold'] for r in bundle['flight_scan']}
        val = read_table(manifest.parent / 'data', 'val_scores', columns=['flight_id', 'split', 'segment_label', 'score'])
        if not val.split.eq('val').all() or len(caps) != len(bundle['flight_scan']):
            raise ValueError(f'源日校准数据分区或预算重复：{manifest}')

    injected = read_upstream(trained, 'inject', expected_module='train')
    if injected != _input(day):
        raise ValueError(f'源模型和指定日期的主实验输入不一致：{trained}')
    group = read_upstream(injected, 'group', expected_module='inject')
    segment = read_upstream(group, 'segment', expected_module='group')
    rules = HardSegmentConfig.from_summary(_json(segment.parent / 'summary.json'))
    groups = read_table(group.parent / 'data', 'groups')
    cells = read_table(group.parent / 'data', 'cell_group_map', columns=['cell_key', 'group_id'])
    experts = read_table(trained.parent, 'expert_summary', columns=['group_id']).group_id
    groups = groups.loc[groups.group_id.isin(experts)].copy()
    state = torch.load(context, map_location='cpu', weights_only=True)
    if not experts.is_unique or sorted(groups.group_id) != sorted(experts) or sorted(state['groups']) != sorted(experts):
        raise ValueError(f'路由、专家和航班头的分组不一致：{trained}')
    for artifact in read_manifest(trained, 'train')['outputs']:
        if artifact['path'].startswith('models/') and artifact['path'].endswith(('/best.pt', '/stats.json')):
            if hash_file(trained.parent / artifact['path']) != artifact['sha256']:
                raise ValueError(f'源模型或归一化参数变化：{artifact["path"]}')

    validation = val.groupby('flight_id').agg(score=('score', 'max'), label=('segment_label', 'max'))
    normal = validation.loc[validation.label.eq(0), 'score'].to_numpy(dtype=float)
    budgets = []
    for cap in OOF_FLIGHT_CAPS:
        cutoff = caps[cap]
        if normal_score_threshold(normal, cap) != cutoff:
            raise ValueError(f'源日冻结阈值与正常验证航班不一致：{day}，预算={cap}')
        budgets.append(dict(budget=cap, threshold=cutoff, cal_normal=len(normal), cal_fp=int((normal > cutoff).sum())))
    provenance = dict(source=day, calibration=calibration, train=str(trained), group=str(group),
                      seed=_json(trained.parent / 'resolved_config.json')['global']['seed'],
                      context=str(context), context_sha256=hash_file(context), comparison='>', rules=rules.as_dict())
    return FrozenSource(trained, rules, groups, cells, state, budgets, provenance)


def _blocks(day: int, rules: HardSegmentConfig) -> list[tuple[Path, pd.DataFrame]]:
    """只复用符合源日切分规则的观测和边界。两套缓存均包含目标日所有划分。"""
    normal = WORK / 'cross21/scores' / f'm{day}'
    other = WORK / 'reviewer22' / f'm{day}'
    left, right = _json(normal / 'ready.json'), _json(other / 'ready.json')
    obs = _input(day).parent / 'data/observations.parquet'
    for entry in (left, right):
        if entry['config']['rules'] != rules.as_dict() or not Path(entry['config']['obs']).samefile(obs):
            raise ValueError(f'目标日缓存的观测来源或切分规则不符：{day}')
    if HardSegmentConfig.from_summary(left['info']) != rules:
        raise ValueError(f'目标日正常轨迹的硬切分不符：{normal}')
    first = read_table(normal, 'segments', columns=SEGMENTS).sort_values(['flight_id', 'ordinal'])
    if first.groupby('flight_id').points.sum().to_dict() != left['counts'] or len(first) != left['info']['segments']:
        raise ValueError(f'完整正常轨迹覆盖不符：{normal}')
    blocks = [(normal / 'input_observations.parquet', first)]
    rest = read_table(other, 'positive', columns=SEGMENTS)
    if (len(rest) != right['segments'] or rest.flight_id.nunique() != right['flights']
            or rest.points.sum() != right['points']):
        raise ValueError(f'标疑轨迹覆盖不符：{other}')
    seen = set()
    for part in right['parts']:
        path = other / f'part{part:03d}.parquet'
        meta = _json(path.with_suffix('.json'))
        ids = meta['flights']
        frame = rest.loc[rest.flight_id.isin(ids)]
        if (meta['day'] != day or meta['part'] != part or frame.flight_id.drop_duplicates().tolist() != ids
                or seen.intersection(ids) or len(frame) != meta['segments'] or frame.points.sum() != meta['n']):
            raise ValueError(f'分块轨迹顺序或点数不符：{path}')
        seen.update(ids)
        blocks.append((path, frame))
    if seen != set(rest.flight_id) or seen.intersection(left['counts']):
        raise ValueError(f'目标日存在遗漏或重复轨迹：{day}')
    return blocks


def _score_block(path: Path, frame: pd.DataFrame, pairs: pd.DataFrame,
                 trained: Path, logger: logging.Logger) -> pd.DataFrame:
    """只读取时间及六个原始字段，按完整片段切片，核对缓存内每段首点。"""
    observations = pd.read_parquet(path, columns=FEATURES)
    bounds = np.r_[0, frame.points.cumsum().to_numpy(dtype=np.int64)]
    if len(observations) != bounds[-1] or (np.diff(bounds) <= 0).any():
        raise ValueError(f'观测与片段边界不一致：{path}')
    times = observations.time_ns.to_numpy(dtype=np.int64)
    sequences = {}
    for i, row in enumerate(frame.itertuples(index=False)):
        lo, hi = bounds[i:i + 2]
        if _segment_id(row.flight_id, row.ordinal, row.cell_key, int(times[lo])) != row.segment_id:
            raise ValueError(f'片段首点与元数据错位：{path}，航班={row.flight_id}，片段={row.segment_id}')
        sequences[row.segment_id] = observations.iloc[lo:hi].reset_index(drop=True)
    routes = pairs.loc[frame.segment_id].reset_index()
    scores = score_pairs(routes, sequences, trained, [torch.device('cuda:0')], 1, 32, logger, joint_only=True)
    return scores[['segment_id', 'score']].rename(columns={'score': 'joint'})


def _evaluate(day: int, segments: pd.DataFrame, source: FrozenSource,
              output: Path, logger: logging.Logger) -> dict:
    """所有分数确定后再读目标日真值，按轨迹与片段分别核对 ID、点数和判决。"""
    truth = WORK / 'reviewer22' / f'm{day}'
    labels = read_table(truth, 'segments', columns=['segment_id', 'flight_id', 'points', 'segment_label'])
    segments = segments.merge(labels, on=['segment_id', 'flight_id', 'points'], how='outer', validate='one_to_one')
    if not segments.segment_label.isin((0, 1)).all() or not np.isfinite(segments.score).all():
        raise ValueError(f'目标日片段覆盖、真值或分数错误：{day}')
    flights = segments.groupby('flight_id').agg(score=('score', 'max'), label=('segment_label', 'max'),
                                                 segments=('segment_id', 'size'), records=('points', 'sum')).reset_index()
    expected = read_table(truth, 'flights', columns=['flight_id', 'flight_label', 'records', 'split'])
    flights = flights.merge(expected, on=['flight_id', 'records'], how='outer', validate='one_to_one')
    if not flights.label.eq(flights.flight_label).all() or set(flights.split) != {'train', 'val', 'test'}:
        raise ValueError(f'目标日轨迹覆盖、标签或点数不一致：{day}')
    rows = []
    for unit, frame, label in (('flight', flights, 'flight_label'), ('segment', segments, 'segment_label')):
        y = frame[label].to_numpy(dtype=int)
        values = frame.score.to_numpy(dtype=float)
        ranking = ranking_metrics(y, values)
        for budget in source.budgets:
            name = f"alarm_{round(100 * budget['budget'])}"
            frame[name] = (values > budget['threshold']).astype(np.int8)
            counts = binary_metrics(y, frame[name].to_numpy())
            row = dict(source=source.provenance['source'], target=day, seed=source.provenance['seed'],
                       unit=unit, **budget, **counts, **ranking)
            if unit == 'segment':
                peaks = frame.groupby('flight_id')[name].max()
                if not flights.flight_id.map(peaks).eq(flights[name]).all():
                    raise ValueError(f'片段和航班级报警不一致：{day}，{name}')
                row['localized_flights'] = int(frame.loc[frame[name].eq(1) & frame[label].eq(1), 'flight_id'].nunique())
            logger.info('跨日结果 %s', row)
            rows.append(row)
    write_table(segments, output, 'segment_scores')
    write_table(flights.drop(columns='label'), output, 'flight_scores')
    pd.DataFrame(rows).to_csv(output / 'metrics.csv', index=False)
    return dict(target=day, flights=len(flights), normal_flights=int(flights.flight_label.eq(0).sum()),
                abnormal_flights=int(flights.flight_label.eq(1).sum()), segments=len(segments),
                points=int(flights.records.sum()), rows=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description='单卡跨日评分，继承源日 B 的冻结航班误报阈值。')
    parser.add_argument('--source', required=True, type=int, choices=range(21, 28))
    parser.add_argument('--target', required=True, type=int, choices=range(21, 28))
    parser.add_argument('--calibration', required=True, help='源日校准 manifest.json，历史 5.21 使用 legacy66')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.source == args.target:
        parser.error('源日与目标日须不同')
    output = PathUtils.project_path(PROJECT_ROOT, args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    logger, log = setup_project_logging(console=True, name='cafad.oof.cross')
    started = perf_counter()
    try:
        with FileLock(output / 'cross.lock', timeout=0):
            if (output / 'summary.json').exists():
                raise FileExistsError(f'跨日实验已经完成，拒绝覆盖：{output}')
            if torch.cuda.device_count() != 1:
                raise ValueError('请将 CUDA_VISIBLE_DEVICES 绑定到一张空闲卡')
            torch.set_num_threads(1)
            source = _source(args.source, args.calibration)
            blocks = _blocks(args.target, source.rules)
            metadata = pd.concat([frame for _, frame in blocks], ignore_index=True)
            routes = _routing_pairs(metadata[['segment_id', 'cell_key']], source.groups, source.cells,
                                    source.rules, logger).set_index('segment_id', verify_integrity=True)
            logger.info('启动跨日评分：源=%s，目标=%d，片段=%d，路由=%s，输出=%s', source.provenance,
                        args.target, len(routes), routes.groupby(['group_id', 'route_mode']).size().to_dict(), output)
            scored = []
            for i, (path, frame) in enumerate(blocks, 1):
                begin = perf_counter()
                scored.append(_score_block(path, frame, routes, source.trained, logger))
                logger.info('跨日进度 %d/%d，输入=%s，片段=%d，耗时=%.2fs', i, len(blocks), path, len(frame),
                            perf_counter() - begin)
            joined = metadata.join(routes, on='segment_id', validate='one_to_one')
            joined = joined.merge(pd.concat(scored, ignore_index=True), on='segment_id', how='outer', validate='one_to_one')
            if len(joined) != len(metadata) or not np.isfinite(joined.joint).all():
                raise ValueError('跨日专家评分覆盖不完整')
            joined['score'] = score_context(joined[['group_id', 'flight_id', 'points', 'joint']], source.state)
            summary = _evaluate(args.target, joined, source, output, logger)
            write_json(output / 'summary.json', dict(**source.provenance, **summary, log=str(log),
                                                     elapsed_s=perf_counter() - started))
            logger.info('跨日完成，源日=%d，目标日=%d，输出=%s，耗时=%.2fs',
                        args.source, args.target, output, perf_counter() - started)
    except Exception:
        logger.exception('跨日评分失败，源日=%d，目标日=%d，配置=%s，输出=%s',
                         args.source, args.target, args.calibration, output)
        raise


if __name__ == '__main__':
    main()
