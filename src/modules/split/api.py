"""api.py | 2026-11-03 | split 模块参数、运行与落盘验收 | Codex."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from fractions import Fraction
from math import gcd, lcm
from pathlib import Path

import numpy as np
import pandas as pd
import duckdb

from src.app.arguments import ProjectArgumentParser
from src.app.artifacts import read_manifest
from src.app.contracts import ModuleResult, RunContext, ValidationReport
from src.app.tables import table_path, read_table, write_table
from src.utils.strings import PathUtils
from src.utils.env import Env


SPLIT_NAMES = ('train', 'val', 'test')
TRAJECTORY_KINDS = ('normal', 'abnormal')


def build_parser() -> argparse.ArgumentParser:
    """定义航班级分区的模块参数。"""
    parser = ProjectArgumentParser(prog='main.py -m split', description='按来源航班划分训练、验证和测试分区。')
    parser.add_argument('--input', required=True, type=Path, help='preprocess 模块已发布的 manifest.json')
    parser.add_argument('--ratios', type=float, nargs=3, default=(0.70, 0.15, 0.15), metavar=('TRAIN', 'VAL', 'TEST'),
                        help='训练、验证、测试比例。继承修复标签时，对无标疑和有标疑轨迹分别按此比例分配。')
    parser.add_argument('--spatial-grid-degrees', type=float, default=0.5,
                        help='按起始经纬度划分排序网格的宽度（度），同一网格内按起始时间排序')
    parser.add_argument('--normal-ratios', type=float, nargs=3, default=(0.50, 0.50, 0.95),
                        metavar=('TRAIN', 'VAL', 'TEST'),
                        help='各分区中计划保持正常的来源航班比例；与 --anomaly-ratios 逐列相加为 1')
    parser.add_argument('--anomaly-ratios', type=float, nargs=3, default=(0.50, 0.50, 0.05),
                        metavar=('TRAIN', 'VAL', 'TEST'),
                        help='各分区异常航班的目标比例；初筛异常先占配额，剩余由 inject 补足')
    return parser


def _counts(total: int, ratios: tuple[float, ...], labels: tuple[str, ...], *, require_each: bool) -> np.ndarray:
    """使用受最小类别数约束的最大余数法分配整数航班数。"""
    values = np.asarray(ratios, dtype=np.float64)
    if len(values) != len(labels) or not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1.0):
        raise ValueError(f'{"、".join(labels)} 的比例必须非负，且和为 1')
    active = values > 0
    if require_each and total < int(active.sum()):
        raise ValueError(f'航班数 {total} 不足以给 {"、".join(np.asarray(labels)[active])} 各分配至少一个来源航班')
    raw = values * total
    counts = np.floor(raw).astype(np.int64)
    for index in np.argsort(-(raw - counts), kind='stable')[:total - int(counts.sum())]:
        counts[index] += 1
    if require_each:
        for missing_index in np.flatnonzero(active & (counts == 0)):
            donor_candidates = np.flatnonzero(counts > 1)
            if not len(donor_candidates):
                raise ValueError('比例约束无法为每个要求的类别保留至少一个来源航班')
            donor_index = donor_candidates[np.argmax(counts[donor_candidates])]
            counts[donor_index] -= 1
            counts[missing_index] += 1
    return counts


def _plan_counts(split_counts: np.ndarray, normal_ratios: tuple[float, float, float],
                 anomaly_ratios: tuple[float, float, float]) -> np.ndarray:
    """为每个分区分配未来正常和异常航班计划，异常只在 inject 后成为真实标签。"""
    normal = np.asarray(normal_ratios, dtype=np.float64)
    anomaly = np.asarray(anomaly_ratios, dtype=np.float64)
    if (len(normal) != len(SPLIT_NAMES) or len(anomaly) != len(SPLIT_NAMES)
            or not np.isfinite(normal).all() or not np.isfinite(anomaly).all()
            or (normal < 0).any() or (anomaly < 0).any() or not np.allclose(normal + anomaly, 1.0)):
        raise ValueError('每个训练／验证／测试分区中的正常与异常比例必须非负，且相加为 1')
    return np.asarray([
        _counts(int(total), (float(normal[index]), float(anomaly[index])), TRAJECTORY_KINDS, require_each=True)
        for index, total in enumerate(split_counts)
    ], dtype=np.int64)


def _minimum_injection_points() -> int:
    """读取全局注入资格下限；该值与协议最长事件及上下文约束须一致。"""
    minimum = Env.get_int('injection_minimum_trajectory_points')
    if minimum < 1:
        raise ValueError('injection_minimum_trajectory_points 必须为正整数')
    return minimum


def _cycle(ratios: tuple[float, ...], labels: tuple[str, ...]) -> list[str]:
    """将比例化成最简整数周期，按用户指定的类别顺序排列。"""
    fractions = [Fraction(str(value)).limit_denominator(1000) for value in ratios]
    denominator = lcm(*(value.denominator for value in fractions))
    counts = [value.numerator * (denominator // value.denominator) for value in fractions]
    divisor = gcd(*counts)
    if divisor == 0 or sum(counts) // divisor > 10_000:
        raise ValueError('划分比例形成的整数周期过长，请使用较简洁的比例')
    return [label for label, count in zip(labels, counts, strict=True) for _ in range(count // divisor)]


def _ordered_labels(total: int, ratios: tuple[float, ...], labels: tuple[str, ...]) -> list[str]:
    """按最简整数比例依次循环，最后不足一个周期时保留前缀。"""
    cycle = _cycle(ratios, labels)
    return [cycle[index % len(cycle)] for index in range(total)]


def _spatiotemporal_order(flights: pd.DataFrame, source_dir: Path, grid: float, logger: object) -> pd.DataFrame:
    """取每架航班首时刻的首条观测，同网格内按时间和运动字段稳定排序。"""
    if not np.isfinite(grid) or grid <= 0:
        raise ValueError('--spatial-grid-degrees 必须为有限正数')
    source = table_path(source_dir, 'observations')
    if not source.is_file():
        raise FileNotFoundError(f'缺少用于提取航班起点的观测表：{source}')
    logger.info('读取航班起点用于时空排序：航班=%d；观测=%s；网格=%.6f度', len(flights), source, grid)
    with duckdb.connect(':memory:') as connection:
        connection.execute("SET memory_limit='4GB'")
        connection.execute('SET threads=4')
        connection.execute('SET enable_progress_bar=false')
        connection.register('flight_starts', flights[['flight_id', 'start_time_ns']])
        starts = connection.execute('''
            SELECT o.flight_id,
                   arg_min(struct_pack(lon := o.longitude_deg, lat := o.latitude_deg,
                       altitude := o.geometric_altitude_m, speed := o.speed_mps,
                       heading := o.heading_deg), o.source_row_index) AS first_point
            FROM read_parquet(?) o JOIN flight_starts f
              ON o.flight_id = f.flight_id AND o.time_ns = f.start_time_ns
            GROUP BY o.flight_id
        ''', [str(source)]).fetchdf()
    if len(starts) != len(flights):
        found = set(starts['flight_id'].astype(str))
        missing = flights.loc[~flights['flight_id'].astype(str).isin(found), 'flight_id'].astype(str).tolist()
        raise ValueError(f'无法找到航班首条观测：数量={len(missing)}；示例={missing[:10]}；文件={source}')
    details = pd.DataFrame(starts.pop('first_point').tolist(), index=starts.index)
    ordered = flights.merge(pd.concat([starts, details], axis=1), on='flight_id', validate='one_to_one')
    for name in ('lon', 'lat', 'altitude', 'speed', 'heading'):
        ordered[name] = pd.to_numeric(ordered[name], errors='coerce')
    invalid = ~np.isfinite(ordered[['lon', 'lat']]).all(axis=1)
    if invalid.any():
        raise ValueError(f'航班起点经纬度无效：数量={int(invalid.sum())}；示例={ordered.loc[invalid, "flight_id"].head(10).tolist()}')
    ordered['_grid_lon'] = np.floor((ordered['lon'] + 180) / grid).astype('int64')
    ordered['_grid_lat'] = np.floor((ordered['lat'] + 90) / grid).astype('int64')
    ordered['heading'] = ordered['heading'] % 360
    result = ordered.sort_values(['_grid_lon', '_grid_lat', 'start_time_ns', 'altitude', 'speed', 'heading', 'flight_id'],
                                 kind='stable', na_position='last').reset_index(drop=True)
    logger.debug('时空排序完成：航班=%d；网格=%d；起点字段空值=%s；示例=%s', len(result),
                 len(result[['_grid_lon', '_grid_lat']].drop_duplicates()),
                 result[['altitude', 'speed', 'heading']].isna().sum().to_dict(),
                 result[['flight_id', '_grid_lon', '_grid_lat', 'start_time_ns']].head(5).to_dict('records'))
    return result


def _injection_plan(partition: pd.DataFrame, normal_ratio: float, abnormal_ratio: float) -> list[str]:
    """先计入初筛异常，再按时空顺序从合格未标记航班中补人工注入名额。"""
    prechecked = partition['precheck_abnormal'].to_numpy(dtype=bool)
    eligible = partition['injection_eligible'].to_numpy(dtype=bool) & ~prechecked
    scheduled = _ordered_labels(len(partition), (normal_ratio, abnormal_ratio), TRAJECTORY_KINDS)
    desired = min(max(scheduled.count('abnormal') - int(prechecked.sum()), 0), int(eligible.sum()))
    selected: set[int] = set()
    for index, value in enumerate(scheduled):
        if len(selected) >= desired:
            break
        if value == 'abnormal' and eligible[index]:
            selected.add(index)
    missed = [index for index, value in enumerate(scheduled) if value == 'abnormal' and not eligible[index]]
    for start in missed:
        if len(selected) >= desired:
            break
        for offset in range(1, len(partition) + 1):
            index = (start + offset) % len(partition)
            if eligible[index] and index not in selected:
                selected.add(index)
                break
    for index in np.flatnonzero(eligible):
        if len(selected) >= desired:
            break
        selected.add(int(index))
    return ['abnormal' if index in selected else 'normal' for index in range(len(partition))]


def _nearest_position(candidates: list[int], index: int) -> int:
    """返回时空排序中最近的候选位置，可用于从候选列表移除该航班。"""
    pos = bisect_left(candidates, index)
    return min((i for i in (pos - 1, pos) if 0 <= i < len(candidates)),
               key=lambda i: abs(candidates[i] - index))


def _rebalance_precheck(ordered: pd.DataFrame, quotas: np.ndarray) -> int:
    """训练或验证的初筛数超额时，在两者之间近邻互换以保留注入名额。"""
    names = SPLIT_NAMES[:2]
    counts = np.asarray([int((ordered['split'].eq(name) & ordered['precheck_abnormal']).sum())
                         for name in names])
    if not (counts > quotas).any() or counts.sum() > quotas.sum():
        return 0
    # 整体名额充足时，让两个分区按目标异常量分摊已知异常，均可保留比例相近的人工名额。
    balanced = _counts(int(counts.sum()), tuple(quotas / quotas.sum()), names, require_each=False)
    source, destination = (0, 1) if counts[0] > balanced[0] else (1, 0)
    swaps = int(counts[source] - balanced[source])
    if not swaps:
        return 0
    source_mask = ordered['split'].eq(names[source]) & ordered['precheck_abnormal']
    target_mask = ordered['split'].eq(names[destination]) & ~ordered['precheck_abnormal']
    candidates = ordered.index[target_mask].tolist()
    # 候选距离相同时沿既有顺序交换，尽量缩小对地理、时间分布的影响。
    flagged = sorted(ordered.index[source_mask],
                     key=lambda index: abs(candidates[_nearest_position(candidates, index)] - index))
    for index in flagged[:swaps]:
        replacement = candidates.pop(_nearest_position(candidates, index))
        ordered.loc[[index, replacement], 'split'] = [names[destination], names[source]]
    return swaps


def _observed_counts(source_dir: Path, workers: int) -> pd.DataFrame:
    """按轨迹内原始行序统计已有标疑点和连续标疑段。"""
    with duckdb.connect(':memory:') as db:
        db.execute("SET memory_limit='4GB'")
        db.execute('SET threads = ?', [workers])
        return db.execute("""
            WITH flagged AS (
                SELECT flight_id, source_row_index,
                       source_row_index - row_number() OVER (
                           PARTITION BY flight_id ORDER BY source_row_index
                       ) AS run_key
                FROM read_parquet(?) WHERE injected_label = 1
            ), runs AS (
                SELECT flight_id, count(*) AS points FROM flagged GROUP BY flight_id, run_key
            )
            SELECT flight_id, sum(points)::BIGINT AS suspect_points,
                   count(*) FILTER (WHERE points = 1) AS singleton_runs,
                   count(*) FILTER (WHERE points > 1) AS consecutive_runs
            FROM runs GROUP BY flight_id
        """, [str(table_path(source_dir, 'observations'))]).fetchdf()


def _observed_split(context: RunContext, args: argparse.Namespace, flights: pd.DataFrame,
                    source_dir: Path, input_manifest: Path) -> ModuleResult:
    """保持同源轨迹同分区，并尽量贴近两类轨迹各自的分配比例。"""
    rows = flights[['flight_id', 'icao', 'call', 'records']].copy()
    if 'source_trajectory_id' in flights:
        rows['source_trajectory_id'] = flights['source_trajectory_id'].astype('string')
    else:
        # S1 按日、ICAO 和呼号分桶，S2 追加拆分序号。
        rows['source_trajectory_id'] = rows['flight_id'].str.extract(
            r'^(m\d{2}_.+)_\d+(?:_(?:gnd|air|tk|de))?$', expand=False)
    if rows['source_trajectory_id'].isna().any() or rows['source_trajectory_id'].str.strip().eq('').any():
        raise ValueError('修复数据缺少可识别的原始轨迹 ID')
    points = _observed_counts(source_dir, context.workers)
    if not points['flight_id'].isin(rows['flight_id']).all():
        raise ValueError('标疑点对应的轨迹不在航班表中')
    rows = rows.merge(points, on='flight_id', how='left', validate='one_to_one')
    columns = ['suspect_points', 'singleton_runs', 'consecutive_runs']
    rows[columns] = rows[columns].fillna(0).astype('int64')
    rows['flight_label'] = rows['suspect_points'].gt(0).astype('int8')
    groups = (rows.groupby(['source_trajectory_id', 'flight_label']).size().unstack(fill_value=0)
              .reindex(columns=[0, 1], fill_value=0))
    if len(groups) < len(SPLIT_NAMES):
        raise ValueError('至少需要三条独立的原始轨迹才能划分训练、验证和测试集')
    targets = np.asarray(args.ratios)[:, None] * groups.sum().to_numpy()[None, :]
    assigned = np.zeros_like(targets)
    weights = np.maximum(targets, 1.)
    values = groups.to_numpy()
    shuffled = np.random.default_rng(context.seed).permutation(len(groups))
    order = shuffled[np.argsort(-values[shuffled].sum(axis=1), kind='stable')]
    destination = np.empty(len(groups), dtype=np.int8)
    for position, index in enumerate(order):
        sizes = values[index]
        cost = ((sizes ** 2 + 2 * sizes * (assigned - targets)) / weights).sum(axis=1)
        empty = assigned.sum(axis=1) == 0
        if len(order) - position == int(empty.sum()):
            cost[~empty] = np.inf
        selected = int(np.argmin(cost))
        destination[index] = selected
        assigned[selected] += sizes
    rows['split'] = rows['source_trajectory_id'].map(pd.Series(
        np.asarray(SPLIT_NAMES)[destination], index=groups.index))
    if set(rows['split']) != set(SPLIT_NAMES):
        raise ValueError('同源轨迹的数量或大小无法覆盖三个分区')
    rows['injection_plan'] = 'observed'
    rows['injection_eligible'] = False
    rows['injection_skip_reason'] = 'inherited_repair_labels'
    rows['precheck_abnormal'] = False
    stats = {}
    for name, part in rows.groupby('split'):
        total_points = int(part['records'].sum())
        suspect_points = int(part['suspect_points'].sum())
        stats[name] = {'flights': len(part), 'suspect_flights': int(part['flight_label'].sum()),
                       'points': total_points, 'suspect_points': suspect_points,
                       'suspect_point_ratio': suspect_points / total_points,
                       'singleton_runs': int(part['singleton_runs'].sum()),
                       'consecutive_runs': int(part['consecutive_runs'].sum())}
    output = context.staging_dir / 'data'
    output.mkdir()
    write_table(rows.drop(columns=['records', *columns]), output, 'splits')
    context.logger.info('继承标签划分完成：输入=%s；同源组=%d；种子=%d；分区统计=%s',
                        input_manifest, len(groups), context.seed, stats)
    return ModuleResult(summary={'input_manifest': str(input_manifest), 'flights': len(rows),
                                 'split_strategy': 'observed_source_group_stratified',
                                 'label_origin': 'repair_state_minus_one', 'synthetic_injection': False,
                                 'ratios': list(args.ratios), 'seed': context.seed,
                                 **{f'{name}_flights': stats[name]['flights'] for name in SPLIT_NAMES},
                                 'observed_split_counts': stats}, dependencies=(input_manifest,))


def run(context: RunContext, args: argparse.Namespace) -> ModuleResult:
    """从 preprocess 的航班清单产生稳定、互斥的 split 表。"""
    input_manifest = PathUtils.project_path(context.project_root, args.input).resolve()
    manifest = read_manifest(input_manifest, expected_module='preprocess')
    if manifest.get('dataset_id') != context.dataset_id:
        raise ValueError('上游数据集身份与本次从 --input 自动识别的身份不一致')
    source_dir = input_manifest.parent / 'data'
    flights = read_table(source_dir, 'flights', dtype={'flight_id': 'string', 'icao': 'string', 'call': 'string'})
    if flights.empty or flights['flight_id'].duplicated().any():
        raise ValueError('上游航班表为空或 flight_id 不唯一')
    if (np.asarray(args.ratios, dtype=np.float64) <= 0).any():
        raise ValueError('训练、验证和测试三个分区比例必须均大于 0')
    _counts(len(flights), tuple(args.ratios), SPLIT_NAMES, require_each=True)
    if manifest.get('synthetic_injection') is False and manifest.get('label_origin') == 'repair_state_minus_one':
        return _observed_split(context, args, flights, source_dir, input_manifest)
    if not (table_path(source_dir, 'precheck_flights')).is_file():
        raise ValueError('preprocess 产物缺少跳变初筛表，请先重新执行预处理')
    flagged = read_table(source_dir, 'precheck_flights', dtype={'flight_id': 'string'})
    _plan_counts(np.ones(3, dtype=np.int64) * 2, tuple(args.normal_ratios), tuple(args.anomaly_ratios))
    minimum_points = _minimum_injection_points()
    context.logger.debug('split 输入：manifest=%s；航班=%d；比例=%s；计划正常=%s；计划异常=%s；最小点数=%d',
                         input_manifest, len(flights), args.ratios, args.normal_ratios, args.anomaly_ratios,
                         minimum_points)
    if 'start_time_ns' not in flights or flights['start_time_ns'].isna().any():
        raise ValueError('航班表缺少有效 start_time_ns，无法按起始时间分配')
    ordered = _spatiotemporal_order(flights, source_dir, args.spatial_grid_degrees, context.logger)
    ordered['precheck_abnormal'] = ordered['flight_id'].isin(flagged['flight_id'])
    ordered['split'] = _ordered_labels(len(ordered), tuple(args.ratios), SPLIT_NAMES)
    # 用正常航班替换测试槽内的可疑航班，保持三个集合的航班数不变。
    test_bad = ordered.index[ordered['split'].eq('test') & ordered['precheck_abnormal']].tolist()
    candidates = ordered.index[ordered['split'].ne('test') & ~ordered['precheck_abnormal']].tolist()
    if len(candidates) < len(test_bad):
        raise ValueError('未初筛异常的航班不足以填满测试集，请调整划分比例')
    for bad in test_bad:
        replacement = candidates.pop(_nearest_position(candidates, bad))
        ordered.loc[bad, 'split'], ordered.loc[replacement, 'split'] = ordered.loc[replacement, 'split'], 'test'
    counts = np.asarray([int(ordered['split'].eq(name).sum()) for name in SPLIT_NAMES])
    if (counts == 0).any():
        raise ValueError('航班数不足以按指定比例周期覆盖训练、验证和测试集，请调整比例或增加数据')
    requested_plans = np.asarray([
        [labels.count(kind) for kind in TRAJECTORY_KINDS]
        for labels in (_ordered_labels(int(counts[index]), (float(args.normal_ratios[index]),
                          float(args.anomaly_ratios[index])), TRAJECTORY_KINDS) for index in range(3))
    ])
    rebalance_swaps = _rebalance_precheck(ordered, requested_plans[:2, 1])
    if rebalance_swaps:
        context.logger.info('训练和验证初筛异常配额再平衡：互换航班对数=%d', rebalance_swaps)
    partitions: list[pd.DataFrame] = []
    for index, split_name in enumerate(SPLIT_NAMES):
        partition = ordered.loc[ordered['split'].eq(split_name)].copy().reset_index(drop=True)
        partition['injection_eligible'] = partition['records'].ge(minimum_points)
        partition['injection_skip_reason'] = np.where(
            partition['injection_eligible'], '', f'points_below_minimum_{minimum_points}',
        )
        partition['injection_plan'] = _injection_plan(
            partition, float(args.normal_ratios[index]), float(args.anomaly_ratios[index]),
        )
        partitions.append(partition)
    result = pd.concat(partitions, ignore_index=True)[
        ['flight_id', 'split', 'injection_plan', 'injection_eligible', 'injection_skip_reason', 'precheck_abnormal']
    ]
    result['flight_label'] = (result['injection_plan'].eq('abnormal') | result['precheck_abnormal']).astype('int8')
    result = result.merge(flights[['flight_id', 'icao', 'call']], on='flight_id', validate='one_to_one')
    output = context.staging_dir / 'data'
    output.mkdir()
    write_table(result, output, 'splits')
    requested_plan_summary = {
        split_name: {kind: int(requested_plans[split_index, kind_index]) for kind_index, kind in enumerate(TRAJECTORY_KINDS)}
        for split_index, split_name in enumerate(SPLIT_NAMES)
    }
    actual_plan_summary = {
        split_name: {kind: int(((result['split'] == split_name) & (result['injection_plan'] == kind)).sum())
                     for kind in TRAJECTORY_KINDS}
        for split_name in SPLIT_NAMES
    }
    anomaly_origins = {}
    for split_name in SPLIT_NAMES:
        part = result.loc[result['split'].eq(split_name)]
        initial = int(part['precheck_abnormal'].sum())
        injected = actual_plan_summary[split_name]['abnormal']
        target = requested_plan_summary[split_name]['abnormal']
        anomaly_origins[split_name] = {'target': target, 'precheck': initial, 'planned_injection': injected,
                                       'labels_abnormal': initial + injected}
        if initial + injected != target:
            context.logger.warning('分区异常标签偏离配额：分区=%s；目标=%d；初筛=%d；人工计划=%d；未标记合格=%d',
                                   split_name, target, initial, injected,
                                   int((part['injection_eligible'] & ~part['precheck_abnormal']).sum()))
    summary: dict[str, object] = {
        'input_manifest': str(input_manifest), 'flights': int(len(result)),
        'train_flights': int(counts[0]), 'val_flights': int(counts[1]), 'test_flights': int(counts[2]),
        'ratios': list(args.ratios), 'normal_ratios': list(args.normal_ratios),
        'anomaly_ratios': list(args.anomaly_ratios), 'injection_minimum_trajectory_points': minimum_points,
        'requested_injection_plan_counts': requested_plan_summary, 'injection_plan_counts': actual_plan_summary,
        'abnormal_flight_counts': anomaly_origins,
        'injection_ineligible_flights': int((~result['injection_eligible']).sum()), 'seed': context.seed,
        'split_strategy': 'spatiotemporal_grid_ratio_cycle', 'injection_plan_strategy': 'spatiotemporal_grid_ratio_cycle',
        'spatial_grid_degrees': args.spatial_grid_degrees,
        'precheck_abnormal_flights': int(result['precheck_abnormal'].sum()), 'precheck_test_swaps': len(test_bad),
        'precheck_train_val_swaps': rebalance_swaps,
    }
    context.logger.info('航班划分完成：train=%d，val=%d，test=%d；最小注入点数=%d；异常航班来源=%s；短轨迹=%d',
                        counts[0], counts[1], counts[2], minimum_points, anomaly_origins,
                        int((~result['injection_eligible']).sum()))
    return ModuleResult(summary=summary, dependencies=(input_manifest,))


def validate_outputs(context: RunContext, args: argparse.Namespace, result: ModuleResult) -> ValidationReport:
    """检查分区表对所有来源航班覆盖一次且标签合法。"""
    table = read_table(context.staging_dir / 'data', 'splits', dtype={'flight_id': 'string'})
    if table.empty or table['flight_id'].duplicated().any():
        raise ValueError('split 表为空或 flight_id 重复')
    allowed = set(SPLIT_NAMES)
    if set(table['split']) - allowed:
        raise ValueError('split 表存在未知分区标签')
    if result.summary.get('split_strategy') == 'observed_source_group_stratified':
        if (len(table) != result.summary['flights'] or set(table['split']) != allowed
                or table['source_trajectory_id'].isna().any() or not table['flight_label'].isin([0, 1]).all()
                or not table['injection_plan'].eq('observed').all()
                or table['injection_eligible'].any()
                or table.groupby('source_trajectory_id', dropna=False)['split'].nunique().gt(1).any()):
            raise ValueError('继承标签划分存在无效分区、标签、注入计划或同源轨迹泄漏')
        for name, part in table.groupby('split'):
            stats = result.summary['observed_split_counts'][name]
            if (len(part), int(part['flight_label'].sum())) != (stats['flights'], stats['suspect_flights']):
                raise ValueError(f'继承标签分区统计不一致：{name}')
        return ValidationReport(checks={'flights': len(table), 'source_group_disjoint': True,
                                        'observed_split_counts': result.summary['observed_split_counts']})
    if 'precheck_abnormal' not in table or (table['split'].eq('test') & table['precheck_abnormal']).any():
        raise ValueError('初筛可疑航班不得进入测试集')
    expected_labels = (table['injection_plan'].eq('abnormal') | table['precheck_abnormal']).astype('int8')
    if 'flight_label' not in table or not table['flight_label'].eq(expected_labels).all():
        raise ValueError('航班标签与注入计划或初筛异常标记不一致')
    required = {'injection_plan', 'injection_eligible', 'injection_skip_reason'}
    if not required.issubset(table.columns) or set(table['injection_plan']) - set(TRAJECTORY_KINDS):
        raise ValueError('split 表缺少或包含无效的注入资格／计划字段')
    if (np.asarray(args.ratios, dtype=np.float64) <= 0).any():
        raise ValueError('训练、验证和测试三个分区比例必须均大于 0')
    minimum_points = _minimum_injection_points()
    if table.loc[~table['injection_eligible'], 'injection_plan'].ne('normal').any():
        raise ValueError('点数不足的航班不得计划为异常注入')
    if (table['precheck_abnormal'] & table['injection_plan'].eq('abnormal')).any():
        raise ValueError('初筛异常航班不能再计划人工注入')
    if table.loc[~table['injection_eligible'], 'injection_skip_reason'].fillna('').ne(f'points_below_minimum_{minimum_points}').any():
        raise ValueError('点数不足航班的跳过原因不一致')
    if table.loc[table['injection_eligible'], 'injection_skip_reason'].astype('string').fillna('').ne('').any():
        raise ValueError('合格航班不应携带跳过原因')
    actual = table.groupby(['split', 'injection_plan']).size()
    for split_index, split_name in enumerate(SPLIT_NAMES):
        total = int(table['split'].eq(split_name).sum())
        requested_abnormal = _ordered_labels(total, (float(args.normal_ratios[split_index]),
                                             float(args.anomaly_ratios[split_index])), TRAJECTORY_KINDS).count('abnormal')
        actual_abnormal = int(actual.get((split_name, 'abnormal'), 0))
        part = table.loc[table['split'].eq(split_name)]
        eligible = int((part['injection_eligible'] & ~part['precheck_abnormal']).sum())
        initial = int(part['precheck_abnormal'].sum())
        expected = min(max(requested_abnormal - initial, 0), eligible)
        if actual_abnormal != expected:
            raise ValueError(f'人工注入计划与分区余量不符：分区={split_name}；计划={actual_abnormal}；预期={expected}')
    counts = table['split'].value_counts().to_dict()
    return ValidationReport(checks={'flights': int(len(table)), 'split_counts': {str(key): int(value) for key, value in counts.items()},
                                    'injection_plan_counts': result.summary['injection_plan_counts'],
                                     'injection_minimum_trajectory_points': minimum_points,
                                    'flight_level_disjoint': True})
