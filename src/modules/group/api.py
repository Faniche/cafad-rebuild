"""api.py | 2026-11-15 | 高度、时间与空间分组及冻结路由 | Codex."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from pyarrow import compute, parquet

from src.app.arguments import ProjectArgumentParser
from src.app.artifacts import read_manifest, read_upstream
from src.app.contracts import ModuleResult, RunContext, ValidationReport
from src.app.tables import read_table, table_path, write_table
from src.utils.strings import PathUtils
from .merge import CELL_GROUP_COLUMNS, LOW_SUPPORT, MERGE_EVENT_COLUMNS, merge_hard_cells


GROUP_COLUMNS = ('group_id', 'expert_id', 'cell_key', 'height_band', 'time_bucket', 'longitude_cell', 'latitude_cell',
                 'members', 'routing_members', 'reference_flights', 'base_cells', 'min_time_bucket', 'max_time_bucket',
                 'min_longitude_cell', 'max_longitude_cell', 'min_latitude_cell', 'max_latitude_cell', 'support_status')
ROUTING_COLUMNS = ('group_id', 'segment_id', 'flight_id', 'cell_key')
REFERENCE_COLUMNS = ('group_id', 'segment_id', 'flight_id', 'cell_key', 'ordinal')
ASSIGNMENT_COLUMNS = ('segment_id', 'flight_id', 'cell_key', 'segment_label', 'group_id', 'expert_id', 'route_mode')
EXCLUSION_COLUMNS = ('segment_id', 'flight_id', 'cell_key', 'segment_label', 'reason')


def build_parser() -> argparse.ArgumentParser:
    """定义细分门槛、目标支持量及合并跨度偏好。"""
    parser = ProjectArgumentParser(prog='main.py -m group', description='按高度、连续时间和相邻经纬网格分组。')
    parser.add_argument('--input', required=True, type=Path, help='segment 模块已发布的 manifest.json')
    parser.add_argument('--min-group-members', type=int, default=2, help='细分后的最少训练片段数。整层支持不足时保留一个组')
    parser.add_argument('--min-reference-flights', type=int, default=2, help='细分后的最少不同训练航班数')
    parser.add_argument('--merge-target-members', type=int, default=8, help='片段数平衡程度相同时参考的目标训练片段数')
    parser.add_argument('--merge-target-reference-flights', type=int, default=4,
                        help='片段数平衡程度相同时参考的目标不同训练航班数')
    parser.add_argument('--merge-max-time-buckets', type=int, default=2,
                        help='优先的连续时间桶跨度。样本不足时可以合并更多相邻时段')
    parser.add_argument('--merge-max-grid-cells', type=int, default=3,
                        help='优先的经纬方向格数。空间切口平衡程度相同时选择更少超出此跨度的切口')
    return parser


def read_segment_store_data(data_dir: Path) -> pd.DataFrame:
    """只读取建立分组所需的片段元数据，不加载轨迹点或逐点映射。"""
    required_segments = {'segment_id', 'flight_id', 'ordinal', 'cell_key', 'height_band', 'time_bucket',
                         'longitude_cell', 'latitude_cell', 'segment_label', 'split', 'injection_plan'}
    segments = read_table(data_dir, 'segments', dtype={'segment_id': 'string', 'flight_id': 'string'})
    if not required_segments.issubset(segments.columns) or segments['segment_id'].duplicated().any():
        raise ValueError('segment 产物缺少硬分组所需字段，或片段 ID 不唯一')
    return segments


def _read_segment_store(path: Path) -> pd.DataFrame:
    """校验上游身份后返回 segment 数据表。"""
    manifest = read_manifest(path, expected_module='segment')
    if manifest.get('dataset_id') is None:
        raise ValueError('segment 清单数据集身份无效')
    return read_segment_store_data(path.parent / 'data')


def _observation_bounds(source: Path) -> dict[str, object]:
    """优先读取 Parquet 行组统计，缺少统计的字段按列补读。"""
    file = parquet.ParquetFile(source)
    result: dict[str, object] = {'points': file.metadata.num_rows}
    fields = {
        'time_ns': ('earliest_time', 'latest_time'),
        'longitude_deg': ('min_longitude_deg', 'max_longitude_deg'),
        'latitude_deg': ('min_latitude_deg', 'max_latitude_deg'),
        'geometric_altitude_m': ('min_altitude_m', 'max_altitude_m'),
    }
    for field, (low, high) in fields.items():
        if field not in file.schema.names:
            raise ValueError(f'观测表缺少范围统计字段：文件={source}；字段={field}')
        index = file.schema.names.index(field)
        ranges = []
        for row in range(file.metadata.num_row_groups):
            stats = file.metadata.row_group(row).column(index).statistics
            if stats is not None and stats.has_min_max:
                ranges.append((stats.min, stats.max))
            else:
                projected = file.read_row_group(row, columns=[field]).column(0)
                values = compute.min_max(projected).as_py()
                if values['min'] is not None:
                    ranges.append((values['min'], values['max']))
        if not ranges:
            raise ValueError(f'观测字段没有有效范围：文件={source}；字段={field}')
        lower, upper = min(a for a, _ in ranges), max(b for _, b in ranges)
        if field == 'time_ns':
            result[low] = pd.to_datetime(lower, unit='ns', utc=True).isoformat()
            result[high] = pd.to_datetime(upper, unit='ns', utc=True).isoformat()
        else:
            result[low], result[high] = float(lower), float(upper)
    return result


def _height_band_support(segments: pd.DataFrame, groups: pd.DataFrame) -> list[dict[str, object]]:
    """公布每层总支持和各个有观测的基础时间桶支持。"""
    result = []
    for height, band in segments.groupby('height_band', sort=True, observed=True):
        bucket = band.groupby('time_bucket', sort=True, observed=True)['flight_id'].agg(['size', 'nunique'])
        band_groups = groups.loc[groups['height_band'].eq(height)]
        result.append({
            'height_band': int(height), 'segments': len(band), 'reference_flights': int(band['flight_id'].nunique()),
            'groups': len(band_groups), 'low_support_group': bool(band_groups['support_status'].eq(LOW_SUPPORT).any()),
            'time_buckets': [{'bucket': int(index), 'segments': int(count), 'reference_flights': int(flights)}
                             for index, count, flights in bucket.itertuples()],
        })
    return result


def _references(normal: pd.DataFrame) -> pd.DataFrame:
    """同一基础单元中每个原始航班只留最早一个正常片段。"""
    return (normal.sort_values(['cell_key', 'flight_id', 'ordinal', 'segment_id'], kind='stable')
            .drop_duplicates(['cell_key', 'flight_id'], keep='first'))


def _group_references(rows: pd.DataFrame) -> pd.DataFrame:
    """对合并后的组再次按航班去重，避免同航班跨基础单元重复进入一份记忆。"""
    return (rows.sort_values(['group_id', 'flight_id', 'ordinal', 'segment_id'], kind='stable')
            .drop_duplicates(['group_id', 'flight_id'], keep='first'))


def _assign(rows: pd.DataFrame, cell_groups: pd.DataFrame, route_mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按基础 cell_key 映射至唯一最终组；未被有效正常组覆盖的片段显式排除。"""
    lookup = cell_groups.loc[cell_groups['group_id'].notna()].set_index('cell_key')[['group_id', 'expert_id']]
    merged = rows.merge(lookup, on='cell_key', how='left', validate='many_to_one')
    assigned = merged.loc[merged['group_id'].notna(), ['segment_id', 'flight_id', 'cell_key', 'segment_label', 'group_id', 'expert_id']].copy()
    assigned['route_mode'] = route_mode
    excluded = merged.loc[merged['group_id'].isna(), ['segment_id', 'flight_id', 'cell_key', 'segment_label']].copy()
    excluded['reason'] = 'hard_cell_without_normal_reference'
    return assigned.loc[:, ASSIGNMENT_COLUMNS], excluded.loc[:, EXCLUSION_COLUMNS]


def run(context: RunContext, args: argparse.Namespace) -> ModuleResult:
    """按高度、时间、空间划分全部训练片段，并冻结唯一专家路由。"""
    input_manifest = PathUtils.project_path(context.project_root, args.input).resolve()
    segments = _read_segment_store(input_manifest)
    training = segments.loc[segments['split'].eq('train')].copy()
    if training.empty:
        raise ValueError('没有训练片段可建立硬时空专家组')
    preprocess = read_upstream(read_upstream(input_manifest, 'split'), 'preprocess')
    bounds = _observation_bounds(table_path(preprocess.parent / 'data', 'observations'))
    context.logger.info('预处理观测范围：%s', bounds)
    cell_groups, groups, merge_events = merge_hard_cells(
        training, minimum_members=args.min_group_members, minimum_flights=args.min_reference_flights,
        target_members=args.merge_target_members, target_flights=args.merge_target_reference_flights,
        max_time_buckets=args.merge_max_time_buckets, max_grid_cells=args.merge_max_grid_cells,
    )
    groups.insert(1, 'expert_id', range(len(groups)))
    groups['routing_members'] = groups['members']
    groups = groups.loc[:, GROUP_COLUMNS]
    cell_groups = cell_groups.merge(groups[['group_id', 'expert_id']], on='group_id', how='left', validate='many_to_one')
    available_cells = cell_groups.loc[cell_groups['group_id'].notna(), ['group_id', 'cell_key']]
    routing = training.merge(available_cells, on='cell_key', how='inner', validate='many_to_one')
    routing = routing.loc[:, ROUTING_COLUMNS]
    references = _group_references(routing.merge(training[['segment_id', 'ordinal']], on='segment_id', validate='one_to_one'))
    references = references.loc[:, REFERENCE_COLUMNS]
    train, train_exclusions = _assign(segments.loc[segments['split'].eq('train')], cell_groups, 'hard_exact')
    validation, validation_exclusions = _assign(segments.loc[segments['split'].eq('val')], cell_groups, 'hard_exact')
    exclusions = pd.concat((train_exclusions, validation_exclusions), ignore_index=True)
    data = context.staging_dir / 'data'; data.mkdir()
    write_table(groups, data, 'groups')
    write_table(cell_groups.loc[:, (*CELL_GROUP_COLUMNS, 'expert_id')], data, 'cell_group_map')
    write_table(merge_events.loc[:, MERGE_EVENT_COLUMNS], data, 'merge_events')
    write_table(routing, data, 'routing_segments')
    write_table(references, data, 'references')
    write_table(train, data, 'train_assignments')
    write_table(validation, data, 'validation_assignments')
    write_table(exclusions, data, 'exclusions')
    coverage = int(train['segment_id'].nunique()) / len(training)
    height_support = _height_band_support(training, groups)
    summary = {
        'input_manifest': str(input_manifest), 'grouping_algorithm': 'height_time_space_partition',
        'dataset_bounds': bounds, 'height_bands': height_support,
        'grouping_basis': 'all_training_segments',
        'training_segments': int(len(training)), 'training_coverage': coverage,
        'effective_groups': int(len(groups)), 'reference_segments': int(len(references)),
        'train_targets': int(len(train)), 'validation_targets': int(len(validation)),
        'excluded_segments': int(len(exclusions)), 'min_group_members': args.min_group_members,
        'min_reference_flights': args.min_reference_flights, 'merge_target_members': args.merge_target_members,
        'merge_target_reference_flights': args.merge_target_reference_flights,
        'merge_max_time_buckets': args.merge_max_time_buckets, 'merge_max_grid_cells': args.merge_max_grid_cells,
        'base_cells': int(len(cell_groups)), 'merged_groups': int((groups['base_cells'] > 1).sum()),
        'merge_events': int(len(merge_events)),
    }
    for band in height_support:
        context.logger.info('高度层 %d：训练片段=%d；不同航班=%d；组数=%d；整层支持不足=%s',
                            band['height_band'], band['segments'], band['reference_flights'], band['groups'], band['low_support_group'])
        context.logger.debug('高度层 %d 基础时间桶支持：%s', band['height_band'], band['time_buckets'])
    context.logger.info('高度、时间与空间分组完成：groups=%d；base_cells=%d；merge_events=%d；training=%d；coverage=%.2f%%；references=%d；train=%d；val=%d；excluded=%d',
                        len(groups), len(cell_groups), len(merge_events), len(training), coverage * 100,
                        len(references), len(train), len(validation), len(exclusions))
    return ModuleResult(summary=summary, dependencies=(input_manifest,))


def validate_outputs(context: RunContext, args: argparse.Namespace, result: ModuleResult) -> ValidationReport:
    """验收唯一覆盖、实际组内支持、整层保留规则和时空范围。"""
    data = context.staging_dir / 'data'
    groups = read_table(data, 'groups', dtype={'group_id': 'string'})
    cell_groups = read_table(data, 'cell_group_map', dtype={'group_id': 'string', 'cell_key': 'string'})
    routing = read_table(data, 'routing_segments', dtype={'group_id': 'string', 'segment_id': 'string', 'flight_id': 'string'})
    references = read_table(data, 'references', dtype={'group_id': 'string', 'segment_id': 'string', 'flight_id': 'string'})
    train = read_table(data, 'train_assignments', dtype={'group_id': 'string', 'segment_id': 'string'})
    validation = read_table(data, 'validation_assignments', dtype={'group_id': 'string', 'segment_id': 'string'})
    mapped = cell_groups.loc[cell_groups['group_id'].notna()]
    if (groups.empty or groups['group_id'].duplicated().any() or groups['cell_key'].duplicated().any()
            or cell_groups['cell_key'].duplicated().any() or not set(mapped['group_id']).issubset(set(groups['group_id']))
            or routing['segment_id'].duplicated().any() or references.duplicated(['group_id', 'flight_id']).any()
            or train['segment_id'].duplicated().any() or validation['segment_id'].duplicated().any()
            or not set(train['group_id']).issubset(set(groups['group_id']))
            or not set(validation['group_id']).issubset(set(groups['group_id']))):
        raise ValueError('硬单元合并后的唯一归属、参考航班或最小组约束无效')
    expected_training = result.summary['training_segments']
    if len(mapped) != len(cell_groups) or len(train) != expected_training or len(routing) != expected_training:
        raise ValueError('分组未覆盖全部训练片段或基础硬单元')
    indexed = groups.set_index('group_id')
    if (not indexed['members'].eq(routing.groupby('group_id').size()).all()
            or not indexed['reference_flights'].eq(references.groupby('group_id').size()).all()):
        raise ValueError('分组的片段数或不同航班数与归属表不符')
    below = groups['members'].lt(args.min_group_members) | groups['reference_flights'].lt(args.min_reference_flights)
    if (not below.eq(groups['support_status'].eq(LOW_SUPPORT)).all()
            or (below & groups['height_band'].duplicated(keep=False)).any()):
        raise ValueError('只有支持不足的整个高度层可以作为单组发布')
    cells = mapped.merge(groups, on='group_id', suffixes=('', '_group'), validate='many_to_one')
    if (not cells['height_band'].eq(cells['height_band_group']).all()
            or any(not cells[field].between(cells[f'min_{field}'], cells[f'max_{field}']).all()
                   for field in ('time_bucket', 'longitude_cell', 'latitude_cell'))):
        raise ValueError('基础硬单元超出其组的高度层、时间或经纬范围')
    return ValidationReport(checks={
        'groups': int(len(groups)), 'references': int(len(references)), 'base_cells': int(len(cell_groups)),
        'train_targets': int(len(train)), 'validation_targets': int(len(validation)),
        'unique_hard_cell_assignment': True, 'normal_reference_deduplicated': True,
        'all_training_segments_assigned': True, 'whole_height_low_support_checked': True,
    })
