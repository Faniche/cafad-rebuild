"""merge.py | 2026-11-15 | 按高度、连续时段和相邻经纬区域分配硬单元 | Codex。"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import pandas as pd


CELL_GROUP_COLUMNS = ('cell_key', 'group_id', 'height_band', 'time_bucket', 'longitude_cell', 'latitude_cell',
                      'members', 'reference_flights', 'status')
MERGE_EVENT_COLUMNS = ('step', 'source_group_id', 'target_group_id', 'result_group_id', 'height_band',
                       'source_members', 'target_members', 'result_members', 'source_reference_flights',
                       'target_reference_flights', 'result_reference_flights', 'merge_stage')
LOW_SUPPORT = 'whole_height_below_minimum'
Bounds = tuple[int, int, int, int]


@dataclass(frozen=True)
class HardCell:
    """不可再分的训练单元，保留不同航班集合供合并后去重。"""

    key: str
    height: int
    time: int
    longitude: int
    latitude: int
    members: int
    flights: frozenset[str]


def merge_hard_cells(segments: pd.DataFrame, *, minimum_members: int, minimum_flights: int,
                     target_members: int, target_flights: int, max_time_buckets: int,
                     max_grid_cells: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """高度层、连续时段、矩形区域依次细分，每个基础键唯一归属。"""
    minimum, target = (minimum_members, minimum_flights), (target_members, target_flights)
    if min(*minimum, max_time_buckets, max_grid_cells) < 1 or not _meets_support(target, minimum):
        raise ValueError('分组下限与优先跨度须为正，目标支持不得低于分组下限')
    cells = _initial_cells(segments)
    if not cells:
        raise ValueError('没有训练片段可建立硬时空专家组')
    groups, mapping, events = [], [], []
    for _, band in _buckets(cells, lambda cell: cell.height):
        if not _meets_support(next(_cumulative_support((band,))), minimum):
            _publish_group(band, (min(c.time for c in band), max(c.time for c in band)), _bounds(band),
                           LOW_SUPPORT, groups, mapping, events)
            continue
        for time_range, block in _time_blocks(band, minimum, target, max_time_buckets):
            for area, region in _space_regions(block, minimum, target, max_grid_cells):
                _publish_group(region, time_range, area, 'minimum_support_met', groups, mapping, events)
    return (pd.DataFrame(mapping, columns=CELL_GROUP_COLUMNS).sort_values('cell_key').reset_index(drop=True),
            pd.DataFrame(groups).sort_values(['height_band', 'min_time_bucket', 'min_longitude_cell',
                                              'min_latitude_cell', 'group_id']).reset_index(drop=True),
            pd.DataFrame(events, columns=MERGE_EVENT_COLUMNS))


def _initial_cells(segments: pd.DataFrame) -> list[HardCell]:
    fields = ['height_band', 'time_bucket', 'longitude_cell', 'latitude_cell']
    required = {*fields, 'cell_key', 'segment_id', 'flight_id'}
    if not required.issubset(segments.columns) or segments[list(required)].isna().any().any():
        raise ValueError('训练片段的硬单元、坐标或身份缺失')
    cells, occupied = [], set()
    for key, frame in segments.groupby('cell_key', sort=True, observed=True):
        values = frame[fields].drop_duplicates()
        if len(values) != 1:
            raise ValueError(f'基础硬单元 {key} 的时空坐标不唯一')
        position = tuple(int(value) for value in values.iloc[0])
        if position in occupied:
            raise ValueError(f'不同 cell_key 映射到同一时空坐标：{key}')
        occupied.add(position)
        cells.append(HardCell(str(key), *position, len(frame), frozenset(frame['flight_id'].astype(str))))
    return cells


def _buckets(cells: list[HardCell], axis: Callable[[HardCell], int]) -> list[tuple[int, list[HardCell]]]:
    ordered: dict[int, list[HardCell]] = defaultdict(list)
    for cell in cells:
        ordered[axis(cell)].append(cell)
    return sorted(ordered.items())


def _cumulative_support(buckets: Iterable[list[HardCell]]) -> Iterator[tuple[int, int]]:
    """按分区顺序累计片段数与去重航班数，避免同航班跨格重复计数。"""
    members = 0
    flights: set[str] = set()
    for bucket in buckets:
        for cell in bucket:
            members += cell.members
            flights.update(cell.flights)
        yield members, len(flights)


def _meets_support(actual: tuple[int, int], minimum: tuple[int, int]) -> bool:
    return actual[0] >= minimum[0] and actual[1] >= minimum[1]


def _target_shortfall(actual: tuple[int, int], target: tuple[int, int]) -> int:
    return max(0, target[0] - actual[0]) + max(0, target[1] - actual[1])


def _time_blocks(cells: list[HardCell], minimum: tuple[int, int], target: tuple[int, int],
                 preferred_span: int) -> Iterator[tuple[tuple[int, int], list[HardCell]]]:
    """动态规划划分连续桶。先最大化时段数，再最小化片段数平方和。"""
    time, buckets = zip(*_buckets(cells, lambda cell: cell.time), strict=True)
    size = len(time)
    costs: list[tuple[int, ...] | None] = [None] * size + [(0, 0, 0, 0)]
    cuts = [0] * size
    for start in range(size - 1, -1, -1):
        for end, support in enumerate(_cumulative_support(buckets[start:]), start + 1):
            suffix = costs[end]
            if suffix is None or not _meets_support(support, minimum):
                continue
            last = time[end] - 1 if end < size else time[-1]
            span = last - time[start] + 1
            own = (-1, support[0] ** 2, max(0, span - preferred_span), _target_shortfall(support, target))
            plan = tuple(left + right for left, right in zip(own, suffix, strict=True))
            if costs[start] is None or plan < costs[start]:
                costs[start], cuts[start] = plan, end
    start = 0
    while start < size:
        end = cuts[start]
        if end <= start:
            raise RuntimeError(f'连续时间桶无法覆盖已达标的高度层：高度层={cells[0].height}；时间桶={time[start]}')
        # 将分界之间的空桶归前段，保持时段连续且互斥。
        last = time[end] - 1 if end < size else time[-1]
        yield (time[start], last), [cell for bucket in buckets[start:end] for cell in bucket]
        start = end


def _bounds(cells: list[HardCell]) -> Bounds:
    return (min(cell.longitude for cell in cells), max(cell.longitude for cell in cells),
            min(cell.latitude for cell in cells), max(cell.latitude for cell in cells))


def _space_regions(cells: list[HardCell], minimum: tuple[int, int], target: tuple[int, int],
                   preferred_span: int) -> Iterator[tuple[Bounds, list[HardCell]]]:
    """沿经纬网格边界划分相邻矩形，任一侧支持不足的切口不入选。"""
    axes = (lambda cell: cell.longitude, lambda cell: cell.latitude)
    pending = [(_bounds(cells), cells)]
    while pending:
        area, region = pending.pop()
        cut = _best_spatial_cut(region, area, axes, minimum, target, preferred_span)
        if cut is None:
            yield area, region
            continue
        axis, boundary = cut
        left_bounds, right_bounds = list(area), list(area)
        left_bounds[2 * axis + 1], right_bounds[2 * axis] = boundary, boundary + 1
        left, right = [], []
        for cell in region:
            (left if axes[axis](cell) <= boundary else right).append(cell)
        pending.append((tuple(right_bounds), right))
        pending.append((tuple(left_bounds), left))


def _best_spatial_cut(cells: list[HardCell], area: Bounds, axes: tuple[Callable[[HardCell], int], ...],
                      minimum: tuple[int, int], target: tuple[int, int],
                      preferred_span: int) -> tuple[int, int] | None:
    if sum(cell.members for cell in cells) < 2 * minimum[0]:
        return None
    best: tuple[int, ...] | None = None
    for axis, get_coordinate in enumerate(axes):
        values, buckets = zip(*_buckets(cells, get_coordinate), strict=True)
        starts = list(_cumulative_support(buckets))
        ends = list(reversed(list(_cumulative_support(reversed(buckets)))))
        for index in range(1, len(values)):
            left, right = starts[index - 1], ends[index]
            if not (_meets_support(left, minimum) and _meets_support(right, minimum)):
                continue
            boundary = (values[index - 1] + values[index] - 1) // 2
            left_width = boundary - area[axis * 2] + 1
            right_width = area[axis * 2 + 1] - boundary
            excess = max(0, left_width - preferred_span) + max(0, right_width - preferred_span)
            rank = (abs(left[0] - right[0]), excess, _target_shortfall(left, target) + _target_shortfall(right, target),
                    abs(left_width - right_width), axis, boundary)
            if best is None or rank < best:
                best = rank
    return None if best is None else (best[-2], best[-1])


def _publish_group(cells: list[HardCell], time: tuple[int, int], area: Bounds, status: str,
                   groups: list[dict[str, object]], mapping: list[dict[str, object]],
                   events: list[dict[str, object]]) -> None:
    """以最小基础键命名，并输出可重放的合并支持量。"""
    anchor, *others = sorted(cells, key=lambda cell: cell.key)
    flights = set(anchor.flights)
    members = anchor.members
    for cell in others:
        before_flights = len(flights)
        flights.update(cell.flights)
        events.append({
            'step': len(events) + 1, 'source_group_id': anchor.key, 'target_group_id': cell.key,
            'result_group_id': anchor.key, 'height_band': anchor.height,
            'source_members': members, 'target_members': cell.members, 'result_members': members + cell.members,
            'source_reference_flights': before_flights, 'target_reference_flights': len(cell.flights),
            'result_reference_flights': len(flights), 'merge_stage': status,
        })
        members += cell.members
    groups.append({
        'group_id': anchor.key, 'cell_key': anchor.key, 'height_band': anchor.height, 'time_bucket': anchor.time,
        'longitude_cell': anchor.longitude, 'latitude_cell': anchor.latitude, 'members': members,
        'routing_members': members, 'reference_flights': len(flights), 'base_cells': len(cells),
        'min_time_bucket': time[0], 'max_time_bucket': time[1], 'min_longitude_cell': area[0],
        'max_longitude_cell': area[1], 'min_latitude_cell': area[2], 'max_latitude_cell': area[3],
        'support_status': status,
    })
    for cell in cells:
        mapping.append({
            'cell_key': cell.key, 'group_id': anchor.key, 'height_band': cell.height, 'time_bucket': cell.time,
            'longitude_cell': cell.longitude, 'latitude_cell': cell.latitude,
            'members': members, 'reference_flights': len(flights),
            'status': LOW_SUPPORT if status == LOW_SUPPORT else 'merged_or_direct',
        })
