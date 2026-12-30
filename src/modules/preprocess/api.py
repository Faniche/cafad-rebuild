"""api.py | 2026-11-03 | preprocess 模块参数、运行与落盘验收 | Codex."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.app.arguments import ProjectArgumentParser
from src.app.contracts import ModuleResult, RunContext, ValidationReport
from src.utils.strings import PathUtils
from .rust_engine import preprocess_rust
from .schema import RAW_FIELDS


def build_parser() -> argparse.ArgumentParser:
    """定义原始 ADS-B CSV 预处理所需的模块参数。"""
    parser = ProjectArgumentParser(prog='main.py -m preprocess', description='清洗一个 ADS-B CSV 并生成规范观测。')
    parser.add_argument('--format', required=True, choices=('adsb-csv', 'recheck'),
                        help='原始数据适配器；当前正式入口仅支持标准 ADS-B CSV')
    parser.add_argument('--input', required=True, type=Path, help='原始 ADS-B CSV 或 recheck 所用的 preprocess manifest')
    parser.add_argument('--skip-precheck', action='store_true', help='原始 CSV 对照不做初筛；默认启用初筛')
    parser.add_argument('--altitude-unit', choices=('m', 'ft'), help='adsb-csv 必填')
    parser.add_argument('--speed-unit', choices=('m/s', 'kt', 'km/h'), help='adsb-csv 必填')
    parser.add_argument('--heading-unit', choices=('deg', 'rad'), help='adsb-csv 必填')
    parser.add_argument('--timestamp-unit', choices=('s', 'ms', 'us', 'ns'),
                        help='仅数值时间戳需要，字符串时间戳不得猜测单位')
    parser.add_argument('--flight-gap-seconds', type=float, default=1800.0,
                        help='同 ICAO/CALL 相邻观测超过该时间间隔时拆分来源航班')
    parser.add_argument('--minimum-flight-records', type=int, default=2,
                        help='连续航班会话至少保留的记录数；默认 2，仅剔除孤立单点会话')
    parser.add_argument('--duckdb-memory-gb', type=int, default=16,
                        help='初筛 DuckDB 内存上限 GiB；Rust 航班分桶使用独立内存')
    parser.add_argument('--repair-mixed-speed-units', action='store_true',
                        help='显式启用逐记录 m/s 与 km/h 混用修复；依据多点位移地速仲裁并保存审计表')
    parser.add_argument('--repair-speed-by-displacement', action='store_true',
                        help='按百米几何高度分层的 ADS-B 位移偏差和双侧参考修复地速')
    parser.add_argument('--repair-zero-altitudes', action='store_true',
                        help='显式启用飞行中零高度占位修复；仅修正被双侧有效高度支持的零值并保存审计表')
    for name in RAW_FIELDS:
        parser.add_argument(f'--{name.replace("_", "-")}-column', dest=f'{name}_column')
    return parser


def run(context: RunContext, args: argparse.Namespace) -> ModuleResult:
    """执行 CSV 清洗并发布前写入 data 目录。"""
    source = PathUtils.project_path(context.project_root, args.input).resolve()
    if args.format == 'recheck':
        if args.repair_speed_by_displacement:
            raise ValueError('位移速度修复仅支持 adsb-csv')
        if args.skip_precheck:
            raise ValueError('recheck 必须执行初筛；仅 adsb-csv 支持 --skip-precheck')
        from .screen import screen_observations

        return screen_observations(context, source, args.duckdb_memory_gb)
    if args.repair_mixed_speed_units and args.repair_speed_by_displacement:
        raise ValueError('--repair-mixed-speed-units 与 --repair-speed-by-displacement 不能同时启用')
    missing = [name for name in ('altitude', 'speed', 'heading') if getattr(args, f'{name}_unit') is None]
    if missing:
        raise ValueError(f'adsb-csv 缺少单位参数：{", ".join(f"--{name}-unit" for name in missing)}')
    overrides = {name: getattr(args, f'{name}_column') for name in ('icao', 'call', 'time', 'longitude', 'latitude',
                 'geometric_altitude', 'barometric_altitude', 'heading', 'speed') if getattr(args, f'{name}_column')}
    context.logger.debug('预处理输入：%s；列覆盖：%s；单位 altitude=%s speed=%s heading=%s timestamp=%s',
                         source, overrides, args.altitude_unit, args.speed_unit, args.heading_unit, args.timestamp_unit)
    summary = preprocess_rust(source, context.staging_dir / 'data', column_overrides=overrides,
                                  altitude_unit=args.altitude_unit, speed_unit=args.speed_unit,
                                  heading_unit=args.heading_unit, timestamp_unit=args.timestamp_unit,
                                  flight_gap_seconds=args.flight_gap_seconds,
                                  minimum_flight_records=args.minimum_flight_records, workers=context.workers,
                                  memory_gb=args.duckdb_memory_gb,
                                  repair_mixed_speed_units=args.repair_mixed_speed_units,
                                  repair_speed_by_displacement=args.repair_speed_by_displacement,
                                  repair_zero_altitudes=args.repair_zero_altitudes, logger=context.logger,
                                  precheck=not args.skip_precheck)
    context.logger.info('预处理完成：输入=%d，保留=%d，剔除=%d，来源航班=%d，孤立会话=%d',
                        summary['input_rows'], summary['kept_rows'], summary['rejected_rows'], summary['flights'],
                        summary['isolated_flight_sessions'])
    return ModuleResult(summary=summary)


def validate_outputs(context: RunContext, args: argparse.Namespace, result: ModuleResult) -> ValidationReport:
    """读取 Rust 对实际 Parquet 验收的结果，并核对模块摘要。"""
    data = context.staging_dir / 'data'
    if args.format == 'recheck':
        from .screen import SCREEN_TABLES

        if any(not (data / name).is_file() for name in SCREEN_TABLES):
            raise ValueError('初筛产物缺少观测、航班、跳变边或标记点表')
        return ValidationReport(checks={key: result.summary[key] for key in
                                       ('kept_rows', 'flights', 'precheck_flights', 'precheck_jumps', 'precheck_points')})
    checks = json.loads((data / 'rust_validation.json').read_text(encoding='utf-8'))
    for filename in ('observations.parquet', 'flights.parquet', 'rejections.parquet', 'precheck_jumps.parquet',
                     'precheck_points.parquet', 'precheck_flights.parquet', 'preprocess_corrections.parquet'):
        if not (data / filename).is_file():
            raise ValueError(f'Rust 预处理缺少产物：{filename}')
    for key in ('unique_record_ids', 'unique_identity_timestamps', 'row_conservation'):
        if checks.get(key) is not True:
            raise ValueError(f'Rust 产物验收未通过：{key}')
    for check, summary in (('observations', 'kept_rows'), ('flights', 'flights'), ('rejections', 'rejected_rows')):
        if checks.get(check) != result.summary.get(summary):
            raise ValueError(f'Rust 验收结果与摘要不一致：{check}')
    return ValidationReport(checks=checks)
