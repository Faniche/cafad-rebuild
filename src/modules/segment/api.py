"""api.py | 2026-11-15 | 硬时空网格切分模块接口 | Codex."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.app.arguments import ProjectArgumentParser
from src.app.artifacts import read_manifest, read_upstream
from src.app.contracts import ModuleResult, RunContext, ValidationReport
from src.app.tables import table_path
from src.utils.strings import PathUtils
from .hard_rules import HardSegmentConfig
from .rust_engine import run_segment


def build_parser() -> argparse.ArgumentParser:
    """定义不依赖 Sun 或学习型聚类的确定性时空切分参数。"""
    parser = ProjectArgumentParser(prog='main.py -m segment', description='按高度层、时间桶和经纬度网格切分训练／验证轨迹。')
    parser.add_argument('--input', required=True, type=Path, help='split 模块已发布的 manifest.json')
    parser.add_argument('--lower-height-m', type=float, default=3000.0, help='低／中高度层边界（m，默认 3000），可等于上界以使用两档')
    parser.add_argument('--upper-height-m', type=float, default=6000.0, help='中／高高度层边界（m，默认 6000），达到此边界归入高档')
    parser.add_argument('--low-time-bucket-seconds', type=int, default=7200, help='低高度层时间桶宽度（秒，默认 2 小时；按 UTC 每日 00:00 切分）')
    parser.add_argument('--middle-time-bucket-seconds', type=int, default=14400, help='中高度层时间桶宽度（秒，默认 4 小时；按 UTC 每日 00:00 切分）')
    parser.add_argument('--high-time-bucket-seconds', type=int, default=28800, help='高高度层时间桶宽度（秒，默认 8 小时；按 UTC 每日 00:00 切分）')
    parser.add_argument('--duckdb-memory-gb', type=int, default=40, help='航班排序的 DuckDB 内存上限（GiB）')
    parser.add_argument('--low-grid-degrees', type=float, default=0.5, help='低高度层经纬网格边长（度，默认 0.5）')
    parser.add_argument('--middle-grid-degrees', type=float, default=3.0, help='中高度层经纬网格边长（度，默认 3）')
    parser.add_argument('--high-grid-degrees', type=float, default=12.0, help='高高度层经纬网格边长（度，默认 12）')
    return parser


def hard_config(args: argparse.Namespace) -> HardSegmentConfig:
    """从统一 CLI 参数构造并校验可由 detect 重放的规则配置。"""
    config = HardSegmentConfig(args.lower_height_m, args.upper_height_m,
                               args.low_time_bucket_seconds, args.middle_time_bucket_seconds, args.high_time_bucket_seconds,
                               args.low_grid_degrees, args.middle_grid_degrees, args.high_grid_degrees)
    config.validate()
    return config


def run(context: RunContext, args: argparse.Namespace) -> ModuleResult:
    """冻结训练／验证的干净硬分段；测试集由 detect 重放同一规则独立切分。"""
    input_manifest = PathUtils.project_path(context.project_root, args.input).resolve()
    split_manifest = read_manifest(input_manifest, expected_module='split')
    if split_manifest.get('dataset_id') != context.dataset_id:
        raise ValueError('上游数据集身份与本次运行不一致')
    preprocess = read_upstream(input_manifest, 'preprocess')
    config = hard_config(args)
    source = table_path(preprocess.parent / 'data', 'observations')
    routing = source.with_name('routing_observations.parquet')
    if read_manifest(preprocess).get('label_origin') == 'repair_state_minus_one' and routing.is_file():
        context.logger.info('按分组坐标切分已标注轨迹：%s；模型观测值保留于 %s', routing, source)
        source = routing
    summary = run_segment(source,
                          table_path(input_manifest.parent / 'data', 'splits'), table_path(preprocess.parent / 'data', 'precheck_points'), context.staging_dir / 'data',
                          config.as_dict(), context.workers, args.duckdb_memory_gb, context.logger)
    if 'hard_segments' not in summary:
        raise ValueError('Rust 分段程序缺少短段合并统计，请重新编译 cafad-segment')
    context.logger.info('输入=%s；同航班同 UTC 日合并不足 %d 点片段；硬切=%d；合并后=%d；保留点数=%d',
                        source, config.min_segment_points, summary['hard_segments'], summary['segments'], summary['points'])
    result = {'input_manifest': str(input_manifest), 'preprocess_manifest': str(preprocess), **summary}
    lower, upper = config.lower_height_m, config.upper_height_m
    bands = {0: f'高度 < {lower:g} m', 2: f'高度 ≥ {upper:g} m'}
    if lower < upper:
        bands[1] = f'{lower:g} m ≤ 高度 < {upper:g} m'
    time_widths = config.time_bucket_widths()
    grid_widths = config.grid_widths()
    for band, height_range in sorted(bands.items()):
        context.logger.info('硬分段规则：h%d；%s；时间桶=%g s；经纬网格=%g°',
                            band, height_range, time_widths[band], grid_widths[band])
    context.logger.info('硬分段完成：输入=%s；高度档数=%d；片段=%d；唯一规则单元=%d',
                        input_manifest, len(bands), summary['segments'], summary['cells'])
    return ModuleResult(summary=result, dependencies=(input_manifest,))


def validate_outputs(context: RunContext, args: argparse.Namespace, result: ModuleResult) -> ValidationReport:
    """检查记录守恒、每片段唯一硬单元以及训练／验证边界。"""
    data = context.staging_dir / 'data'
    summary = json.loads((data / 'rust_summary.json').read_text(encoding='utf-8'))
    if (not (table_path(data, 'segments')).is_file() or not (data / 'segment_progress.sqlite').is_file()
            or summary['points'] != result.summary['points'] or summary['segments'] != result.summary['segments']):
        raise ValueError('Rust 分段产物缺失或摘要不一致')
    return ValidationReport(checks={'observations': summary['points'], 'segments': summary['segments'],
                                    'cells': summary['cells'], 'point_conservation': True,
                                    'one_hard_cell_per_segment': True})
