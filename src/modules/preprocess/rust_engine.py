"""rust_engine.py | 2026-11-17 | Rust 预处理进程调用及日志转发 | Codex."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import tempfile
from typing import Mapping

from src.utils.rust_process import run_rust
from .screen import screen_data


def _binary() -> Path:
    name = 'cafad-preprocess.exe' if sys.platform == 'win32' else 'cafad-preprocess'
    path = Path(__file__).parent / 'rust' / 'target' / 'release' / name
    if not path.is_file():
        raise FileNotFoundError(f'Rust 预处理程序未编译：{path}；请在 src/modules/preprocess/rust 执行 cargo build --release --locked')
    return path


def preprocess_rust(source: Path, destination: Path, *, column_overrides: Mapping[str, str],
                    altitude_unit: str, speed_unit: str, heading_unit: str, timestamp_unit: str | None,
                    flight_gap_seconds: float, minimum_flight_records: int, workers: int,
                    memory_gb: int, logger: logging.Logger, repair_mixed_speed_units: bool = False,
                    repair_zero_altitudes: bool = False, precheck: bool = True,
                    repair_speed_by_displacement: bool = False) -> dict[str, object]:
    """运行 Rust 航班流水线，再用同一套初筛规则顺序读取规范观测。"""
    with tempfile.TemporaryDirectory(prefix='.rust-preprocess-', dir=destination.parent) as directory:
        temporary = Path(directory)
        configuration = {'input': str(source), 'temporary_dir': str(temporary), 'destination': str(destination),
                         'column_overrides': dict(column_overrides), 'altitude_unit': altitude_unit,
                         'speed_unit': speed_unit, 'heading_unit': heading_unit, 'timestamp_unit': timestamp_unit,
                         'flight_gap_seconds': flight_gap_seconds, 'minimum_flight_records': minimum_flight_records,
                         'workers': workers,
                         'repair_mixed_speed_units': repair_mixed_speed_units,
                         'repair_speed_by_displacement': repair_speed_by_displacement,
                         'repair_zero_altitudes': repair_zero_altitudes}
        logger.info('启动预处理：输入=%s；输出=%s；Rust 线程配额=%d；初筛 DuckDB 内存上限=%d GiB',
                    source, destination, workers, memory_gb)
        run_rust(_binary(), temporary / 'config.json', configuration, logger, '预处理')
        summary = json.loads((temporary / 'rust_summary.json').read_text(encoding='utf-8'))
    summary['duckdb_memory_gb'] = memory_gb
    summary.update(screen_data(destination, memory_gb, workers, logger, enabled=precheck,
                               ordered=summary.get('observations_order') == 'flight_time'))
    return summary
