"""rust_engine.py | 2026-11-17 | Rust 分段进程参数与日志转发 | Codex."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import tempfile
from typing import Mapping

from src.utils.rust_process import run_rust


def run_segment(observations: Path, splits: Path, precheck_points: Path, destination: Path, rules: Mapping[str, float],
                workers: int, memory_gb: int, logger: logging.Logger) -> dict[str, object]:
    """启动二进制并透传结构化日志；只读取 Rust 返回的摘要。"""
    executable = 'cafad-segment.exe' if sys.platform == 'win32' else 'cafad-segment'
    binary = Path(__file__).parent / 'rust' / 'target' / 'release' / executable
    if not binary.is_file():
        raise FileNotFoundError(f'Rust 分段程序未编译：{binary}；请在 src/modules/segment/rust 执行 cargo build --release --locked')
    with tempfile.TemporaryDirectory(prefix='.rust-segment-', dir=destination.parent) as directory:
        settings = {'observations': str(observations), 'splits': str(splits), 'precheck_points': str(precheck_points),
                    'destination': str(destination), 'rules': dict(rules), 'workers': workers, 'memory_gb': memory_gb}
        run_rust(binary, Path(directory) / 'config.json', settings, logger, '分段')
    return json.loads((destination / 'rust_summary.json').read_text(encoding='utf-8'))
