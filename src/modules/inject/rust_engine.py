"""rust_engine.py | 2026-11-17 | 调用 Rust 注入并转发结构化日志 | Codex。"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import tempfile
from typing import Mapping

from src.utils.rust_process import run_rust


def run_inject(config: Mapping[str, object], destination: Path, logger: logging.Logger) -> dict[str, object]:
    """启动 Rust 注入可执行文件，捕获退出状态并保留来源进程与线程日志。"""
    name = 'cafad-inject.exe' if sys.platform == 'win32' else 'cafad-inject'
    binary = Path(__file__).parent / 'rust' / 'target' / 'release' / name
    if not binary.is_file():
        raise FileNotFoundError(f'Rust 注入程序未编译：{binary}；请在 src/modules/inject/rust 执行 cargo build --release --locked')
    with tempfile.TemporaryDirectory(prefix='.rust-inject-', dir=destination.parent) as temp:
        settings = {**config, 'operation': 'inject', 'destination': str(destination)}
        run_rust(binary, Path(temp) / 'config.json', settings, logger, '注入')
    return json.loads((destination / 'rust_summary.json').read_text(encoding='utf-8'))
