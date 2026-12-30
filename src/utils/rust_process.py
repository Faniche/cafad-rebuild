"""rust_process.py | 2026-11-23 | 运行模块 Rust 二进制并转发结构化日志 | Codex。"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import json
import logging
import os
from pathlib import Path
import subprocess


def _forward_log(logger: logging.Logger, line: str, pid: int) -> str:
    """由项目日志单写者接收结构化事件，保留 Rust 源进程及源线程。"""
    try:
        event = json.loads(line)
        fields = event['fields']
        message = str(fields['message'])
        level = getattr(logging, str(event.get('level', 'INFO')).upper(), logging.INFO)
        record = logger.makeRecord(logger.name, level, str(event.get('filename', 'rust')), int(event.get('line_number') or 0),
                                   message, (), None)
        record.process = int(fields.get('pid', pid))
        record.thread = event.get('threadId', 'unknown')
        if name := event.get('threadName'):
            record.threadName = str(name)
            record.msg = f'thread={record.threadName} {message}'
    except (ValueError, TypeError, KeyError, AttributeError):
        message = line.rstrip()
        record = logger.makeRecord(logger.name, logging.ERROR, 'rust', 0, message, (), None)
        record.process, record.thread = pid, 'unknown'
    if logger.isEnabledFor(record.levelno):
        logger.handle(record)
    return message


def run_rust(binary: Path, config: Path, settings: Mapping[str, object], logger: logging.Logger,
             operation: str) -> None:
    """保存配置、运行子进程，并在失败时返回最近的日志。"""
    config.write_text(json.dumps(dict(settings), ensure_ascii=False), encoding='utf-8')
    environment = os.environ.copy()
    level = logging.getLevelName(logger.getEffectiveLevel()).lower()
    environment['CAFAD_RUST_LOG_LEVEL'] = {'warning': 'warn', 'critical': 'error'}.get(level, level)
    recent: deque[str] = deque(maxlen=10)
    with subprocess.Popen([str(binary), str(config)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          text=True, encoding='utf-8', errors='replace', env=environment) as process:
        assert process.stderr is not None
        for line in process.stderr:
            recent.append(_forward_log(logger, line, process.pid))
        code = process.wait()
    if code:
        raise RuntimeError(f'Rust {operation}失败，退出码={code}：{"；".join(recent)}')
