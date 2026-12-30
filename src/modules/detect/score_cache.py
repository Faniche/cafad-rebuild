"""校准和检测共享的只读输入缓存。模型输出和验证阈值始终按本次运行生成。"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Callable, TypeVar

import pandas as pd
from filelock import FileLock

from src.app.tables import write_table
from src.modules.train.data import OBSERVATION_FIELDS

T = TypeVar('T')
ROOT = Path(__file__).resolve().parents[3]


def _stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def cache_path(stage: str, manifests: tuple[Path, ...], experts: list[str]) -> Path:
    """用已发布的输入身份、文件元数据和实现版本隔离缓存，不扫描大型观测文件内容。"""
    if not stage.replace('-', '').isalnum():
        raise ValueError(f'未知评分缓存分区：{stage}')
    files = {}
    for manifest in manifests:
        parent = manifest.parent
        for path in (manifest, parent / 'summary.json', *(parent / 'data').glob('*.parquet')):
            if path.is_file():
                files[str(path.resolve())] = _stamp(path)
    modules = ROOT / 'src/modules'
    code = ['../app/tables', 'detect/score_cache', 'detect/api', 'detect/segmentation', 'segment/hard_rules']
    if stage != 'segmentation':
        code += ['detect/inference', 'detect/fusion', 'train/data', 'train/api']
    digest = hashlib.sha256(json.dumps([stage, files, sorted(experts)], sort_keys=True).encode())
    for name in code:
        digest.update((modules / (name + '.py')).read_bytes())
    data = ROOT / 'data'
    base = data.resolve().parent if data.is_symlink() and data.resolve().name == ROOT.name else data
    return base / 'tmp' / ROOT.name / 'score-inputs' / stage / digest.hexdigest()


def reuse(path: Path, build: Callable[[Path], T], load: Callable[[Path], T],
          logger: logging.Logger) -> T:
    """每个键只有一个生产者。目录原子发布，读者不持锁并发读取不可变产物。"""
    start = monotonic()
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + '.lock'):
        waited = monotonic() - start
        if path.exists():
            try:
                inventory = json.loads((path / 'ready.json').read_text('utf-8'))
                if not inventory or inventory != {p.name: _stamp(p) for p in path.iterdir() if p.name != 'ready.json'}:
                    raise ValueError('缓存文件清单、大小或修改时间不符')
            except (OSError, ValueError):
                logger.warning('输入缓存失效，重建目录=%s', path, exc_info=True)
                shutil.rmtree(path)
        if not path.exists():
            logger.info('输入缓存未命中，开始构建：目录=%s；等待=%.2fs', path, waited)
            with TemporaryDirectory(dir=path.parent, prefix='.building-') as tmp:
                staging = Path(tmp) / 'payload'
                staging.mkdir()
                result = build(staging)
                inventory = {p.name: _stamp(p) for p in staging.iterdir()}
                (staging / 'ready.json').write_text(json.dumps(inventory), encoding='utf-8')
                staging.rename(path)
            logger.info('输入缓存发布：目录=%s；文件=%d；字节=%d；耗时=%.2fs',
                        path, len(inventory), sum(v[0] for v in inventory.values()), monotonic() - start)
            return result
    result = load(path)
    logger.info('输入缓存命中：目录=%s；等待=%.2fs；加载=%.2fs', path, waited, monotonic() - start - waited)
    return result


def cached_segmentation(path: Path, output: Path, generate: Callable[[], dict], logger: logging.Logger) -> dict:
    """保留每次 detect 的独立分段表，清理缓存不会破坏历史产物。"""
    def build(folder: Path) -> dict:
        summary = generate()
        for table in output.glob('*.parquet'):
            shutil.copyfile(table, folder / table.name)
        (folder / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
        return summary

    def load(folder: Path) -> dict:
        summary = json.loads((folder / 'summary.json').read_text('utf-8'))
        output.mkdir(parents=True, exist_ok=True)
        for table in folder.glob('*.parquet'):
            shutil.copyfile(table, output / table.name)
        return summary

    return reuse(path, build, load, logger)


def cached_sequences(path: Path, targets: pd.DataFrame, experts: list[str],
                     prepare: Callable, logger: logging.Logger) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """按专家和片段原顺序保存有界分片，读回按点数切片，避免重复联表、排序和路由。"""
    ids = targets.segment_id.astype(str).tolist()
    lengths = dict(zip(ids, targets.points.astype(int), strict=True))
    if not ids or len(lengths) != len(ids) or min(lengths.values()) < 1:
        raise ValueError('评分输入片段缺失、重复或点数无效')

    def chunks(pairs: pd.DataFrame):
        if set(pairs.segment_id) != set(lengths) or len(pairs) != len(ids) or not pairs.group_id.isin(experts).all():
            raise ValueError('评分缓存片段集合或专家归属不符')
        for group, rows in pairs.groupby('group_id', sort=True, observed=True):
            keys = rows.segment_id.astype(str).tolist()
            for start in range(0, len(keys), 256):
                yield f'group_{group_index[group]}_{start}', keys[start:start + 256]

    group_index = {group: i for i, group in enumerate(sorted(experts))}

    def build(folder: Path):
        sequences, pairs = prepare()
        write_table(pairs, folder, 'routes')
        for name, keys in chunks(pairs):
            if any(len(sequences[key]) != lengths[key] for key in keys):
                raise ValueError(f'评分输入点数不符：分片={name}')
            values = pd.concat([sequences[key] for key in keys], ignore_index=True)
            write_table(values.loc[:, list(OBSERVATION_FIELDS)], folder, name)
        return sequences, pairs

    def load(folder: Path):
        pairs = pd.read_parquet(folder / 'routes.parquet')
        sequences = {}
        for name, keys in chunks(pairs):
            values = pd.read_parquet(folder / (name + '.parquet'))
            offset = 0
            for key in keys:
                end = offset + lengths[key]
                sequences[key] = values.iloc[offset:end].reset_index(drop=True)
                offset = end
            if offset != len(values):
                raise ValueError(f'评分缓存点数不符：分片={name}；预期={offset}；实际={len(values)}')
        # 文件切片使用写入时的路由顺序，恢复后再对齐本次元数据顺序。
        if pairs.segment_id.tolist() != ids:
            pairs = pairs.set_index('segment_id').loc[ids].reset_index()
        return sequences, pairs

    return reuse(path, build, load, logger)
