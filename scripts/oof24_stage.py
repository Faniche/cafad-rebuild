"""oof24_stage.py | 2026-12-24 | 标准 B 分阶段发布、续跑与验证集选优统计 | Codex."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.app.artifacts import hash_file, read_manifest, write_json

WORK = ROOT / 'work/formal24'
INPUTS = json.loads((ROOT / 'configs/oof24_inputs.json').read_text('utf-8'))
SEEDS = (42, 142, 242, 342, 442)
LOG = logging.getLogger('formal24')


@dataclass(frozen=True)
class Candidate:
    width: int = 32
    stride: int = 4
    lr: float = .0002
    dropout: float = .25
    point: float = .5
    hidden: int = 256
    layers: int = 6
    patch: int = 16
    component: str = 'none'
    data: str = 'm21'
    seed: int = 42
    epochs: int = 64

    @property
    def key(self) -> str:
        return (f'{self.data}-{self.seed}-w{self.width}s{self.stride}-lr{self.lr:g}-do{self.dropout:g}'
                f'-pt{self.point:g}-h{self.hidden}l{self.layers}p{self.patch}-e{self.epochs}-{self.component}')

    @property
    def root(self) -> Path:
        return WORK / self.key

    def options(self) -> list[str]:
        return (f'--method segment-decoder --ablation mixer-gate-raw --flight-fusion oof '
                f'--component-ablation {self.component} --segment-evidence --window-classifier --overlap-points '
                f'--v2-width {self.width} --v2-stride {self.stride} --patch-size {self.patch} '
                f'--d-model {self.hidden} --branch-layers {self.layers} --branch-heads 8 '
                f'--bidirectional-height-bands 2 --classification-weight 1 --point-loss-weight {self.point} '
                f'--pair-weight 0 --screen-artifact-policy keep --adaptive-first-batch 4096 '
                f'--batch-size 256 --micro-batch-size 256 --precision bf16 --epochs {self.epochs} '
                f'--dropout {self.dropout} --learning-rate {self.lr} --weight-decay 0.001').split()

    def source(self) -> Path:
        path = ROOT / INPUTS[self.data]
        data = json.loads(path.read_text('utf-8'))
        if (data.get('status') != 'SUCCEEDED' or data.get('label_origin') != 'repair_state_minus_one'
                or data.get('synthetic_injection') is not False):
            raise ValueError(f'只接受正式继承标签清单：{path}')
        return path


def guarded_json(path: Path, data: dict) -> None:
    if path.exists():
        if json.loads(path.read_text('utf-8')) != data:
            raise ValueError(f'配置与现有记录不一致，拒绝覆盖：{path}')
    else:
        write_json(path, data)


def stage(c: Candidate, module: str, source: Path, gpus: str = '0,1,2', shards: Path | None = None,
          *, device: str | None = None, workers: int | None = None) -> Path:
    """只复用上游和参数完全相同、通过正式清单验收的发布结果。"""
    c.root.mkdir(parents=True, exist_ok=True)
    record = c.root / f'{module}.json'
    options = {'train': c.options(), 'calibrate': ['--decision', 'auto', '--flight-fpr-cap', '0.05'],
               'detect': ['--split', 'test'], 'evaluate': []}[module]
    meta = dict(config=asdict(c), module=module, source=str(source.resolve()), sha256=hash_file(source), options=list(options))
    if record.exists():
        saved = json.loads(record.read_text('utf-8'))
        path = Path(saved['manifest'])
        if saved['meta'] != meta or saved['digest'] != hash_file(path):
            raise ValueError(f'续跑身份不一致：{record}')
        read_manifest(path, expected_module=module)
        return path
    if module == 'train' and shards:
        options.extend(['--expert-shards', str(shards)])
    if module != 'evaluate':
        options.extend(['--gpus', gpus])
    cmd = [sys.executable, '-u', 'main.py', '--console', '--seed', str(c.seed), '-m', module,
           '--input', str(source), *options]
    if shutil.disk_usage(WORK).free < 35 * 1024**3:
        raise RuntimeError('数据盘剩余低于 35 GiB，暂停派单')
    log = c.root / f'{module}-{time.time_ns()}.log'
    LOG.info('启动 %s %s，日志=%s，命令=%s', c.key, module, log, cmd)
    start = time.monotonic()
    env = os.environ.copy()
    if device is not None:
        env['CUDA_VISIBLE_DEVICES'] = device
    if workers is not None:
        env.update(nproc=str(workers), data_proc_usage='1')
    with log.open('x') as f:
        result = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    marker = '模块完成并发布：'
    with log.open(encoding='utf-8') as f:
        paths = [Path(line.split(marker, 1)[1].strip()) / 'manifest.json' for line in f if marker in line]
    if result.returncode or len(paths) != 1:
        raise RuntimeError(f'阶段未完成：{module}，退出码={result.returncode}，日志={log}')
    path = paths[0]
    read_manifest(path, expected_module=module)
    write_json(record, dict(meta=meta, manifest=str(path), digest=hash_file(path), cmd=cmd,
                            log=str(log), elapsed=time.monotonic() - start, devices=env.get('CUDA_VISIBLE_DEVICES')))
    LOG.info('已发布 %s %s，耗时=%.1f 秒，%s', c.key, module, time.monotonic() - start, path)
    return path


def validation(c: Candidate, calibration: Path | None) -> dict:
    """只使用验证集，严格大于第 floor(0.05N)+1 高的正常航班得分才报警。"""
    if calibration is None:
        if c != Candidate():
            raise ValueError('仅 #66 和原始 B 允许复用独立归档')
        old = ROOT / 'work/rawbc24'
        hashes = json.loads((old / 'results/verified.json').read_text())['sha256']
        if any(hash_file(old / name) != hashes[name] for name in ('identity.json', 'B_val_fused.parquet', 'B_thresholds.json')):
            raise ValueError('历史 B 验证产物与归档不一致')
        inputs = json.loads((old / 'identity.json').read_text())['plan']['inputs']
        if inputs[str(c.source().resolve())] != hash_file(c.source()):
            raise ValueError('历史 #66 上游清单不一致')
        x = pd.read_parquet(old / 'B_val_fused.parquet').reset_index().rename(columns={'s': 'score'})
        cutoff = json.loads((old / 'B_thresholds.json').read_text())['0.05']
    else:
        x = pd.read_parquet(calibration.parent / 'data/val_scores.parquet')
        bundle = json.loads((calibration.parent / 'system_bundle.json').read_text())
        if bundle['decision'] != 'oof' or bundle['comparison'] != '>' or bundle['flight_fpr_cap'] != .05:
            raise ValueError(f'校准口径不符：{calibration}')
        cutoff = bundle['threshold']
    if (not x.segment_id.is_unique or x[['segment_label', 'flight_id', 'score']].isna().any().any()
            or not x.segment_label.isin([0, 1]).all()):
        raise ValueError(f'验证集重复或缺失：{c.key}')
    if c.data == 'm21':
        ids = x[['segment_id', 'flight_id', 'segment_label']].sort_values('segment_id')
        canonical = ids.astype({'segment_label': 'int8'}).to_csv(index=False, lineterminator='\n')
        guarded_json(WORK / 'm21_validation_sample.json', dict(sha256=hashlib.sha256(canonical.encode()).hexdigest()))
    flights = x.groupby('flight_id')[['segment_label', 'score']].max()
    normal = flights.loc[flights.segment_label.eq(0), 'score'].sort_values(ascending=False)
    if cutoff != normal.iloc[int(.05 * len(normal))]:
        raise ValueError(f'验证阈值与正常分位数不一致：{c.key}')
    metrics = dict(key=c.key, seed=c.seed, threshold=float(cutoff), source=str(calibration or 'legacy66'))
    for level, frame in [('flight', flights), ('segment', x)]:
        positive, alarm = frame.segment_label.eq(1), frame.score.gt(cutoff)
        tp, fp = int((positive & alarm).sum()), int((~positive & alarm).sum())
        p, n = int(positive.sum()), int((~positive).sum())
        metrics[level] = dict(tp=tp, fp=fp, tn=n-fp, fn=p-tp, recall=tp/p, far=fp/n, f1=2*tp/(p+tp+fp))
    c.root.mkdir(parents=True, exist_ok=True)
    guarded_json(c.root / 'validation.json', metrics)
    return metrics


if __name__ == '__main__':
    # 第一组用正式入口启动，后续队列按同一份清单续接。
    import fcntl
    from contextlib import ExitStack
    from src.utils.logging_utils import setup_project_logging

    setup_project_logging(name='formal24', console=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for lock in [WORK / 'queue.lock', *(ROOT / 'scripts' / f'{uid}.lock'
                      for uid in os.environ['CUDA_VISIBLE_DEVICES'].split(','))]:
            fcntl.flock(locks.enter_context(lock.open('a')), fcntl.LOCK_NB | fcntl.LOCK_EX)
        LOG.info('复用 #66 验证结果 %s', validation(Candidate(), None))
        first = Candidate(width=16)
        train = stage(first, 'train', first.source())
        calibrated = stage(first, 'calibrate', train)
        LOG.info('首个候选验证完成 %s', validation(first, calibrated))
