"""oof24_pool.py | 2026-12-24 | 全量与五折专家跨配置共用空闲卡，到齐后立即发布 | Codex."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Event
import time

from oof24_stage import Candidate, LOG, WORK, ROOT, validation, stage, guarded_json
from dual_pool import gpu_map, busy_reason
from src.app.artifacts import hash_file, write_json
from src.app.tables import read_table
from src.modules.train import api
from src.modules.train.oof import FOLD_COUNT, task_name, prepare_folds
from src.modules.train.parallel import train_pool
from src.utils.env import Env
from src.utils.logging_utils import setup_project_logging, close_project_logging

if __name__ == '__mp_main__':
    from oof24_cache import install
    install()


@dataclass
class Plan:
    candidate: Candidate
    folder: Path
    args: object
    inputs: tuple[Path, Path, Path]
    identity: dict
    folds: object
    pending: int = 0


def plan_jobs(c: Candidate, jobs: Queue) -> Plan:
    """逐组排队。未完成的配置可以继承同一计划下已验收的专家。"""
    folder = c.root / 'shards'
    folder.mkdir(parents=True, exist_ok=True)
    args = api.build_parser().parse_args(['--input', str(c.source()), '--expert-shards', str(folder), *c.options()])
    tasks, _, group, segment, inject, _ = api.prepare_tasks(ROOT, LOG, args)
    inputs = group, segment, inject
    identity = api.shard_identity(args, c.seed, inputs)
    guarded_json(folder / 'plan.json', identity)
    if (folder / 'oof_plan.json').exists():
        folds = read_table(folder, 'folds').set_index('flight_id', verify_integrity=True)
    else:
        folds = prepare_folds(segment, group, folder, LOG)
    guarded_json(folder / 'oof_plan.json', dict(identity=identity, folds_sha256=hash_file(folder / 'folds.parquet')))
    plan = Plan(c, folder, args, inputs, identity, folds.fold)
    for task in tasks:
        for fold in (None, *range(FOLD_COUNT)):
            dest = folder / task_name(task[0], fold)
            if dest.exists():
                api.load_shard(dest, task, identity, fold=fold)
                continue
            jobs.put((plan, task, fold))
            plan.pending += 1
    LOG.info('配置=%s，待派=%d，已复用=%d', c.key, plan.pending, len(tasks)*(1+FOLD_COUNT)-plan.pending)
    return plan


def train_one(plan: Plan, task: tuple[str, int], fold: int | None, device, workers: int) -> None:
    name = task_name(task[0], fold)
    dest = plan.folder / name
    if shutil.disk_usage(WORK).free < 35 * 1024**3:
        raise RuntimeError('数据盘剩余低于 35 GiB，暂停派单')
    args = copy(plan.args)
    args.duckdb_memory_gb //= 3
    logger, log = setup_project_logging(project_root=ROOT, name=f'formal24.{device}',
                                        filename=f'oof24-{time.time_ns()}-{name}.log')
    start = time.monotonic()
    try:
        with TemporaryDirectory(dir=plan.folder, prefix=f'.{name}-') as tmp:
            work = Path(tmp) / 'result'
            work.mkdir()
            logger.info('配置=%s 输入=%s 任务=%s 设备=%s 临时目录=%s', plan.candidate, plan.inputs, name, device, work)
            LOG.info('领取 %s %s %s 日志=%s', device, plan.candidate.key, name, log)
            row, = train_pool([task], [device], *plan.inputs, args, plan.candidate.seed, work / 'models',
                              logger, workers, Path(tmp) / 'cache',
                              folds=None if fold is None else plan.folds, selected_fold=fold)
            if 'error' in row:
                raise RuntimeError(f'{name} 训练失败，详见 {log}，{row["error"]}')
            location = work / api._shard_model(task[0], fold)
            files = {p.name: hash_file(p) for p in location.iterdir() if p.is_file()}
            write_json(work / 'done.json', dict(identity=plan.identity, summary=row, files=files,
                                               log=str(log), seconds=time.monotonic()-start))
            api.load_shard(work, task, plan.identity, fold=fold)
            work.rename(dest)
        LOG.info('完成 %s %s %s，耗时 %.1fs', device, plan.candidate.key, name, time.monotonic()-start)
    finally:
        close_project_logging(logger)


@contextmanager
def claim(uid: str):
    """只锁定本次领取的一张卡，申请前先排除其他用户的计算进程。"""
    with (ROOT / 'scripts' / f'{uid}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            reason = busy_reason(uid, allow_fixed20=False)
        except (BlockingIOError, OSError, subprocess.SubprocessError) as exc:
            reason = str(exc)
        if reason:
            LOG.info('设备 %s 暂不可用，60 秒后重查，原因=%s', uid, reason)
        yield not reason


def dispatch(jobs: Queue, action) -> None:
    """每张卡单独领取任务，处理中的任务保留，发生错误后停止发新任务。"""
    devices = gpu_map('0,1,2')
    if len(set(devices.values())) != 3:
        raise ValueError(f'请求三张物理卡，得到 {devices}')
    stop = Event()

    def consume(device, uid):
        while not stop.is_set() and not jobs.empty():
            try:
                with claim(uid) as ready:
                    if ready:
                        try:
                            job = jobs.get_nowait()
                        except Empty:
                            return
                        action(device, uid, job)
                        continue
                stop.wait(60)
            except Exception:
                LOG.exception('任务失败，停止派单，保留已完成结果，设备=%s', uid)
                stop.set()
                raise

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        results = [pool.submit(consume, d, uid) for d, uid in devices.items()]
        for result in results:
            result.result()


def publish(c: Candidate, uid: str, workers: int, test: bool) -> dict:
    # 每个阶段由正式 CLI 分配运行号并验收。训练分片合并不需要 CUDA。
    train = stage(c, 'train', c.source(), 'cpu', c.root / 'shards', device='', workers=workers)
    cal = stage(c, 'calibrate', train, '0', device=uid, workers=workers)
    result = validation(c, cal)
    if test:
        detect = stage(c, 'detect', cal, '0', device=uid, workers=workers)
        stage(c, 'evaluate', detect, device='', workers=workers)
    return result


def batch(candidates: list[Candidate], *, test: bool) -> dict[str, dict]:
    """只在合并和评分时持有发布锁。每组第 42 项完成即评估，其余卡继续其他配置。"""
    jobs = Queue()
    summaries = {}
    publish_lock, counter = Lock(), Lock()
    workers = Env.data_process_workers() // 3
    if workers < 4:
        raise RuntimeError('CPU 配额不足以支持三卡训练和预取')
    for c in dict.fromkeys(candidates):
        if c == Candidate():
            summaries[c.key] = validation(c, None)
        elif (c.root / 'train.json').exists():
            jobs.put((c, None, None))
        elif not plan_jobs(c, jobs).pending:
            jobs.put((c, None, None))

    def action(device, uid, job):
        plan, task, fold = job
        if task is not None:
            train_one(plan, task, fold, device, workers)
            with counter:
                plan.pending -= 1
                if plan.pending:
                    return
            c = plan.candidate
        else:
            c = plan
        with publish_lock:
            summaries[c.key] = publish(c, uid, workers, test)

    if not jobs.empty():
        LOG.info('候选=%d，队列=%d，每卡 CPU 预算=%d，测试=%s', len(candidates), jobs.qsize(), workers, test)
        dispatch(jobs, action)
    if summaries.keys() != {c.key for c in candidates}:
        raise RuntimeError('存在未完成配置，禁止选优')
    return summaries


def cross_days(sources: list[Candidate]) -> None:
    jobs = Queue()
    for c in sources:
        day = int(c.data[1:])
        calibration = 'legacy66' if c == Candidate() else json.loads((c.root / 'calibrate.json').read_text())['manifest']
        for target in range(21, 28):
            if day != target:
                jobs.put((c, day, target, calibration))

    def score(device, uid, job):
        c, day, target, calibration = job
        output = WORK / 'cross' / c.key / f'm{target}'
        output.mkdir(parents=True, exist_ok=True)
        guarded_json(output / 'source.json', dict(source=c.key, target=target, calibration=calibration))
        flag = output / 'summary.json'
        if not flag.exists():
            cmd = [sys.executable, '-u', 'scripts/oof24_cross.py', '--source', str(day), '--target', str(target),
                   '--calibration', calibration, '--output', str(output)]
            LOG.info('开始跨日 %s %s', uid, cmd)
            with (output / f'run-{time.time_ns()}.log').open('x') as log:
                subprocess.run(cmd, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=uid))
        saved = json.loads(flag.read_text())
        if saved['source'] != day or saved['target'] != target or len(saved['rows']) != 6:
            raise ValueError(f'跨日输出不完整：{output}')
        LOG.info('跨日完成 %s %d 到 %d，%d 条航班', device, day, target, saved['flights'])

    if jobs.qsize() != 42:
        raise ValueError('跨日应有 42 对')
    dispatch(jobs, score)


if __name__ == '__main__':
    from oof24_queue import run
    setup_project_logging(console=True, name='formal24')
    Env.load(ROOT / '.env')
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / 'queue.lock').open('a') as lock:
        LOG.info('等待初始组完成后接管队列')
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            run(batch, cross_days)
        except Exception:
            LOG.exception('正式实验暂停。检查出错阶段的正式日志后，使用同一配置恢复')
            raise
