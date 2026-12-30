"""跨窗口调度独立的整段 Decoder 专家，按配置合并为正式 train 产物。

用法：python scripts/train_experts.py --workspace data/expert_jobs/run1
      --windows 8/4 32/16 -- [正式 train 参数，不含 -m train 和窗口参数]
可加 --groups h2_t0_x21_y10 单独训练，去掉后续跑。--merge-only 仅合并。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import json
import logging
import multiprocessing
import os
from pathlib import Path
from queue import Empty, PriorityQueue
import sys
import subprocess
from threading import Lock, BoundedSemaphore, Event
from collections.abc import Callable
from tempfile import TemporaryDirectory
import time

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from src.app.artifacts import ProjectRunLock, hash_file, write_json
from src.modules.train import api
from src.modules.train.parallel import train_pool
from src.utils.env import Env
from src.utils.logging_utils import close_project_logging, setup_project_logging


if __name__ == '__mp_main__':
    import ablation19_cache
    ablation19_cache.install()

def published(root: Path) -> Path | None:
    """暂存或验收失败时只有路径记录，不能算已发布。"""
    marker = root / 'publication.json'
    if marker.is_file():
        path = Path(json.loads(marker.read_text('utf-8'))['manifest'])
        if path.is_file():
            return path
    return None


GPU_INDICES = (0, 1, 3)


def _nvidia_smi(*args: str) -> list[str]:
    return subprocess.check_output(['nvidia-smi', *args, '--format=csv,noheader,nounits'],
                                   timeout=10, text=True).strip().splitlines()


def gpu_query(*args: str) -> list[str]:
    """从驱动读取允许使用的物理卡，在查询负载前核对 UUID 所属卡号。"""
    if args == ('--query-gpu=index,uuid',):
        return [_nvidia_smi('-i', str(i), *args)[0] for i in GPU_INDICES]
    if args[0] == '-i' and args[1].startswith('GPU-'):
        index, = _nvidia_smi('-i', args[1], '--query-gpu=index')
        if int(index) not in GPU_INDICES:
            raise ValueError(f'GPU 不在允许的物理卡范围内：{index}')
    return _nvidia_smi(*args)


def gpu_map(gpus: str) -> dict:
    """固定 PCI 顺序，将可见设备号映射到物理 UUID，避免误用故障卡。"""
    if gpus.strip().lower() == 'cpu':
        return {api.torch.device('cpu'): None}
    cards = dict(line.split(', ') for line in gpu_query('--query-gpu=index,uuid'))
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', ','.join(cards)).split(',')
    ids = [int(i) for i in gpus.split(',')]
    if not ids or min(ids) < 0 or max(ids) >= len(visible) or len(ids) != len(set(ids)):
        raise ValueError(f'设备列表无效：{gpus} 可见={visible}')
    mapped = [cards.get(v.strip(), v.strip()) for v in visible]
    if len(set(mapped)) != len(mapped) or not set(mapped) <= set(cards.values()):
        raise ValueError(f'请使用物理编号或完整 GPU UUID：{visible}')
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(mapped)
    return {api.torch.device('cuda', i): mapped[i] for i in ids}


def busy_reason(uuid: str, *, allow_fixed20: bool = True) -> str:
    """计算进程即使利用率为零也要等待，仅豁免小型桌面会话。"""
    rows = gpu_query('-i', uuid, '--query-compute-apps=pid,process_name,used_memory')
    for row in rows:
        pid, name, mem = row.split(', ', 2)
        if name == '/usr/libexec/gnome-remote-desktop-daemon' and int(mem) <= 1536:
            continue
        # Share only with the low-memory fixed20 comparison workers.
        proc=Path('/proc')/pid
        try:
            if (allow_fixed20 and int(mem) <= 3072
                    and (proc / 'cwd').resolve(strict=True) == (ROOT / 'data/tmp/fixed20').resolve()
                    and any(Path(os.fsdecode(arg)).name in ('queue18.py','queue_fixed20.py')
                            for arg in (proc/'cmdline').read_bytes().split(bytes([0])))):
                continue
        except (ValueError,OSError):
            pass
        return f'计算进程 PID={pid} 显存={mem}MiB'
    used, = gpu_query('-i', uuid, '--query-gpu=memory.used')
    return f'显存占用={used}MiB' if int(used) > 4096 else ''


def schedule(options: argparse.Namespace, common: list[str], logger: logging.Logger,
             on_ready: Callable[[Path, int, int], None] | None = None) -> tuple[list, bool]:
    """线程只负责设备派单，实际训练与 CPU 预计算沿用正式 spawn 进程池。"""
    started = time.monotonic()
    workers = Env.data_process_workers()
    args = api.build_parser().parse_args(common)
    if args.method != api.SEGMENT_DECODER or args.expert_shards:
        raise ValueError('只支持整段 Decoder 训练参数，合并路径由脚本管理')
    if options.windows and any(x.split('=')[0] in {'--v2-width', '--v2-stride'} for x in common):
        raise ValueError('指定 --windows 时请移除单独的窗口参数')
    windows = [tuple(map(int, w.split('/'))) for w in options.windows] or [(args.v2_width, args.v2_stride)]
    if len(set(windows)) != len(windows):
        raise ValueError('存在重复窗口配置')
    args.v2_width, args.v2_stride = windows[0]
    if options.merge_only:
        args.expert_shards = options.workspace
    probe = copy(args)
    probe.expert_shards = options.workspace
    tasks, _, group, segment, inject, _ = api.prepare_tasks(ROOT, logger, probe)
    # 保留 prepare_tasks 推导的专家分配，仅恢复临时覆盖的分片路径。
    probe.expert_shards = args.expert_shards
    args = probe
    devices = {} if options.merge_only else gpu_map(args.gpus)
    inputs = (group, segment, inject)
    selected = set(options.groups or [])
    unknown = selected.difference(g for g, _ in tasks)
    if unknown or not tasks:
        raise ValueError(f'没有可用专家或指定了未知分组：{unknown}')
    jobs = PriorityQueue()
    configs = []
    notified = set()
    mutex = Lock()

    def notify(root: Path, width: int, stride: int) -> None:
        """原子目录落盘后检查完整性，多个设备同时完成也只派发一次。"""
        if on_ready is None:
            return
        with mutex:
            if root not in notified and all((root / g / 'done.json').is_file() for g, _ in tasks):
                notified.add(root)
                logger.info('专家齐全，加入正式发布和评分队列：%s', root)
                on_ready(root, width, stride)

    for (width, stride), dropout in ((w, d) for w in windows for d in options.dropouts or [None]):
        spec = copy(args)
        if dropout is not None:
            spec.dropout = dropout / 1000
        spec.v2_width, spec.v2_stride = width, stride
        api.validate_options(spec)
        root = options.workspace / (f'w{width}-s{stride}' + (f'-d{dropout:03}' if dropout is not None else ''))
        root.mkdir(parents=True, exist_ok=True)
        identity = api.shard_identity(spec, options.seed, inputs)
        baseline=json.loads((options.workspace/'expected.json').read_text())
        if identity['options']!=baseline['options'] or identity['seed']!=baseline['seed'] or sorted(identity['inputs'].values())!=sorted(baseline['inputs'].values()):
            raise ValueError('Configuration or upstream inputs differ from May 21 seed 42 patch16')
        plan = root / 'plan.json'
        if plan.exists() and json.loads(plan.read_text('utf-8')) != identity:
            raise ValueError(f'参数、上游或训练源码已变，请另选工作目录：{root}')
        write_json(plan, identity)
        if published(root):
            if on_ready is not None:
                on_ready(root, width, stride)
            logger.info('配置=%s；已有正式产物，跳过：%s', root, published(root))
            continue
        configs.append((root, width, stride))
        for rank, task in enumerate(tasks):
            dest = root / task[0]
            if dest.exists():
                api.load_shard(dest, task, identity)
            elif not options.merge_only and (not selected or task[0] in selected):
                # 各配置的重专家优先，末尾留短任务用于填充空闲卡。
                # 流式评估优先凑齐一组；保留下一组长任务提前启动的机会。
                priority = (len(configs) - int(rank == 0), rank) if on_ready else (rank, len(configs))
                jobs.put((*priority, dest, task, spec, identity))
        notify(root, width, stride)

    from ablation19_cache import directory
    ready_paths = {g:directory(inject,g,args)/'index.pkl' for g,_ in tasks}
    def take():
        import heapq
        with jobs.mutex:
            if not jobs.queue:
                raise Empty
            pending=jobs.queue
            choice=min((i for i,job in enumerate(pending) if ready_paths[job[3][0]].is_file()),
                       key=lambda i:pending[i][:2],default=0)
            result=pending.pop(choice)
            heapq.heapify(pending)
            jobs.not_full.notify()
            return result
    total = jobs.qsize()
    count = min(total, len(devices), workers, args.duckdb_memory_gb)
    logger.info('输入=%s；待训=%d；设备=%s；CPU配额=%d；并发=%d', inject, total, devices, workers, count)

    slots = BoundedSemaphore(count)
    drained = Event()

    def dispatch(device: api.torch.device) -> int:
        """单卡串行领取任务，失败保留日志，下一次启动只补缺失任务。"""
        failed = 0
        uuid = devices[device]
        checked = not uuid
        import fcntl
        lock=open(Path(__file__).parent/(uuid+'.lock'),'a')
        while not jobs.empty():
            fcntl.flock(lock,fcntl.LOCK_UN)
            if any(not (f.parent/'detected.txt').exists() and not (f.parent/'failed').exists()
                   for f in Path(__file__).parent.glob('*/assessment/trained.txt')):
                drained.wait(0.35)
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                drained.wait(0.5)
                continue
            if uuid:
                try:
                    reason = busy_reason(uuid)
                except (OSError, subprocess.SubprocessError, ValueError):
                    logger.exception('查询设备失败=%s；60秒后重试', uuid)
                    drained.wait(60)
                    continue
                if reason:
                    fcntl.flock(lock,fcntl.LOCK_UN)
                    logger.info('等待设备=%s %s；%s；待派=%d；60秒后重查', device, uuid, reason, jobs.qsize())
                    drained.wait(60)
                    continue
            if not slots.acquire(timeout=1):
                continue
            try:
                _, _, dest, task, spec, identity = take()
            except Empty:
                slots.release()
                return failed
            if jobs.empty():
                drained.set()
                (options.workspace/"dispatched").touch()
                logger.info('待派队列已空，正在训练的专家结束后逐卡退出')
            logger.info('fixed input group=%s ready=%s cache=%s',task[0],ready_paths[task[0]].is_file(),ready_paths[task[0]])
            logger.info('设备已接单=%s UUID=%s；专家=%s', device, uuid, dest)
            begin = time.monotonic()
            task_logger = None
            try:
                if not checked:
                    subprocess.run([sys.executable, '-c',
                        "import torch,sys; from src.utils.precision import validate_precision; validate_precision(sys.argv[1],torch.device('cuda:0'))",
                        args.precision], cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': uuid}, check=True, timeout=90)
                    checked = True
                local = copy(spec)
                local.duckdb_memory_gb //= count
                if Path(task[0]).name != task[0] or task[0] in ('', '.', '..'):
                    raise ValueError(f'分组标识不能作为目录名：{task[0]}')
                task_logger, path = setup_project_logging(
                    project_root=ROOT, name=f'cafad.queue.{device}',
                    filename=f'expert-{time.time_ns()}-{os.getpid()}-{dest.parent.name}-{task[0]}.log')
                logger.info('领取任务=%s；设备=%s；尚未派发=%d；日志=%s', dest, device, jobs.qsize(), path)
                with TemporaryDirectory(dir=dest.parent, prefix=f'.{task[0]}-') as tmp:
                    work = Path(tmp) / 'result'
                    work.mkdir()
                    models = work / 'models'
                    task_logger.info('任务=%s；输入=%s；设备=%s；进度目录=%s', dest, inputs, device, work)
                    row, = train_pool([task], [device], *inputs, local, options.seed, models,
                                      task_logger, workers // count, Path(tmp) / 'cache')
                    if 'error' in row:
                        raise RuntimeError(row['error'])
                    files = {p.name: hash_file(p) for p in (models / task[0]).iterdir() if p.is_file()}
                    write_json(work / 'done.json', {'identity': identity, 'summary': row, 'files': files, 'log': str(path)})
                    work.rename(dest)
                notify(dest.parent, spec.v2_width, spec.v2_stride)
                logger.info('完成任务=%s；设备=%s；耗时=%.2fs', dest, device, time.monotonic() - begin)
            except Exception:
                failed += 1
                logger.exception('任务失败=%s；设备=%s；耗时=%.2fs；继续领取', dest, device, time.monotonic() - begin)

            finally:
                # 每次 train_pool 仅提交一个专家，退出 ExitStack 时同步关闭进程池。
                slots.release()
                logger.info('专家进程池已退出；设备=%s；任务=%s；重新检查占用', device, dest)
                if task_logger is not None:
                    close_project_logging(task_logger)

        return failed

    failures = 0
    if count:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futures = [pool.submit(dispatch, device) for device in devices]
            for future in futures:
                try:
                    failures += future.result()
                except Exception:
                    logger.exception('设备调度异常；未派发=%d', jobs.qsize())
                    failures += 1
    ready = []
    for root, width, stride in configs:
        missing = [g for g, _ in tasks if not (root / g / 'done.json').is_file()]
        if missing:
            logger.warning('配置=%s；未完成=%s；暂不发布', root, missing)
            if not selected:
                failures += 1
        else:
            ready.append((root, width, stride))
    logger.info('派单结束；可合并=%d；耗时=%.2fs', len(ready), time.monotonic() - started)
    return ready, bool(failures)


def main() -> int:
    """训练与正式发布分离，流式模式下每组完成即提交。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--windows', nargs='+', default=[])
    parser.add_argument('--dropouts', nargs='+', type=int, help='千分数，例如 125 150 175')
    parser.add_argument('--wait-publish-pid', type=int, help='Linux 下等旧训练进程退出后再发布')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--score-hook', type=Path, help='每组完成后串行调用 Bash 脚本，传入配置名和正式 train 清单')
    parser.add_argument('--initial-train', type=Path, help='同时评分已完成的上一组 train 清单')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--groups', nargs='+')
    mode.add_argument('--merge-only', action='store_true')
    argv = sys.argv[1:]
    if '--' not in argv:
        parser.print_help()
        return 0 if '-h' in argv or '--help' in argv else 2
    cut = argv.index('--')
    options = parser.parse_args(argv[:cut])
    options.workspace = (ROOT / options.workspace).absolute()
    common = argv[cut + 1:]
    if options.dropouts and (len(set(options.dropouts)) != len(options.dropouts) or
                             any(not 0 <= d < 1000 for d in options.dropouts)):
        parser.error('dropouts 需为不重复的 0 至 999 整数')
    Env.load(ROOT / '.env')
    logger, log = setup_project_logging(console=True, project_root=ROOT, name='cafad.experts')
    try:
        logger.info('专家训练目录=%s；日志=%s', options.workspace, log)
        def publish(root: Path, width: int, stride: int) -> bool:
            """在独立进程中由正式 CLI 申请项目锁并发布；不占用训练卡。"""
            manifest = published(root)
            if manifest is None:
                entry = ROOT / 'src/main.py'
                if not entry.is_file():
                    entry = ROOT / 'main.py'
                params = common.copy()
                if options.dropouts:
                    params.append('--dropout=' + str(json.loads((root / 'plan.json').read_text('utf-8'))['options']['dropout']))
                command = [sys.executable, str(entry), '--seed', str(options.seed), '-m', 'train', *params,
                           '--v2-width', str(width), '--v2-stride', str(stride), '--expert-shards', str(root)]
                with open(Path(__file__).parent/'publish.lock','a') as pub:
                    import fcntl
                    fcntl.flock(pub,fcntl.LOCK_EX)
                    result = subprocess.run(command, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
                manifest = published(root)
                if result.returncode or not manifest:
                    logger.error('合并失败=%s；请核对正式 train 日志', root)
                    return False
            logger.info('已发布=%s；清单=%s', root, manifest)
            return score(root.name, manifest)

        def score(key: str, manifest: Path) -> bool:
            if not options.score_hook:
                return True
            logger.info('启动评分：配置=%s；训练清单=%s', key, manifest)
            result = subprocess.run(['bash', str(options.score_hook.resolve()), key, str(manifest)], cwd=ROOT)
            logger.info('评分结束：配置=%s；退出码=%d', key, result.returncode)
            return result.returncode == 0

        if options.initial_train and not options.score_hook:
            raise ValueError('--initial-train 需要 --score-hook')
        if options.score_hook and not options.score_hook.is_file():
            raise FileNotFoundError(options.score_hook)
        options.workspace.mkdir(parents=True, exist_ok=True)
        # 私有分片不写运行登记；正式合并、校准、检测、评估共用一个串行消费者，逐次申请项目锁。
        with ProjectRunLock(options.workspace), ThreadPoolExecutor(max_workers=1) as consumer:
            pending = []

            def enqueue(root: Path, width: int, stride: int) -> None:
                pending.append(consumer.submit(publish, root, width, stride))

            if options.initial_train:
                manifest = options.initial_train.resolve(strict=True)
                data = json.loads(manifest.with_name('summary.json').read_text('utf-8'))
                key = f"w{data['v2_width']}-s{data['v2_stride']}"
                pending.append(consumer.submit(score, key, manifest))
            if options.score_hook:
                _, failed = schedule(options, common, logger, enqueue)
            else:
                ready, failed = schedule(options, common, logger)
                while options.wait_publish_pid and Path(f'/proc/{options.wait_publish_pid}').exists():
                    time.sleep(10)
                for config in ready:
                    enqueue(*config)
            for future in pending:
                try:
                    if not future.result():
                        failed = True
                except Exception:
                    failed = True
                    logger.exception('发布或评分任务失败；保留其他配置的任务')
        return int(failed)
    except Exception:
        logger.exception('专家队列异常；目录=%s', options.workspace)
        return 1
    finally:
        close_project_logging(logger)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    raise SystemExit(main())
