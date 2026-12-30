"""main.py | 2026-11-21 | 对比方法统一入口 | Codex。"""
from __future__ import annotations

import argparse
from concurrent.futures import as_completed
from logging.handlers import QueueHandler, QueueListener
import multiprocessing as mp
import logging
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from src.app.artifacts import write_json
from src.app.tables import write_table
from src.compare.context_data import Context, build_full_context
from src.compare.data import Data, prepare
from src.compare.window_features import RAW_COLUMNS
from src.compare.reporting import FLIGHT_FAR, evaluate
from src.compare.training import ATTENTION, METHODS, fit, training_protocol
from src.utils.env import Env
from src.utils.logging_utils import close_project_logging, setup_project_logging
from src.utils.process_pool import InterruptibleProcessPoolExecutor, configure_worker_threads
from src.utils.strings import PathUtils


SEED = 42
STEPS = 16
WIDTH = 32
EPOCHS = 8
BATCH_SIZE = 256


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='按论文 Table 3 和 Fig. B2 的逐日配置运行 CAFAD 对比方法')
    parser.add_argument('--inject-manifest', required=True, type=Path, help='已发布的 SJ-SA 修复状态输入清单')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--device', default='cuda:0', help='cpu、单卡或逗号分隔的逻辑卡号，如 cuda:0,cuda:1')
    parser.add_argument('--processes', type=int, default=1, help='CPU 并行进程数，多卡时每卡独立进程')
    parser.add_argument('--threads-per-process', type=int, default=1, help='每个 CPU 工作进程的 PyTorch 线程数')
    parser.add_argument('--console', action='store_true')
    return parser


def compare_one(method: str, data: Data, context: Context, output: Path,
                args: argparse.Namespace, logger: logging.Logger) -> dict:
    start = time.monotonic()
    device = torch.device('cpu' if method == 'nearest_context' else args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    label, loss = training_protocol(method, data.day)
    logger.info('开始对比 日期=05%d 方法=%s 种子=%d 设备=%s 训练目标=%s 损失=%s',
                data.day, method, SEED, device, label, loss)
    model, scores, history = fit(method, data, context, SEED, EPOCHS, WIDTH, BATCH_SIZE, device, logger)
    metrics, windows, flights = evaluate(data, scores)
    target = output / f'seed_{SEED}' / method
    target.mkdir(parents=True)
    parameters = 0
    if model is not None:
        parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        torch.save(model.state_dict(), target / 'weights.pt')
    write_table(windows, target, 'scores')
    write_table(flights, target, 'flights')
    row = dict(seed=SEED, day=data.day, method=method, level='flight', parameters=parameters,
               training_target=label, loss=loss, **metrics)
    write_json(target / 'metrics.json', dict(row, epoch_loss=history, input_fields=RAW_COLUMNS))
    logger.info('对比完成 方法=%s 种子=%d 航班指标=%s 耗时=%.1fs', method, SEED, metrics, time.monotonic()-start)
    return row


def init_compare_worker(cache: Path, output: Path, day: int, context: Context, args: argparse.Namespace,
                        messages: mp.Queue, devices: mp.SimpleQueue) -> None:
    global worker_data, worker_context, worker_output, worker_args, worker_logger
    args.device = devices.get()
    torch.set_num_threads(args.threads_per_process)
    torch.use_deterministic_algorithms(True)
    # 只加载训练和评价需要的元数据，完整窗口边界保留在主进程的产物中。
    columns = ['window_id', 'split', 'flight_id', 'flight_label', 'last_label', 'window_label', 'bag', 'valid_points']
    worker_data = Data(np.load(cache / 'x.npy', mmap_mode='r'),
                       pd.read_parquet(output / 'windows.parquet', columns=columns), day, {})
    worker_context, worker_output, worker_args = context, output, args
    worker_logger = logging.getLogger('cafad.compare.worker')
    worker_logger.setLevel(logging.DEBUG)
    worker_logger.propagate = False
    worker_logger.addHandler(QueueHandler(messages))


def compare_task(method: str) -> dict:
    try:
        return compare_one(method, worker_data, worker_context, worker_output, worker_args, worker_logger)
    except Exception:
        worker_logger.exception('对比任务失败 方法=%s 设备=%s', method, worker_args.device)
        raise


def compare_parallel(data: Data, context: Context, output: Path, args: argparse.Namespace, workers: int,
                     logger: logging.Logger) -> list[dict]:
    configure_worker_threads()
    spawn = mp.get_context('spawn')
    messages = spawn.Queue()
    devices = spawn.SimpleQueue()
    for device in (['cpu'] * workers if args.device == 'cpu' else args.device.split(',')[:workers]):
        devices.put(device)
    listener = QueueListener(messages, *logger.handlers, respect_handler_level=True)
    priority = ('timesnet', 'standard_cross_attention', 'candidate_attention')
    methods = sorted(args.methods, key=lambda name: (name not in priority, args.methods.index(name)))
    with tempfile.TemporaryDirectory(prefix=f'{output.name}_', dir=os.environ.get('TMPDIR') or output) as temp:
        cache = Path(temp)
        np.save(cache / 'x.npy', data.x, allow_pickle=False)
        logger.info('共享六维窗口已暂存：文件=%s；形状=%s；进程数=%d', cache / 'x.npy', data.x.shape, workers)
        failures = []
        listener.start()
        results = []
        try:
            with InterruptibleProcessPoolExecutor(workers, spawn, initializer=init_compare_worker,
                    initargs=(cache, output, data.day, context, args, messages, devices)) as pool:
                futures = {pool.submit(compare_task, method): method for method in methods}
                for future in as_completed(futures):
                    method = futures[future]
                    try:
                        results.append(future.result())
                    except Exception:
                        failures.append(method)
                        logger.exception('已记录失败，继续其余对比 方法=%s', method)
                        continue
                    logger.info('实验进度 %d/%d 个方法完成', len(results), len(methods))
        finally:
            listener.stop()
            messages.close()
            devices.close()
        if failures:
            raise RuntimeError(f'对比结果不完整，已保留成功结果，失败任务={failures}')
    return sorted(results, key=lambda row: args.methods.index(row['method']))


def run(root: Path, args: argparse.Namespace, logger: logging.Logger) -> None:
    devices = args.device.split(',')
    if len(devices) > 1:
        if len(set(devices)) != len(devices) or any(not name.startswith('cuda:') or not name[5:].isdigit()
                                                   for name in devices):
            raise ValueError('多卡设备须为不重复的 cuda:N 列表')
        args.processes = len(devices)
    if (args.processes < 1 or args.threads_per_process < 1
            or (args.processes > 1 and args.device != 'cpu' and len(devices) == 1)
            or len(set(args.methods)) != len(args.methods)):
        raise ValueError('请检查进程与线程数、设备和重复的方法名')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    Env.load(root / '.env')
    quota = Env.data_process_workers()
    workers = min(quota, 8)
    processes = min(args.processes, quota // args.threads_per_process, len(args.methods))
    if not processes:
        raise ValueError('单进程线程数超过项目 CPU 配额')
    if processes == 1:
        args.device = devices[0]
    torch.set_num_threads(workers if args.device != 'cpu' else args.threads_per_process)
    logger.info('实验资源：设备=%s；线程配额=%d；准备线程=%d；实际进程=%d；每进程线程=%d',
                args.device, quota, workers, processes, args.threads_per_process)
    inject = (root / args.inject_manifest).resolve(strict=True)
    output = (root / args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = prepare(inject, STEPS, workers, logger)
    attention = bool(set(ATTENTION).intersection(args.methods))
    training_only = not attention and 'nearest_context' not in args.methods
    logger.info('准备全量窗口索引 数据=%s 参考库=%s 参考分折=%s', inject, not training_only, attention)
    context = build_full_context(data, SEED, training_only=training_only, with_folds=attention)
    write_table(data.meta, output, 'windows')
    write_json(output / 'configuration.json', dict(
        data.provenance, seed=SEED, methods=list(args.methods), width=WIDTH, epochs=EPOCHS,
        protocols={method: dict(zip(('target', 'loss'), training_protocol(method, data.day), strict=True))
                   for method in args.methods},
        batch_size=BATCH_SIZE, deterministic=True, flight_far_budget=FLIGHT_FAR,
        processes=processes, threads_per_process=args.threads_per_process, device=args.device,
        training_target_windows=len(context.training_rows),
        training_reference_fold_window_ids=[bank.fit_rows.tolist() for bank in context.fold_contexts],
        reference_window_ids=context.fit_rows.tolist(),
        reference_flights=int(data.meta.loc[context.fit_rows.ravel(), 'flight_id'].nunique()),
    ))
    if processes > 1:
        results = compare_parallel(data, context, output, args, processes, logger)
    else:
        results = [compare_one(method, data, context, output, args, logger) for method in args.methods]
    write_table(pd.DataFrame(results), output, 'comparison')
    logger.info('共享报告已写入 %s 日期=05%d 方法数=%d', output, data.day, len(results))


def main() -> int:
    args = build_parser().parse_args()
    root = PathUtils.get_project_root()
    logger, _ = setup_project_logging(console=args.console, project_root=root,
                                      name='cafad.compare', level=logging.DEBUG)
    try:
        run(root, args, logger)
    except Exception:
        logger.exception('对比实验失败')
        return 1
    finally:
        close_project_logging(logger)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
