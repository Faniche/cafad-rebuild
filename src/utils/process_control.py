"""清理本地计算任务的工作进程。"""
from collections.abc import Iterable
import multiprocessing as mp
import time


def terminate_workers(processes: Iterable[mp.Process]) -> None:
    """统一清理已持有的工作进程：先全部终止，再有界等待和强杀。"""
    workers = list(processes)
    for process in workers:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + 2.0
    for process in workers:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    for process in workers:
        if process.is_alive():
            process.kill()
    for process in workers:
        process.join(timeout=0.1)
