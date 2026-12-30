"""score_idle.py | 2026-12-20 | 为每次校准或检测领取空闲的物理卡 | Codex。"""
from contextlib import ExitStack
import fcntl
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

from scheduler import GPU_INDICES, ROOT, busy_reason, gpu_query

LOG = logging.getLogger('mixer.score')
RETRY_SECONDS = 60


def claim(index: int, stack: ExitStack) -> tuple[str, str]:
    """复用专家锁，两个实验的评分进程另共用一把同卡锁。"""
    try:
        row, = gpu_query('-i', str(index), '--query-gpu=index,uuid')
        physical, uuid = row.split(', ')
        if int(physical) != index or not uuid.startswith('GPU-'):
            return '', f'GPU 身份不匹配 {row}'
        with ExitStack() as pending:
            for path in (ROOT.parent / 'data/tmp' / f'.mixer-{uuid}.lock',
                         ROOT / 'scripts' / f'{uuid}.lock'):
                lock = pending.enter_context(path.open('a'))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            reason = busy_reason(uuid, allow_fixed20=False)
            if reason:
                return '', reason
            stack.enter_context(pending.pop_all())
            return uuid, ''
    except BlockingIOError:
        return '', '设备锁被占用'
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return '', f'设备查询或加锁失败 {exc}'


def main() -> int:
    logging.basicConfig(level=logging.INFO, datefmt='%Y-%m-%d %H:%M:%S%z',
                        format='%(asctime)s %(filename)s:%(lineno)d %(levelname)s pid=%(process)d tid=%(thread)d %(message)s')
    module, source, *options = sys.argv[1:]
    if module not in ('calibrate', 'detect') or any(s.split('=')[0] == '--gpus' for s in options):
        raise ValueError('仅校准和检测可以自动领卡，禁止再次指定 --gpus')
    while True:
        with ExitStack() as locks:
            cards = {i: claim(i, locks) for i in GPU_INDICES}
            selected = {i: uid for i, (uid, _) in cards.items() if uid}
            skipped = {i: why for i, (_, why) in cards.items() if why}
            if selected:
                logical = ','.join(map(str, range(len(selected))))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(selected.values()))
                args = [sys.executable, '-u', 'main.py', '--seed', os.environ['seed'], '--console',
                        '-m', module, '--input', source, '--gpus', logical, *options]
                LOG.info('分支=%s 阶段=%s 输入=%s 物理卡及UUID=%s 对应逻辑卡=%s 跳过=%s',
                         ROOT.name, module, source, selected, logical, skipped)
                (ROOT/'work/tune20/score-waiting').unlink(missing_ok=True)
                start = time.monotonic()
                result = subprocess.run(args, cwd=ROOT, env=env)
                LOG.info('分支=%s 阶段=%s 物理卡=%s 退出码=%d 耗时=%.2fs',
                         ROOT.name, module, list(selected), result.returncode, time.monotonic() - start)
                return result.returncode
        LOG.info('分支=%s 阶段=%s 输入=%s 无可用卡=%s，%d 秒后重查',
                 ROOT.name, module, source, skipped, RETRY_SECONDS)
        time.sleep(RETRY_SECONDS)


if __name__ == '__main__':
    sys.exit(main())

