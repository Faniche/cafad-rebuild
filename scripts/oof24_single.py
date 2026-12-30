"""oof24_single.py | 2026-12-29 | 在正式队列之后运行 5 月 21 日全局单专家对照 | Codex."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
import fcntl
import json
import os
from pathlib import Path
from queue import Queue
import shutil
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from oof24_stage import Candidate, LOG, ROOT, SEEDS, WORK, guarded_json
import oof24_cache as cache
from oof24_pool import batch, plan_jobs
from oof24_report import export_results
from src.app.artifacts import hash_file, read_manifest, read_upstream, write_json, _output_entries
from src.app.tables import parquet_batch_writer, read_table, write_table
from src.modules.train import parallel as worker
from src.modules.train.data import expert_parquet
from src.modules.train.oof import FOLD_COUNT, task_name
from src.utils.env import Env
from src.utils.logging_utils import setup_project_logging

SINGLE = WORK / 'single'
INPUT = SINGLE / 'input'
GROUP = 'global'


class Single(Candidate):
    """保留 m21 的验证样本核对，分开保存全局模型、上游和指标。"""

    @property
    def key(self) -> str:
        return 'single-' + super().key

    @property
    def root(self) -> Path:
        return SINGLE / self.key

    def source(self) -> Path:
        return INPUT / 'inject/manifest.json'

    def options(self) -> list[str]:
        # 单个 Mixer 只支持固定方向。全局模型允许查看完整窗口，预测路径仍为因果。
        options = super().options()
        pos = options.index('--bidirectional-height-bands')
        options[pos:pos + 2] = ['--bidirectional-points']
        return options


def build_group(source: Path, data: Path) -> dict[str, int]:
    """保留原分段和训练集合，所有已见网格、未见网格回退均只有一个可选专家。"""
    train = read_table(source, 'train_assignments')
    groups = read_table(source, 'groups')
    cells = read_table(source, 'cell_group_map')
    if (len(groups) != 7 or set(train.group_id) != set(groups.group_id)
            or not train.segment_id.is_unique or not cells.cell_key.is_unique):
        raise ValueError(f'原始七专家路由或训练片段异常：{source}')
    for name in ('train_assignments', 'validation_assignments', 'routing_segments', 'references', 'cell_group_map'):
        rows = read_table(source, name)
        rows['group_id'] = GROUP
        if 'expert_id' in rows:
            rows['expert_id'] = 0
        if name == 'references':
            rows = rows.sort_values(['flight_id', 'ordinal', 'segment_id']).drop_duplicates('flight_id')
        write_table(rows, data, name)
    # 现有路由器对未见单元按包围框查找最近组。只设一个候选，几何元数据不参与专家选择。
    row = dict(group_id=GROUP, expert_id=0, cell_key=GROUP, height_band=0, time_bucket=0,
               longitude_cell=0, latitude_cell=0, members=len(train), routing_members=len(train),
               reference_flights=train.flight_id.nunique(), base_cells=len(cells), support_status='global',
               min_time_bucket=0, max_time_bucket=int(cells.time_bucket.max()),
               min_longitude_cell=0, max_longitude_cell=int(cells.longitude_cell.max()),
               min_latitude_cell=0, max_latitude_cell=int(cells.latitude_cell.max()))
    write_table(pd.DataFrame([row], columns=groups.columns), data, 'groups')
    return dict(segments=len(train), flights=train.flight_id.nunique(), cells=len(cells))


def build_input(base: Candidate, directory: Path) -> None:
    """只生成新路由和顺序合并的专家文件。继承标签、事件、原始观测均只读复用。"""
    start = monotonic()
    original = base.source().resolve()
    group = read_upstream(original, 'group', expected_module='inject')
    source = read_manifest(original, 'inject')
    g, inj = directory / 'group', directory / 'inject'
    counts = build_group(group.parent / 'data', g / 'data')
    dataset = source['dataset_id']
    write_json(g / 'manifest.json', dict(status='SUCCEEDED', module='group', dataset_id=dataset,
               dependencies=read_manifest(group, 'group')['dependencies'], grouping='global', **counts,
               source=str(group), outputs=_output_entries(g)))
    data = inj / 'data'
    dest = data / 'experts' / f'group_id={GROUP}'
    dest.mkdir(parents=True)
    for name in ('observations', 'segments', 'injection_events'):
        file = original.parent / 'data' / f'{name}.parquet'
        os.link(file, data / file.name)
    ids = read_table(group.parent / 'data', 'groups').group_id
    merged = dest / 'data_0.parquet'
    rows = 0
    with parquet_batch_writer(merged) as append:
        for name in sorted(ids):
            file = expert_parquet(original.parent / 'data/experts', name)
            for part in pq.ParquetFile(file).iter_batches(batch_size=131072, use_threads=False):
                append(pa.Table.from_batches([part]))
                rows += part.num_rows
            LOG.info('合并单专家观测，来源=%s，累计=%d，耗时=%.1fs', file, rows, monotonic()-start)
    meta = read_table(data, 'segments', columns=['segment_id', 'points', 'split'])
    assigned = read_table(g / 'data', 'train_assignments', columns=['segment_id'])
    val = read_table(g / 'data', 'validation_assignments', columns=['segment_id'])
    expected = meta.loc[meta.segment_id.isin(pd.concat([assigned.segment_id, val.segment_id])), 'points'].sum()
    if (rows != expected or set(assigned.segment_id) != set(meta.loc[meta.split.eq('train'), 'segment_id'])
            or pq.ParquetFile(merged).metadata.num_rows != rows):
        raise ValueError('单专家存在训练片段缺失或合并行数错误')
    dependency = dict(manifest=str(INPUT.resolve() / 'group/manifest.json'), sha256=hash_file(g / 'manifest.json'))
    write_json(inj / 'manifest.json', dict(status='SUCCEEDED', module='inject', dataset_id=dataset,
               dependencies=[dependency], source=str(original), label_origin=source['label_origin'],
               synthetic_injection=False, expert_rows=rows, outputs=_output_entries(inj)))
    LOG.info('单专家输入完成，训练集=%s，总观测=%d，耗时=%.1fs', counts, rows, monotonic()-start)

def partition(state: worker.WorkerState, group: str, fold: int | None) -> cache._Partition:
    """隔离按折拟合的输入。跨种子只复用归一化、标签与固定张量，权重从头训练。"""
    rows = state.assignments
    if (state.experts.resolve() != (INPUT / 'inject/data/experts').resolve() or group != GROUP
            or not rows.group_id.eq(GROUP).all() or state.args.screen_artifact_policy != 'keep'):
        raise ValueError(f'单专家缓存身份不符：{state.experts}，组={group}')
    held = rows.iloc[:0].copy()
    if fold is not None:
        ids = rows.flight_id.map(state.folds)
        if ids.isna().any() or ids.eq(fold).all() or not ids.eq(fold).any():
            raise ValueError(f'单专家折号错误：{fold}')
        held = rows.loc[ids.eq(fold)].copy()
    train = rows.loc[~rows.flight_id.isin(held.flight_id)].copy()
    refs = state.references.segment_id.isin(train.segment_id).sum()
    lengths = state.segment_metadata.set_index('segment_id', verify_integrity=True).points.loc[rows.segment_id]
    if not refs or lengths.min() < 2:
        raise ValueError(f'单专家参考或训练片段长度异常，折={fold}')
    path = cache.CACHE / task_name(group, fold)
    return cache._Partition(path, train, held, lengths.to_dict(), int(refs))


def run_expert(state: worker.WorkerState, group: str, expert: int, seed: int,
               fold: int | None = None) -> dict[str, object]:
    """冷启动错开大表加载，预计算后仅保留帧长度和监督信息。训练与折外评分可并行。"""
    with (SINGLE / 'prepare.lock').open('a') as lock:
        if not (cache.CACHE / task_name(group, fold)).is_dir():
            state.logger.info('单专家等待冷加载，组=%s，折=%s', group, fold)
            fcntl.flock(lock, fcntl.LOCK_EX)
        original = cache._prepare

        @contextmanager
        def prepare(sequences: dict, originals: pd.DataFrame, stats: dict, *args: object,
                    **kwargs: object) -> Iterator[cache.PreparedSequences]:
            with original(sequences, originals, stats, *args, **kwargs) as prepared:
                if not originals.empty or prepared.entries.keys() != sequences.keys():
                    raise ValueError('单专家仅允许完整的继承标签输入')
                for key, frame in sequences.items():
                    sequences[key] = cache._Frame(len(frame), frame.attrs.copy())
                fcntl.flock(lock, fcntl.LOCK_UN)
                state.logger.info('单专家预计算已释放加载锁，组=%s，折=%s，片段=%d', group, fold, len(sequences))
                yield prepared

        cache._prepare = prepare
        try:
            return cache._run(state, group, expert, seed, fold)
        finally:
            cache._prepare = original


def plan(base: Candidate, runs: list[Single]) -> None:
    """锁定正式参数及相同的源轨迹折表。启动前用正式分片入口逐一验收可续跑任务。"""
    folders = base.root / 'shards'
    ref = json.loads((folders / 'plan.json').read_text())
    for path, digest in ref['inputs'].items():
        if hash_file(Path(path)) != digest:
            raise ValueError(f'主实验输入已改变：{path}')
    guarded_json(SINGLE / 'protocol.json', dict(winner=asdict(base), seeds=list(SEEDS), folds=FOLD_COUNT,
                 base_inputs=ref['inputs'], options=runs[0].options(), train_sha256=ref['train_sha256'],
                 group=GROUP, direction='bidirectional', task_count=len(runs)*(FOLD_COUNT+1),
                 runs=[r.key for r in runs], flight_far=[.01, .05, .10]))
    if not INPUT.exists():
        with TemporaryDirectory(dir=SINGLE, prefix='.building-') as tmp:
            build_input(base, Path(tmp))
            Path(tmp).rename(INPUT)
    inputs = runs[0].source()
    for file in (inputs, read_upstream(inputs, 'group')):
        for item in read_manifest(file)['outputs']:
            if hash_file(file.parent / item['path']) != item['sha256']:
                raise ValueError(f'单专家上游校验失败：{file}，{item["path"]}')
    folds = read_table(folders, 'folds').sort_values('flight_id').reset_index(drop=True)
    jobs = Queue()
    for run in runs:
        item = plan_jobs(run, jobs)
        if (not read_table(item.folder, 'folds').sort_values('flight_id').reset_index(drop=True).equals(folds)
                or item.identity['train_sha256'] != ref['train_sha256']
                or item.identity['options']['bidirectional_groups'] != [GROUP]):
            raise ValueError(f'单专家折表、训练实现或方向与方案不符：{run.key}')
    guarded_json(SINGLE / 'ready.json', dict(inputs=hash_file(inputs), folds=hash_file(folders / 'folds.parquet'),
                 protocol=hash_file(SINGLE / 'protocol.json'), cache=hash_file(Path(cache.__file__))))
    LOG.info('单专家已排队，任务=%d，等待原队列成功结束并释放锁，当前不领卡', jobs.qsize())


def run() -> None:
    """只在原五项消融发布成功后接管，原协议、汇总和完成标志保持不动。"""
    base = Candidate(**json.loads((WORK / 'winner.json').read_text()))
    runs = [Single(**asdict(replace(base, seed=seed))) for seed in SEEDS]
    if base.data != 'm21' or base.component != 'none' or base.seed != 42:
        raise ValueError(f'期望 5 月 21 日已锁定完整参数，实际={base}')
    if shutil.disk_usage(SINGLE).free < 160 * cache.GIB and not (SINGLE / 'ready.json').exists():
        raise RuntimeError('剩余空间不足，单专家输入、六份分折缓存及评分要求保留 160 GiB 空间')
    plan(base, runs)
    while not (WORK / 'complete.json').is_file():
        sleep(30)
    with (WORK / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main = json.loads((WORK / 'complete.json').read_text())
        prior = json.loads((WORK / 'ablation_complete.json').read_text())
        components = json.loads((WORK / 'protocol.json').read_text())['components']
        expected = {replace(base, seed=s, component=c).key for c in ['none', *components] for s in SEEDS}
        if main['parameters'] != asdict(base) or set(prior['runs']) != expected:
            raise ValueError('原正式队列参数或消融验收名单不符')
        LOG.info('原队列已结束，开始单专家训练，使用正式三卡池，种子=%s', SEEDS)
        batch(runs, test=True)
        export_results(SINGLE, 'single', runs)
        raw = pd.read_csv(SINGLE / 'single_raw.csv')
        daily = pd.read_csv(WORK / 'daily_raw.csv')
        reference = daily.loc[daily.data.eq('m21')]
        if (len(raw) != 6 * len(SEEDS) or len(pd.read_csv(SINGLE / 'single_summary.csv')) != 6
                or set(raw.seed) != set(reference.seed) or raw.sample_sha256.nunique() != 1
                or set(raw.sample_sha256) != set(reference.sample_sha256)):
            raise ValueError('单专家汇总与主实验种子或测试样本不一致')
        guarded_json(SINGLE / 'complete.json', dict(runs=[r.key for r in runs], sample_sha256=raw.sample_sha256.iat[0],
                     raw=hash_file(SINGLE / 'single_raw.csv'), summary=hash_file(SINGLE / 'single_summary.csv')))
        LOG.info('单专家配对消融全部完成，已验收 %d 行指标', len(raw))


if __name__ == '__mp_main__':
    # 仅改变本控制器所派训练子进程的缓存位置和冷加载方式，不触及既有脚本和训练源码。
    cache.CACHE = SINGLE / 'inputs'
    cache._partition = partition
    worker._run_segment_decoder = run_expert

if __name__ == '__main__':
    setup_project_logging(console=True, name='formal24')
    Env.load(ROOT / '.env')
    SINGLE.mkdir(parents=True, exist_ok=True)
    with (SINGLE / 'controller.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (SINGLE / 'controller.pid').write_text(str(os.getpid()) + '\n')
        try:
            run()
        except Exception:
            LOG.exception('单专家控制器中断，保留已验收分片，检查日志后按相同配置续跑')
            raise
