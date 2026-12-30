"""oof.py | 2026-12-24 | 训练分区同源五折的留出评分、清点和航班融合 | Codex."""
from __future__ import annotations

import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.app.artifacts import hash_file, read_upstream
from src.app.tables import read_table, write_table
from src.utils.precision import precision_context
from .flight_context import CONTEXT_STEPS, FOLD_COUNT, assign_folds, fit_context
from .prepared_sequences import PreparedSequences
from .segment_decoder import SegmentDecoder, inference_logits


FOLD_SEED = 42  # 固定内层划分，模型种子独立变化。


def task_name(group: str, fold: int | None) -> str:
    """只给进度记录加折号，专家参数、路由和随机种子仍以原分组为准。"""
    return group if fold is None else f'fold{fold}_{group}'


def prepare_folds(segment_manifest: Path, group_manifest: Path, output: Path,
                  logger: logging.Logger) -> pd.DataFrame:
    """检查外层谱系，落盘训练航班与折号，在启动 GPU 之前拒绝不完整的折。"""
    source = read_upstream(segment_manifest, 'split', expected_module='segment')
    splits = read_table(source.parent / 'data', 'splits', keep_default_na=False)
    if not splits.loc[splits.split.eq('train'), 'injection_plan'].eq('observed').all():
        raise ValueError(f'航班上下文训练只支持继承标签的训练集，来源={source}')
    folds = assign_folds(splits, FOLD_SEED)
    assignments = read_table(group_manifest.parent / 'data', 'train_assignments',
                             columns=['segment_id', 'flight_id', 'group_id'])
    if not assignments.segment_id.is_unique or set(assignments.flight_id) != set(folds.index):
        raise ValueError(f'分组与训练航班覆盖不一致或片段重复，来源={group_manifest}')
    counts = assignments.flight_id.map(folds.fold).groupby(assignments.group_id, observed=True).nunique()
    if counts.ne(FOLD_COUNT).any():
        raise ValueError(f'有专家缺少留出样本，实际折数={counts[counts.ne(FOLD_COUNT)].to_dict()}')
    path = write_table(folds.reset_index(), output, 'folds')
    logger.info('同源五折已冻结，来源=%s，内层种子=%d，航班=%d，片段=%d，任务数=%d，输出=%s',
                source, FOLD_SEED, len(folds), len(assignments), len(counts) * FOLD_COUNT, path)
    return folds


@torch.inference_mode()
def score_held_out(output: Path, held: pd.DataFrame, prepared: PreparedSequences, stats: dict,
                   device: torch.device, logger: logging.Logger) -> None:
    """用本折训练结束的权重给本折留出片段评分，沿用本折的输入变换。"""
    started = perf_counter()
    saved = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
    model = SegmentDecoder(**saved['architecture'])
    model.load_state_dict(saved['state_dict'])
    model.to(device).eval()
    scale = torch.as_tensor(stats['step_scale'], device=device, dtype=torch.float32)
    rows = held[['segment_id', 'group_id', 'flight_id', 'segment_label', 'points']].sort_values(
        ['points', 'segment_id']).reset_index(drop=True)
    keys = rows.segment_id.tolist()
    scores: list[float] = []

    def predict(batch: list[str]) -> list[float]:
        with precision_context(saved['precision'], device):
            _, _, joint = inference_logits(model, *prepared.inputs(batch, device), scale)
        return joint.float().cpu().tolist()

    batch_size = 64
    while len(scores) < len(keys):
        batch = keys[len(scores):len(scores) + batch_size]
        try:
            scores.extend(predict(batch))
        except torch.cuda.OutOfMemoryError:
            logger.warning('折外评分显存不足，模型=%s，偏移=%d，首片段=%s，批量=%d',
                           output, len(scores), batch[0], len(batch))
            if len(batch) == 1:
                raise
            batch_size = min(len(batch) - 1, (len(batch) * 4 + 4) // 5)
            torch.cuda.empty_cache()
    if len(scores) != len(rows) or not np.isfinite(scores).all():
        raise ValueError(f'折外分数数量或数值无效，模型={output}')
    rows['joint'] = scores
    path = write_table(rows, output, 'held')
    logger.info('折外评分已完成，片段=%d，输出=%s，耗时=%.2fs', len(rows), path, perf_counter() - started)


def finish_oof(output: Path, folds: pd.DataFrame, records: list[dict], tasks: list[tuple[str, int]],
               group_manifest: Path, inject_manifest: Path, seed: int, epochs: int, workers: int,
               logger: logging.Logger) -> dict:
    """逐一核对留出分数归属和上游标签，只有所有训练片段恰好各一次时才拟合 B。"""
    expected = {(group, expert, fold) for group, expert in tasks for fold in range(FOLD_COUNT)}
    actual = {(r['group_id'], r['expert_id'], r['fold']) for r in records}
    if expected != actual or len(records) != len(expected):
        raise ValueError(f'折内专家清单不完整或重复，缺少={expected - actual}，多出={actual - expected}')
    assignments = read_table(group_manifest.parent / 'data', 'train_assignments',
                             columns=['segment_id', 'group_id', 'flight_id'])
    segments = read_table(inject_manifest.parent / 'data', 'segments',
                          columns=['segment_id', 'segment_label', 'points'])
    target = assignments.merge(segments, on='segment_id', how='left', validate='one_to_one')
    counts = target.groupby('group_id', observed=True).size()
    chunks = []
    for record in records:
        group, fold = record['group_id'], record['fold']
        model = output / 'oof' / f'fold{fold}' / group
        data = read_table(model, 'held')
        if (record['epochs'] != epochs or record['held_targets'] != len(data)
                or record['targets'] + len(data) != counts[group] or not data.group_id.eq(group).all()
                or not data.flight_id.map(folds.fold).eq(fold).fillna(False).all()):
            raise ValueError(f'折内模型训练轮数、路由或留出航班错误，模型={model}')
        record['checkpoint_sha256'] = hash_file(model / 'best.pt')
        chunks.append(data.assign(fold=fold))
    scores = pd.concat(chunks, ignore_index=True)
    keys = ['segment_id', 'group_id', 'flight_id', 'segment_label', 'points']
    match = target.merge(scores, on=keys, how='outer', indicator=True, validate='one_to_one')
    missing = match['_merge'].ne('both')
    if not scores.segment_id.is_unique or missing.any():
        raise ValueError(f'折外片段与上游不一致，示例={match.loc[missing, "segment_id"].head().tolist()}')
    scores = scores.join(folds[['source_trajectory_id', 'flight_label', 'split']], on='flight_id',
                         validate='many_to_one').sort_values('segment_id')
    write_table(pd.DataFrame(records).sort_values(['fold', 'group_id']), output, 'oof_audit')
    write_table(scores, output, 'oof_scores')
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(min(3, workers))
        state = fit_context(scores, seed)
    finally:
        torch.set_num_threads(previous)
    path = output / 'flight_context.pt'
    torch.save(state, path)
    logger.info('五折融合已保存，训练航班=%d，折外片段=%d，折内专家=%d，损失=%.8f，权重=%s',
                len(folds), len(scores), len(records), state['loss'], path)
    return {'folds': FOLD_COUNT, 'fold_seed': FOLD_SEED, 'experts': len(records),
            'flights': len(folds), 'segments': len(scores), 'context_seed': seed,
            'steps': CONTEXT_STEPS, 'loss': state['loss'], 'sha256': hash_file(path)}
