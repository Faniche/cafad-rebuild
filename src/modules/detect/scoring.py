"""scoring.py | 2026-11-09 | 校准与检测共享的多设备动态评分池 | Codex."""
from concurrent.futures import wait, FIRST_COMPLETED
from src.utils.process_pool import InterruptibleProcessPoolExecutor as ProcessPoolExecutor
from dataclasses import dataclass
import json
import logging
import time
from logging.handlers import QueueListener
import multiprocessing as mp
import os
from pathlib import Path
from collections.abc import Callable, Iterator
import numpy as np
import pandas as pd
import torch
from src.modules.train.api import _encode
from src.modules.train.batching import RAW_ALTITUDE_INPUT_POLICY
from src.modules.train.model import ExpertModel
from src.modules.train.segment_decoder import SEGMENT_DECODER, SegmentDecoder, score_segment_batch
from src.utils.precision import precision_context, validate_precision
from src.utils.logging_utils import worker_logger


ScoredPair = tuple[int, float, np.ndarray | None, np.ndarray | None, float | None]


@dataclass
class Scorer:
    """进程独占设备，仅缓存最近一个专家，限制显存占用。"""
    device: torch.device
    model: ExpertModel | SegmentDecoder | None = None
    memory: torch.Tensor | None = None
    stats: dict | None = None
    folder: Path | None = None
    precision: str = 'fp32'
    step_scale: torch.Tensor | None = None
    mask_density_evidence: bool = False
    density_gap_mask_seconds: float = 0.
    logger: logging.Logger | None = None
    export_forecast_residuals: bool = False

    batch_limit: int | None = None
    completed: int = 0
    joint_only: bool = False

    def score(self, folder: Path, samples: list[tuple[int, pd.DataFrame]]) -> list[ScoredPair]:
        if folder != self.folder:
            self.batch_limit = None
            self.model = None; self.memory = None; self.step_scale = None
            checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
            # 旧检查点没有真实精度记录，其历史计算均为FP32。
            self.precision = checkpoint.get('precision', 'fp32')
            validate_precision(self.precision, self.device)
            decoder = checkpoint.get('method') == SEGMENT_DECODER
            if self.joint_only and not decoder:
                raise ValueError(f'航班上下文需要门控专家：{folder}')
            model_type = SegmentDecoder if decoder else ExpertModel
            model = model_type(**checkpoint['architecture']).to(self.device)
            model.load_state_dict(checkpoint['state_dict']); model.eval()
            if (self.mask_density_evidence or self.density_gap_mask_seconds > 0) and (
                    not isinstance(model, SegmentDecoder) or model.parallel_points is None):
                raise ValueError(f'密度证据消融需要六路并行检查点：{folder}')
            self.model = model
            self.stats = json.loads((folder / 'stats.json').read_text(encoding='utf-8'))
            source = 'stats.json' if 'altitude_input_policy' in self.stats else '旧产物默认原值'
            policy = self.stats.setdefault('altitude_input_policy', RAW_ALTITUDE_INPUT_POLICY)
            if self.logger is not None:
                self.logger.debug('载入评分专家：group=%s；device=%s；precision=%s；高度输入策略=%s；来源=%s',
                                  folder.name, self.device, self.precision, policy, source)
            if decoder:
                self.step_scale = torch.tensor(self.stats['step_scale'], dtype=torch.float32, device=self.device)
            else:
                self.memory = torch.from_numpy(np.load(folder / 'memory.npy', allow_pickle=False)).to(self.device)
            self.folder = folder
        with torch.inference_mode(), precision_context(self.precision, self.device):
            if isinstance(self.model, SegmentDecoder):
                return self._decoder_batches(folder, samples)
            results = []
            for index, frame in samples:
                try:
                    encoded = _encode(self.model, frame, self.stats, self.device)
                    score = torch.sigmoid(self.model.logits(encoded, self.memory).float())
                    results.append((index, float(score.item()), None, None, None))
                except Exception as exc:
                    segment = frame.segment_id.iloc[0] if not frame.empty and 'segment_id' in frame else None
                    raise RuntimeError(f'评分失败：group={folder.name}；device={self.device}；'
                                       f'pair_index={index}；segment_id={segment}；points={len(frame)}') from exc
            return results

    def _decoder_batches(self, folder: Path, samples: list[tuple[int, pd.DataFrame]]) -> list[ScoredPair]:
        """单点段单独处理，显存不足只重试尚未返回的片段。"""
        log = self.logger or logging.getLogger(__name__)
        start = 0
        results = []
        while start < len(samples):
            size = min(self.batch_limit or len(samples), len(samples) - start)
            for offset in range(size):
                if len(samples[start + offset][1]) < 2:
                    size = max(1, offset)
                    break
            batch = samples[start:start + size]
            frames = [frame for _, frame in batch]
            began = time.perf_counter()
            try:
                if not self.joint_only and len(frames[0]) < 2 and not (self.model.classifier or self.model.point_classifier):
                    results.append((batch[0][0], 0., None, None, None))
                    start += 1
                    continue
                scores, points, forecasts, classes = score_segment_batch(
                    self.model, frames, self.stats, self.device, self.step_scale,
                    mask_density_evidence=self.mask_density_evidence,
                    density_gap_mask_seconds=self.density_gap_mask_seconds,
                    export_forecast_residuals=self.export_forecast_residuals, joint_only=self.joint_only)
            except torch.cuda.OutOfMemoryError:
                if size == 1 or self.device.type != 'cuda':
                    log.exception('评分显存不足：专家=%s；索引=%d；点数=%d', folder.name, batch[0][0], len(frames[0]))
                    raise
                self.batch_limit = size // 2
                log.warning('评分显存不足：专家=%s；设备=%s；索引=%d；最长=%d；批量=%d→%d',
                            folder.name, self.device, batch[0][0], max(map(len, frames)), size, self.batch_limit)
            except Exception:
                log.exception('评分失败：专家=%s；设备=%s；索引及片段=%s', folder.name, self.device,
                              [(i, f.segment_id.iloc[0] if len(f) and 'segment_id' in f else None) for i, f in batch])
                raise
            else:
                for row, (index, frame) in enumerate(batch):
                    n = len(frame)
                    results.append((index, float(scores[row]),
                                    points[row, :n].numpy().copy() if points is not None else None,
                                    forecasts[row, :n].numpy().copy() if forecasts is not None else None,
                                    float(classes[row]) if classes is not None else None))
                start += size
                self.completed += size
                if self.completed == size or self.completed // 1024 != (self.completed - size) // 1024:
                    elapsed = time.perf_counter() - began
                    log.info('批量评分：专家=%s；设备=%s；首索引=%d；批量=%d；最长=%d；累计=%d；本批耗时=%.3fs；片段/s=%.1f',
                             folder.name, self.device, batch[0][0], size, max(map(len, frames)),
                             self.completed, elapsed, size / max(elapsed, 1e-9))
                continue
            # 离开异常作用域后释放失败前向的临时张量。
            torch.cuda.empty_cache()
        return results


_scorer: Scorer | None = None


def initialize_scorer(devices: object, messages: object, level: int, threads: int,
                      mask_density_evidence: bool, density_gap_mask_seconds: float,
                      export_forecast_residuals: bool, joint_only: bool = False) -> None:
    """spawn 进程绑定独占设备，避免 CUDA fork 与 Python GIL 争用。"""
    global _scorer
    device = torch.device(devices.get())
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(.75, device)
    torch.set_num_threads(threads)
    _scorer = Scorer(device, mask_density_evidence=mask_density_evidence,
                     density_gap_mask_seconds=density_gap_mask_seconds,
                     logger=worker_logger('cafad.score.worker', messages, level),
                     export_forecast_residuals=export_forecast_residuals, joint_only=joint_only)


def score_task(folder: Path, samples: list[tuple[int, pd.DataFrame]]) -> tuple[list[ScoredPair], str, int]:
    if _scorer is None:
        raise RuntimeError('评分进程未初始化')
    _scorer.logger.debug('开始评分批次：group=%s；device=%s；首末索引=%d/%d；pairs=%d',
                         folder.name, _scorer.device, samples[0][0], samples[-1][0], len(samples))
    try:
        return _scorer.score(folder, samples), str(_scorer.device), os.getpid()
    except Exception:
        _scorer.logger.exception('评分批次失败：group=%s；首末索引=%d/%d', folder.name,
                                 samples[0][0], samples[-1][0])
        raise


def iter_tasks(scores: pd.DataFrame, sequences: dict[str, pd.DataFrame], trained: Path,
               task_size: int) -> Iterator[tuple[Path, list[tuple[int, pd.DataFrame]]]]:
    """惰性构建任务载荷，不向每个进程复制整个数据集。专家内按长度稳定排序以减少填充。"""
    for group, frame in scores.groupby('group_id', sort=True):
        lengths = frame.segment_id.map(lambda key: len(sequences[str(key)]))
        frame = frame.iloc[np.argsort(lengths.to_numpy(), kind='stable')]
        for start in range(0, len(frame), task_size):
            batch = frame.iloc[start:start + task_size]
            yield trained.parent / 'models' / str(group), [(int(i), sequences[str(row.segment_id)]) for i, row in batch.iterrows()]


def score_pairs(scores: pd.DataFrame, sequences: dict[str, pd.DataFrame], trained: Path, devices: list[torch.device],
                workers: int, task_size: int, logger: logging.Logger,
                 point_sink: Callable[[int, np.ndarray], None] | None = None, *,
                 mask_density_evidence: bool = False, density_gap_mask_seconds: float = 0.,
                 forecast_sink: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
                 joint_only: bool = False) -> pd.DataFrame:
    """有界公共任务池；完成顺序不影响按原始 pair 索引恢复的结果。"""
    if task_size < 1 or workers < 1 or scores.empty:
        raise ValueError('评分任务大小、进程配额必须为正，评分对不能为空')
    if joint_only and (point_sink is not None or forecast_sink is not None):
        raise ValueError('航班上下文评分不导出独立逐点判决或残差')
    result = scores.copy(); result['score'] = np.nan
    tasks = iter_tasks(scores, sequences, trained, task_size)
    task_count = sum((size + task_size - 1) // task_size for size in scores.groupby('group_id').size())
    count = min(len(devices), workers, task_count)
    logger.info('评分调度：pairs=%d；tasks=%d；processes=%d；devices=%s；task_size=%d',
                len(scores), task_count, count, [str(item) for item in devices[:count]], task_size)

    def accept(values: list[ScoredPair]) -> None:
        for index, score, logits, residuals, classification in values:
            if classification is not None:
                result.at[index, 'classifier_score'] = classification
            result.at[index, 'score'] = score
            if forecast_sink is not None:
                if logits is None or residuals is None:
                    raise ValueError(f'评分专家未返回逐点预测残差：评分对={index}')
                forecast_sink(index, logits, residuals)
            elif point_sink is not None:
                if logits is None:
                    raise ValueError(f'启用了逐点评分但专家未返回逐点 logit：评分对={index}')
                point_sink(index, logits)

    if count == 1:
        scorer = Scorer(devices[0], mask_density_evidence=mask_density_evidence,
                        density_gap_mask_seconds=density_gap_mask_seconds,
                        logger=logger, export_forecast_residuals=forecast_sink is not None, joint_only=joint_only)
        for folder, samples in tasks:
            accept(scorer.score(folder, samples))
    else:
        context = mp.get_context('spawn')
        queue, messages = context.Queue(), context.Queue()
        listener = QueueListener(messages, *logger.handlers, respect_handler_level=True)
        for device in devices[:count]:
            queue.put(str(device))
        listener.start()
        try:
            with ProcessPoolExecutor(max_workers=count, mp_context=context, initializer=initialize_scorer,
                                     initargs=(queue, messages, logger.getEffectiveLevel(), max(1, workers // count),
                                               mask_density_evidence, density_gap_mask_seconds,
                                               forecast_sink is not None, joint_only)) as executor:
                pending = set()
                exhausted = False
                while pending or not exhausted:
                    while not exhausted and len(pending) < count * 2:
                        task = next(tasks, None)
                        if task is None:
                            exhausted = True
                        else:
                            pending.add(executor.submit(score_task, *task))
                    if not pending:
                        break
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        values, device, pid = future.result()
                        accept(values)
                        logger.info('评分任务完成：pid=%d；device=%s；pairs=%d', pid, device, len(values))
        finally:
            listener.stop()
            for resource in (messages, queue):
                resource.close()
                resource.join_thread()
    if not np.isfinite(result['score']).all():
        raise ValueError('评分对缺失或分数非有限')
    if not joint_only and not result['score'].between(0, 1).all():
        raise ValueError('异常分数超出 [0,1]')
    return result
