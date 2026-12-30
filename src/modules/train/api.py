"""api.py | 2026-11-08 | 由 GroupIndex 训练独立专家并保存固定记忆 | Codex."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.app.arguments import ProjectArgumentParser
from src.app.artifacts import hash_file, read_manifest, read_upstream, write_json
from src.app.contracts import ModuleResult, RunContext, ValidationReport
from src.app.tables import read_table, table_path, write_table
from src.utils.precision import precision_context, validate_precision

from .model import ExpertModel
from .progress import ProgressReporter
from .batching import (ALTITUDE_INPUT_POLICY, LEGACY_ALTITUDE_INPUT_POLICY, accumulation_windows, collate_frames, encode_frames,
                       length_batches, reference_memories)
from .data import OBSERVATION_FIELDS, read_segment_sequences
from .mixer import COMPONENT_ABLATIONS
from .point_kinematics import point_geometry
from .segment_decoder import DEFAULT_PATCH_SIZE, SEGMENT_DECODER, SEGMENT_MEMORY, SegmentDecoder
from .segment_point_branches import POINT_BRANCH_NAMES
from .timing import StageTimer, dominant_timing, format_timing


def build_parser() -> argparse.ArgumentParser:
    """定义启动期小模型训练参数；输入只接受直接上游 inject 清单。"""
    parser = ProjectArgumentParser(prog='main.py -m train', description='训练按分组路由的完整轨迹片段专家。')
    parser.add_argument('--expert-shards', type=Path, help='导入同配置全量专家。使用 oof 时可通过 oof_plan.json 一并导入折内专家')
    parser.add_argument('--input', required=True, type=Path, help='inject 模块已发布的 manifest.json')
    parser.add_argument('--method', choices=(SEGMENT_DECODER, SEGMENT_MEMORY), default=SEGMENT_DECODER,
                        help='整段因果预测与注入前后排序，或整段双分支记忆分类对照')
    parser.add_argument('--patch-size', type=int, default=DEFAULT_PATCH_SIZE,
                        help='整段 Decoder 每个 token 的连续观测点数；块不重叠，1 为逐点整段编码')
    parser.add_argument('--classification-weight', type=float, default=0.,
                        help='窗口分类损失权重。启用门控时包括片段门控 BCE')
    parser.add_argument('--point-loss-weight', type=float, default=0.,
                        help='逐点分类和密度损失权重。五折模式只导出片段与航班判决')
    parser.add_argument('--focal-gamma', type=float, default=0.,
                        help='整段 Decoder 的逐点 Focal 参数，0 沿用普通 BCE')
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument('--bidirectional-points', action='store_true',
                           help='所有专家的 Mixer 使用双向判别，预测主干仍为因果')
    direction.add_argument('--bidirectional-height-bands', type=int, nargs='+', default=(),
                           help='只让指定高度档的 Mixer 使用双向判别，取分组表 height_band 的整数值')
    parser.add_argument('--window-fusion', action='store_true', help='V3 在16点窗口内分别取六路峰值后融合')
    parser.add_argument('--v2-width', type=int, default=16, help='判别与分类窗口点数，须为8的倍数')
    parser.add_argument('--v2-stride', type=int, default=8, help='判别与分类步长，须整除窗口点数')
    parser.add_argument('--overlap-points', action='store_true',
                        help='逐点 Mixer 使用重叠窗口，预测主干仍按 Patch 编码')
    parser.add_argument('--window-classifier', action='store_true',
                        help='按 v2-width 与 v2-stride 进行窗口分类，保留逐点监督')
    parser.add_argument('--segment-evidence', action='store_true',
                        help='继承标签训练时将有效点的融合证据注意力汇总与峰值接入整段分类')
    parser.add_argument('--point-architecture', choices=('parallel', 'shared'), default='parallel',
                        help='Dual 使用 parallel，融合局部 Mixer 分数与条件密度证据')
    parser.add_argument('--spike-loss-weight', type=float, default=0.,
                        help='独立单点高斯分类损失权重；启用时需要正值 --point-loss-weight')
    parser.add_argument('--normal-rank-weight', type=float, default=0.,
                        help='融合标疑峰值与同组正常航班峰值的排序权重，0 关闭')
    parser.add_argument('--hard-negative-weight', type=float, default=0.,
                        help='独立单点头同专家难负例排序权重；启用时需要正值 --spike-loss-weight')
    parser.add_argument('--screen-artifact-policy', choices=('exclude', 'keep'), default='exclude',
                        help='初筛系统伪影点训练策略：默认不作为异常正例；keep 保留原始初筛标签')
    parser.add_argument('--altitude-input-policy', choices=(ALTITUDE_INPUT_POLICY, LEGACY_ALTITUDE_INPUT_POLICY),
                        default=ALTITUDE_INPUT_POLICY, help='模型双零高度输入处理版本；校准、检测沿用训练保存值')
    parser.add_argument('--pair-weight', type=float, default=.25, help='整段 Decoder 配对排序损失权重')
    parser.add_argument('--pair-margin', type=float, default=1., help='整段 Decoder 按注入强度调整的排序间距上限')
    parser.add_argument('--gpus', default='0,1,2,3', help='逗号分隔的 CUDA 设备号；故障时终止，不自动回退；仅显式 cpu 使用CPU')
    parser.add_argument('--d-model', type=int, default=64)
    parser.add_argument('--branch-layers', type=int, default=2)
    parser.add_argument('--branch-heads', type=int, default=4)
    parser.add_argument('--group-layers', type=int, default=1)
    parser.add_argument('--group-heads', type=int, default=4)
    parser.add_argument('--pool-heads', type=int, default=4)
    parser.add_argument('--memory-slots', type=int, default=8)
    parser.add_argument('--ref-limit', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=16, help='每次优化器更新的有效目标片段数；不足时按实际尾批数量归一化')
    parser.add_argument('--micro-batch-size', type=int, default=4,
                        help='同时编码的片段数上限；整段 Decoder 前向或反传遇到 CUDA 显存溢出时，微批乘 0.8 向上取整且至少减一')
    parser.add_argument('--adaptive-first-batch', type=int, default=0,
                        help='整段 Decoder 首轮按长度升序尝试的首批片段数，逐批更新参数，后续打乱整批和批内顺序。正值覆盖固定批和微批，0 沿用梯度累积')
    parser.add_argument('--duckdb-memory-gb', type=int, default=40, help='并行读取专家观测的 DuckDB 总内存预算（GiB）')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--min-delta', type=float, default=0.0001)
    parser.add_argument('--learning-rate', type=float, default=0.0003)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--precision', choices=('fp32', 'fp16', 'bf16'), default='bf16',
                        help='计算精度：默认BF16 AMP；FP16 AMP使用梯度缩放；FP32关闭AMP。校准/检测沿用检查点精度')
    parser.add_argument('--ablation', choices=('none', 'no-source-exclusion', 'window-flat', 'window-grad',
                                               'window-flat-grad', 'mixer-hidden', 'mixer-gate', 'mixer-gate-raw'),
                        default='none', help='窗口变体。mixer-gate 使用片段门控，mixer-gate-raw 增加原始观测旁路')
    parser.add_argument('--component-ablation', choices=COMPONENT_ABLATIONS, default='none',
                        help='Dual 单项消融。屏蔽密度或局部逐点证据、窗口池化、窗口历史或衍生运动学特征')
    parser.add_argument('--flight-fusion', choices=('none', 'oof'), default='none',
                        help='oof 以训练集同源五折的门控分数训练航班上下文头，另训练每折专家')
    return parser


def _load_sequences_from_data(data: Path, mapping_data: Path | None = None) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """以指定观测／映射表构造模型序列；用于冻结边界和测试时动态边界两种场景。"""
    mapping_data = mapping_data or data
    columns = list(OBSERVATION_FIELDS)
    points = read_table(mapping_data, 'point_segment_map', columns=['segment_id', 'record_id'],
                        dtype={'segment_id': 'string', 'record_id': 'string'})
    observation_name = 'input_observations' if (data / 'input_observations.parquet').is_file() else 'observations'
    observations = read_table(data, observation_name, columns=columns, dtype={'record_id': 'string'})
    values = points[['segment_id', 'record_id']].merge(observations[columns], on='record_id', how='left', validate='one_to_one')
    if values.isna().any().any() or values['segment_id'].isna().any():
        raise ValueError('训练片段无法与最终观测完整对齐')
    sequences = {str(segment_id): frame.sort_values('time_ns', kind='stable').reset_index(drop=True)
                 for segment_id, frame in values.groupby('segment_id', sort=False, observed=True)}
    metadata = read_table(mapping_data, 'segments', columns=['segment_id', 'flight_id'],
                          dtype={'segment_id': 'string', 'flight_id': 'string'})
    return sequences, metadata


def _load_sequences(segment_manifest: Path, observation_manifest: Path | None = None, *, split: str | None = None,
                    threads: int = 1) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """以干净阶段边界读取注入后的变长序列；未给注入产物时回退到 segment 自身。"""
    data = observation_manifest.parent / 'data' if observation_manifest is not None else segment_manifest.parent / 'data'
    mapping_data = data if (data / 'point_segment_map.parquet').is_file() else segment_manifest.parent / 'data'
    if table_path(mapping_data, 'point_segment_map').is_file():
        return _load_sequences_from_data(data, mapping_data)
    metadata = read_table(data, 'segments')
    if split is not None:
        metadata = metadata.loc[metadata.split.eq(split)]
    if observation_manifest is None:
        split_manifest = read_upstream(segment_manifest, 'split', expected_module='segment')
        data = read_upstream(split_manifest, 'preprocess').parent / 'data'
    return read_segment_sequences(table_path(data, 'observations'), metadata, threads, 40), metadata[['segment_id', 'flight_id']]


def _stats(reference_ids: list[str], sequences: dict[str, pd.DataFrame]) -> dict:
    """仅由该专家正常参考的有效观测拟合输入统计量。"""
    values = pd.concat([sequences[item] for item in reference_ids], ignore_index=True)
    names = ['longitude_deg', 'latitude_deg', 'geometric_altitude_m', 'barometric_altitude_m', 'speed_mps']
    mean = values[names].mean().to_numpy(dtype=np.float32)
    std = values[names].std(ddof=0).to_numpy(dtype=np.float32)
    std[std == 0] = 1.0
    return {'names': names, 'mean': mean.tolist(), 'std': std.tolist(),
            'time_encoding': 'relative_ns_v1', 'altitude_input_policy': ALTITUDE_INPUT_POLICY}


def _tensor(frame: pd.DataFrame, stats: dict[str, list[float]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """保留检测调用的单片段接口，与训练共用同一特征转换和 mask 规则。"""
    return collate_frames([frame], stats, device)


def _encode(model: ExpertModel, frame: pd.DataFrame, stats: dict[str, list[float]], device: torch.device) -> torch.Tensor:
    space, kinematic, times, mask = _tensor(frame, stats, device)
    return model.encode(space, kinematic, times, mask)


def _select_references(references: pd.DataFrame, flight_id: str, limit: int, seed: int, exclude_source: bool) -> list[str]:
    candidates = references if not exclude_source else references.loc[~references['flight_id'].eq(flight_id)]
    if candidates.empty:
        raise ValueError('同源排除后没有正常参考，group 产物或参考数量约束不一致')
    ids = candidates['segment_id'].astype(str).tolist()
    if len(ids) <= limit:
        return ids
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.asarray(ids, dtype=object), size=limit, replace=False).tolist())


def _devices(gpus: str) -> list[torch.device]:
    """显式选择设备；GPU初始化失败不能伪装成正常CPU实验。"""
    if gpus.strip().lower() == 'cpu':
        return [torch.device('cpu')]
    requested = [item.strip() for item in gpus.split(',') if item.strip()]
    if not requested or any(not item.isdigit() for item in requested):
        raise ValueError('--gpus 必须为非空 CUDA 设备号列表，例如 0,1,2,3')
    if torch.cuda.is_available():
        numbers = [int(item) for item in requested]
        if len(set(numbers)) != len(numbers):
            raise ValueError('--gpus 不能重复指定同一 CUDA 设备')
        if max(numbers) >= torch.cuda.device_count():
            raise RuntimeError(f'CUDA_DEVICE_UNAVAILABLE: 请求 CUDA:{max(numbers)}，但可用设备数为 {torch.cuda.device_count()}；终止运行')
        return [torch.device(f'cuda:{number}') for number in numbers]
    raise RuntimeError('CUDA_DEVICE_UNAVAILABLE: 已指定GPU，但CUDA初始化失败或不可用；禁止自动回退CPU')


def _seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256('|'.join(str(part) for part in parts).encode()).digest()[:8], 'big')


def _loss_function(targets: pd.DataFrame, device: torch.device) -> tuple[nn.Module, float]:
    """按专家训练目标自动平衡逐片段 BCE；两类齐全时异常类获得负正样本数比重。"""
    positives = int(targets['segment_label'].sum())
    negatives = int(len(targets) - positives)
    weight = float(negatives / positives) if positives and negatives else 1.0
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32, device=device)), weight


def _train_expert(group_id: str, expert_index: int, assignments: pd.DataFrame, validation: pd.DataFrame, references: pd.DataFrame,
                  sequences: dict[str, pd.DataFrame], args: argparse.Namespace, root_seed: int, output: Path,
                  logger: object, device: torch.device) -> dict[str, object]:
    """按长度组微批训练独立专家，每个目标在批内仍有自己的参考集合与记忆。"""
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    validate_precision(args.precision, device)
    progress = ProgressReporter(logger, group_id, device, args.epochs)
    progress.update(force=True, state='initializing')
    train = assignments.loc[assignments['group_id'].eq(group_id)].copy()
    validate = validation.loc[validation['group_id'].eq(group_id)].copy()
    refs = references.loc[references['group_id'].eq(group_id)].copy()
    reference_ids = refs['segment_id'].astype(str).tolist()
    stats = _stats(reference_ids, sequences)
    model = ExpertModel(args.d_model, args.branch_layers, args.branch_heads, args.group_layers, args.group_heads,
                        args.pool_heads, args.memory_slots, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=args.precision == 'fp16')
    logger.info('专家 %s 计算精度=%s；AMP=%s；梯度缩放=%s；参数与检查点保留FP32；device=%s',
                group_id, args.precision, args.precision != 'fp32', scaler.is_enabled(), device)
    loss_fn, positive_weight = _loss_function(train, device)
    positives = int(train['segment_label'].sum())
    logger.info('专家 %s 训练标签：normal=%d；abnormal=%d；BCE pos_weight=%.6f',
                group_id, len(train) - positives, positives, positive_weight)
    if positives == 0 or positives == len(train):
        logger.warning('专家 %s 当前没有同时覆盖正常与异常训练片段；保留该专家但其 BCE 无法学习双类边界', group_id)
    best_loss, stale, history, best_state = float('inf'), 0, [], None
    checkpoint_selection = 'validation_loss' if not validate.empty else 'training_loss_no_validation'
    if validate.empty:
        logger.warning('专家 %s 没有验证目标；保留冻结组，按训练损失选择检查点，不能用于该组内早停评估', group_id)
    exclude_source = args.ablation != 'no-source-exclusion'
    for epoch in range(args.epochs):
        epoch_started = StageTimer(device)
        progress.update(force=True, state='training', epoch=epoch + 1, completed=0, total=len(train))
        model.train(); running = 0.0; completed = 0; micro_batches = 0; padded = 0; valid = 0
        with epoch_started.stage('train_batch_plan'):
            batches = length_batches(train, sequences, args.micro_batch_size, _seed(root_seed, group_id, epoch))
        for window in accumulation_windows(batches, args.batch_size):
            window_size = sum(len(batch) for batch in window)
            with epoch_started.stage('optimizer_zero_grad', gpu=True):
                optimizer.zero_grad(set_to_none=True)
            for batch in window:
                with epoch_started.stage('train_prepare'):
                    selections = [_select_references(refs, str(row.flight_id), args.ref_limit,
                                  _seed(root_seed, epoch, row.segment_id), exclude_source) for row in batch.itertuples(index=False)]
                    frames = [sequences[str(item)] for item in batch['segment_id']]
                    labels = torch.tensor(batch['segment_label'].to_numpy(dtype=np.float32), device=device)
                with epoch_started.stage('train_reference_memory', gpu=True):
                    with precision_context(args.precision, device):
                        memory = reference_memories(model, selections, sequences, stats, device, args.micro_batch_size)
                with epoch_started.stage('train_target_forward_and_loss', gpu=True):
                    with precision_context(args.precision, device):
                        target_q = model.encode(*collate_frames(frames, stats, device))
                        loss = loss_fn(model.logits(target_q, memory).float(), labels)
                with epoch_started.stage('train_backward', gpu=True):
                    scaler.scale(loss * (len(batch) / window_size)).backward()
                running += float(loss.detach()) * len(batch)
                completed += len(batch); micro_batches += 1
                valid += sum(len(frame) for frame in frames)
                padded += len(frames) * max(len(frame) for frame in frames)
                progress.update(completed=completed, train_loss=running / completed,
                                micro_batch_size=len(batch), effective_batch_size=window_size)
            with epoch_started.stage('optimizer_step', gpu=True):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < previous_scale:
                logger.warning('专家 %s epoch=%d FP16梯度非有限，跳过本次更新并降低scale：%g→%g',
                               group_id, epoch + 1, previous_scale, scaler.get_scale())
        logger.debug('专家 %s epoch=%d；微批数=%d；有效目标=%d；目标有效点=%d；填充后点=%d；padding比例=%.4f',
                     group_id, epoch + 1, micro_batches, completed, valid, padded, 1 - valid / padded)
        train_loss = running / completed
        progress.update(force=True, state='validating', completed=0, total=len(validate), train_loss=train_loss)
        validation_loss, validation_timing = _validation_loss(model, validate, refs, sequences, stats, args, root_seed,
                                                              device, loss_fn, progress)
        progress.update(force=True, completed=len(validate), validation_loss=validation_loss)
        checkpoint_loss = validation_loss if checkpoint_selection == 'validation_loss' else train_loss
        history.append({'epoch': epoch + 1, 'train_loss': train_loss, 'validation_loss': validation_loss,
                        'checkpoint_loss': checkpoint_loss, 'checkpoint_selection': checkpoint_selection})
        logger.debug('专家 %s epoch=%d；train_loss=%.6f；validation_loss=%s；checkpoint_loss=%.6f；device=%s',
                     group_id, epoch + 1, train_loss,
                     f'{validation_loss:.6f}' if np.isfinite(validation_loss) else 'NA', checkpoint_loss, device)
        training_timing = epoch_started.summary_seconds()
        logger.debug('专家 %s epoch=%d 阶段耗时；训练=%s；训练慢项=%s；验证=%s；验证慢项=%s', group_id, epoch + 1,
                     format_timing(training_timing), dominant_timing(training_timing),
                     format_timing(validation_timing), dominant_timing(validation_timing))
        if checkpoint_loss < best_loss - args.min_delta:
            best_loss, stale = checkpoint_loss, 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError('专家训练未产生有效检查点')
    model.load_state_dict(best_state); model.eval()
    progress.update(force=True, state='saving', best_loss=best_loss)
    saving_timing = StageTimer(device)
    with saving_timing.stage('final_reference_memory', gpu=True):
        with torch.no_grad(), precision_context(args.precision, device):
            final_ids = reference_ids[:args.ref_limit]
            reference_q = encode_frames(model, [sequences[item] for item in final_ids], stats, device, args.micro_batch_size)
            final_memory = model.memory(reference_q).float().cpu().numpy()
    output.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': best_state, 'architecture': _architecture(args), 'precision': args.precision}, output / 'best.pt')
    np.save(output / 'memory.npy', final_memory)
    write_json(output / 'stats.json', stats); write_json(output / 'reference_ids.json', {'reference_ids': final_ids})
    write_table(pd.DataFrame(history), output, 'history')
    progress.update(force=True, state='completed', early_stopped=len(history) < args.epochs)
    logger.debug('专家 %s 保存阶段耗时；%s', group_id, format_timing(saving_timing.summary_seconds()))
    logger.info('专家 %s 完成：device=%s；targets=%d；validation=%d；checkpoint_selection=%s；best_loss=%.6f',
                group_id, device, len(train), len(validate), checkpoint_selection, best_loss)
    return {'group_id': group_id, 'expert_id': expert_index, 'targets': int(len(train)), 'validation_targets': int(len(validate)),
            'normal_targets': int(len(train) - positives), 'abnormal_targets': positives, 'positive_weight': positive_weight,
            'best_checkpoint_loss': best_loss, 'checkpoint_selection': checkpoint_selection,
            'device': str(device), 'precision': args.precision, 'epochs': len(history)}


def _validation_loss(model: ExpertModel, validation: pd.DataFrame, references: pd.DataFrame, sequences: dict[str, pd.DataFrame],
                     stats: dict[str, list[float]], args: argparse.Namespace, root_seed: int, device: torch.device, loss_fn: nn.Module,
                     progress: ProgressReporter | None = None) -> tuple[float, dict[str, tuple[float, float | None]]]:
    if validation.empty:
        return float('inf'), {}
    model.eval(); total_loss = 0.0; completed = 0
    timing = StageTimer(device)
    with timing.stage('validation_reference_memory', gpu=True):
        with torch.no_grad(), precision_context(args.precision, device):
            full_ids = references['segment_id'].astype(str).tolist()[:args.ref_limit]
            memory = model.memory(encode_frames(model, [sequences[item] for item in full_ids], stats, device, args.micro_batch_size))
    with torch.no_grad(), precision_context(args.precision, device):
        for batch in length_batches(validation, sequences, args.micro_batch_size):
            with timing.stage('validation_prepare'):
                frames = [sequences[str(item)] for item in batch['segment_id']]
                labels = torch.tensor(batch['segment_label'].to_numpy(dtype=np.float32), device=device)
            with timing.stage('validation_target_forward_and_loss', gpu=True):
                target_q = model.encode(*collate_frames(frames, stats, device))
                loss = loss_fn(model.logits(target_q, memory).float(), labels)
            total_loss += float(loss) * len(batch)
            completed += len(batch)
            if progress is not None:
                progress.update(completed=completed)
    model.train()
    return total_loss / completed, timing.summary_seconds()


def _architecture(args: argparse.Namespace) -> dict[str, object]:
    return {name: getattr(args, name) for name in ('d_model', 'branch_layers', 'branch_heads', 'group_layers', 'group_heads', 'pool_heads', 'memory_slots', 'dropout')}


def _with_injected_labels(assignments: pd.DataFrame, injected_segments: pd.DataFrame) -> pd.DataFrame:
    """将冻结的 clean routing 与 inject 后逐点 OR 得到的片段标签按 stable segment_id 合并。"""
    labels = injected_segments[['segment_id', 'segment_label']].copy()
    labels['segment_id'] = labels['segment_id'].astype(str)
    if labels['segment_id'].duplicated().any():
        raise ValueError('inject 片段标签存在重复 segment_id')
    merged = assignments.drop(columns=['segment_label']).merge(labels, on='segment_id', how='inner', validate='one_to_one')
    if len(merged) != len(assignments) or merged['segment_label'].isna().any():
        raise ValueError('冻结路由无法完整匹配 inject 后片段标签')
    return merged.loc[:, list(assignments.columns)]


def _expert_tasks(groups: pd.DataFrame, assignments: pd.DataFrame, segments: pd.DataFrame,
                  args: argparse.Namespace, logger: logging.Logger) -> list[tuple[str, int]]:
    """为整段 Decoder 优先排入预计计算量大的专家。"""
    if args.method != SEGMENT_DECODER:
        costs = assignments.groupby('group_id').size().to_dict()
    else:
        eligible = segments.points.ge(2)
        if not (args.classification_weight > 0 or args.point_loss_weight > 0):
            eligible &= segments.precheck_segment.eq(0)
        rows = assignments[['group_id', 'segment_id']].merge(
            segments.loc[eligible, ['segment_id', 'points']], on='segment_id', validate='one_to_one',
        )
        tokens = (rows.points + args.patch_size - 1) // args.patch_size
        # 注意力计算量随 token 数平方增长，投影和前馈成本随长度线性增长。
        rows['cost'] = tokens * (tokens + 2 * args.d_model)
        by_group = rows.groupby('group_id', observed=True)
        costs = by_group.cost.sum().to_dict()
        for group_id in sorted(costs, key=costs.get, reverse=True):
            lengths = by_group.get_group(group_id).points
            p50, p95 = lengths.quantile([.5, .95])
            logger.info('专家排队统计：组=%s；片段=%d；点数=%d；片段长度 P50=%.0f P95=%.0f max=%d；成本=%d',
                        group_id, len(lengths), int(lengths.sum()), p50, p95, int(lengths.max()), costs[group_id])
    ordered = sorted(groups.itertuples(index=False), key=lambda row: (-costs.get(row.group_id, 0), row.expert_id))
    return [(str(row.group_id), int(row.expert_id)) for row in ordered]


def _prepared_cache_prefix(context: RunContext) -> Path:
    """发布目录为 cafad/<分支>，本地工作树用其自身的数据目录。"""
    project = context.project_root
    deployed = (project / '.cafad-release.json').is_file()
    root = project.parent if deployed else project
    branch = project.name
    log_path = getattr(context.logger, 'project_log_path', None)
    stem = log_path.stem if log_path is not None else (
        f'{context.run_timestamp}#{context.dataset_id}#{context.module_name}#{context.run_id}_{context.seed}'
    )
    return root / 'data' / 'tmp' / branch / stem


def validate_options(args: argparse.Namespace) -> None:
    """整组训练与独立专家共用参数校验。"""
    if args.component_ablation != 'none' and (args.method != SEGMENT_DECODER or not args.window_classifier):
        raise ValueError('组件消融要求 Dual 整段模型和窗口分类头')
    if args.ablation not in ('none', 'no-source-exclusion') and (
            not args.window_classifier or not args.overlap_points or args.window_fusion):
        raise ValueError('窗口变体要求 --window-classifier、--overlap-points，并关闭 --window-fusion')
    if args.flight_fusion == 'oof' and (args.ablation not in ('mixer-gate', 'mixer-gate-raw')
                                       or args.screen_artifact_policy != 'keep' or args.pair_weight != 0):
        raise ValueError('同源五折需要门控专家、--screen-artifact-policy keep 和 --pair-weight 0')
    if (args.bidirectional_points or args.bidirectional_height_bands) and (
            args.method != SEGMENT_DECODER or args.point_architecture != 'parallel' or not args.point_loss_weight):
        raise ValueError('双向判别需要 segment-decoder、parallel 和正的逐点损失权重')
    if args.v2_width < 8 or args.v2_width % 8 or args.v2_stride < 1 or args.v2_width % args.v2_stride:
        raise ValueError('窗口必须为8的正倍数，步长必须为正且整除窗口')
    if (args.v2_width, args.v2_stride) != (16, 8) and (not args.overlap_points or args.window_fusion):
        raise ValueError('自定义窗口仅用于 V2')
    if args.window_fusion and not args.overlap_points:
        raise ValueError('--window-fusion 要求 --overlap-points')
    if args.overlap_points and not args.window_classifier:
        raise ValueError('--overlap-points 要求 --window-classifier')
    if args.window_classifier and (not args.segment_evidence or args.patch_size not in (2,4,8,16,32)):
        raise ValueError('--window-classifier 要求 --segment-evidence 和 --patch-size 2,4,8,16,32')
    if args.segment_evidence and (args.method != SEGMENT_DECODER or args.point_architecture != 'parallel'
                                  or not args.classification_weight or not args.point_loss_weight
                                  or args.spike_loss_weight or args.normal_rank_weight):
        raise ValueError('片段证据实验需要 parallel 逐点分类与分类头，关闭单点头及正常排序')
    if not np.isfinite(args.normal_rank_weight) or args.normal_rank_weight < 0:
        raise ValueError('--normal-rank-weight 必须为有限非负数')
    if args.normal_rank_weight and (args.method != SEGMENT_DECODER or args.point_architecture != 'parallel'
                                    or not args.point_loss_weight or args.spike_loss_weight):
        raise ValueError('正常航班排序需要六路并行逐点训练且关闭独立单点头')
    if not np.isfinite(args.focal_gamma) or args.focal_gamma < 0:
        raise ValueError('--focal-gamma 必须是有限非负数')
    if args.focal_gamma > 0 and (args.method != SEGMENT_DECODER or args.point_loss_weight == 0):
        raise ValueError('--focal-gamma 需要整段 Decoder 的逐点训练')
    if args.adaptive_first_batch < 0 or (args.adaptive_first_batch and args.method != SEGMENT_DECODER):
        raise ValueError('--adaptive-first-batch 必须非负且仅支持整段 Decoder')
    if min(args.duckdb_memory_gb, args.micro_batch_size, args.d_model, args.branch_layers, args.branch_heads,
           args.batch_size, args.epochs) < 1:
        raise ValueError('内存、批量、网络宽度、层数、头数与 epoch 必须为正')
    if args.method == SEGMENT_MEMORY and min(args.group_layers, args.group_heads, args.pool_heads,
                                           args.memory_slots, args.ref_limit, args.patience) < 1:
        raise ValueError('组层数、组头数、池化头数、记忆槽位、参考上限与耐心值必须为正')
    if not 0 <= args.dropout < 1 or args.learning_rate <= 0 or args.weight_decay < 0 or args.grad_clip <= 0:
        raise ValueError('训练优化器参数无效')
    if args.method == SEGMENT_DECODER:
        if args.patch_size < 1:
            raise ValueError('--patch-size 必须为正')
        if args.d_model % 2 or args.d_model % args.branch_heads:
            raise ValueError('整段 Decoder 的 d-model 必须为偶数且可被 branch-heads 整除')
        weights = (args.pair_weight, args.pair_margin, args.classification_weight, args.point_loss_weight,
                   args.spike_loss_weight, args.hard_negative_weight)
        if not np.isfinite(weights).all() or min(weights) < 0:
            raise ValueError('配对权重、间距与分类权重必须为有限非负数')
        if args.spike_loss_weight > 0 and args.point_loss_weight == 0:
            raise ValueError('--spike-loss-weight 需要启用 --point-loss-weight')
        if args.hard_negative_weight > 0 and args.spike_loss_weight == 0:
            raise ValueError('--hard-negative-weight 需要启用 --spike-loss-weight')
    elif args.spike_loss_weight != 0 or args.hard_negative_weight != 0:
        raise ValueError('单点头与难负例排序只用于 segment-decoder')


def prepare_tasks(project_root: Path, logger: logging.Logger, args: argparse.Namespace
                  ) -> tuple[list[tuple[str, int]], list[torch.device], Path, Path, Path, int]:
    """固定上游、专家编号和双向分配，窗口扫描只读取一次分配表。"""
    validate_options(args)
    inject_manifest = (project_root / args.input).resolve()
    read_manifest(inject_manifest, expected_module='inject')
    if args.method == SEGMENT_DECODER and not (inject_manifest.parent / 'data' / 'experts').is_dir():
        raise ValueError('整段 Decoder 需要新版 inject 的独立专家 Parquet 和实际修改点账本')
    group_manifest = read_upstream(inject_manifest, 'group', expected_module='inject')
    segment_manifest = read_upstream(group_manifest, 'segment', expected_module='group')
    logger.info('模型高度输入策略：policy=%s',
                        args.altitude_input_policy if args.method == SEGMENT_DECODER else ALTITUDE_INPUT_POLICY)
    group_data = group_manifest.parent / 'data'
    groups = read_table(group_data, 'groups', dtype={'group_id': 'string'})
    # 以训练分组表为准，沿用两档划分时高空仍为 2 的编号。一个工作进程可先后训练不同高度的专家。
    bands = set(args.bidirectional_height_bands)
    if bands:
        missing = bands.difference(groups.height_band)
        if missing:
            raise ValueError(f'指定的双向高度档没有专家：{sorted(missing)}，分组表={group_manifest}')
    args.bidirectional_groups = tuple(str(g.group_id) for g in groups.itertuples(index=False)
                                      if args.bidirectional_points or (bands and g.height_band in bands))
    if args.method == SEGMENT_DECODER and args.point_architecture == 'parallel' and args.point_loss_weight:
        logger.info('逐点判别分配：全部双向=%s；指定高度档=%s；双向专家=%s；因果专家=%s',
                            args.bidirectional_points, sorted(bands), args.bidirectional_groups,
                            sorted(set(groups.group_id).difference(args.bidirectional_groups)))
    assignments = read_table(group_data, 'train_assignments', dtype={'group_id': 'string', 'segment_id': 'string', 'flight_id': 'string'})
    validation = read_table(group_data, 'validation_assignments', dtype={'group_id': 'string', 'segment_id': 'string', 'flight_id': 'string'})
    injected_segments = read_table(inject_manifest.parent / 'data', 'segments',
                                   dtype={'segment_id': 'string', 'flight_id': 'string'})
    assignments = _with_injected_labels(assignments, injected_segments)
    validation = _with_injected_labels(validation, injected_segments)
    if args.flight_fusion == 'oof':
        # 折外覆盖以训练分组为分母，先拒绝主干无法构造一步预测的片段。
        invalid = injected_segments.loc[injected_segments.segment_id.isin(assignments.segment_id)
                                         & ~injected_segments.points.ge(2).fillna(False), 'segment_id']
        if not invalid.empty:
            raise ValueError(f'五折训练含 {len(invalid)} 个不足两点的片段，示例={invalid.head().tolist()}')
    devices = [] if args.expert_shards else _devices(args.gpus)
    tasks = _expert_tasks(groups, assignments, injected_segments, args, logger)
    logger.info('核对训练任务：method=%s；groups=%d；训练目标=%d（异常=%d）；验证集片段=%d（异常=%d）；devices=%s；并发进程上限=%d',
                        args.method, len(groups), len(assignments), int(assignments['segment_label'].sum()), len(validation),
                        int(validation['segment_label'].sum()), ','.join(str(item) for item in devices), len(devices))
    if args.adaptive_first_batch:
        logger.info('整段动态组批：首轮长度升序，首批=%d；每批更新一次，本次忽略固定批和微批；'
                            '后续轮复用成员并打乱整批和批内顺序，显存不足只拆失败批', args.adaptive_first_batch)
    else:
        logger.info('长度组批：micro_batch_size=%d；每次更新目标数=%d；动态padding+mask；尾批按实际目标数归一化',
                            args.micro_batch_size, args.batch_size)
    if args.method == SEGMENT_DECODER:
        logger.info('整段 Decoder 输入：每个 patch %d 点；片段内无重叠分块；逐点预测', args.patch_size)
    return tasks, devices, group_manifest, segment_manifest, inject_manifest, int(validation['segment_label'].sum())


def shard_identity(args: argparse.Namespace, seed: int, manifests: tuple[Path, ...]) -> dict:
    """允许换卡续跑，阻止跨配置、上游或训练源码混用。"""
    # 第二层只读取第一层输出，不改变全量专家训练。折内权重不作为全量分片导入。
    options = {k: v for k, v in vars(args).items() if k not in {'gpus', 'expert_shards', 'input', 'flight_fusion'}}
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob('*.py')):
        digest.update(path.relative_to(Path(__file__).parent).as_posix().encode())
        digest.update(path.read_bytes())
    return {'seed': seed, 'options': json.loads(json.dumps(options, default=str)), 'train_sha256': digest.hexdigest(),
            'inputs': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in manifests}}


def _shard_model(group: str, fold: int | None) -> Path:
    """分片和正式产物共用相同的模型相对路径。"""
    if not group or group in ('.', '..') or Path(group).name != group:
        raise ValueError(f'非法专家分组目录：{group!r}')
    return Path('models') / group if fold is None else Path('oof') / f'fold{fold}' / group


def load_shard(directory: Path, task: tuple[str, int], identity: dict, *, fold: int | None = None) -> dict:
    """只接收完整训练且归属明确的专家。"""
    group, expert = task
    model = directory / _shard_model(group, fold)
    data = json.loads((directory / 'done.json').read_text('utf-8'))
    row = data['summary']
    if (data['identity'] != identity or (row['group_id'], row['expert_id']) != task
            or row.get('fold') != fold or (fold is None and 'fold' in row)
            or 'error' in row or row['epochs'] != identity['options']['epochs']):
        raise ValueError(f'专家归属、折号、训练轮数或配置不一致：{directory}')
    required = {'best.pt', 'stats.json', 'history.parquet'}
    if fold is not None:
        required.add('held.parquet')
    if not required.issubset(data['files']):
        raise ValueError(f'缺少必要的专家文件记录：{directory}')
    for name, digest in data['files'].items():
        if Path(name).name != name or hash_file(model / name) != digest:
            raise ValueError(f'专家文件校验失败：{directory}；文件={name}')
    return row


def _merge_shards(root: Path, output: Path, tasks: list[tuple[str, int]], identity: dict,
                  use_oof: bool, logger: logging.Logger) -> tuple[list[dict], bool]:
    """核对调度计划，导入全量和可选的全部折内分片，禁止缺折时临时补训。"""
    from .oof import FOLD_COUNT, task_name

    if json.loads((root / 'plan.json').read_text('utf-8')) != identity:
        raise ValueError(f'训练计划与合并参数不一致：{root}')
    plan = root / 'oof_plan.json'
    import_folds = plan.exists()
    variants: list[int | None] = [None]
    if import_folds:
        if not use_oof:
            raise ValueError(f'折内分片要求 --flight-fusion oof：{plan}')
        expected = {'identity': identity, 'folds_sha256': hash_file(table_path(root, 'folds'))}
        if json.loads(plan.read_text('utf-8')) != expected:
            raise ValueError(f'折内分片计划或折表摘要不一致：{plan}')
        # 两张表经同一读取接口恢复 dtype，以航班为键核对同源、标签和折号等全部列。
        staged = read_table(output, 'folds').set_index('flight_id', verify_integrity=True).sort_index()
        supplied = read_table(root, 'folds').set_index('flight_id', verify_integrity=True).sort_index()
        if not supplied.equals(staged):
            raise ValueError(f'折内分片的航班划分与正式重建结果不一致：{root}')
        variants.extend(range(FOLD_COUNT))

    summaries, progress = [], []
    updated_at = 0.
    for fold in variants:
        for task in tasks:
            relative = _shard_model(task[0], fold)
            directory = root / task_name(task[0], fold)
            summaries.append(load_shard(directory, task, identity, fold=fold))
            shutil.copytree(directory / relative, output / relative)
            snapshot = directory / 'training_progress.json'
            if fold is None or snapshot.exists():
                progress.extend(json.loads(snapshot.read_text('utf-8'))['experts'])
            updated_at = max(updated_at, (directory / 'done.json').stat().st_mtime)
    write_json(output / 'training_progress.json',
               {'schema_version': 1, 'updated_at': updated_at, 'experts': progress})
    logger.info('专家合并：来源=%s；全量=%d；折内=%d；待正式校验', root, len(tasks), len(summaries) - len(tasks))
    return summaries, import_folds


def run(context: RunContext, args: argparse.Namespace) -> ModuleResult:
    """读取直接 inject 输入，以冻结干净路由训练每个专家的正常／异常片段分类器。"""
    tasks, devices, group_manifest, segment_manifest, inject_manifest, abnormal_validation = prepare_tasks(
        context.project_root, context.logger, args)
    bands = set(args.bidirectional_height_bands)
    model_dir = context.staging_dir / 'models'
    folds = None
    oof_summary = None
    if args.flight_fusion == 'oof':
        from .oof import prepare_folds, finish_oof
        folds = prepare_folds(segment_manifest, group_manifest, context.staging_dir, context.logger)
    point_architecture = args.point_architecture if args.method == SEGMENT_DECODER and args.point_loss_weight > 0 else None
    summaries = []
    imported_folds = False
    if args.expert_shards:
        root = context.project_root / args.expert_shards
        identity = shard_identity(args, context.seed, (group_manifest, segment_manifest, inject_manifest))
        summaries, imported_folds = _merge_shards(root, context.staging_dir, tasks, identity,
                                                  folds is not None, context.logger)
    if not args.expert_shards or (folds is not None and not imported_folds):
        if args.expert_shards:
            devices = _devices(args.gpus)
        cache_prefix = _prepared_cache_prefix(context) if args.method == SEGMENT_DECODER else None
        from .parallel import train_pool
        summaries.extend(train_pool(tasks, devices, group_manifest, segment_manifest, inject_manifest,
                                    args, context.seed, model_dir, context.logger, context.workers, cache_prefix,
                                    folds=None if folds is None else folds.fold))
    failures = [item for item in summaries if 'error' in item]
    if folds is not None:
        if failures:
            raise RuntimeError(f'五折方案有 {len(failures)} 项专家任务失败，拒绝发布部分结果：{failures}')
        records = [item for item in summaries if 'fold' in item]
        summaries = [item for item in summaries if 'fold' not in item]
        if len(summaries) != len(tasks) or {item['group_id'] for item in summaries} != {g for g, _ in tasks}:
            raise ValueError('五折方案缺少全量专家或专家重复')
        oof_summary = finish_oof(context.staging_dir, folds, records, tasks, group_manifest, inject_manifest,
                                 context.seed, args.epochs, context.workers, context.logger)
    summaries = [item for item in summaries if 'error' not in item]
    if not summaries:
        raise RuntimeError(f'全部专家训练失败：{failures}')
    if failures:
        context.logger.warning('本轮仅发布成功专家：完成=%d；失败=%d；失败详情=%s',
                               len(summaries), len(failures), failures)
    summaries.sort(key=lambda item: int(item['expert_id']))
    write_table(pd.DataFrame(summaries), context.staging_dir, 'expert_summary')
    if args.expert_shards:
        write_json(root / 'publication.json', {'manifest': str(context.final_dir / 'manifest.json')})
    return ModuleResult(summary={'method': args.method, 'input_manifest': str(inject_manifest), 'group_manifest': str(group_manifest), 'segment_manifest': str(segment_manifest),
                                 'experts': len(summaries), 'failed_experts': failures, 'targets': sum(item['targets'] for item in summaries),
                                 'validation_targets': sum(item['validation_targets'] for item in summaries),
                                 'abnormal_targets': sum(item['abnormal_targets'] for item in summaries),
                                 'abnormal_validation_targets': (0 if args.method == SEGMENT_DECODER
                                                                 else abnormal_validation),
                                 'ablation': args.ablation, 'component_ablation': args.component_ablation,
                                 'precision': args.precision,
                                 'flight_fusion': args.flight_fusion, 'oof': oof_summary,
                                 'patch_size': args.patch_size if args.method == SEGMENT_DECODER else None,
                                 'classification_weight': args.classification_weight if args.method == SEGMENT_DECODER else None,
                                 'point_loss_weight': args.point_loss_weight if args.method == SEGMENT_DECODER else None,
                                 'normal_rank_weight': args.normal_rank_weight,
                                 'segment_evidence': args.segment_evidence, 'window_classifier': args.window_classifier,
                                 'v2_width': args.v2_width, 'v2_stride': args.v2_stride,
                                 'overlap_points': args.overlap_points, 'window_fusion': args.window_fusion,
                                 'bidirectional_points': args.bidirectional_points if not bands else None,
                                 'bidirectional_height_bands': sorted(bands),
                                 'bidirectional_groups': [s['group_id'] for s in summaries if s.get('bidirectional_points')],
                                 'focal_gamma': args.focal_gamma if args.method == SEGMENT_DECODER else None,
                                 'altitude_input_policy': args.altitude_input_policy if args.method == SEGMENT_DECODER else ALTITUDE_INPUT_POLICY,
                                 'point_architecture': point_architecture,
                                 'point_branches': list(POINT_BRANCH_NAMES) if point_architecture == 'parallel' else None,
                                 'point_kinematics': args.method == SEGMENT_DECODER and args.point_loss_weight > 0,
                                 'spike_loss_weight': args.spike_loss_weight if args.method == SEGMENT_DECODER else None,
                                 'hard_negative_weight': args.hard_negative_weight if args.method == SEGMENT_DECODER else None,
                                 'screen_artifact_policy': args.screen_artifact_policy if args.method == SEGMENT_DECODER else None,
                                 'screen_artifact_only_targets': sum(item.get('screen_artifact_only_targets', 0)
                                                                     for item in summaries),
                                 'adaptive_first_batch': args.adaptive_first_batch,
                                 'micro_batch_size': None if args.adaptive_first_batch else args.micro_batch_size,
                                 'batch_size': None if args.adaptive_first_batch else args.batch_size,
                                 'batching': ('ascending-probe-shuffled-updates' if args.adaptive_first_batch
                                              else 'length-sorted-shuffled-microbatches')}, dependencies=(inject_manifest,))


def validate_outputs(context: RunContext, args: argparse.Namespace, result: ModuleResult) -> ValidationReport:
    """检查每个有效组都有可重新加载的权重、统计量、参考 ID 和固定记忆。"""
    summary = read_table(context.staging_dir, 'expert_summary', dtype={'group_id': 'string'})
    if summary.empty or summary['group_id'].duplicated().any():
        raise ValueError('训练没有为每个有效组产出唯一专家摘要')
    decoder = args.method == SEGMENT_DECODER
    if args.flight_fusion == 'oof':
        from .flight_context import FOLD_COUNT, score_context
        path = context.staging_dir / 'flight_context.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        audit = read_table(context.staging_dir, 'oof_audit')
        scores = read_table(context.staging_dir, 'oof_scores')
        if (state['groups'] != sorted(summary.group_id.tolist()) or hash_file(path) != result.summary['oof']['sha256']
                or len(audit) != FOLD_COUNT * len(summary) or audit.held_targets.sum() != summary.targets.sum()
                or len(scores) != summary.targets.sum() or not scores.segment_id.is_unique):
            raise ValueError('航班上下文权重、折内专家记录或折外片段覆盖不完整')
        score_context(scores, state)
    for group_id in summary['group_id'].astype(str):
        directory = context.staging_dir / 'models' / group_id
        required = [directory / name for name in ('best.pt', 'stats.json', 'history.parquet')]
        if args.adaptive_first_batch:
            required.append(directory / 'batch_plan.json')
        if not decoder:
            required.extend(directory / name for name in ('memory.npy', 'reference_ids.json'))
        if not all(item.is_file() for item in required):
            raise ValueError(f'专家 {group_id} 缺少权重、记忆或配置')
        checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, dict) or 'state_dict' not in checkpoint:
            raise ValueError(f'专家 {group_id} 检查点无法安全读取')
        if decoder:
            model = SegmentDecoder(**checkpoint['architecture'])
            model.load_state_dict(checkpoint['state_dict'])
            stats = json.loads((directory / 'stats.json').read_text(encoding='utf-8'))
            scales = np.asarray(stats['step_scale'])
            if (checkpoint.get('method') != SEGMENT_DECODER or model.patch_size != args.patch_size
                    or model.window_variant != args.ablation
                    or model.parallel_points.dual_ablation != args.component_ablation
                    or model.segment_evidence != args.segment_evidence
                    or model.window_classifier != args.window_classifier
                    or (model.v2_width, model.v2_stride) != (args.v2_width, args.v2_stride)
                    or model.overlap_points != args.overlap_points
                    or model.window_fusion != args.window_fusion
                    or (model.parallel_points is not None
                        and model.parallel_points.bidirectional != (group_id in args.bidirectional_groups))
                    or model.classifier != (args.classification_weight > 0)
                    or model.point_classifier != (args.point_loss_weight > 0)
                    or (model.parallel_points is not None) != (args.point_loss_weight > 0 and args.point_architecture == 'parallel')
                    or model.point_kinematics != model.point_classifier
                    or model.spike_classifier != (args.spike_loss_weight > 0)
                    or scales.shape != (7,)
                    or not np.isfinite(scales).all() or (scales <= 0).any()
                    or any(not torch.isfinite(value).all() for value in model.parameters())):
                raise ValueError(f'专家 {group_id} 的 Decoder 权重、patch 大小或残差尺度无效')
            if model.point_kinematics:
                expected_geometry = point_geometry(stats['mean'], stats['std'])
                if not torch.isfinite(expected_geometry).all() or not torch.equal(model.point_geometry, expected_geometry):
                    raise ValueError(f'专家 {group_id} 的逐点运动学参数与训练归一化统计量不一致')
            if model.parallel_points is not None and model.parallel_points.fusion is not None:
                fusion = model.parallel_points.fusion
                config = json.loads((directory / 'fusion.json').read_text(encoding='utf-8'))
                if (not torch.isfinite(fusion.center).all() or not torch.isfinite(fusion.variance).all()
                        or (fusion.variance < 0.).any() or config != fusion.configuration()):
                    raise ValueError(f'专家 {group_id} 的冻结融合参数无效或与检查点不一致')
        else:
            memory = np.load(directory / 'memory.npy', allow_pickle=False)
            if memory.shape != (args.memory_slots, 2 * args.d_model) or not np.isfinite(memory).all():
                raise ValueError(f'专家 {group_id} 最终记忆形状或数值无效')
    artifact_check = 'step_scales_valid' if decoder else 'fixed_memories_valid'
    return ValidationReport(checks={'experts': int(len(summary)), 'models_reloadable': True, artifact_check: True})
