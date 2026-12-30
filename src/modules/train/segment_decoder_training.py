"""segment_decoder_training.py | 2026-11-29 | 完整片段的鲁棒预测与注入配对训练 | Codex。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
import logging
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.nn import functional as F

from src.app.artifacts import write_json
from src.app.tables import write_table
from src.utils.precision import precision_context
from .batching import AscendingBatchPlan, accumulation_windows, length_batches, raw_zero_altitudes
from .density_diagnostics import DensityDiagnostics, focal_terms
from .mixer import JOINT, VARIANT, CHANNELS
from .point_kinematics import POINT_KINEMATIC_WIDTH, point_geometry
from .prepared_sequences import PreparedSequences, original_changes, restored_frame
from .progress import ProgressReporter
from .segment_decoder import SEGMENT_DECODER, SegmentDecoder, decoder_inputs, point_evidence
from .segment_point_branches import POINT_BRANCH_NAMES
from .spike_training import SpikeTraining
from .timing import StageTimer, dominant_timing, format_timing


CUDA_TIMING_UPDATE_INTERVAL = 8


def fit_step_scale(frames: list[pd.DataFrame], stats: dict[str, object]) -> list[float]:
    """以正常训练片段的相邻增量估计七个通道的残差尺度。"""
    sum_squares = np.zeros(7)
    count = 0
    for frame in frames:
        numeric = frame[stats['names']].to_numpy(dtype=np.float64) / np.asarray(stats['std'])
        heading = np.deg2rad(frame.heading_deg.to_numpy(dtype=np.float64))
        transformed = np.column_stack((numeric, np.sin(heading), np.cos(heading)))
        steps = np.diff(transformed, axis=0)
        sum_squares += np.square(steps).sum(axis=0)
        count += len(steps)
    if not count or not np.isfinite(sum_squares).all():
        raise ValueError('整段 Decoder 的正常训练参考缺少有限的相邻观测增量')
    return np.maximum(np.sqrt(sum_squares / count), 1e-4).tolist()


def _point_bce(logits: Tensor, valid: Tensor, changed: Tensor | None = None, *, gamma: float = 0.) -> Tensor:
    """逐片段对有效正负点分别平均；两类都出现时各占一半权重。"""
    normal = valid if changed is None else valid & ~changed
    normal_count = normal.sum(dim=1)
    negative = focal_terms(F.softplus(logits), gamma).masked_fill(~normal, 0.).sum(dim=1) / normal_count.clamp_min(1)
    if changed is None:
        return negative.sum()
    abnormal = valid & changed
    abnormal_count = abnormal.sum(dim=1)
    positive = focal_terms(F.softplus(-logits), gamma).masked_fill(~abnormal, 0.).sum(dim=1) / abnormal_count.clamp_min(1)
    return ((negative + positive) / (1 + ((normal_count > 0) & (abnormal_count > 0)))).sum()


def _point_supervision(model: SegmentDecoder, frames: list[pd.DataFrame],
                       inputs: tuple[Tensor, Tensor, Tensor], forecast: tuple[Tensor, Tensor], *,
                       ids: list[str], prepared: PreparedSequences | None,
                       zero_altitudes: Tensor, gamma: float, diagnostics: DensityDiagnostics | None,
                       timing: StageTimer,
                       changed: Tensor | None = None, clean: Tensor | None = None,
                       density_scores: Tensor | None = None, positive_only: bool = False,
                       peaks: dict[str, Tensor] | None = None, evidence: list[Tensor | tuple] | None = None) -> Tensor:
    values, times, valid = inputs
    errors, hidden = forecast
    if clean is not None or peaks is not None or positive_only or evidence is None:
        raise ValueError('Only inherited point labels, no paired or ranking losses')
    physics = None
    if prepared is not None and not JOINT and model.parallel_points.dual_ablation != 'no-motion':
        physics = prepared.evidence(ids, values.device, timing=timing)[0]
    active = F.pad(valid, (1, 0), value=True)
    with timing.stage('Mixer forward and overlap reduction', gpu=True):
        first, second, context = model.mixer_scores(values, times, valid, errors, hidden, zero_altitudes,
                                           physics=physics, density_scores=density_scores)
        if JOINT:
            evidence.append(second)
            point_logits = first
        else:
            fusion = model.parallel_points.fusion
            if changed is None:
                trusted = active.new_tensor([bool(f.attrs.get('trusted_normal')) for f in frames])
                fusion.observe_normal(first.detach(), second & trusted[:, None, None])
            point_logits = fusion(first, second)
            # 门控的片段损失允许回传。窗口内的注意力池化仍停止逐点分数梯度。
            logits = point_logits if (model.window_grad or model.use_segment_gate) else point_logits.detach()
            evidence.append((logits, context) if model.use_mixer_hidden else logits)
    with timing.stage('point BCE', gpu=True):
        loss = _point_bce(point_logits, active, changed, gamma=gamma)
        if not JOINT:
            loss = loss + _point_bce(first[..., 0], active, changed, gamma=gamma)
        return loss


def _observed_inputs(frames: list[pd.DataFrame], stats: dict[str, object], device: torch.device, timing: StageTimer
                     ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    with timing.stage('即时观测组批与搬运'):
        values, times, valid = decoder_inputs(frames, stats, device)
        zeros = np.zeros(values.shape[:2], dtype=bool)
        for row, frame in enumerate(frames):
            zeros[row, :len(frame)] = raw_zero_altitudes(frame)
        return values, times, valid, torch.from_numpy(zeros).to(device)


def decoder_batch(model: SegmentDecoder, frames: list[pd.DataFrame], originals: pd.DataFrame,
                  stats: dict[str, object], step_scale: Tensor, device: torch.device,
                  pair_margin: float, ids: list[str], spike: SpikeTraining | None,
                  sampling_offset: float, prepared: PreparedSequences | None = None,
                  gamma: float = 0., diagnostics: DensityDiagnostics | None = None, timing: StageTimer | None = None,
                  normal_rank: bool = False
                  ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """合并初筛正例的有标签损失与正常和人工注入片段的原有损失。"""
    timing = timing if timing is not None else StageTimer(device, enabled=False)
    with timing.stage('样本与标签准备'):
        flagged_rows = [row for row, frame in enumerate(frames) if frame.attrs.get('precheck_segment')]
    if not flagged_rows:
        return _injected_decoder_losses(model, frames, originals, stats, step_scale, device,
                                        pair_margin, ids, spike, sampling_offset, prepared, gamma, diagnostics, timing)
    peaks = {} if normal_rank else None
    flagged = [frames[row] for row in flagged_rows]
    flagged_ids = [ids[row] for row in flagged_rows]
    values, times, valid, zeros = (prepared.inputs(flagged_ids, device, timing=timing) if prepared is not None
                                   else _observed_inputs(flagged, stats, device, timing))
    zero = values.new_zeros(())
    classification = zero
    evidence = [] if model.segment_evidence else None
    if model.classifier and evidence is None:
        with timing.stage('整段分类前向与损失', gpu=True):
            classification = F.softplus(-model.segment_logits(values, times, valid)).sum()
    point_loss = zero
    if model.point_classifier:
        with timing.stage('预测前向', gpu=True):
            errors, hidden = model.forecast_outputs(values, times, step_scale)
        with timing.stage('样本与标签准备'):
            mask = np.zeros(values.shape[:2], dtype=bool)
            for row, (key, frame) in enumerate(zip(flagged_ids, flagged, strict=True)):
                if prepared is None:
                    mask[row, :len(frame)] = (frame.precheck_label.eq(1) & ~frame.precheck_artifact).to_numpy()
                else:
                    mask[row, prepared.positives(key)] = True
        with timing.stage('标签搬运', gpu=True):
            positive = torch.from_numpy(mask).to(device)
        point_loss = _point_supervision(model, flagged, (values, times, valid), (errors, hidden),
                                        ids=flagged_ids, prepared=prepared,
                                        zero_altitudes=zeros, gamma=gamma, diagnostics=diagnostics, timing=timing,
                                        changed=positive, peaks=peaks, evidence=evidence, positive_only=not all(
                                            frame.attrs.get('observed_point_labels') for frame in flagged))
    if evidence is not None:
        if model.window_classifier:
            with timing.stage('滑窗分类前向与损失', gpu=True):
                if model.window_grad and not evidence[0].requires_grad:
                    raise RuntimeError('窗口分类未连接逐点计算图')
                classification = model.window_classification(values, times, valid, hidden, evidence[0], positive)
        else:
            with timing.stage('整段分类前向与损失', gpu=True):
                classification = F.softplus(-model.segment_logits(values, times, valid, evidence[0])).sum()
    ordinary = [(key, frame) for key, frame in zip(ids, frames, strict=True) if not frame.attrs.get('precheck_segment')]
    if not ordinary:
        return zero, zero, classification, point_loss, zero, zero, zero
    ordinary_ids, ordinary_frames = zip(*ordinary)
    prediction, pair, cls, point, spike_bce, ranking, matches = _injected_decoder_losses(
        model, list(ordinary_frames), originals, stats, step_scale, device, pair_margin, list(ordinary_ids),
        spike, sampling_offset, prepared, gamma, diagnostics, timing, peaks=peaks,
    )
    if peaks and 'positive' in peaks and 'negative' in peaks:
        with timing.stage('正常航班难负例排序', gpu=True):
            # 压缩条件密度的极端分数，防止少数正常峰值主导梯度。无有效正例的片段不参加排序。
            pos = peaks['positive'].float()
            neg = peaks['negative'].float().topk(min(3, peaks['negative'].numel())).values
            valid_pos = pos.ne(-torch.inf)
            delta = neg.asinh()[None, :] - pos.masked_fill(~valid_pos, 0.).asinh()[:, None]
            matches = valid_pos.sum() * neg.numel()
            ranking = F.relu(pair_margin + delta).masked_fill(~valid_pos[:, None], 0.).sum() / matches.clamp_min(1)
            return prediction, pair, classification + cls, point_loss + point, spike_bce, ranking, matches
    spike_fraction = len(ordinary) / len(frames)
    return prediction, pair, classification + cls, point_loss + point, spike_bce * spike_fraction, ranking * spike_fraction, matches


def _injected_decoder_losses(model: SegmentDecoder, frames: list[pd.DataFrame], originals: pd.DataFrame,
                             stats: dict[str, object], step_scale: Tensor, device: torch.device,
                             pair_margin: float, ids: list[str], spike: SpikeTraining | None,
                             sampling_offset: float, prepared: PreparedSequences | None,
                             gamma: float, diagnostics: DensityDiagnostics | None, timing: StageTimer,
                             peaks: dict[str, Tensor] | None = None
                             ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """以片段为损失权重单位，排序只比较账本实际改动且有历史的位置。"""
    if prepared is None:
        with timing.stage('注入前原值恢复'):
            changes = [original_changes(frame, originals) for frame in frames]
            positions = [changed for changed, _ in changes]
            clean = [restored_frame(frame, *change) for frame, change in zip(frames, changes, strict=True)]
        values, times, valid, zeros = _observed_inputs(clean, stats, device, timing)
    else:
        with timing.stage('样本与标签准备'):
            positions = [prepared.positives(key) for key in ids]
        values, times, valid, zeros = prepared.inputs(ids, device, original=True, timing=timing)
    with timing.stage('预测前向', gpu=True):
        errors, hidden = model.forecast_outputs(values, times, step_scale)
    with timing.stage('Huber 预测损失', gpu=True):
        robust = F.huber_loss(errors, torch.zeros_like(errors), reduction='none').mean(dim=-1)
        prediction_loss = ((robust * valid).sum(dim=1) / valid.sum(dim=1)).sum()
    classification = point_loss = errors.new_zeros(())
    if model.parallel_points is not None:
        with timing.stage('正常密度前向与损失', gpu=True):
            nll, sigma = model.parallel_points.density(errors, hidden, times, zeros)
            point_loss = (nll.masked_fill(~valid, 0.).sum(dim=1) / valid.sum(dim=1).clamp_min(1)).sum()
        if diagnostics is not None:
            with timing.stage('密度与正例诊断统计', gpu=True):
                diagnostics.scales(sigma, nll, times, valid)
    spike_losses = (classification, classification, classification)
    evidence = [] if model.segment_evidence else None
    if model.classifier and evidence is None:
        with timing.stage('整段分类前向与损失', gpu=True):
            logits = model.segment_logits(values, times, valid)
            classification = F.softplus(logits).sum()
    with timing.stage('样本与标签准备'):
        point_or_segment = model.classifier or model.point_classifier
        is_modified = [bool(changed.size and (point_or_segment or changed[-1] > 0)) for changed in positions]
        paired_rows = [index for index, modified in enumerate(is_modified) if modified]
    if model.point_classifier:
        normal_rows = [index for index, modified in enumerate(is_modified) if not modified]
        if normal_rows:
            # 无注入时直接传原批张量，避免高级索引复制整个微批。
            if not paired_rows:
                point_loss = point_loss + _point_supervision(
                    model, frames, (values, times, valid), (errors, hidden), ids=ids, prepared=prepared,
                    zero_altitudes=zeros, peaks=peaks, gamma=gamma, diagnostics=diagnostics, timing=timing,
                    evidence=evidence, density_scores=nll if model.parallel_points is not None else None)
            else:
                normal_frames = [frames[row] for row in normal_rows]
                # 运动学与漂移共用同一个组批长度。正常子批可能短于原微批。
                limit = max(map(len, normal_frames))
                hidden_limit = (limit - 1 + model.patch_size - 1) // model.patch_size
                point_loss = point_loss + _point_supervision(
                    model, normal_frames, (values[normal_rows, :limit], times[normal_rows, :limit], valid[normal_rows, :limit - 1]),
                    (errors[normal_rows, :limit - 1], hidden[normal_rows, :hidden_limit]),
                    ids=[ids[row] for row in normal_rows], prepared=prepared,
                    zero_altitudes=zeros[normal_rows, :limit], peaks=peaks, gamma=gamma, diagnostics=diagnostics, timing=timing,
                )
    if evidence is not None:
        if paired_rows:
            raise ValueError('整段证据训练不支持人工注入配对')
        if model.window_classifier:
            with timing.stage('滑窗分类前向与损失', gpu=True):
                classification = model.window_classification(values, times, valid, hidden, evidence[0])
        else:
            with timing.stage('整段分类前向与损失', gpu=True):
                classification = F.softplus(model.segment_logits(values, times, valid, evidence[0])).sum()
    if not paired_rows:
        if spike is not None:
            with timing.stage('单点与难负例损失', gpu=True):
                spike_losses = spike.losses(model, ids, list(map(len, frames)), (values, times), (values, times),
                                            paired_rows, sampling_offset)
        return prediction_loss, errors.new_zeros(()), classification, point_loss, *spike_losses
    modified_ids = [ids[row] for row in paired_rows]
    modified_frames = [frames[row] for row in paired_rows]
    modified, modified_times, modified_valid, modified_zeros = (
        prepared.inputs(modified_ids, device, timing=timing) if prepared is not None
        else _observed_inputs(modified_frames, stats, device, timing))
    if model.classifier:
        with timing.stage('整段分类前向与损失', gpu=True):
            modified_logits = model.segment_logits(modified, modified_times, modified_valid)
            # 一段本来正常只算一次 BCE；有注入时原段与注入段各占该片段分类损失的一半。
            classification = classification + ((F.softplus(-modified_logits) - F.softplus(logits[paired_rows])) / 2).sum()
    with timing.stage('预测前向', gpu=True):
        injected, modified_hidden = model.forecast_outputs(modified, modified_times, step_scale)
    with timing.stage('样本与标签准备'):
        changed = np.zeros(modified.shape[:2], dtype=bool)
        for row, index in enumerate(paired_rows):
            changed[row, positions[index]] = True
    with timing.stage('标签搬运', gpu=True):
        changed_points = torch.from_numpy(changed).to(device)
    clean_values = values[paired_rows, :modified.shape[1]]
    if model.point_classifier:
        point_loss = point_loss + _point_supervision(
            model, modified_frames, (modified, modified_times, modified_valid),
            (injected, modified_hidden), ids=modified_ids, prepared=prepared,
            zero_altitudes=modified_zeros, gamma=gamma, diagnostics=diagnostics, timing=timing,
            changed=changed_points, clean=clean_values,
        )
    if spike is not None:
        with timing.stage('单点与难负例损失', gpu=True):
            spike_losses = spike.losses(model, ids, list(map(len, frames)), (values, times), (modified, modified_times),
                                        paired_rows, sampling_offset)
    with timing.stage('配对损失', gpu=True):
        eligible = changed_points[:, 1:]
        clean = errors[paired_rows, :injected.shape[1]]
        # 保留有效改动位置的最大分，与推理的整段最大残差口径一致。
        clean_peak = point_evidence(clean).masked_fill(~eligible, 0.).amax(dim=1)
        injected_peak = point_evidence(injected).masked_fill(~eligible, 0.).amax(dim=1)
        severity = ((modified[:, 1:] - clean_values[:, 1:]).abs() / step_scale).amax(dim=-1)
        severity = severity.masked_fill(~eligible, 0.).amax(dim=1)
        # 微弱扰动只要求小幅提分；归一化物理偏差越大，间距越接近配置上限。
        margin = pair_margin * (severity / (1. + severity))
        pair_loss = F.relu(margin + clean_peak - injected_peak).sum()
    return prediction_loss, pair_loss, classification, point_loss, *spike_losses


def _backward_decoder_batch(model: SegmentDecoder, frames: list[pd.DataFrame], originals: pd.DataFrame,
                            stats: dict[str, object], step_scale: Tensor, args: argparse.Namespace,
                            scaler: torch.amp.GradScaler, effective: int, ids: list[str],
                            spike: SpikeTraining | None, sampling_offset: float, prepared: PreparedSequences | None,
                            diagnostics: DensityDiagnostics | None, timing: StageTimer) -> Tensor:
    """完成一次微批反传，避免失败后上一批的局部张量仍占用显存。"""
    with precision_context(args.precision, step_scale.device):
        prediction, pair, classification, point_loss, spike_bce, ranking, matches = decoder_batch(
            model, frames, originals, stats, step_scale, step_scale.device, args.pair_margin, ids, spike, sampling_offset,
            prepared, getattr(args, 'focal_gamma', 0.), diagnostics, timing, normal_rank=args.normal_rank_weight > 0,
        )
        with timing.stage('损失加权汇总', gpu=True):
            spike_bce, ranking = spike_bce * len(frames), ranking * len(frames)
            loss = (prediction + args.pair_weight * pair + args.classification_weight * classification
                    + args.point_loss_weight * point_loss) / effective
            if args.normal_rank_weight:
                loss = loss + args.normal_rank_weight * ranking / effective
            if spike is not None:
                loss = loss + (args.spike_loss_weight * spike_bce + args.hard_negative_weight * ranking) / effective
    with timing.stage('反向传播', gpu=True):
        scaler.scale(loss).backward()
    return torch.stack((prediction, pair, classification, point_loss, spike_bce, ranking, matches)).detach()


def fit_decoder_epoch(model: SegmentDecoder, train: pd.DataFrame, sequences: dict[str, pd.DataFrame],
                      originals: pd.DataFrame, stats: dict[str, object], step_scale: Tensor,
                      args: argparse.Namespace, seed: int, optimizer: torch.optim.Optimizer,
                      scaler: torch.amp.GradScaler, progress: ProgressReporter,
                      micro_batch_size: int, spike: SpikeTraining | None = None, prepared: PreparedSequences | None = None,
                      weak_segments: set[str] | None = None, plan: AscendingBatchPlan | None = None
                      ) -> tuple[float, float, float, float, float, float, int, int]:
    """固定批按片段累积，升序计划每批更新一次。仅允许重试优化器尚未提交的前向和反向。"""
    device = step_scale.device
    timing = StageTimer(device, enabled=progress.logger.isEnabledFor(logging.DEBUG))
    totals = step_scale.new_zeros(7)
    completed = 0
    micro_batches = attempted_micro_batches = valid_points = padded_slots = retries = cuda_samples = 0
    sampling_offset = float(np.random.default_rng(seed).random()) if spike is not None else 0.
    if plan is None:
        with timing.stage('批次规划'):
            windows = accumulation_windows(length_batches(train, sequences, micro_batch_size, seed), args.batch_size)
    fusion = model.parallel_points.fusion if model.parallel_points is not None else None
    diagnostic_totals = (torch.zeros((4, 5), dtype=torch.float64, device=device)
                         if fusion is not None and weak_segments is not None else None)
    diagnostics = (DensityDiagnostics(torch.zeros_like(diagnostic_totals), weak_segments)
                   if diagnostic_totals is not None else None)
    prefetch = (ThreadPoolExecutor(max_workers=1)
                if prepared is not None and prepared.host_prefetch else nullcontext())
    update_index = 0
    planned = None
    with prefetch as executor, ExitStack() as pending:
        while completed < len(train):
            update_index += 1
            update_start = time.monotonic()
            # 计时事件覆盖完整的更新窗口，每个专家每轮抽样，避免在所有微批创建事件。
            timing.record_cuda = (timing.enabled and device.type == 'cuda'
                                  and (update_index - 1) % CUDA_TIMING_UPDATE_INTERVAL == 0)
            cuda_samples += int(timing.record_cuda)
            if plan is None:
                with timing.stage('更新窗口准备'):
                    window = next(windows)
                    effective = sum(len(batch) for batch in window)
                    batch_ids = [batch.segment_id.astype(str).tolist() for batch in window]
            with timing.stage('梯度清零及融合快照', gpu=True):
                optimizer.zero_grad(set_to_none=True)
                fusion_state = (fusion.center.clone(), fusion.variance.clone()) if fusion is not None else None
            while True:
                attempt_micro_batches = attempt_points = attempt_slots = 0
                window_totals = torch.zeros_like(totals)
                if diagnostics is not None:
                    diagnostics.window.zero_()
                timing.failed_stage = None
                sample_ids: list[str] = []
                try:
                    with timing.stage('微批调度'):
                        if plan is not None:
                            # 预取可跨越优化器更新，缩批后必须丢弃已预取的旧边界。
                            if planned is None:
                                planned = plan.batches(update_index - 1)
                                if executor is not None:
                                    planned = prepared.micro_batches(planned, executor, timing)
                                pending.enter_context(closing(planned))
                            sample_ids = next(planned)
                            effective = micro_batch_size = len(sample_ids)
                            current = nullcontext((sample_ids,))
                        else:
                            slices = (ids[start:start + micro_batch_size] for ids in batch_ids
                                      for start in range(0, len(ids), micro_batch_size))
                            current = closing(prepared.micro_batches(slices, executor, timing)
                                              if executor is not None else slices)
                    with current as batches_to_run:
                        for sample_ids in batches_to_run:
                            attempt_micro_batches += 1
                            attempted_micro_batches += 1
                            with timing.stage('定位微批片段'):
                                frames = [sequences[item] for item in sample_ids]
                                if timing.enabled:
                                    lengths = [len(frame) for frame in frames]
                                    attempt_points += sum(lengths)
                                    attempt_slots += len(lengths) * max(lengths)
                            window_totals += _backward_decoder_batch(model, frames, originals, stats, step_scale,
                                                                    args, scaler, effective, sample_ids, spike,
                                                                    sampling_offset, prepared, diagnostics, timing)
                except Exception as exc:
                    progress.logger.debug('整段 Decoder 微批失败：组=%s；device=%s；epoch=%s；更新窗口=%d；窗口内微批=%d；'
                                          '已提交片段=%d；阶段=%s；片段数=%d；首尾片段=%s；对应点数=%s',
                                          progress.group, device, progress.values['epoch'], update_index, attempt_micro_batches,
                                          completed, timing.failed_stage, len(sample_ids), sample_ids[:1] + sample_ids[-1:],
                                          [len(sequences[item]) if item in sequences else None
                                           for item in sample_ids[:1] + sample_ids[-1:]],
                                          exc_info=True)
                    if (not isinstance(exc, torch.OutOfMemoryError) or device.type != 'cuda'
                            or 'cuda' not in str(exc).lower() or len(sample_ids) <= 1):
                        raise
                else:
                    break
                # 等异常栈释放后再回收显存。本次累积的部分梯度全部丢弃，按同一批片段重算。
                retries += 1
                with timing.stage('OOM 回退处理'):
                    if plan is not None:
                        pending.close()
                        planned = None
                    optimizer.zero_grad(set_to_none=True)
                    if fusion_state is not None:
                        fusion.center.copy_(fusion_state[0])
                        fusion.variance.copy_(fusion_state[1])
                    torch.cuda.empty_cache()
                # 小微批向上取整可能不变，至少减一以免重复尝试相同尺寸。
                reduced = min(len(sample_ids) - 1, math.ceil(len(sample_ids) * 0.8))
                if plan is not None:
                    plan.shrink(update_index - 1, reduced)
                progress.logger.warning('CUDA 显存溢出，重试本次参数更新：组=%s；device=%s；epoch=%s；批=%d；'
                                        '阶段=%s；已提交片段=%d；有效批=%d；失败微批=%d；上限=%d→%d；峰值分配/保留MiB=%.0f/%.0f',
                                        progress.group, device, progress.values['epoch'], update_index, timing.failed_stage,
                                        completed, effective, len(sample_ids), micro_batch_size, reduced,
                                        torch.cuda.max_memory_allocated(device) / 2**20, torch.cuda.max_memory_reserved(device) / 2**20)
                micro_batch_size = reduced
                progress.update(force=True, micro_batch_size=micro_batch_size)
            # 优化器一旦开始更新，不能假设模型参数和优化器状态仍可原样重试。
            with timing.stage('优化器更新与梯度裁剪', gpu=True):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            totals += window_totals
            if diagnostics is not None:
                diagnostic_totals += diagnostics.window
            completed += effective
            micro_batches += attempt_micro_batches
            valid_points += attempt_points
            padded_slots += attempt_slots
            if plan is not None and timing.enabled:
                start, end = plan.spans[update_index - 1]
                progress.logger.debug('动态批次提交：组=%s；epoch=%s；批=%d；范围=[%d,%d)；片段=%d；标疑=%d；'
                                      '最短=%d；最长=%d；有效点=%d；主机耗时含重试=%.5fs',
                                      progress.group, progress.values['epoch'], update_index, start, end,
                                      effective, len(plan.flagged.intersection(sample_ids)),
                                      min(lengths), max(lengths), attempt_points, time.monotonic() - update_start)
            with timing.stage('进度上报'):
                progress.update(completed=completed, train_completed=completed, micro_batch_size=micro_batch_size)
    if plan is not None and (completed != len(train) or update_index != len(plan.spans) or micro_batches != update_index):
        raise RuntimeError(f'升序批次对账失败：组={progress.group}，提交={completed}/{len(train)}，更新={update_index}')
    with timing.stage('整轮损失回读'):
        prediction, pair, classification, point_loss, spike_bce, ranking, matches = totals.tolist()
    losses = [value / completed for value in (prediction, pair, classification, point_loss, spike_bce, ranking)]
    if not np.isfinite(losses).all():
        raise ValueError(f'整段 Decoder 损失非有限：组={progress.group}；预测/配对/分类/逐点/单点/排序={losses}')
    if diagnostic_totals is not None:
        with timing.stage('整轮诊断回读与日志'):
            DensityDiagnostics.log(diagnostic_totals, progress.logger, progress.group, int(progress.values['epoch']))
    if timing.enabled:
        # 损失回读已经等到该 CUDA 流的工作结束，无需额外同步。
        summary = timing.summary_seconds(synchronize=False)
        padding_percent = 100 * (1 - valid_points / padded_slots)
        progress.logger.debug('整段 Decoder 分项计时：组=%s；epoch=%s/%s；设备=%s；提交微批=%d；尝试微批=%d；'
                              'OOM 回退=%d；提交有效点=%d；微批补齐点位上界=%d；估算 padding=%.2f%%；CUDA 采样更新窗口=%d'
                              '（首窗及其后每隔 %d 窗）；host=整轮主机墙钟累计含等待与重试；gpu=样本 CUDA 流累计；%s；%s',
                              progress.group, progress.values.get('epoch'), progress.values['epochs'], device, micro_batches,
                              attempted_micro_batches, retries, valid_points, padded_slots, padding_percent, cuda_samples,
                              CUDA_TIMING_UPDATE_INTERVAL, dominant_timing(summary), format_timing(summary))
    return (*losses, int(matches), micro_batch_size)


def train_segment_decoder(group_id: str, expert_id: int, train: pd.DataFrame, sequences: dict[str, pd.DataFrame],
                          originals: pd.DataFrame, stats: dict[str, object], args: argparse.Namespace, seed: int,
                          output: Path, logger: logging.Logger, device: torch.device,
                          spike: SpikeTraining | None = None, prepared: PreparedSequences | None = None,
                          weak_segments: set[str] | None = None, *, progress_id: str | None = None) -> dict[str, object]:
    """仅用训练片段拟合模型，冻结最后一轮供独立校准阶段使用。"""
    point_enabled = args.point_loss_weight > 0
    parallel_enabled = point_enabled and args.point_architecture == 'parallel'
    bidirectional = group_id in args.bidirectional_groups
    # 使用旧消融检查点的字段名。未指定该字段的 #66 权重按完整模型重载。
    architecture = {'window_variant': args.ablation, 'dual_ablation': args.component_ablation,
                    'mixer_variant': VARIANT, 'width': args.d_model, 'heads': args.branch_heads, 'layers': args.branch_layers,
                    'dropout': args.dropout, 'patch_size': args.patch_size, 'classifier': args.classification_weight > 0,
                    'point_classifier': point_enabled, 'spike_classifier': spike is not None,
                    'point_kinematics': point_enabled, 'parallel_points': parallel_enabled,
                    'segment_evidence': args.segment_evidence, 'bidirectional_points': bidirectional,
                    'window_classifier': args.window_classifier, 'overlap_points': args.overlap_points,
                    'window_fusion': args.window_fusion, 'v2_width': args.v2_width, 'v2_stride': args.v2_stride}
    if device.type=='cuda':
        torch.cuda.set_per_process_memory_fraction(.75, device)
    model = SegmentDecoder(**architecture).to(device)
    logger.info('专家=%s 窗口变体=%s 组件消融=%s 窗口投影=%s 窗口到逐点梯度=%s', progress_id or group_id,
                model.window_variant, model.parallel_points.dual_ablation, model.window_projection, model.window_grad)
    if model.use_mixer_hidden:
        logger.info('专家=%s 窗口输入=Mixer第2层；每窗=%d点×%d维；重用窗口索引；窗口再次Patch=关闭；'
                    '隐藏特征反传=开启；逐点池化梯度=关闭；点损失权重=%s；窗口BCE权重=%s',
                    group_id, model.v2_width, CHANNELS, args.point_loss_weight, args.classification_weight)
    if model.use_segment_gate:
        logger.info('专家=%s 片段门控=%s；两路梯度开启；窗口和片段 BCE 共同乘权重=%g',
                    group_id, model.segment_gate, args.classification_weight)
    model.point_geometry.copy_(point_geometry(stats['mean'], stats['std']))
    if model.window_variant == 'mixer-gate-raw':
        if list(stats['names'][2:4]) != ['geometric_altitude_m', 'barometric_altitude_m']:
            raise ValueError(f'专家 {group_id} 的原始观测旁路高度字段顺序错误：{stats["names"]}')
        center = torch.as_tensor(stats['mean'][2:4], device=device, dtype=torch.float32)
        model.zero_pair.copy_(-center / model.point_geometry[2:4])
    logger.info('group=%s variant=%s Mixer layers=2 channels=%s W/S=%s/%s bidirectional=%s patch=%s params=%d device=%s',
                group_id, VARIANT, CHANNELS, model.v2_width, model.v2_stride, bidirectional, model.patch_size,
                sum(p.numel() for p in model.parameters()), device)
    step_scale = torch.tensor(stats['step_scale'], device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=args.precision == 'fp16')
    progress = ProgressReporter(logger, progress_id or group_id, device, args.epochs)
    abnormal = int(train.segment_label.sum())
    plan = None
    versions: dict[str, list[int]] = {}
    if args.adaptive_first_batch:
        start = time.monotonic()
        plan = AscendingBatchPlan(train, sequences, args.adaptive_first_batch)
        logger.info('专家=%s；升序计划初始化：片段=%d；长度=%d至%d点；首批尝试=%d；排序耗时=%.3fs',
                    group_id, len(plan.ids), len(sequences[plan.ids[0]]), len(sequences[plan.ids[-1]]),
                    plan.spans[0][1], time.monotonic() - start)
    micro_batch_size = plan.spans[0][1] if plan else min(args.micro_batch_size, args.batch_size)
    output.mkdir(parents=True)
    progress.update(force=True, state='training', total=len(train), train_normal=len(train) - abnormal,
                    train_abnormal=abnormal, val_normal=0, val_abnormal=0, micro_batch_size=micro_batch_size)
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        if plan is not None:
            if epoch > 1:
                plan.shuffle(seed + epoch)
                logger.debug('组=%s；epoch=%d；复用片段区间，打乱批次和批内顺序；种子=%d；计划批数=%d',
                             group_id, epoch, seed + epoch, len(plan.spans))
            first_start, first_end = plan.spans[0]
            micro_batch_size = first_end - first_start
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
        progress.update(force=True, epoch=epoch, completed=0, train_completed=0, micro_batch_size=micro_batch_size)
        prediction, pair, classification, point_loss, spike_bce, ranking, matches, micro_batch_size = fit_decoder_epoch(
            model, train, sequences, originals, stats, step_scale, args, seed + epoch, optimizer, scaler,
            progress, micro_batch_size, spike, prepared, weak_segments, plan,
        )
        loss = (prediction + args.pair_weight * pair + args.classification_weight * classification
                + args.point_loss_weight * point_loss + args.spike_loss_weight * spike_bce
                + (args.hard_negative_weight + args.normal_rank_weight) * ranking)
        elapsed = time.monotonic() - start
        history.append({'epoch': epoch, 'train_loss': loss, 'forecast_loss': prediction, 'pair_loss': pair,
                        'classification_loss': classification, 'point_loss': point_loss, 'spike_loss': spike_bce,
                        'hard_negative_loss': ranking, 'hard_negative_pairs': matches, 'elapsed_seconds': elapsed,
                        'micro_batch_size': micro_batch_size})
        if plan is not None:
            sizes = plan.checked_sizes()
            changed = not versions or sizes != next(reversed(versions.values()))
            if changed:
                versions[str(epoch)] = sizes
                write_json(output / 'batch_plan.json', {'first_attempt': args.adaptive_first_batch,
                           'segments': len(train), 'expert_seed': seed, 'sizes_by_change_epoch': versions})
            allocated = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else 0.
            reserved = torch.cuda.max_memory_reserved(device) / 2**20 if device.type == 'cuda' else 0.
            first_size = plan.spans[0][1] - plan.spans[0][0]
            history[-1].update(optimizer_updates=len(sizes), first_batch_size=first_size,
                               peak_allocated_mib=allocated, peak_reserved_mib=reserved)
            logger.info('升序批次对账：组=%s；epoch=%d；计划=%s；更新=%d；首批=%d；尾批=%d；'
                        '提交=%d/%d；峰值分配/保留MiB=%.0f/%.0f；吞吐=%.1f片段/s',
                        group_id, epoch, '首轮记录' if epoch == 1 else ('缩批更新' if changed else '复用'),
                        len(sizes), first_size, micro_batch_size, sum(sizes), len(train),
                        allocated, reserved, len(train) / elapsed)
        progress.update(force=True, train_loss=loss, completed=len(train), train_completed=len(train))
        logger.info('整段 Decoder：组=%s；epoch=%d/%d；预测损失=%.6f；配对损失=%.6f；分类损失=%.6f；逐点损失=%.6f；总损失=%.6f；%s=%d；耗时=%.2fs',
                    group_id, epoch, args.epochs, prediction, pair, classification, point_loss, loss,
                    '尾批' if plan else '微批上限', micro_batch_size, elapsed)
        if args.normal_rank_weight:
            report = logger.info if matches else logger.warning
            report('正常航班排序：组=%s；轮=%d；权重=%g；间距=%g；排序损失=%.6f；有效排序对=%d',
                   group_id, epoch, args.normal_rank_weight, args.pair_margin, ranking, matches)
        if spike is not None:
            logger.debug('单点头训练：组=%s；epoch=%d；单点损失=%.6f；难负例损失=%.6f；有效排序对=%d',
                         group_id, epoch, spike_bce, ranking, matches)
    progress.update(force=True, state='saving')
    torch.save({'method': SEGMENT_DECODER, 'architecture': architecture,
                'state_dict': {name: value.cpu() for name, value in model.state_dict().items()},
                'precision': args.precision}, output / 'best.pt')
    write_json(output / 'stats.json', stats)
    if model.parallel_points.fusion is not None:
        fusion = model.parallel_points.fusion.configuration()
        write_json(output / 'fusion.json', fusion)
        logger.debug('专家逐点融合参数：组=%s；%s', group_id, fusion)
    write_table(pd.DataFrame(history), output, 'history')
    progress.update(force=True, state='completed')
    return {'group_id': group_id, 'expert_id': expert_id, 'targets': len(train), 'validation_targets': 0,
            'normal_targets': len(train) - abnormal, 'abnormal_targets': abnormal, 'epochs': args.epochs,
            'micro_batch_size': micro_batch_size, 'bidirectional_points': bidirectional,
            'checkpoint_selection': 'final_epoch', 'device': str(device), 'precision': args.precision}
