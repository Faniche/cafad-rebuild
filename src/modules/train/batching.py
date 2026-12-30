"""batching.py | 2026-11-09 | 变长片段组批、填充与独立参考集合的批量编码 | Codex."""
from collections.abc import Iterator

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

from .model import ExpertModel

ALTITUDE_INPUT_POLICY = 'causal_double_zero_v1'
LEGACY_ALTITUDE_INPUT_POLICY = 'whole_run_double_zero_v1'
RAW_ALTITUDE_INPUT_POLICY = 'raw_v1'


def raw_zero_altitudes(frame: pd.DataFrame) -> np.ndarray:
    """标记高度输入回填前的双零观测。"""
    return frame.geometric_altitude_m.eq(0).to_numpy() & frame.barometric_altitude_m.eq(0).to_numpy()


def altitude_input_values(frame: pd.DataFrame, names: list[str], policy: str) -> np.ndarray:
    """按模型输入版本恢复双零高度，因果版本只使用当前记录及历史。"""
    if policy == RAW_ALTITUDE_INPUT_POLICY:
        return frame[names].to_numpy(dtype=np.float32)
    if policy == LEGACY_ALTITUDE_INPUT_POLICY:
        return carry_forward_short_zero_altitudes(frame, names)
    if policy != ALTITUDE_INPUT_POLICY:
        raise ValueError(f'未知的高度输入策略：{policy}')
    values = frame[names].to_numpy(dtype=np.float32, copy=True)
    columns = [names.index('geometric_altitude_m'), names.index('barometric_altitude_m')]
    observed = values[:, columns]
    zero = (observed == 0).all(axis=1)
    if not zero.any():
        return values
    index = np.arange(len(frame))
    time = frame.time_ns.to_numpy(dtype=np.int64)
    previous = np.maximum.accumulate(np.where(~zero, index, -1))
    # 时间倒序后不能再使用倒序之前的记录作为参考。
    boundary = np.maximum.accumulate(np.where(np.r_[False, time[1:] < time[:-1]], index, -1))
    elapsed = time - time[previous.clip(min=0)]
    fill = zero & (previous >= 0) & (previous >= boundary) & (elapsed >= 0) & (elapsed <= 60_000_000_000)
    values[np.ix_(fill, columns)] = observed[previous[fill]]
    return values


def carry_forward_short_zero_altitudes(frame: pd.DataFrame, names: list[str],
                                       max_seconds: float = 60.) -> np.ndarray:
    """仅在整段双零占位持续不超过上限且已有非占位高度时恢复模型输入。"""
    values = frame[names].to_numpy(dtype=np.float32).copy()
    geo, baro = names.index('geometric_altitude_m'), names.index('barometric_altitude_m')
    timestamps = frame.time_ns.to_numpy(dtype=np.int64)
    zeros = (values[:, geo] == 0) & (values[:, baro] == 0)
    starts = np.flatnonzero(zeros & np.r_[True, ~zeros[:-1]])
    ends = np.flatnonzero(zeros & np.r_[~zeros[1:], True]) + 1
    for start, end in zip(starts, ends, strict=True):
        if start > 0 and 0 <= timestamps[end - 1] - timestamps[start - 1] <= max_seconds * 1e9:
            values[start:end, geo] = values[start - 1, geo]
            values[start:end, baro] = values[start - 1, baro]
    return values


def frame_inputs(frame: pd.DataFrame, stats: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成单个片段的归一化观测、圆周航向和模型时间。"""
    mean = np.asarray(stats['mean'], dtype=np.float32)
    std = np.asarray(stats['std'], dtype=np.float32)
    altitude_policy = stats.get('altitude_input_policy', RAW_ALTITUDE_INPUT_POLICY)
    normalized = (altitude_input_values(frame, stats['names'], altitude_policy) - mean) / std
    heading = np.deg2rad(frame['heading_deg'].to_numpy(dtype=np.float32))
    motion = np.column_stack((normalized[:, 4], np.sin(heading), np.cos(heading)))
    timestamps = frame['time_ns'].to_numpy(dtype=np.int64)
    time_mode = stats.get('time_encoding', 'legacy_absolute_float32')
    if time_mode == 'relative_ns_v1':
        times = ((timestamps - timestamps[0]) / 1e9).astype(np.float32)
    elif time_mode == 'legacy_absolute_float32':
        times = (timestamps.astype(np.float64) / 1e9).astype(np.float32)
    else:
        raise ValueError(f'未知的时间编码版本：{time_mode}')
    return normalized[:, :4], motion, times


def collate_frames(frames: list[pd.DataFrame], stats: dict, device: torch.device
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """只补到当前微批最大长度，不删除或重采样有效记录；True 表示 padding。"""
    if not frames or any(frame.empty for frame in frames):
        raise ValueError('编码微批及其中每个片段均不能为空')
    lengths = [len(frame) for frame in frames]
    shape = (len(frames), max(lengths))
    space = np.zeros((*shape, 4), dtype=np.float32)
    kinematic = np.zeros((*shape, 3), dtype=np.float32)
    times = np.zeros(shape, dtype=np.float32)
    mask = np.ones(shape, dtype=bool)
    for index, (frame, length) in enumerate(zip(frames, lengths)):
        space[index, :length], kinematic[index, :length], times[index, :length] = frame_inputs(frame, stats)
        times[index, length:] = times[index, length - 1]
        mask[index, :length] = False
    return tuple(torch.from_numpy(value).to(device) for value in (space, kinematic, times, mask))


def encode_frames(model: ExpertModel, frames: list[pd.DataFrame], stats: dict,
                  device: torch.device, micro_batch_size: int) -> torch.Tensor:
    """按长度分批编码，再恢复输入顺序；保留全部梯度，不缓存跨更新表示。"""
    if not frames or micro_batch_size < 1:
        raise ValueError('编码输入不能为空，微批大小必须为正')
    order = sorted(range(len(frames)), key=lambda index: len(frames[index]))
    outputs = []
    for start in range(0, len(order), micro_batch_size):
        selected = [frames[index] for index in order[start:start + micro_batch_size]]
        outputs.append(model.encode(*collate_frames(selected, stats, device)))
    inverse = torch.argsort(torch.tensor(order, device=device))
    return torch.cat(outputs, dim=0).index_select(0, inverse)


class AscendingBatchPlan:
    """每位专家只排一次序，批次数组按实际提交的片段数定位，轮次间直接复用。"""

    def __init__(self, targets: pd.DataFrame, sequences: dict[str, pd.DataFrame], first: int) -> None:
        ids = targets.segment_id.astype(str).tolist()
        if first < 1 or not ids or len(set(ids)) != len(ids):
            raise ValueError('动态组批要求首批大小为正且训练片段非空、ID 唯一')
        self.ids = sorted(ids, key=lambda key: len(sequences[key]))
        self.flagged = set(targets.loc[targets.segment_label.eq(1), 'segment_id'].astype(str))
        self.spans = [(start, min(len(ids), start + first)) for start in range(0, len(ids), first)]
        self.shuffle_seed: int | None = None

    def shuffle(self, seed: int) -> None:
        """打乱整批顺序，始终用首次排序下的区间界定成员。"""
        self.shuffle_seed = seed
        np.random.default_rng(seed).shuffle(self.spans)

    def batches(self, index: int) -> Iterator[list[str]]:
        """按区间独立打乱批内顺序。丢弃预取再重读时，其他批次的随机顺序保持一致。"""
        for start, end in self.spans[index:]:
            ids = self.ids[start:end]
            if self.shuffle_seed is not None:
                np.random.default_rng([self.shuffle_seed, start]).shuffle(ids)
            yield ids

    def shrink(self, index: int, reduced: int) -> None:
        """探测轮向后传递新上限。打乱后只拆失败的原批，避免影响其他长度的片段。"""
        start, end = self.spans[index]
        if not 0 < reduced < end - start:
            raise ValueError(f'缩批大小错误：批次={index + 1}，范围=[{start},{end})，新上限={reduced}')
        probing = self.shuffle_seed is None
        stop = len(self.ids) if probing else end
        self.spans[index:len(self.spans) if probing else index + 1] = [
            (pos, min(stop, pos + reduced)) for pos in range(start, stop, reduced)]

    def checked_sizes(self) -> list[int]:
        """按初始片段顺序核对覆盖，无重叠也无缺口，返回可还原所有批次成员的实际大小。"""
        sizes = []
        cursor = 0
        for start, end in sorted(self.spans):
            if start != cursor or end <= start:
                raise RuntimeError(f'批次边界不连续：应从 {cursor} 开始，实际范围=[{start},{end})')
            sizes.append(end - start)
            cursor = end
        if cursor != len(self.ids):
            raise RuntimeError(f'批次片段总数不一致：覆盖={cursor}，应为={len(self.ids)}')
        return sizes


def length_batches(targets: pd.DataFrame, sequences: dict[str, pd.DataFrame],
                   micro_batch_size: int, seed: int | None = None) -> list[pd.DataFrame]:
    """相邻长度组成微批；训练随机打乱等长样本、微批顺序和批内顺序，每条恰好一次。"""
    if micro_batch_size < 1:
        raise ValueError('微批大小必须为正')
    rng = np.random.default_rng(seed) if seed is not None else None
    order = rng.permutation(len(targets)).tolist() if rng is not None else list(range(len(targets)))
    ids = targets['segment_id'].astype(str).tolist()
    order.sort(key=lambda index: len(sequences[ids[index]]))
    batches = [order[start:start + micro_batch_size] for start in range(0, len(order), micro_batch_size)]
    if rng is not None:
        rng.shuffle(batches)
        for batch in batches:
            rng.shuffle(batch)
    return [targets.iloc[batch] for batch in batches]


def accumulation_windows(batches: list[pd.DataFrame], batch_size: int) -> Iterator[list[pd.DataFrame]]:
    """按实际目标数打包优化器更新；必要时拆微批，不要求两种批大小整除。"""
    if batch_size < 1:
        raise ValueError('有效批大小必须为正')
    window, count = [], 0
    for batch in batches:
        start = 0
        while start < len(batch):
            take = min(len(batch) - start, batch_size - count)
            window.append(batch.iloc[start:start + take])
            count += take
            start += take
            if count == batch_size:
                yield window
                window, count = [], 0
    if window:
        yield window


def reference_memories(model: ExpertModel, selections: list[list[str]], sequences: dict[str, pd.DataFrame],
                       stats: dict, device: torch.device, micro_batch_size: int) -> torch.Tensor:
    """同源排除已在 selections 完成；参考仅在各自 batch 行内相互注意。"""
    if not selections or any(not ids for ids in selections):
        raise ValueError('每个目标必须有非空正常参考集合')
    # 保留每次参考出现，不跨目标去重，避免额外引入共享 dropout 表示的训练变化。
    frames = [sequences[item] for ids in selections for item in ids]
    encoded = encode_frames(model, frames, stats, device, micro_batch_size)
    lengths = [len(ids) for ids in selections]
    grouped = pad_sequence(encoded.split(lengths), batch_first=True)
    mask = torch.arange(grouped.shape[1], device=device)[None, :] >= torch.tensor(lengths, device=device)[:, None]
    return model.memory(grouped, mask)
