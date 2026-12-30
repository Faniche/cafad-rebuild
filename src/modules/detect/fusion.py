"""fusion.py | 2026-11-09 | 固定规则融合与片段/航班判别 | Codex."""
import numpy as np
import pandas as pd

FALLBACK_THRESHOLD_GROUP = '__fallback__'
NEAREST_ROUTING = 'nearest_group'
POINT_LOGIT_CHANNELS = ('point_logit', 'spike_logit')
OOF_FLIGHT_CAPS = (.01, .05, .10)
ChannelThresholds = dict[str, dict[str, float]]

def fallback_score(scores: np.ndarray) -> float:
    """严格多数最短窗口；并列比较与全体中位数距离、起始索引。"""
    values = np.sort(scores, kind='stable')
    size = len(values) // 2 + 1
    median = np.median(values)
    start = min(range(len(values) - size + 1), key=lambda i: (
        values[i + size - 1] - values[i], abs(np.median(values[i:i + size]) - median), i))
    return float(np.median(values[start:start + size]))


def segment_thresholds(scores: pd.DataFrame, threshold: float | dict[str, float] | None) -> pd.Series:
    """按路由分组对齐冻结阈值，也支持历史产物的单一阈值。"""
    if not isinstance(threshold, dict):
        if threshold is None or not np.isfinite(threshold):
            raise ValueError(f'检测缺少有限的全局阈值：threshold={threshold}')
        return pd.Series(threshold, index=scores.index, dtype=np.float64)
    values = scores['group_id'].map(threshold).astype(np.float64)
    if not np.isfinite(values).all():
        groups = scores.loc[~np.isfinite(values), 'group_id'].unique().tolist()
        raise ValueError(f'检测分组缺少有限阈值：groups={groups}')
    return values


def make_predictions(scores: pd.DataFrame, threshold: float | dict[str, float] | None,
                     *, channel_thresholds: ChannelThresholds | None = None,
                     strict: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按冻结的片段阈值判别，再按来源航班取 OR。"""
    result = scores.copy()
    if strict and (channel_thresholds is not None or isinstance(threshold, dict)):
        raise ValueError('严格大于判决需要统一航班阈值')
    if channel_thresholds is None:
        cutoffs = segment_thresholds(result, threshold)
        values = result['score'].astype(np.float64)
        if strict and not np.isfinite(values).all():
            raise ValueError('航班上下文判决分数必须有限')
        result['prediction'] = (values.gt(cutoffs) if strict else values.ge(cutoffs)).astype(int)
        if strict or isinstance(threshold, dict):
            result['threshold'] = cutoffs
    else:
        margins = []
        for channel, mapping in channel_thresholds.items():
            cutoffs = segment_thresholds(result, mapping)
            values = result[channel].astype(np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f'检测通道存在非有限分数：channel={channel}')
            result[f'{channel}_threshold'] = cutoffs
            margins.append(values - cutoffs)
        result['score'] = pd.concat(margins, axis=1).max(axis=1)
        result['threshold'] = 0.
        result['prediction'] = result['score'].ge(0.).astype(int)
    flights = result.groupby('flight_id', sort=True).agg(score=('score', 'max'), prediction=('prediction', 'max'),
                                                        segments=('segment_id', 'size')).reset_index()
    return result, flights


def joint_scores(scores: pd.DataFrame, reference: pd.DataFrame, multiplier: float) -> pd.DataFrame:
    """只用验证正常片段拟合经验尾部。同分取保守侧，宽松档必须有整段分类支持。"""
    result = scores.copy()
    fields = ['point_logit', 'classifier_score']
    if not reference['split'].eq('val').all() or not np.isfinite(multiplier) or multiplier < 1:
        raise ValueError('联合判决只允许验证集参考，宽松倍数必须为不小于 1 的有限数')
    normal = reference.loc[reference.segment_label.eq(0)]
    if result.group_id.isna().any() or not np.isfinite(result[fields].to_numpy(float)).all():
        raise ValueError('联合判决缺少专家或存在非有限分数')
    for group, block in result.groupby('group_id', observed=True):
        ref = normal.loc[normal.group_id.eq(group), fields].to_numpy(float)
        n = len(ref)
        if not n or not np.isfinite(ref).all():
            raise ValueError(f'专家 {group} 缺少有效的正常验证分数')
        values = np.vstack([ref, block[fields].to_numpy(float)])
        fusion, head = [(n - np.searchsorted(np.sort(ref[:, i]), values[:, i])) / n for i in range(2)]
        tail = np.minimum(fusion, np.maximum(fusion / multiplier, head))
        result.loc[block.index, 'score'] = 1 - np.searchsorted(np.sort(tail[:n]), tail[n:], side='right') / n
    return result


def joint_cutoff(scores: pd.DataFrame, group_cap: float, flight_cap: float) -> float:
    """对航班最大分数限制误报数，避免阈值处并列导致超额。"""
    flights = scores.groupby('flight_id').agg(label=('segment_label', 'max'), peak=('score', 'max'))
    normal = np.sort(flights.loc[flights.label.eq(0), 'peak'])
    if not len(normal) or not 0 <= flight_cap < 1 or not 0 <= group_cap < 1:
        raise ValueError('联合校准需要正常验证航班，误报率上限须在 [0,1) 内')
    return float(max(1 - group_cap, np.nextafter(normal[-1-int(len(normal)*flight_cap)], np.inf)))
