"""threshold.py | 2026-11-09 | 完整验证片段 F1 阈值扫描 | Codex."""
import numpy as np
import pandas as pd
from src.modules.detect.fusion import FALLBACK_THRESHOLD_GROUP, OOF_FLIGHT_CAPS, POINT_LOGIT_CHANNELS


THRESHOLD_METHODS = ('empirical', 'p95', 'three-sigma', 'validation-f1', 'pot')


def fit_cutoffs(scores: np.ndarray, labels: np.ndarray, cap: float, method: str) -> np.ndarray:
    """在验证集拟合阈值。经验分位与 POT 使用严格超越，落盘适配 >=。"""
    normal = scores[labels == 0]
    if method == 'empirical':
        return _joint_cutoffs(normal, int(len(normal) * cap))
    if method == 'p95':
        return np.nextafter(np.quantile(normal, .95, axis=0), np.inf)
    if method == 'three-sigma':
        return np.nextafter(normal.mean(axis=0) + 3. * normal.std(axis=0), np.inf)
    if method == 'validation-f1':
        # 用同一名次比较多路；同分以最保守的名次作为进入 OR 的位置。
        ordered = np.sort(scores, axis=0)[::-1]
        ranks = np.column_stack([
            len(scores) - np.searchsorted(ordered[::-1, i], col, side='right')
            for i, col in enumerate(scores.T)
        ]).min(axis=1)
        if not labels.any():
            return np.nextafter(ordered[0], np.inf)
        total = np.cumsum(np.bincount(ranks, minlength=len(scores)))
        positives = np.cumsum(np.bincount(ranks, weights=labels, minlength=len(scores)))
        return ordered[int(np.argmax(2. * positives / (total + labels.sum())))]
    if method != 'pot':
        raise ValueError(f'未知阈值方法：{method}')
    if not 0 < cap < .05:
        raise ValueError('POT 目标尾部概率须大于 0 且小于 5%')
    from scipy.stats import genpareto

    # 把 OR 的尾部预算均分到各路，尾部样本不足时由调用方使用经验阈值。
    thresholds = []
    for column in normal.T:
        base = float(np.quantile(column, .95))
        excess = column[column > base] - base
        if len(excess) < 30 or np.unique(excess).size < 3:
            raise ValueError('POT 尾部有效超越样本不足')
        shape, _, scale = genpareto.fit(excess, floc=0)
        probability = (cap / scores.shape[1]) * len(column) / len(excess)
        if not 0 < probability < 1 or not np.isfinite(scale) or scale <= 0:
            raise ValueError('POT 尾部概率或尺度无效')
        thresholds.append(base + genpareto.isf(probability, shape, scale=scale))
    cutoffs = np.asarray(thresholds)
    if not np.isfinite(cutoffs).all():
        raise ValueError('POT 拟合得到非有限阈值')
    return np.nextafter(cutoffs, np.inf)


def select_segment_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, pd.DataFrame]:
    """score>=threshold；F1 并列时取较大阈值，两类标签必须齐全。"""
    if len(scores) != len(labels) or not np.isfinite(scores).all() or set(labels) != {0, 1}:
        raise ValueError('完整验证集必须包含正常和异常标签，分数必须有限')
    rows = []
    for threshold in np.unique(np.r_[0.0, scores, 1.0]):
        predicted = scores >= threshold
        tp = int(np.sum(predicted & (labels == 1)))
        fp = int(np.sum(predicted & (labels == 0)))
        fn = int(np.sum(~predicted & (labels == 1)))
        rows.append({'threshold': float(threshold), 'tp': tp, 'fp': fp, 'fn': fn, 'f1': 2 * tp / (2 * tp + fp + fn)})
    scan = pd.DataFrame(rows)
    best = scan.sort_values(['f1', 'threshold']).iloc[-1]
    return float(best['threshold']), scan


def select_flight_threshold(segments: pd.DataFrame, cap: float,
                            method: str = 'empirical', *, oof: bool = False) -> tuple[float, pd.DataFrame]:
    """航班只聚合一次。五折上下文记录各预算的严格大于阈值，历史模式保留单行 >= 阈值。"""
    if not 0 <= cap < 1 or not np.isfinite(segments['score']).all():
        raise ValueError('航班误报预算必须在 [0, 1) 内，且验证分数必须有限')
    if oof and (method != 'empirical' or not segments['split'].eq('val').all()
                or not segments.segment_label.isin((0, 1)).all()):
        raise ValueError('五折航班上下文只使用验证分区的二元标签与经验阈值')
    flights = segments.groupby('flight_id').agg(score=('score', 'max'), label=('segment_label', 'max'))
    normal = flights.loc[flights.label.eq(0), 'score'].to_numpy(dtype=np.float64)
    if not len(normal):
        raise ValueError('航班误报校准至少需要一架正常验证航班')
    values = flights.score.to_numpy(dtype=np.float64)
    labels = flights.label.to_numpy(dtype=np.int8)
    abnormal = flights.label.eq(1).to_numpy()
    rows = []
    budgets = sorted({*OOF_FLIGHT_CAPS, cap}) if oof else [cap]
    for target in budgets:
        if oof:
            threshold = normal_score_threshold(normal, target)
            predicted = values > threshold
        else:
            threshold = float(fit_cutoffs(values[:, None], labels, cap, method)[0])
            predicted = flights.score.to_numpy() >= threshold
        tp = int((predicted & abnormal).sum())
        fp = int((predicted & ~abnormal).sum())
        fn = int((~predicted & abnormal).sum())
        row = {'threshold': threshold, 'normal_flights': len(normal), 'fp_budget': int(len(normal) * target),
               'tp': tp, 'fp': fp, 'fn': fn, 'false_positive_rate': fp / len(normal),
               'f1': 2 * tp / max(2 * tp + fp + fn, 1)}
        if oof:
            row.update(flight_fpr_cap=target, selected=target == cap)
        rows.append(row)
    scan = pd.DataFrame(rows)
    selected = scan.loc[scan.selected] if oof else scan
    return float(selected.threshold.iloc[0]), scan


def _joint_cutoffs(normal: np.ndarray, budget: int) -> np.ndarray:
    """每路取相同尾部名次，在多路合计误报预算内选最宽松名次。"""
    ordered = np.sort(normal, axis=0)
    low, high = 0, budget
    while low < high:
        mid = (low + high + 1) // 2
        cutoff = ordered[-(mid + 1)]
        if np.count_nonzero((normal > cutoff).any(axis=1)) <= budget:
            low = mid
        else:
            high = mid - 1
    return np.nextafter(ordered[-(low + 1)], np.inf)


def select_expert_thresholds(segments: pd.DataFrame, group_ids: list[str], cap: float,
                             method: str = 'empirical') -> pd.DataFrame:
    """在各组验证片段上拟合阈值，也支持复算包含旧回退组的冻结评分。"""
    logits = [name for name in POINT_LOGIT_CHANNELS if name in segments]
    fields = ['base_score', *logits] if logits and 'base_score' in segments else logits or ['score']
    if not 0 <= cap < 1 or not np.isfinite(segments[fields].to_numpy()).all():
        raise ValueError(f'分组误报预算必须在 [0, 1) 内，且验证分数必须有限：cap={cap}')
    groups = list(group_ids)
    if segments.group_id.eq(FALLBACK_THRESHOLD_GROUP).any():
        groups.append(FALLBACK_THRESHOLD_GROUP)
    unknown = set(segments['group_id']) - set(groups)
    if unknown:
        raise ValueError(f'验证片段被路由到未知专家：groups={sorted(unknown)}')
    pooled = segments.loc[segments.segment_label.eq(0), fields].to_numpy(dtype=np.float64)
    if not len(pooled):
        raise ValueError('分组校准至少需要一个正常验证片段')
    rows = []
    grouped = dict(iter(segments.groupby('group_id', sort=False)))
    for group in groups:
        frame = grouped.get(group, segments.iloc[:0])
        normal = frame.loc[frame.segment_label.eq(0), fields].to_numpy(dtype=np.float64)
        reference = normal if len(normal) else pooled
        budget = int(len(normal) * cap)
        values = frame[fields].to_numpy(dtype=np.float64)
        abnormal = frame.segment_label.eq(1).to_numpy()
        effective_method = method
        note = ''
        if not len(normal):
            if method == 'validation-f1':
                effective_method = 'empirical'
                note = '组内无正常验证片段'
            reference_values = reference
            labels = np.zeros(len(reference), dtype=np.int8)
        else:
            reference_values = values
            labels = abnormal.astype(np.int8)
        try:
            cutoffs = fit_cutoffs(reference_values, labels, cap, effective_method)
        except ValueError as exc:
            if effective_method != 'pot' or not 0 < cap < .05:
                raise
            cutoffs = fit_cutoffs(reference_values, labels, cap, 'empirical')
            effective_method = 'empirical'
            note = str(exc)
        predicted = (values >= cutoffs).any(axis=1)
        tp = int((predicted & abnormal).sum())
        fp = int((predicted & ~abnormal).sum())
        fn = int((~predicted & abnormal).sum())
        cutoffs_by_name = ({f'{channel}_threshold': cutoff for channel, cutoff in zip(fields, cutoffs)}
                           if logits else {'threshold': float(cutoffs[0]), 'normal_at_one': int((normal == 1.0).sum())})
        rows.append({'group_id': group, **cutoffs_by_name, 'normal_segments': len(normal),
                     'abnormal_segments': int(abnormal.sum()), 'fp_budget': budget,
                     'threshold_source': 'group_validation' if len(normal) else 'pooled_validation',
                     'threshold_method': effective_method, 'threshold_note': note,
                     'tp': tp, 'fp': fp, 'fn': fn, 'false_positive_rate': fp / len(normal) if len(normal) else np.nan,
                     'f1': 2 * tp / max(2 * tp + fp + fn, 1)})
    return pd.DataFrame(rows)


def normal_score_threshold(normal_maxima: np.ndarray, cap: float) -> float:
    """严格大于阈值才报警，保留同分并列时的误报率上限。"""
    if not 0 <= cap < 1 or not len(normal_maxima) or not np.isfinite(normal_maxima).all():
        raise ValueError(f'校准需要有限的正常航班分数和 [0,1) 误报率上限：航班={len(normal_maxima)}；上限={cap}')
    allowed = int(cap * len(normal_maxima))
    index = len(normal_maxima) - 1 - allowed
    return float(np.partition(normal_maxima, index)[index])
