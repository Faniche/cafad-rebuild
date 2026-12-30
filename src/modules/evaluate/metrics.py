"""metrics.py | 2026-11-09 | 二分类计数、指标与严格 ID 对齐 | Codex."""
import numpy as np
import pandas as pd


def binary_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, object]:
    """未定义分母有样本时记零并标记；无样本指标记 null。"""
    if len(labels) != len(predictions) or not set(labels).issubset({0, 1}) or not set(predictions).issubset({0, 1}):
        raise ValueError('标签和预测必须一一对应且为 0/1')
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    return metrics_from_counts(tp, tn, fp, fn)


def metrics_from_counts(tp: int, tn: int, fp: int, fn: int) -> dict[str, object]:
    """从聚合混淆矩阵得到与逐行计算一致的指标。"""
    samples = tp + tn + fp + fn
    ratios = {'precision': (tp, tp + fp), 'recall': (tp, tp + fn), 'f1': (2 * tp, 2 * tp + fp + fn),
              'false_positive_rate': (fp, fp + tn), 'accuracy': (tp + tn, samples)}
    return {'samples': samples, 'normal': tn + fp, 'abnormal': tp + fn, 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
            **{key: numerator / denominator if denominator else (0.0 if samples else None)
               for key, (numerator, denominator) in ratios.items()},
            'undefined_metrics': [key for key, (_, denominator) in ratios.items() if denominator == 0]}


def scored_metrics(frame: pd.DataFrame, label: str, score: str = 'score') -> dict[str, object]:
    """计算有判决样本的分类指标和按保存分数排列的排序指标。"""
    valid = frame.loc[frame.prediction.notna()]
    result = binary_metrics(valid[label].to_numpy(), valid.prediction.to_numpy())
    ap = auroc = None
    if score in valid and result['normal'] and result['abnormal'] and np.isfinite(valid[score]).all():
        ordered = valid.sort_values(score, ascending=False)
        counts = ordered.groupby(score, sort=False)[label].agg(['size', 'sum'])
        positives = counts['sum'].to_numpy(dtype=np.float64)
        negatives = counts['size'].to_numpy(dtype=np.float64) - positives
        tp, fp = positives.cumsum(), negatives.cumsum()
        ap = float(np.sum((positives / tp[-1]) * tp / (tp + fp)))
        auroc = float(np.sum(negatives * (tp - .5 * positives)) / (tp[-1] * fp[-1]))
    return {**result, 'total': len(frame), 'unscored': len(frame) - len(valid),
            'unscored_abnormal': int(frame.loc[frame.prediction.isna(), label].sum()),
            'coverage': len(valid) / len(frame) if len(frame) else None,
            'score_field': score if score in frame else None, 'ap': ap, 'auroc': auroc}


def align_segments(predictions: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """严格匹配完整分区，不通过 inner join 静默丢弃未预测样本。"""
    if predictions.empty or predictions.segment_id.duplicated().any() or truth.segment_id.duplicated().any():
        raise ValueError('预测为空或片段 ID 重复')
    if set(predictions.segment_id) != set(truth.segment_id):
        raise ValueError('预测与真实分区的片段 ID 不完全一致')
    result = predictions.merge(truth, on='segment_id', validate='one_to_one', suffixes=('', '_truth'))
    for field in ('flight_id', 'cell_key', 'split'):
        if not result[field].equals(result[field + '_truth']):
            raise ValueError(f'预测与真实片段的 {field} 不一致')
    if not np.isfinite(result.score).all() or not result.score.between(0, 1).all():
        raise ValueError('预测分数无效')
    return result.drop(columns=['flight_id_truth', 'cell_key_truth', 'split_truth'])


def ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """相同分数合并为一个阈值，以阶梯积分计算 AP，以梯形积分计算 AUROC。"""
    if len(labels) != len(scores) or not len(labels):
        raise ValueError('排序指标需要等长且非空的标签和分数')
    order = np.argsort(scores)[::-1]
    ordered = scores[order]
    end = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(order) - 1]
    tp = np.cumsum(labels[order], dtype=np.int64)[end]
    total = end + 1
    positive, negative = int(tp[-1]), len(order) - int(tp[-1])
    if not positive or not negative:
        raise ValueError(f'排序指标需要两类测试窗口：正常={negative}；异常={positive}')
    recall = np.r_[0., tp / positive]
    fpr = np.r_[0., (total - tp) / negative]
    ap = np.sum(np.diff(recall) * tp / total)
    auc = np.sum(np.diff(fpr) * (recall[:-1] + recall[1:]) * .5)
    return {'ap': float(ap), 'auroc': float(auc)}
