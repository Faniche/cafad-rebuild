"""用正常验证航班定阈，在同日测试航班上报告 Table 3 和 Fig. B2 的指标。"""
import numpy as np
import pandas as pd

from src.compare.data import Data
from src.modules.calibrate.threshold import normal_score_threshold
from src.modules.evaluate.metrics import binary_metrics, ranking_metrics

FLIGHT_FAR = 0.05


def evaluate(data: Data, scores: dict[str, np.ndarray]) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    windows, flights = [], []
    for split in ('val', 'test'):
        columns = ['window_id', 'split', 'flight_id', 'flight_label']
        rows = data.meta.loc[data.meta.split.eq(split), columns].copy()
        values = scores[split]
        if len(values) != len(rows) or not np.isfinite(values).all():
            raise ValueError(f'{split} 评分不完整或非有限，窗口={len(rows)}，得分={len(values)}')
        rows['logit'] = values
        windows.append(rows[['window_id', 'split', 'logit']])
        # 航班真值取自整条轨迹。窗口末点可能遗漏轨迹中间的异常报文。
        flights.append(rows.groupby(['split', 'flight_id'], as_index=False, sort=False).agg(
            truth=('flight_label', 'first'), score=('logit', 'max')))
    val, test = flights
    normal = val.loc[val.truth.eq(0), 'score'].to_numpy(dtype=np.float64)
    threshold = normal_score_threshold(normal, FLIGHT_FAR)
    truth = test.truth.to_numpy()
    scores_test = test.score.to_numpy(dtype=np.float64)
    metrics = dict(far_budget=FLIGHT_FAR, threshold=threshold, validation_far=float((normal > threshold).mean()),
                   **binary_metrics(truth, scores_test > threshold), **ranking_metrics(truth, scores_test))
    return metrics, pd.concat(windows, ignore_index=True), pd.concat(flights, ignore_index=True)
