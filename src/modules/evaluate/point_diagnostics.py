"""point_diagnostics.py | 2026-12-02 | 流式聚合逐点评价与注入事件诊断 | Codex。"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import duckdb
import pandas as pd

from src.app.artifacts import read_upstream
from src.app.contracts import RunContext
from src.app.tables import read_table, table_path, write_table
from src.modules.inject.provenance import LEDGER_FIELDS, changed_records
from .metrics import metrics_from_counts

POST_EVENT_SECONDS = 5


def _point_metrics(db: duckdb.DuckDBPyConnection, expected: dict[str, int]) -> dict[str | None, dict[str, object]]:
    counts = db.execute('''
        SELECT group_id, count(*), count(prediction),
            count(*) FILTER (WHERE truth=1 AND prediction=1),
            count(*) FILTER (WHERE truth=0 AND prediction=0),
            count(*) FILTER (WHERE truth=0 AND prediction=1),
            count(*) FILTER (WHERE truth=1 AND prediction=0),
            count(*) FILTER (WHERE truth=1 AND prediction IS NULL),
            count(*) FILTER (WHERE prediction IS NOT NULL AND NOT coalesce(isfinite(score), false))
        FROM points GROUP BY GROUPING SETS ((group_id), ())
    ''').fetchall()
    result: dict[str | None, dict[str, object]] = {}
    for group, rows, scored, tp, tn, fp, fn, unscored_positive, bad_scores in counts:
        if tp + tn + fp + fn != scored:
            raise ValueError(f'逐点标签或判决无效：group={group}；rows={rows}；scored={scored}')
        total = max(rows, sum(expected.values()) if group is None else expected.get(group, 0))
        ap = auroc = None
        if tp + fn and tn + fp and not bad_scores:
            where = '' if group is None else ' AND group_id = ?'
            ap, auroc = db.execute(f'''
                WITH bins AS (
                    SELECT score, sum(truth)::DOUBLE pos, (count(*)-sum(truth))::DOUBLE neg
                    FROM points WHERE prediction IS NOT NULL {where} GROUP BY score
                ), ordered AS (
                    SELECT pos, neg, sum(pos) OVER w tp, sum(neg) OVER w fp
                    FROM bins WINDOW w AS (ORDER BY score DESC ROWS UNBOUNDED PRECEDING)
                )
                SELECT sum(pos*tp/(tp+fp)) / ?, sum(neg*(tp-pos/2)) / ?
                FROM ordered
            ''', ([] if group is None else [group]) + [tp + fn, float(tp + fn) * (tn + fp)]).fetchone()
        result[group] = {**metrics_from_counts(tp, tn, fp, fn), 'total': total, 'unscored': total - scored,
                         'unscored_abnormal_in_scores': unscored_positive, 'coverage': scored / total if total else None,
                         'ap': ap, 'auroc': auroc}
    for group, total in expected.items():
        result.setdefault(group, {**metrics_from_counts(0, 0, 0, 0), 'total': total, 'unscored': total,
                                 'unscored_abnormal_in_scores': 0, 'coverage': 0. if total else None,
                                 'ap': None, 'auroc': None})
    return result


def _event_details(db: duckdb.DuckDBPyConnection, detected: Path, split: str) -> pd.DataFrame:
    summary = json.loads((detected.parent / 'summary.json').read_text(encoding='utf-8'))
    if summary.get('test_inject_manifest'):
        injected = read_upstream(detected, 'inject', expected_module='detect')
        if injected != Path(summary['test_inject_manifest']).resolve():
            raise ValueError('检测的替代注入摘要与正式依赖不一致')
    else:
        calibration = read_upstream(detected, 'calibrate', expected_module='detect')
        trained = read_upstream(calibration, 'train', expected_module='calibrate')
        injected = read_upstream(trained, 'inject', expected_module='train')
    events = read_table(injected.parent / 'data', 'injection_events',
                        columns=(*LEDGER_FIELDS, 'start_time_ns', 'last_affected_time_ns'))
    events = events.loc[events.split.eq(split)].reset_index(drop=True)
    records = changed_records(events, f'评价分区={split}')
    ledger = events.loc[records.index, ['event_id', 'flight_id', 'start_time_ns',
                                       'last_affected_time_ns']].assign(record_id=records.to_numpy())
    db.register('changed_records', ledger)
    return events.merge(db.execute('''
        WITH matched AS (
            SELECT c.event_id, c.flight_id,
                count(p.prediction) scored_points,
                count(*) FILTER (WHERE p.prediction=1) hit_points,
                min(c.start_time_ns) event_start_ns, max(c.last_affected_time_ns) last_changed_ns,
                count(*) FILTER (WHERE p.truth IS NOT NULL AND p.truth<>1) wrong_labels
            FROM changed_records c LEFT JOIN points p USING (record_id, flight_id)
            GROUP BY c.event_id, c.flight_id
        ), bounds AS (
            SELECT *, lead(event_start_ns) OVER (PARTITION BY flight_id ORDER BY event_start_ns, event_id) next_start
            FROM matched
        )
        SELECT b.event_id, any_value(b.scored_points) scored_points, any_value(b.hit_points) hit_points,
            any_value(b.wrong_labels) wrong_labels,
            (min(p.time_ns) - any_value(b.last_changed_ns)) / 1e9 AS post_event_delay_seconds
        FROM bounds b LEFT JOIN points p ON p.flight_id=b.flight_id AND p.truth=0 AND p.prediction=1
          AND p.time_ns>b.last_changed_ns AND p.time_ns<=b.last_changed_ns+?
          AND (b.next_start IS NULL OR p.time_ns<b.next_start)
        GROUP BY b.event_id
    ''', [POST_EVENT_SECONDS * 10**9]).fetchdf(), on='event_id', how='left', validate='one_to_one')


def diagnose_points(context: RunContext, detected: Path, segments: pd.DataFrame, split: str,
                    output: Path, *, event_table: str = 'event_results') -> dict[str, object]:
    """按检测保存的判决报告覆盖、混淆矩阵、排序指标和实际改动事件。"""
    source = table_path(detected.parent / 'data', 'point_scores')
    if not source.is_file():
        context.logger.warning('逐点和事件指标不可计算：缺少逐点评分；path=%s', source)
        return {'point': {'available': False, 'reason': 'missing_point_scores'}}
    started = monotonic()
    context.logger.info('开始逐点评价：split=%s；path=%s；workers=%d', split, source, context.workers)
    groups = segments[['segment_id']].assign(group_id=segments.get('group_id', '__ungrouped__')).fillna('__ungrouped__')
    expected = (segments.assign(group_id=groups.group_id).groupby('group_id').points.sum().astype(int).to_dict()
                if 'points' in segments else {})
    with TemporaryDirectory(prefix='evaluation_spill_', dir=output.parent) as spill, duckdb.connect() as db:
        db.execute('SET threads=?', [context.workers])
        db.execute('SET temp_directory=?', [spill])
        db.read_parquet(str(source)).create_view('point_input')
        columns = {row[0] for row in db.execute('DESCRIBE point_input').fetchall()}
        label = 'injected_label' if 'injected_label' in columns else 'label'
        score = 'fusion_logit' if 'fusion_logit' in columns else 'score'
        db.register('segment_groups', groups)
        db.execute(f'''
            CREATE VIEW points AS SELECT p.flight_id, p.segment_id, record_id, time_ns, prediction,
                p."{label}" AS truth, p."{score}" AS score, coalesce(g.group_id, '__ungrouped__') AS group_id
            FROM point_input p LEFT JOIN segment_groups g USING (segment_id)
        ''')
        aggregates = _point_metrics(db, expected)
        events = _event_details(db, detected, split)
        if (events.wrong_labels.fillna(0).ne(0).any()
                or events.scored_points.fillna(0).gt(events.n_changed_points).any()
                or int(events.hit_points.sum()) != aggregates[None]['tp']):
            raise ValueError('测试注入账本和逐点评分的实际改动标签不一致')
        peaks = db.execute('''
            SELECT flight_id, segment_id, record_id, time_ns, group_id, score, alerts
            FROM (
                SELECT *, count(*) OVER (PARTITION BY flight_id, segment_id) alerts,
                       row_number() OVER (PARTITION BY flight_id, segment_id ORDER BY score DESC, time_ns, record_id) r
                FROM points WHERE prediction=1 AND truth=0
            ) WHERE r=1 ORDER BY score DESC, record_id
        ''').fetchdf()
    point = {**aggregates.pop(None), 'available': True, 'score_field': score,
             'unscored_abnormal': int(events.n_changed_points.sum() - events.scored_points.sum())}
    point_groups = [{'group_id': group, **item} for group, item in sorted(aggregates.items())]
    if point_groups:
        write_table(pd.DataFrame(point_groups), output, 'point_metrics_by_group')
    write_table(peaks, output, 'point_false_positive_peaks')
    events['hit'] = events.hit_points.gt(0)
    write_table(events, output, event_table)
    by_type = {}
    for kind, part in events.groupby('event_type', sort=True):
        hit, total = int(part.hit.sum()), len(part)
        changed, modified_hits = int(part.n_changed_points.sum()), int(part.hit_points.sum())
        by_type[str(kind)] = {'events': total, 'hit': hit, 'missed': total - hit,
                              'recall': hit / total, 'changed_points': changed, 'hit_points': modified_hits,
                              'changed_point_recall': modified_hits / changed if changed else None,
                              'late_only': int((~part.hit & part.post_event_delay_seconds.notna()).sum())}
    context.logger.info('点级评价：%s', point)
    for item in point_groups:
        context.logger.info('逐点评价分组：%s', item)
    for kind, item in by_type.items():
        context.logger.info('异常事件识别：type=%s；%s', kind, item)
    for row in events.itertuples(index=False):
        context.logger.debug('事件明细：event=%s；type=%s；flight=%s；修改/评分/命中点=%s/%s/%s；延迟秒=%s',
                             row.event_id, row.event_type, row.flight_id, row.n_changed_points,
                             row.scored_points, row.hit_points, row.post_event_delay_seconds)
    thresholds = segments.set_index('segment_id')['threshold'].to_dict() if 'threshold' in segments else {}
    for row in peaks.groupby('group_id', sort=False).head(20).itertuples(index=False):
        context.logger.debug('逐点误报峰值：group=%s；flight=%s；segment=%s；record=%s；time_ns=%d；score=%g；'
                             '片段阈值=%s；误报点=%d', row.group_id, row.flight_id, row.segment_id, row.record_id,
                             row.time_ns, row.score, thresholds.get(row.segment_id), row.alerts)
    context.logger.info('逐点和事件诊断完成：误报片段峰值=%d；耗时=%.3fs', len(peaks), monotonic() - started)
    return {'point': point, 'point_by_group': point_groups, 'events': {
        'by_type': by_type, 'total': len(events), 'hit': int(events.hit.sum()),
        'changed_points': int(events.n_changed_points.sum()), 'hit_changed_points': int(events.hit_points.sum()),
        'post_event_window_seconds': POST_EVENT_SECONDS}}
