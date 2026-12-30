"""screen.py | 2026-12-01 | 对已规范化的观测重新标记不可解释的相邻报文突变 | Codex."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic

import duckdb

from src.app.artifacts import read_manifest
from src.app.contracts import ModuleResult, RunContext


SCREEN_TABLES = ('observations.parquet', 'flights.parquet', 'precheck_jumps.parquet',
                 'precheck_points.parquet', 'precheck_flights.parquet')

# 联合使用跳变幅度和速率。保留既有的长距离跳变判据，短间隔规则不依据单点高度或速度值。
RULES = {
    'short_interval_s': 2.,
    'gross_distance_m': 10_000., 'gross_implied_speed_mps': 1_000.,
    'short_distance_m': 2_000., 'short_implied_speed_mps': 650.,
    'speed_step_mps': 90., 'speed_rate_mps2': 100.,
    'altitude_step_m': 300., 'altitude_rate_mps': 150.,
    'reversal_window_s': 3., 'reversal_step_mps': 60., 'reversal_return_mps': 12.,
    'motion_edge_min_s': .4, 'motion_edge_max_s': 15., 'motion_window_s': 25.,
    'motion_agreement_mps': 50., 'motion_reference_error_mps': 25.,
    'speed_geometry_error_mps': 85.,
    'long_motion_edge_min_s': .75, 'long_motion_edge_max_s': 30., 'long_motion_near_edge_s': 3.,
    'long_motion_agreement_mps': 35., 'long_motion_heading_change_deg': 20.,
    'dual_altitude_interval_s': 5., 'dual_altitude_step_m': 1000.,
    'dual_zero_altitude_interval_s': 10., 'dual_zero_altitude_rate_mps': 100.,
}


def _flag_edges(db: duckdb.DuckDBPyConnection, *, ordered: bool = False) -> None:
    """用相邻边和三点局部几何证据识别报文异常，记录证据所涉点位。"""
    # 新版写入器保证航班连续且时间递增。单线程顺序扫描时，直接用相邻行，
    # 再用相邻航班 ID 切断边界。旧产物仍由 SQL 按航班排序。
    window = '()' if ordered else '(PARTITION BY flight_id ORDER BY time_ns, record_id)'
    previous_valid = 'flight_id = previous_flight_id' if ordered else 'previous_record_id IS NOT NULL'
    next_valid = 'CASE WHEN flight_id = next_flight_id THEN' if ordered else 'CASE WHEN next_record_id IS NOT NULL THEN'
    db.execute('''
        CREATE MACRO screen_distance(lat1, lon1, lat2, lon2) AS
            2 * 6371000 * asin(sqrt(least(1., greatest(0.,
                pow(sin(radians(lat2-lat1)/2),2)
                + cos(radians(lat1))*cos(radians(lat2))*pow(sin(radians(lon2-lon1)/2),2)))))
    ''')
    db.execute(f'''
        CREATE TEMP TABLE jumps AS
        WITH adjacent AS (
            SELECT flight_id, record_id, time_ns, latitude_deg, longitude_deg, speed_mps, heading_deg,
                   geometric_altitude_m, barometric_altitude_m,
                   lag(flight_id) OVER w AS previous_flight_id, lead(flight_id) OVER w AS next_flight_id,
                   lag(record_id) OVER w AS previous_record_id, lag(time_ns) OVER w AS previous_time_ns,
                   lag(latitude_deg) OVER w AS previous_latitude, lag(longitude_deg) OVER w AS previous_longitude,
                   lag(speed_mps) OVER w AS previous_speed_mps,
                   lag(heading_deg) OVER w AS previous_heading_deg,
                   lag(geometric_altitude_m) OVER w AS previous_geometric_altitude_m,
                   lag(barometric_altitude_m) OVER w AS previous_barometric_altitude_m,
                   lead(record_id) OVER w AS next_record_id, lead(time_ns) OVER w AS next_time_ns,
                   lead(latitude_deg) OVER w AS next_latitude, lead(longitude_deg) OVER w AS next_longitude,
                   lead(speed_mps) OVER w AS next_speed_mps, lead(heading_deg) OVER w AS next_heading_deg
            FROM observations
            WINDOW w AS {window}
        ), edges AS (
            SELECT * EXCLUDE (previous_flight_id, next_flight_id) REPLACE (
                       {next_valid} next_record_id END AS next_record_id,
                       {next_valid} next_time_ns END AS next_time_ns,
                       {next_valid} next_latitude END AS next_latitude,
                       {next_valid} next_longitude END AS next_longitude,
                       {next_valid} next_speed_mps END AS next_speed_mps,
                       {next_valid} next_heading_deg END AS next_heading_deg),
                   (time_ns - previous_time_ns) / 1e9 AS time_delta_s,
                   {next_valid} (next_time_ns - time_ns) / 1e9 END AS next_time_delta_s,
                   screen_distance(previous_latitude, previous_longitude, latitude_deg, longitude_deg) AS distance_m,
                   speed_mps - previous_speed_mps AS speed_delta_mps,
                   {next_valid} speed_mps - next_speed_mps END AS speed_vs_next_mps,
                   geometric_altitude_m - previous_geometric_altitude_m AS geometric_delta_m,
                   barometric_altitude_m - previous_barometric_altitude_m AS barometric_delta_m
            FROM adjacent WHERE {previous_valid}
        ), motion AS (
            SELECT *, distance_m / nullif(time_delta_s, 0) AS implied_speed_mps,
                   CASE WHEN next_time_delta_s BETWEEN $motion_edge_min_s AND $long_motion_edge_max_s
                        THEN screen_distance(latitude_deg, longitude_deg, next_latitude, next_longitude) / next_time_delta_s
                   END AS next_implied_speed_mps
            FROM edges
        ), flags AS (
            SELECT *,
                   CASE WHEN distance_m > $gross_distance_m
                                  AND distance_m > $gross_implied_speed_mps * time_delta_s AND time_delta_s > 0
                        THEN 'gross_position_jump'
                        WHEN time_delta_s <= $short_interval_s AND distance_m >= $short_distance_m
                                  AND distance_m > $short_implied_speed_mps * time_delta_s
                        THEN 'short_position_jump' END AS position_rule,
                   time_delta_s <= $short_interval_s AND abs(speed_delta_mps) >= $speed_step_mps
                       AND abs(speed_delta_mps) > $speed_rate_mps2 * time_delta_s AS speed_jump,
                   time_delta_s <= $short_interval_s AND abs(geometric_delta_m) >= $altitude_step_m
                       AND abs(geometric_delta_m) > $altitude_rate_mps * time_delta_s AS geometric_jump,
                   time_delta_s <= $short_interval_s AND abs(barometric_delta_m) >= $altitude_step_m
                       AND abs(barometric_delta_m) > $altitude_rate_mps * time_delta_s AS barometric_jump,
                   time_delta_s > $short_interval_s AND time_delta_s <= $dual_altitude_interval_s
                       AND least(abs(geometric_delta_m), abs(barometric_delta_m)) >= $dual_altitude_step_m
                       AND geometric_delta_m * barometric_delta_m > 0 AS extreme_dual_altitude_jump,
                   time_delta_s > $dual_altitude_interval_s
                       AND (time_delta_s <= $dual_zero_altitude_interval_s
                            OR least(abs(geometric_delta_m), abs(barometric_delta_m))
                               >= $dual_zero_altitude_rate_mps * time_delta_s)
                       AND least(abs(geometric_delta_m), abs(barometric_delta_m)) >= $dual_altitude_step_m
                       AND geometric_delta_m * barometric_delta_m > 0
                       AND ((geometric_altitude_m = 0 AND barometric_altitude_m = 0)
                            OR (previous_geometric_altitude_m = 0 AND previous_barometric_altitude_m = 0))
                       AS dual_zero_altitude_jump,
                   time_delta_s + next_time_delta_s <= $reversal_window_s
                       AND abs(previous_speed_mps - next_speed_mps) <= $reversal_return_mps
                       AND least(abs(speed_delta_mps), abs(speed_vs_next_mps)) >= $reversal_step_mps
                       AND speed_delta_mps * speed_vs_next_mps > 0 AS speed_reversal,
                   least(abs(speed_mps - implied_speed_mps), abs(speed_mps - next_implied_speed_mps))
                           >= $speed_geometry_error_mps
                       AND (speed_mps - implied_speed_mps) * (speed_mps - next_implied_speed_mps) > 0
                       AND ((abs(previous_speed_mps - implied_speed_mps) <= $motion_reference_error_mps
                               AND abs(speed_delta_mps) >= $reversal_step_mps)
                            OR (abs(next_speed_mps - next_implied_speed_mps) <= $motion_reference_error_mps
                               AND abs(speed_vs_next_mps) >= $reversal_step_mps)) AS speed_geometry_evidence,
                   speed_geometry_evidence AND time_delta_s BETWEEN $motion_edge_min_s AND $motion_edge_max_s
                       AND next_time_delta_s <= $motion_edge_max_s
                       AND time_delta_s + next_time_delta_s <= $motion_window_s
                       AND abs(implied_speed_mps - next_implied_speed_mps) <= $motion_agreement_mps
                       AS speed_geometry_disagreement,
                   speed_geometry_evidence AND greatest(time_delta_s, next_time_delta_s) > $motion_edge_max_s
                       AND greatest(time_delta_s, next_time_delta_s) <= $long_motion_edge_max_s
                       AND least(time_delta_s, next_time_delta_s)
                           BETWEEN $long_motion_edge_min_s AND $long_motion_near_edge_s
                       AND abs(implied_speed_mps - next_implied_speed_mps) <= $long_motion_agreement_mps
                       AND abs(((heading_deg - previous_heading_deg + 540) % 360) - 180)
                           <= $long_motion_heading_change_deg
                       AND abs(((heading_deg - next_heading_deg + 540) % 360) - 180)
                           <= $long_motion_heading_change_deg AS long_gap_speed_geometry_disagreement
            FROM motion
        )
        SELECT *, position_rule IS NOT NULL OR speed_jump OR geometric_jump OR barometric_jump
                   OR extreme_dual_altitude_jump OR dual_zero_altitude_jump AS mark_previous, list_filter([
            position_rule,
            CASE WHEN speed_jump THEN 'speed_jump' END,
            CASE WHEN geometric_jump AND barometric_jump THEN 'both_altitudes_jump'
                 WHEN geometric_jump THEN 'geometric_altitude_jump'
                 WHEN barometric_jump THEN 'barometric_altitude_jump' END,
            CASE WHEN time_delta_s = 0 THEN 'same_timestamp_conflict' END,
            CASE WHEN extreme_dual_altitude_jump THEN 'extreme_dual_altitude_jump' END,
            CASE WHEN dual_zero_altitude_jump THEN 'dual_zero_altitude_jump' END,
            CASE WHEN speed_reversal THEN 'speed_reversal' END,
            CASE WHEN speed_geometry_disagreement THEN 'speed_geometry_disagreement' END,
            CASE WHEN long_gap_speed_geometry_disagreement THEN 'long_gap_speed_geometry_disagreement' END
        ], reason -> reason IS NOT NULL) AS reasons
        FROM flags WHERE position_rule IS NOT NULL OR speed_jump OR geometric_jump OR barometric_jump
                      OR extreme_dual_altitude_jump OR dual_zero_altitude_jump
                      OR speed_reversal OR speed_geometry_disagreement
                      OR long_gap_speed_geometry_disagreement
    ''', RULES)


def _write_screen_tables(db: duckdb.DuckDBPyConnection, data: Path) -> None:
    """边异常标记两端，有三点证据的速度异常只标记中间点。"""
    db.execute('''CREATE TEMP TABLE points AS
        WITH edge_evidence AS (
            SELECT flight_id, record_id, previous_record_id, mark_previous, reasons,
                   len(reasons) = 1 AND reasons[1] = 'dual_zero_altitude_jump'
                   AND (time_delta_s > 10 OR (
                       abs((CASE WHEN geometric_altitude_m = 0 THEN previous_geometric_altitude_m
                                 ELSE geometric_altitude_m END) * 3.28084 / 25
                           - round((CASE WHEN geometric_altitude_m = 0 THEN previous_geometric_altitude_m
                                         ELSE geometric_altitude_m END) * 3.28084 / 25)) * 25 <= 1
                       AND abs((CASE WHEN barometric_altitude_m = 0 THEN previous_barometric_altitude_m
                                     ELSE barometric_altitude_m END) * 3.28084 / 25
                           - round((CASE WHEN barometric_altitude_m = 0 THEN previous_barometric_altitude_m
                                         ELSE barometric_altitude_m END) * 3.28084 / 25)) * 25 <= 1
                   )) AS artifact_candidate
            FROM jumps
        ), incident AS (
            SELECT flight_id, record_id, reasons, artifact_candidate FROM edge_evidence
            UNION ALL
            SELECT flight_id, previous_record_id, reasons, artifact_candidate
            FROM edge_evidence WHERE mark_previous
        )
        SELECT flight_id, record_id, list_sort(list_distinct(flatten(list(reasons)))) AS reasons,
               bool_and(artifact_candidate) AS artifact
        FROM incident GROUP BY flight_id, record_id
    ''')
    db.execute('''CREATE TEMP TABLE flagged_flights AS
        SELECT flights.*, suspicious_jumps FROM flights
        JOIN (SELECT flight_id, count(*) AS suspicious_jumps FROM jumps GROUP BY flight_id) j USING(flight_id)
    ''')
    queries = {
        'precheck_jumps': 'SELECT * FROM jumps ORDER BY flight_id,time_ns,record_id',
        'precheck_points': 'SELECT * FROM points ORDER BY flight_id,record_id',
        'precheck_flights': 'SELECT * FROM flagged_flights ORDER BY start_time_ns,flight_id',
    }
    for name, query in queries.items():
        db.execute(f'COPY ({query}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)', [str(data / f'{name}.parquet')])


def screen_observations(context: RunContext, manifest: Path, memory_gb: int) -> ModuleResult:
    """校验数据身份，发布共用规范表和新初筛证据，原始 Parquet 始终只读。"""
    source_manifest = read_manifest(manifest, expected_module='preprocess')
    if source_manifest['dataset_id'] != context.dataset_id or memory_gb < 1:
        raise ValueError('初筛数据集身份错误或 DuckDB 内存上限小于 1 GiB')
    source = manifest.parent / 'data'
    source_summary = json.loads((manifest.parent / 'summary.json').read_text(encoding='utf-8'))
    data = context.staging_dir / 'data'
    data.mkdir()
    for item in source.iterdir():
        if not item.is_file() or item.name.startswith('precheck_') or item.name == 'rust_validation.json':
            continue
        try:
            (data / item.name).hardlink_to(item)
        except OSError:
            shutil.copy2(item, data / item.name)
    context.logger.info('读取规范观测重新初筛：manifest=%s；线程=%d；DuckDB 内存=%dGiB',
                        manifest, context.workers, memory_gb)
    findings = screen_data(data, memory_gb, context.workers, context.logger,
                           ordered=source_summary.get('observations_order') == 'flight_time')
    return ModuleResult(summary={**source_summary, **findings, 'input_manifest': str(manifest),
                                 'precheck_enabled': True}, dependencies=(manifest,))


def screen_data(data: Path, memory_gb: int, workers: int, logger: logging.Logger, *,
                enabled: bool = True, ordered: bool = False) -> dict[str, object]:
    """对已在暂存目录中的规范观测写出初筛表，供两种入口复用。"""
    started = monotonic()
    logger.info('初筛开始：目录=%s；启用=%s；扫描方式=%s；DuckDB 内存=%dGiB',
                data, enabled, '按落盘顺序读取' if ordered else '按航班和时间排序', memory_gb)
    with TemporaryDirectory(prefix='.duckdb-', dir=data.parent) as scratch, duckdb.connect(':memory:') as db:
        db.execute('SET temp_directory = ?', [scratch])
        db.execute('SET memory_limit = ?', [f'{memory_gb}GiB'])
        db.execute('SET threads = ?', [workers])
        for name in ('observations', 'flights'):
            relation = db.read_parquet(str(data / f'{name}.parquet'))
            (relation if enabled else relation.filter('false')).create_view(name)
        if ordered:
            db.execute('SET threads = 1')
            db.execute('SET preserve_insertion_order = true')
        scan_started = monotonic()
        _flag_edges(db, ordered=ordered)
        if ordered:
            db.execute('SET threads = ?', [workers])
        reasons = dict(db.execute(
            'SELECT reason, count(*) FROM jumps, unnest(reasons) AS r(reason) GROUP BY reason ORDER BY reason'
        ).fetchall())
        logger.info('初筛边扫描完成：目录=%s；各规则标记边数=%s；耗时=%.3fs；一条边可命中多个规则',
                    data, reasons, monotonic() - scan_started)
        _write_screen_tables(db, data)
        artifacts = db.execute('SELECT count(*) FROM points WHERE artifact').fetchone()[0]
        rows, flights, flagged, edges, points = db.execute('''
            SELECT (SELECT count(*) FROM observations), (SELECT count(*) FROM flights),
                   (SELECT count(*) FROM flagged_flights), (SELECT count(*) FROM jumps), (SELECT count(*) FROM points)
        ''').fetchone()
        unknown = db.execute('SELECT count(*) FROM points ANTI JOIN flights USING(flight_id)').fetchone()[0]
        if unknown or not (flagged <= flights and edges <= points * 2):
            raise ValueError(f'初筛谱系核对失败：未知航班标记点={unknown}；已标航班={flagged}；边={edges}；点={points}')
    logger.info('初筛完成：目录=%s；启用=%s；航班=%d/%d；扫描观测=%d；标记点=%d；系统伪影点=%d；跳变边=%d；耗时=%.3fs',
                data, enabled, flagged, flights, rows, points, artifacts, edges, monotonic() - started)
    counts = {'kept_rows': rows, 'flights': flights} if enabled else {}
    return {**counts, 'precheck_enabled': enabled, 'precheck_flights': flagged, 'precheck_jumps': edges,
            'precheck_points': points, 'precheck_artifact_points': artifacts, 'rule_counts': reasons, 'rules': RULES}
