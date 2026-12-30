"""observed_m21.py | 2026-12-07 | 已修复 ADS-B 观测的有标签流水线适配 | Codex。"""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
import shutil
import tempfile
import duckdb

LOG = logging.getLogger(__name__)
DATASET = 'adsbrawdata_0521_repair_labels'


def sql(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def manifest(root: Path, module: str, upstream: Path | None = None) -> None:
    from src.app.artifacts import write_json
    files = sorted((root / 'data').glob('*.parquet'))
    outputs = [{'path': str(p.relative_to(root)), 'bytes': p.stat().st_size} for p in files]
    if module != 'preprocess':
        from src.app.artifacts import hash_file
        outputs = [{'path': str(p.relative_to(root)), 'sha256': hash_file(p), 'bytes': p.stat().st_size} for p in files]
    write_json(root / 'manifest.json', {'module': module, 'dataset_id': DATASET, 'status': 'SUCCEEDED',
              'output_validation': 'size', 'label_origin': 'repair_state_minus_one', 'synthetic_injection': False, 'outputs': outputs,
              'dependencies': [{'manifest': str(upstream)}] if upstream else []})


def setup(db: duckdb.DuckDBPyConnection, path: Path) -> None:
    db.execute("SET threads=24")
    db.execute("SET memory_limit='48GB'")
    db.execute(f"SET temp_directory={sql(path)}")


def copy(db: duckdb.DuckDBPyConnection, query: str, dest: Path) -> None:
    db.execute(f'COPY ({query}) TO {sql(dest)} (FORMAT PARQUET, COMPRESSION ZSTD)')


def prepare(source: Path, root: Path) -> None:
    destination = root / 'data'
    destination.mkdir(parents=True, exist_ok=True)
    files = sorted(source.glob('*/*_seg*.csv'))
    if len(files) != 20776:
        raise ValueError(f'5.21 轨迹文件数不一致 {len(files)}')
    summary = json.loads((source / 'summary.json').read_text())
    LOG.info('开始适配；输入=%s；轨迹=%d；预期点=%d；正例=%d', source, len(files), summary['points'], summary['suspect'])
    with tempfile.TemporaryDirectory(dir=root) as temp, duckdb.connect() as db:
        scratch = Path(temp)
        setup(db, scratch / 'spill')
        batches = []
        for start in range(0, len(files), 256):
            paths = ", ".join(map(sql, files[start:start + 256]))
            fragment = scratch / f'{start:06d}.parquet'
            copy(db, rf"""WITH parsed AS (
                SELECT regexp_extract(filename, '/([^/]+)/[^/]+$', 1) flight_id,
                    "icao号" icao, "call号" AS "call", "经度"::DOUBLE longitude_deg, "纬度"::DOUBLE latitude_deg,
                    "水平高度"::DOUBLE geometric_altitude_m, "气压高度"::DOUBLE barometric_altitude_m,
                    "航向"::DOUBLE heading_deg, "速度"::DOUBLE speed_mps,
                    epoch_ms(strptime(regexp_replace("时间", ' ([0-9]{{1,6}})$', '.\1'),
                         ['%Y-%m-%d %H:%M:%S.%f','%Y-%m-%d %H:%M:%S','%Y/%m/%d %H:%M:%S','%Y/%m/%d %H:%M'])) * 1000000 time_ns,
                    CASE state WHEN '-1' THEN 1 WHEN '0' THEN 0 WHEN '1' THEN 0 ELSE error('unexpected state') END::TINYINT injected_label
                FROM read_csv([{paths}], header=true, all_varchar=true, filename=true))
                SELECT flight_id || ':' || time_ns AS record_id,
                    row_number() OVER (PARTITION BY flight_id ORDER BY time_ns)::BIGINT source_row_index, *
                FROM parsed ORDER BY flight_id,time_ns""", fragment)
            batches.append(fragment)
            LOG.info('CSV 转换批次完成；输入=%s；已完成轨迹=%d/%d；分块=%s', source, min(len(files), start+256), len(files), fragment)
        observations = destination / 'observations.parquet'
        copy(db, f"SELECT * FROM read_parquet([{', '.join(map(sql,batches))}])", observations)
        db.execute(f'CREATE VIEW obs AS SELECT * FROM read_parquet({sql(observations)})')
        copy(db, """SELECT flight_id, min(icao) icao, min("call") AS "call", 0::BIGINT flight_ordinal_for_identity, count(*) records,
                    min(time_ns) start_time_ns, max(time_ns) end_time_ns
                    FROM obs GROUP BY flight_id ORDER BY flight_id""", destination / 'flights.parquet')
        copy(db, 'SELECT flight_id FROM obs LIMIT 0', destination / 'precheck_flights.parquet')
        copy(db, 'SELECT flight_id, record_id, false artifact FROM obs LIMIT 0', destination / 'precheck_points.parquet')
        points, positive, invalid = db.execute('SELECT count(*), sum(injected_label), count(*) FILTER (WHERE time_ns IS NULL OR NOT isfinite(longitude_deg) OR NOT isfinite(latitude_deg)) FROM obs').fetchone()
        if (points, positive, invalid) != (summary['points'], summary['suspect'], 0):
            raise ValueError(f'观测数量不一致，点={points}，正例={positive}，无效={invalid}')
    (root / 'summary.json').write_text(json.dumps({'flight_gap_seconds': 1800, 'tracks': len(files),
                                    'points': points, 'positives': positive, 'label_origin': 'repair_state_minus_one'}))
    manifest(root, 'preprocess')
    LOG.info('适配完成；输入=%s；轨迹=%d；点=%d；正例=%d；清单=%s', source,len(files),points,positive,root/'manifest.json')


def labels(source: Path, root: Path) -> None:
    """只封装现有标签和专家 Parquet，沿用既有下游清单接口。"""
    from src.app.artifacts import read_upstream
    global DATASET
    DATASET = json.loads(source.read_text())['dataset_id']
    segment = read_upstream(source, 'segment')
    split = read_upstream(segment, 'split')
    preprocess = read_upstream(split, 'preprocess')
    data = root / 'data'
    data.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp, duckdb.connect() as db:
        setup(db, Path(temp))
        tables = {'obs': (preprocess, 'observations'), 'splits': (split, 'splits'),
                  'segments': (segment, 'segments'), 'train_assignment': (source, 'train_assignments'),
                  'val_assignment': (source, 'validation_assignments')}
        for name, (parent, filename) in tables.items():
            db.execute(f'CREATE VIEW {name} AS SELECT * FROM read_parquet({sql(parent.parent / "data" / (filename + ".parquet"))})')
        db.execute('CREATE TEMP TABLE positives AS SELECT record_id,flight_id,source_row_index-1 point_index,time_ns FROM obs WHERE injected_label=1')
        db.execute('CREATE TEMP TABLE bad_flights AS SELECT DISTINCT flight_id FROM positives')
        db.execute('''CREATE TEMP TABLE runs AS
            WITH marked AS (
                SELECT p.*, f.split, coalesce(s.segment_id,'') segment_id
                FROM positives p JOIN splits f USING(flight_id)
                LEFT JOIN segments s ON p.flight_id=s.flight_id AND p.point_index>=s.start_index
                                      AND p.point_index<s.end_index_exclusive
            ), grouped AS (
                SELECT *, point_index-row_number() OVER (PARTITION BY flight_id,segment_id ORDER BY point_index) AS run_gap FROM marked
            )
            SELECT 'observed:'||flight_id||':'||min(point_index) event_id, flight_id, segment_id, split,
                   'observed_repair_state' event_type, count(*) n_changed_points,
                   to_json(list(record_id ORDER BY point_index))::VARCHAR changed_record_ids_json,
                   min(time_ns) start_time_ns,max(time_ns) last_affected_time_ns
            FROM grouped GROUP BY flight_id,segment_id,split,run_gap''')
        copy(db, 'SELECT * FROM runs ORDER BY flight_id,start_time_ns', data / 'injection_events.parquet')
        db.execute('''CREATE TEMP TABLE observed_segments AS
            SELECT s.* EXCLUDE(segment_label,precheck_segment), (r.segment_id IS NOT NULL)::INTEGER segment_label,
                   (r.segment_id IS NOT NULL)::INTEGER precheck_segment
            FROM segments s LEFT JOIN (SELECT DISTINCT segment_id FROM runs WHERE segment_id<>'') r USING(segment_id)''')
        copy(db, 'SELECT * FROM observed_segments', data / 'segments.parquet')
        LOG.info('现有标签入账；分区事件、点数=%s', db.execute('SELECT split,count(*),sum(n_changed_points) FROM runs GROUP BY split ORDER BY split').fetchall())
        # 源观测已按航班、时间排序。保留这个顺序，供下游逐航班流式评分。
        combined = data / 'observations.parquet'
        if not combined.exists():
            staged = Path(temp) / combined.name
            copy(db, '''SELECT o.*, f.split, (b.flight_id IS NOT NULL)::TINYINT flight_label,
                       o.injected_label AS precheck_label, 'observed'::VARCHAR injection_plan
                       FROM obs o JOIN splits f USING(flight_id) LEFT JOIN bad_flights b USING(flight_id)
                       ORDER BY o.flight_id,o.time_ns''', staged)
            staged.rename(combined)
        else:
            LOG.info('复用已落盘分区观测；文件=%s', combined)
        observations = sql(data / 'observations.parquet')
        db.execute('''CREATE TEMP TABLE assigned AS
                       SELECT group_id,segment_id FROM train_assignment
                       UNION ALL SELECT group_id,segment_id FROM val_assignment''')
        experts = data / 'experts'
        experts.mkdir(exist_ok=True)
        groups = db.execute('SELECT DISTINCT group_id FROM assigned ORDER BY group_id').fetchall()
        expected = db.execute('SELECT sum(points) FROM observed_segments SEMI JOIN assigned USING(segment_id)').fetchone()[0]
        parts = Path(temp) / 'expert_parts'
        db.execute(f'''COPY (WITH selected AS (
                SELECT s.*, a.group_id FROM observed_segments s JOIN assigned a USING(segment_id)
            ) SELECT s.group_id,s.segment_id,s.segment_label,s.precheck_segment,o.record_id,o.flight_id,o.time_ns,
                o.longitude_deg,o.latitude_deg,o.geometric_altitude_m,o.barometric_altitude_m,o.heading_deg,o.speed_mps,
                o.split,o.flight_label,o.injected_label,o.precheck_label
            FROM read_parquet({observations}) o JOIN selected s
              ON o.flight_id=s.flight_id AND o.source_row_index-1>=s.start_index AND o.source_row_index-1<s.end_index_exclusive)
            TO {sql(parts)} (FORMAT PARQUET,COMPRESSION ZSTD,PARTITION_BY(group_id))''')
        total = 0
        for index, (name,) in enumerate(groups, 1):
            output = experts / f'group_id={name}'
            output.mkdir(exist_ok=True)
            query = f'SELECT * FROM read_parquet({sql(parts / f"group_id={name}" / "*.parquet")}, hive_partitioning=false) ORDER BY segment_id,time_ns,record_id'
            points = db.execute(f'COPY ({query}) TO {sql(output / "data_0.parquet")} (FORMAT PARQUET,COMPRESSION ZSTD)').fetchone()[0]
            total += points
            LOG.info('按专家归集完成；专家=%s；进度=%d/%d；点=%d；输出=%s', name,index,len(groups),points,output)
        if total != expected:
            raise ValueError(f'专家归集点数不符 {total}/{expected}')
        shutil.rmtree(parts)
        coverage = db.execute(f'SELECT split, count(*),sum(injected_label),count(DISTINCT flight_id) FROM read_parquet({observations}) GROUP BY split ORDER BY split').fetchall()
        if tuple(sum(item[i] for item in coverage) for i in (1, 2)) != db.execute('SELECT count(*),sum(injected_label) FROM obs').fetchone():
            raise ValueError(f'分区观测和现有标签不守恒 {coverage}')
        (root / 'summary.json').write_text(json.dumps({'synthetic_injection':False, 'label_origin':'repair_state_minus_one',
                                              'partition_points_positives_flights':coverage,'expert_points':total}))
    manifest(root, 'inject', source)
    LOG.info('无注入数据适配完成；分区点数、正例、轨迹=%s；专家数=%d；清单=%s',coverage,len(groups),root/'manifest.json')


def routing(source: Path, root: Path) -> None:
    """为正式 Rust 分段提供有效网格坐标。模型输入仍引用未限幅的观测。"""
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp, duckdb.connect() as db:
        setup(db, Path(temp))
        view = f'read_parquet({sql(source)})'
        count = db.execute(f'SELECT count(*) FROM {view} WHERE latitude_deg NOT BETWEEN -90 AND 90 OR longitude_deg NOT BETWEEN -180 AND 180').fetchone()[0]
        copy(db, f'''SELECT record_id,flight_id,icao,"call",time_ns,
                     greatest(-180.,least(180.,longitude_deg)) AS longitude_deg,
                     greatest(-90.,least(90.,latitude_deg)) AS latitude_deg,geometric_altitude_m FROM {view}''',
             root / 'routing_observations.parquet')
    LOG.info('分组坐标适配完成；输入=%s；越界坐标点=%d；分组表=%s；保留原始模型输入', source,count,root/'routing_observations.parquet')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare','labels','routing'])
    parser.add_argument('source', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--log', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(filename=args.log, level=logging.INFO, encoding='utf-8', datefmt='%Y-%m-%d %H:%M:%S%z',
                        format='%(asctime)s %(filename)s:%(lineno)d %(levelname)s pid=%(process)d tid=%(thread)d %(message)s')
    try:
        {'prepare': prepare, 'labels': labels, 'routing': routing}[args.mode](args.source.resolve(), args.root.resolve())
    except Exception:
        LOG.exception('处理失败；阶段=%s；输入=%s；输出=%s', args.mode,args.source,args.root)
        raise


if __name__ == '__main__':
    main()
