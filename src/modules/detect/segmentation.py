"""segmentation.py | 2026-11-18 | 测试航班按批读取和硬规则分段 | Codex。"""
import logging
from pathlib import Path
import duckdb
import pandas as pd
import pyarrow as pa

from src.app.tables import complete_flight_batches, parquet_batch_writer, table_path, write_table
from src.modules.segment.hard_rules import HardSegmentConfig, SEGMENT_COLUMNS, _flight_segments, assign_cells


def segment_test(observations: Path, output: Path, rules: HardSegmentConfig, logger: logging.Logger) -> dict:
    """DuckDB 排序后逐航班分段，分批写映射；只保留一个航班的观测。"""
    output.mkdir(parents=True, exist_ok=True)
    source = table_path(output, 'input_observations')
    escaped = str(source).replace("'", "''")
    rows: list[dict] = []
    points = 0
    flights = 0
    mapping_path = table_path(output, 'point_segment_map')
    with duckdb.connect(':memory:') as db, parquet_batch_writer(mapping_path, align_schema=True) as append:
        db.execute("SET memory_limit='8GiB'; SET threads=4")
        db.execute(f"COPY (SELECT * FROM read_parquet(?) WHERE split='test' ORDER BY flight_id,time_ns,record_id) TO '{escaped}' (FORMAT PARQUET,COMPRESSION ZSTD)", [str(observations)])
        reader = db.execute('SELECT * FROM read_parquet(?)', [str(source)]).to_arrow_reader(100_000)

        def save_flight(frame: pd.DataFrame) -> None:
            nonlocal points, flights
            assigned = assign_cells(frame, rules, 0)
            segments, mapping = _flight_segments(assigned, rules.min_segment_points)
            rows.extend(segments)
            table = pa.Table.from_pandas(pd.concat(mapping, ignore_index=True), preserve_index=False)
            append(table)
            points += len(frame); flights += 1
            if flights % 100 == 0:
                logger.debug('测试分段进度：航班=%d；点=%d；片段=%d', flights, points, len(rows))

        for frame in complete_flight_batches(reader):
            for _, flight in frame.groupby('flight_id', sort=False):
                save_flight(flight)
    if not rows:
        raise ValueError('inject 产物没有测试集观测')
    segments = pd.DataFrame(rows, columns=SEGMENT_COLUMNS)
    write_table(segments, output, 'segments')
    logger.info('测试集硬分段完成：航班=%d；点=%d；片段=%d', flights, points, len(rows))
    return {'points': points, 'flights': flights, 'segments': len(rows), 'cells': int(segments.cell_key.nunique()),
            'anomalous_segments': int(segments.segment_label.sum()), 'segmenter': 'hard_grid', 'time_mode': 'utc_day',
            'time_origin_ns': 0, 'hard_rules': rules.as_dict()}
