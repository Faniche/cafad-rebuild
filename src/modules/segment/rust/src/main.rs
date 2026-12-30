//! main.rs | 2026-11-17 | 流式读取航班、并行切分并写出片段元数据 | Codex
mod parallel;
mod rules;

use chrono::{DateTime, Utc};
use duckdb::Connection;
use rules::{Point, Rules};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{env, fs, fs::File, path::Path};

type Error = Box<dyn std::error::Error + Send + Sync>;
const FLIGHTS_PER_BATCH: usize = 64;
const POINTS_PER_BATCH: usize = 500_000;
const COLUMNS: [&str; 28] = ["segment_id", "flight_id", "icao", "call", "ordinal", "cell_key", "height_band", "time_bucket", "longitude_cell", "latitude_cell", "start_index", "end_index_exclusive", "points", "start_time", "end_time", "duration_seconds", "start_longitude_deg", "start_latitude_deg", "end_longitude_deg", "end_latitude_deg", "span_km", "start_altitude_m", "end_altitude_m", "altitude_difference_m", "segment_label", "precheck_segment", "split", "injection_plan"];

struct Flight { id: String, icao: String, call: String, split: String, plan: String, label: i64, suspicious: Vec<usize> }
fn sql_path(value: &str) -> String { format!("'{}'", value.replace('\'', "''")) }
fn timestamp(ns: i64) -> Result<String, Error> {
    let date = DateTime::<Utc>::from_timestamp(ns.div_euclid(1_000_000_000), ns.rem_euclid(1_000_000_000) as u32).ok_or("时间越界")?;
    Ok(date.to_rfc3339())
}
fn val(raw: &Value, key: &str) -> Result<f64, Error> {
    let v = raw[key].as_f64().ok_or_else(|| format!("缺少参数 {key}"))?;
    if !v.is_finite() { return Err(format!("参数 {key} 不是有限数").into()); }
    Ok(v)
}
fn flush(writer: &mut csv::Writer<File>, meta: &mut Vec<Flight>, batches: &mut Vec<Vec<Point>>,
         rules: &Rules, minimum: usize, workers: usize, progress: &mut rusqlite::Connection) -> Result<(usize, usize), Error> {
    if meta.is_empty() { return Ok((0, 0)); }
    let result = parallel::split_batch(batches, rules, workers)?;
    let transaction = progress.transaction()?;
    let mut count = 0;
    let mut raw_count = 0;
    for (flight, mut segments) in meta.iter().zip(result) {
        let before = segments.len();
        raw_count += before;
        rules::merge_short_segments(&mut segments, minimum);
        if before != segments.len() {
            tracing::debug!(pid=std::process::id(), "航班={}；短段合并下限={minimum}；合并前={before}；合并后={}", flight.id, segments.len());
        }
        for (ordinal, s) in segments.into_iter().enumerate() {
            let c = s.cell;
            let cell = format!("h{}_t{}_x{}_y{}", c.height_band, c.time_bucket, c.longitude_cell, c.latitude_cell);
            let id = format!("{:x}", Sha256::digest(format!("{}|{}|{}|{}", flight.id, ordinal, cell, s.start.time_ns).as_bytes()));
            transaction.execute("INSERT INTO segments VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20)",
                rusqlite::params![&id[..24], flight.id, flight.icao, flight.call, cell, c.height_band, c.time_bucket, c.longitude_cell, c.latitude_cell,
                    (s.end_index_exclusive-s.start_index) as i64, timestamp(s.start.time_ns)?, timestamp(s.end.time_ns)?,
                    (s.end.time_ns-s.start.time_ns) as f64/1e9, s.start.longitude_deg, s.start.latitude_deg, s.end.longitude_deg,
                    s.end.latitude_deg, s.span_km, s.start.altitude_m, s.end.altitude_m])?;
            writer.write_record([id[..24].to_owned(), flight.id.clone(), flight.icao.clone(), flight.call.clone(), ordinal.to_string(), cell,
                c.height_band.to_string(), c.time_bucket.to_string(), c.longitude_cell.to_string(), c.latitude_cell.to_string(),
                s.start_index.to_string(), s.end_index_exclusive.to_string(), (s.end_index_exclusive-s.start_index).to_string(),
                timestamp(s.start.time_ns)?, timestamp(s.end.time_ns)?, ((s.end.time_ns-s.start.time_ns) as f64/1e9).to_string(),
                s.start.longitude_deg.to_string(), s.start.latitude_deg.to_string(), s.end.longitude_deg.to_string(),
                s.end.latitude_deg.to_string(), s.span_km.to_string(), s.start.altitude_m.to_string(), s.end.altitude_m.to_string(),
                (s.end.altitude_m-s.start.altitude_m).to_string(), flight.label.to_string(), if flight.suspicious.iter().any(|i|*i>=s.start_index && *i<s.end_index_exclusive) {"1"} else {"0"}.into(), flight.split.clone(), flight.plan.clone()])?;
            count += 1;
        }
    }
    writer.flush()?; transaction.commit()?; meta.clear(); batches.clear(); Ok((raw_count, count))
}

fn run() -> Result<(), Error> {
    let config = env::args_os().nth(1).ok_or("缺少配置文件")?;
    let raw: Value = serde_json::from_reader(File::open(config)?)?;
    let rule = &raw["rules"];
    let minimum = rule["min_segment_points"].as_u64().filter(|&n| n > 0).ok_or("缺少有效的分段点数下限")? as usize;
    let seconds = |name| -> Result<u32, Error> { let n = val(rule, name)?; if n < 1.0 || n > 86400.0 || n.fract() != 0.0 { return Err(format!("{name} 必须为 1 至 86400 的整数秒").into()); } Ok(n as u32) };
    let rules = Rules { altitude_bounds_m: [val(rule,"lower_height_m")?, val(rule,"upper_height_m")?],
        time_seconds: [seconds("low_time_bucket_seconds")?, seconds("middle_time_bucket_seconds")?, seconds("high_time_bucket_seconds")?],
        grid_degrees: [val(rule,"low_grid_degrees")?, val(rule,"middle_grid_degrees")?, val(rule,"high_grid_degrees")?] };
    rules.validate()?;
    let source = raw["observations"].as_str().ok_or("缺少观测文件")?;
    let splits = raw["splits"].as_str().ok_or("缺少划分文件")?;
    let precheck = raw["precheck_points"].as_str().ok_or("缺少初筛点位文件")?;
    let output = raw["destination"].as_str().ok_or("缺少输出目录")?;
    let workers = raw["workers"].as_u64().ok_or("缺少线程配额")? as usize;
    let memory = raw["memory_gb"].as_u64().ok_or("缺少内存上限")?;
    if workers == 0 || memory == 0 { return Err("线程及内存上限必须为正".into()); }
    fs::create_dir_all(output)?;
    let mut progress = rusqlite::Connection::open(Path::new(output).join("segment_progress.sqlite"))?;
    progress.execute_batch("PRAGMA journal_mode=WAL; CREATE TABLE segments (segment_id TEXT PRIMARY KEY, flight_id TEXT NOT NULL, icao TEXT NOT NULL, call TEXT NOT NULL, cell_key TEXT NOT NULL, height_band INTEGER NOT NULL, time_bucket INTEGER NOT NULL, longitude_cell INTEGER NOT NULL, latitude_cell INTEGER NOT NULL, points INTEGER NOT NULL, start_time TEXT NOT NULL, end_time TEXT NOT NULL, duration_seconds REAL NOT NULL, start_longitude_deg REAL NOT NULL, start_latitude_deg REAL NOT NULL, end_longitude_deg REAL NOT NULL, end_latitude_deg REAL NOT NULL, span_km REAL NOT NULL, start_altitude_m REAL NOT NULL, end_altitude_m REAL NOT NULL)")?;
    let db = Connection::open_in_memory()?;
    db.execute_batch(&format!("SET threads={workers}; SET memory_limit='{memory}GiB'; SET temp_directory={};", sql_path(&format!("{output}/.spill"))))?;
    let duplicate_splits: i64 = db.query_row(&format!("SELECT count(*) FROM (SELECT flight_id FROM read_parquet({}) GROUP BY flight_id HAVING count(*) <> 1)", sql_path(splits)), [], |row| row.get(0))?;
    if duplicate_splits != 0 { return Err("split 表含重复航班 ID".into()); }
    let csv_path = Path::new(output).join(".segments.csv");
    let mut writer = csv::Writer::from_path(&csv_path)?;
    writer.write_record(COLUMNS)?;
    let sql = format!("SELECT o.flight_id,o.icao,o.call,s.split,s.injection_plan,o.time_ns,o.longitude_deg,o.latitude_deg,o.geometric_altitude_m,p.record_id IS NOT NULL,s.flight_label FROM read_parquet({}) o JOIN read_parquet({}) s USING (flight_id) LEFT JOIN read_parquet({}) p USING (flight_id,record_id) WHERE s.split IN ('train','val') ORDER BY o.flight_id,o.time_ns,o.record_id", sql_path(source), sql_path(splits), sql_path(precheck));
    tracing::info!(pid=std::process::id(), "开始按航班读取与排序；线程配额={workers}；内存上限={memory}GiB");
    let mut meta: Vec<Flight> = Vec::new(); let mut batches: Vec<Vec<Point>> = Vec::new();
    let mut points = 0usize; let mut flights = 0usize; let mut segments = 0usize; let mut batch_points = 0usize;
    let mut hard_segments = 0usize;
    {
        let mut stmt = db.prepare(&sql)?; let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            if meta.last().is_none_or(|last| last.id != id) {
                if !meta.is_empty() && (meta.len() >= FLIGHTS_PER_BATCH || batch_points >= POINTS_PER_BATCH) {
                    flights += meta.len();
                    let (before, after) = flush(&mut writer, &mut meta, &mut batches, &rules, minimum, workers, &mut progress)?;
                    hard_segments += before; segments += after; batch_points = 0;
                    tracing::info!(pid=std::process::id(), "已切分航班={flights}；片段={segments}；观测={points}");
                }
                meta.push(Flight { id, icao: row.get(1)?, call: row.get(2)?, split: row.get(3)?, plan: row.get(4)?, label: row.get(10)?, suspicious: Vec::new() });
                batches.push(Vec::new());
            }
            if row.get::<_,bool>(9)? { meta.last_mut().ok_or("航班队列为空")?.suspicious.push(batches.last().ok_or("航班队列为空")?.len()); }
            batches.last_mut().ok_or("航班队列为空")?.push(Point { time_ns: row.get(5)?, longitude_deg: row.get(6)?, latitude_deg: row.get(7)?, altitude_m: row.get(8)? });
            points += 1; batch_points += 1;
        }
    }
    flights += meta.len();
    let (before, after) = flush(&mut writer, &mut meta, &mut batches, &rules, minimum, workers, &mut progress)?;
    hard_segments += before; segments += after;
    if points == 0 { return Err("训练和验证集没有观测".into()); }
    drop(writer); drop(progress);
    let csv = sql_path(csv_path.to_str().ok_or("输出路径无效")?);
    let parquet_path = Path::new(output).join("segments.parquet");
    let parquet = sql_path(parquet_path.to_str().ok_or("输出路径无效")?);
    let types = "{'segment_id':'VARCHAR','flight_id':'VARCHAR','icao':'VARCHAR','call':'VARCHAR','ordinal':'BIGINT','cell_key':'VARCHAR','height_band':'INTEGER','time_bucket':'INTEGER','longitude_cell':'INTEGER','latitude_cell':'INTEGER','start_index':'BIGINT','end_index_exclusive':'BIGINT','points':'BIGINT','start_time':'VARCHAR','end_time':'VARCHAR','duration_seconds':'DOUBLE','start_longitude_deg':'DOUBLE','start_latitude_deg':'DOUBLE','end_longitude_deg':'DOUBLE','end_latitude_deg':'DOUBLE','span_km':'DOUBLE','start_altitude_m':'DOUBLE','end_altitude_m':'DOUBLE','altitude_difference_m':'DOUBLE','segment_label':'INTEGER','precheck_segment':'INTEGER','split':'VARCHAR','injection_plan':'VARCHAR'}";
    db.execute_batch(&format!("COPY (SELECT * FROM read_csv({csv}, header=true, columns={types})) TO {parquet} (FORMAT PARQUET, COMPRESSION ZSTD)"))?;
    let (count, point_sum, cells, unique, bad, anomalous): (i64,i64,i64,i64,i64,i64) = db.query_row(&format!("SELECT count(*),sum(points),count(DISTINCT cell_key),count(DISTINCT segment_id),count(*) FILTER (WHERE points <> end_index_exclusive-start_index OR points <= 0),count(*) FILTER (WHERE segment_label=1) FROM read_parquet({parquet})"), [], |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?,row.get(4)?,row.get(5)?)))?;
    let bad_labels:i64=db.query_row(&format!("SELECT count(*) FROM read_parquet({parquet}) s JOIN read_parquet({}) f USING(flight_id) WHERE s.segment_label<>f.flight_label OR s.precheck_segment NOT IN (0,1) OR (s.precheck_segment=1 AND s.segment_label<>1)",sql_path(splits)),[],|r|r.get(0))?;
    if count != segments as i64 || point_sum != points as i64 || unique != count || bad != 0 || bad_labels != 0 { return Err(format!("片段验收失败：片段={count}；点数={point_sum}；无效区间={bad}；标签不一致={bad_labels}").into()); }
    fs::remove_file(csv_path)?;
    serde_json::to_writer(File::create(Path::new(output).join("rust_summary.json"))?, &json!({"points":points,"flights":flights,"hard_segments":hard_segments,"segments":segments,"cells":cells,"anomalous_segments":anomalous,"segmenter":"hard_grid","time_mode":"utc_day","time_origin_ns":0,"hard_rules":rule}))?;
    tracing::info!(pid=std::process::id(), "分段验收完成：航班={flights}；片段={segments}；观测={points}");
    Ok(())
}
fn main() {
    let level = env::var("CAFAD_RUST_LOG_LEVEL").unwrap_or_else(|_| "info".into());
    tracing_subscriber::fmt().json().with_thread_ids(true).with_file(true).with_line_number(true)
        .with_env_filter(tracing_subscriber::EnvFilter::new(level)).with_writer(std::io::stderr).init();
    if let Err(error) = run() { tracing::error!(pid=std::process::id(), "Rust 分段失败：{error}"); std::process::exit(1); }
}
