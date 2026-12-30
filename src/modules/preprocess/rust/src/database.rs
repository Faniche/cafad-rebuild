//! database.rs | 2026-11-17 | 有序航班处理、顺序写入 Parquet 和行数验收 | Codex
use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int64Array, Int8Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use crossbeam_channel::bounded;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use crate::{corrections, Error, Identity, Observation, Parsed, Rejection};
use corrections::{SpeedCorrection, SpeedRepair};

struct Flight {
    id: String,
    ordinal: usize,
    points: Vec<Observation>,
    corrections: Vec<corrections::Correction>,
}

struct Prepared {
    identity: Identity,
    flights: Vec<Flight>,
    rejected: Vec<Rejection>,
    isolated: usize,
    isolated_rows: usize,
}

fn prepare(
    identity: Identity, mut rows: Vec<Observation>, gap_ns: f64, minimum: usize, speed: SpeedRepair<'_>, altitude: bool,
) -> Prepared {
    rows.sort_unstable_by_key(|p| (p.time, p.row));
    let mut rejected = Vec::new();
    rows.dedup_by(|point, prev| {
        if point.time != prev.time { return false; }
        rejected.push((point.row, "duplicate_timestamp_within_identity"));
        true
    });
    let (icao, call) = &identity;
    let identity_json = format!("[{}, {}, ", json!(icao), json!(call));
    let mut flights = Vec::new();
    let mut isolated = 0;
    let mut isolated_rows = 0;
    let mut start = 0;
    let mut ordinal = 0;
    for end in 1..=rows.len() {
        if end < rows.len() && (rows[end].time as i128 - rows[end - 1].time as i128) as f64 <= gap_ns { continue; }
        let sequence = &rows[start..end];
        if sequence.len() < minimum {
            isolated += 1;
            isolated_rows += sequence.len();
            rejected.extend(sequence.iter().map(|p| (p.row, "flight_records_below_minimum")));
        } else {
            // 沿用原航班 ID 的序列化，历史航班范围用同一个身份键。
            let hash = format!("{:x}", Sha256::digest(format!("{identity_json}{}]", sequence[0].time)));
            let mut points = sequence.to_vec();
            let id = hash[..24].to_owned();
            let corrections = corrections::apply(&mut points, speed, altitude, &id);
            flights.push(Flight { id, ordinal, points, corrections });
        }
        start = end;
        ordinal += 1;
    }
    Prepared { identity, flights, rejected, isolated, isolated_rows }
}

const OBSERVATIONS: &[(&str, DataType)] = &[
    ("record_id", DataType::Utf8), ("source_row_index", DataType::Int64), ("flight_id", DataType::Utf8),
    ("icao", DataType::Utf8), ("call", DataType::Utf8), ("time_ns", DataType::Int64),
    ("longitude_deg", DataType::Float64), ("latitude_deg", DataType::Float64),
    ("geometric_altitude_m", DataType::Float64), ("barometric_altitude_m", DataType::Float64),
    ("heading_deg", DataType::Float64), ("speed_mps", DataType::Float64), ("injected_label", DataType::Int8),
];
const FLIGHTS: &[(&str, DataType)] = &[
    ("flight_id", DataType::Utf8), ("icao", DataType::Utf8), ("call", DataType::Utf8),
    ("flight_ordinal_for_identity", DataType::Int64), ("records", DataType::Int64),
    ("start_time_ns", DataType::Int64), ("end_time_ns", DataType::Int64),
];
const REJECTIONS: &[(&str, DataType)] = &[("source_row_index", DataType::Int64), ("reason", DataType::Utf8)];
const CORRECTIONS: &[(&str, DataType)] = &[
    ("record_id", DataType::Utf8), ("source_row_index", DataType::Int64), ("flight_id", DataType::Utf8),
    ("time_ns", DataType::Int64), ("original_speed_mps", DataType::Float64),
    ("corrected_speed_mps", DataType::Float64), ("speed_reference_mps", DataType::Float64),
    ("speed_unit_corrected", DataType::Boolean), ("original_geometric_altitude_m", DataType::Float64),
    ("corrected_geometric_altitude_m", DataType::Float64), ("geometric_zero_invalid", DataType::Boolean),
    ("geometric_altitude_corrected", DataType::Boolean), ("original_barometric_altitude_m", DataType::Float64),
    ("corrected_barometric_altitude_m", DataType::Float64), ("barometric_zero_invalid", DataType::Boolean),
    ("barometric_altitude_corrected", DataType::Boolean), ("correction_reason", DataType::Utf8),
    ("speed_displacement_corrected", DataType::Boolean),
];

struct Table {
    name: &'static str,
    schema: Arc<Schema>,
    writer: ArrowWriter<File>,
    rows: usize,
    started: Instant,
}

impl Table {
    fn new(path: &Path, name: &'static str, fields: &[(&str, DataType)]) -> Result<Self, Error> {
        let schema = Arc::new(Schema::new(fields.iter().map(|(name, kind)|
            Field::new(*name, kind.clone(), *name == "speed_reference_mps")).collect::<Vec<_>>()));
        let file = path.join(format!("{name}.parquet"));
        let props = WriterProperties::builder().set_compression(Compression::ZSTD(ZstdLevel::default()))
            .set_max_row_group_row_count(Some(131_072)).build();
        let writer = ArrowWriter::try_new(File::create(&file)?, schema.clone(), Some(props))?;
        tracing::info!(pid = std::process::id(), "创建 Parquet 写入器：表={name}；路径={}", file.display());
        Ok(Self { name, schema, writer, rows: 0, started: Instant::now() })
    }

    fn write(&mut self, columns: Vec<ArrayRef>) -> Result<(), Error> {
        let batch = RecordBatch::try_new(self.schema.clone(), columns)?;
        self.writer.write(&batch)?;
        self.rows += batch.num_rows();
        Ok(())
    }

    fn finish(self) -> Result<usize, Error> {
        let metadata = self.writer.close()?;
        if metadata.file_metadata().num_rows() != self.rows as i64 {
            return Err(format!("Parquet 行数不符：表={}；元数据={}；实际提交={}", self.name,
                metadata.file_metadata().num_rows(), self.rows).into());
        }
        tracing::info!(pid = std::process::id(), "Parquet 写入完成：表={}；行数={}；行组={}；耗时={:.2}s",
            self.name, self.rows, metadata.num_row_groups(), self.started.elapsed().as_secs_f64());
        Ok(self.rows)
    }
}

fn ints(values: impl Iterator<Item = i64>) -> ArrayRef { Arc::new(Int64Array::from_iter_values(values)) }
fn floats(values: impl Iterator<Item = f64>) -> ArrayRef { Arc::new(Float64Array::from_iter_values(values)) }
fn texts<T: AsRef<str>>(values: impl Iterator<Item = T>) -> ArrayRef { Arc::new(StringArray::from_iter_values(values)) }
fn flags(values: impl Iterator<Item = bool>) -> ArrayRef { Arc::new(BooleanArray::from_iter(values.map(Some))) }

fn write_flight(table: &mut Table, flight: &Flight, identity: &Identity) -> Result<(), Error> {
    let p = &flight.points;
    table.write(vec![
        texts(p.iter().map(|row| format!("{}:{}", flight.id, row.time))),
        ints(p.iter().map(|row| row.row as i64)),
        texts(std::iter::repeat_n(flight.id.as_str(), p.len())),
        texts(std::iter::repeat_n(identity.0.as_str(), p.len())),
        texts(std::iter::repeat_n(identity.1.as_str(), p.len())),
        ints(p.iter().map(|row| row.time)),
        floats(p.iter().map(|row| row.lon)),
        floats(p.iter().map(|row| row.lat)),
        floats(p.iter().map(|row| row.geo)),
        floats(p.iter().map(|row| row.baro)),
        floats(p.iter().map(|row| row.heading)),
        floats(p.iter().map(|row| row.speed)),
        Arc::new(Int8Array::from_iter_values(std::iter::repeat_n(0, p.len()))),
    ])
}

fn write_corrections(table: &mut Table, flight: &Flight, counts: &mut [usize; 4], repair_altitude: bool) -> Result<(), Error> {
    let audits = &flight.corrections;
    if audits.is_empty() { return Ok(()); }
    let fixed = |a: &corrections::Correction| flight.points[a.index];
    let reasons: Vec<_> = audits.iter().map(|a| {
        let point = fixed(a);
        let geo = a.geometric_invalid && a.original.geo != point.geo;
        let baro = a.barometric_invalid && a.original.baro != point.baro;
        counts[0] += usize::from(a.speed_correction == Some(SpeedCorrection::MixedUnits));
        counts[1] += usize::from(geo);
        counts[2] += usize::from(baro);
        counts[3] += usize::from(a.speed_correction == Some(SpeedCorrection::Displacement));
        let mut reasons = Vec::new();
        match a.speed_correction {
            Some(SpeedCorrection::MixedUnits) => reasons.push("mixed_speed_kmh_to_mps"),
            Some(SpeedCorrection::Displacement) => reasons.push("speed_displacement_reference"),
            None => {}
        }
        if repair_altitude && a.geometric_invalid {
            reasons.push(if geo { "geometric_zero_placeholder" } else { "geometric_zero_unresolved" });
        }
        if repair_altitude && a.barometric_invalid {
            reasons.push(if baro { "barometric_zero_placeholder" } else { "barometric_zero_unresolved" });
        }
        reasons.join(",")
    }).collect();
    let values = || audits.iter();
    table.write(vec![
        texts(values().map(|a| format!("{}:{}", flight.id, a.original.time))),
        ints(values().map(|a| a.original.row as i64)),
        texts(std::iter::repeat_n(flight.id.as_str(), audits.len())),
        ints(values().map(|a| a.original.time)),
        floats(values().map(|a| a.original.speed)),
        floats(values().map(|a| fixed(a).speed)),
        Arc::new(Float64Array::from_iter(values().map(|a| a.speed_reference))),
        flags(values().map(|a| a.speed_correction == Some(SpeedCorrection::MixedUnits))),
        floats(values().map(|a| a.original.geo)),
        floats(values().map(|a| fixed(a).geo)),
        flags(values().map(|a| a.geometric_invalid)),
        flags(values().map(|a| a.geometric_invalid && a.original.geo != fixed(a).geo)),
        floats(values().map(|a| a.original.baro)),
        floats(values().map(|a| fixed(a).baro)),
        flags(values().map(|a| a.barometric_invalid)),
        flags(values().map(|a| a.barometric_invalid && a.original.baro != fixed(a).baro)),
        texts(reasons.iter()),
        flags(values().map(|a| a.speed_correction == Some(SpeedCorrection::Displacement))),
    ])
}

fn write_rejections(table: &mut Table, rows: &[Rejection], short_reason: &str) -> Result<(), Error> {
    if rows.is_empty() { return Ok(()); }
    table.write(vec![ints(rows.iter().map(|(row, _)| *row as i64)),
        texts(rows.iter().map(|(_, reason)| if *reason == "flight_records_below_minimum" { short_reason } else { *reason }))])
}

pub fn assemble(raw: &Value, path: &Path, parsed: Parsed, input_rows: usize) -> Result<Value, Error> {
    let workers = raw["workers"].as_u64().ok_or("缺少线程数")? as usize;
    let gap = raw["flight_gap_seconds"].as_f64().ok_or("缺少航班切分间隔")?;
    let minimum = raw["minimum_flight_records"].as_u64().ok_or("缺少最少观测数")? as usize;
    if workers == 0 || minimum == 0 || !gap.is_finite() || gap <= 0.0 { return Err("预处理航班参数无效".into()); }
    let repair_units = raw["repair_mixed_speed_units"].as_bool().unwrap_or(false);
    let profile = if raw["repair_speed_by_displacement"].as_bool().unwrap_or(false) {
        Some(corrections::speed_displacement::Reference::load()?)
    } else { None };
    let speed = match &profile {
        Some(reference) => SpeedRepair::Displacement(reference),
        None if repair_units => SpeedRepair::MixedUnits,
        None => SpeedRepair::Disabled,
    };
    let altitude = raw["repair_zero_altitudes"].as_bool().unwrap_or(false);
    let short_reason = format!("flight_records_below_minimum_{minimum}");
    let mut groups: Vec<_> = parsed.groups.into_iter().flat_map(|(icao, calls)|
        calls.into_iter().map(move |(call, rows)| ((icao.clone(), call), rows))).collect();
    groups.sort_unstable_by(|a,b| a.0.cmp(&b.0));
    let total_groups = groups.len();
    let mut groups = groups.into_iter().enumerate();
    let started = Instant::now();
    tracing::info!(pid = std::process::id(), "开始逐航班处理并写入：输入观测={input_rows}；身份桶={total_groups}；工作线程={workers}；航班间隔阈值={gap}s；混合单位修复={repair_units}；位移速度修复={}；零高度修复={altitude}；输出={}", profile.is_some(), path.display());
    fs::create_dir(path)?;
    let mut observations = Table::new(path, "observations", OBSERVATIONS)?;
    let mut flights = Table::new(path, "flights", FLIGHTS)?;
    let mut rejections = Table::new(path, "rejections", REJECTIONS)?;
    let mut corrections = Table::new(path, "preprocess_corrections", CORRECTIONS)?;
    for batch in parsed.rejected.chunks(131_072) { write_rejections(&mut rejections, batch, &short_reason)?; }
    let mut counts = [0; 4];
    let mut short = [0; 2];
    let mut ids = std::collections::HashSet::new();
    let mut done = 0;
    let mut last_log = Instant::now();
    let mut write = |prepared: Prepared| -> Result<(), Error> {
        let (icao, call) = &prepared.identity;
        for f in &prepared.flights {
            if !ids.insert(f.id.clone()) { return Err(format!("航班 ID 重复：ICAO={icao}；呼号={call}；航班={}", f.id).into()); }
            write_flight(&mut observations, f, &prepared.identity).map_err(|err| {
                format!("写入观测失败：ICAO={icao}；呼号={call}；航班={}；点数={}；{err}", f.id, f.points.len())
            })?;
            write_corrections(&mut corrections, f, &mut counts, altitude)?;
        }
        if !prepared.flights.is_empty() {
            let items = &prepared.flights;
            flights.write(vec![texts(items.iter().map(|f| f.id.as_str())),
                texts(std::iter::repeat_n(icao.as_str(), items.len())), texts(std::iter::repeat_n(call.as_str(), items.len())),
                ints(items.iter().map(|f| f.ordinal as i64)), ints(items.iter().map(|f| f.points.len() as i64)),
                ints(items.iter().map(|f| f.points[0].time)), ints(items.iter().map(|f| f.points.last().unwrap().time))])?;
        }
        write_rejections(&mut rejections, &prepared.rejected, &short_reason)?;
        short[0] += prepared.isolated;
        short[1] += prepared.isolated_rows;
        done += 1;
        if done == total_groups || done % 1000 == 0 || last_log.elapsed().as_secs() >= 30 {
            tracing::info!(pid = std::process::id(), "逐航班处理进度：身份桶={done}/{total_groups}；已写航班={}；观测={}；已剔除={}；修复混合单位/几何高度/气压高度/位移速度={counts:?}；最近 ICAO={icao}；呼号={call}；累计耗时={:.2}s",
                flights.rows, observations.rows, rejections.rows, started.elapsed().as_secs_f64());
            last_log = Instant::now();
        }
        Ok(())
    };
    if workers == 1 {
        for (_, (identity, rows)) in groups { write(prepare(identity, rows, gap * 1e9, minimum, speed, altitude))?; }
    } else {
        thread::scope(|scope| -> Result<(), Error> {
            let limit = 2 * (workers - 1);
            let (tx, rx) = bounded::<(usize, (Identity, Vec<Observation>))>(limit);
            let (results, finished) = bounded::<(usize, Prepared)>(limit);
            let mut handles = Vec::new();
            for _ in 0..(workers - 1).min(total_groups) {
                let rx = rx.clone();
                let results = results.clone();
                handles.push(scope.spawn(move || {
                    for (index, (identity, rows)) in rx {
                        if results.send((index, prepare(identity, rows, gap * 1e9, minimum, speed, altitude))).is_err() { break; }
                    }
                }));
            }
            drop(rx);
            drop(results);
            let outcome = (|| {
                let mut in_flight = 0;
                let mut next = 0;
                let mut reorder = std::collections::BTreeMap::new();
                for task in groups.by_ref().take(limit) { tx.send(task).map_err(|_| "航班处理线程提前退出")?; in_flight += 1; }
                while in_flight > 0 {
                    let (index, output) = finished.recv()?;
                    reorder.insert(index, output);
                    while let Some(output) = reorder.remove(&next) {
                        write(output)?;
                        next += 1;
                        in_flight -= 1;
                        if let Some(task) = groups.next() { tx.send(task).map_err(|_| "航班处理线程提前退出")?; in_flight += 1; }
                    }
                }
                Ok(())
            })();
            drop(tx);
            drop(finished);
            for handle in handles { handle.join().map_err(|_| "航班处理线程异常终止")?; }
            outcome
        })?;
    }
    let kept = observations.finish()?;
    let flights = flights.finish()?;
    let rejected = rejections.finish()?;
    corrections.finish()?;
    if kept == 0 || kept + rejected != input_rows || flights != ids.len() {
        return Err(format!("Parquet 行数验收失败：输入={input_rows}；保留={kept}；剔除={rejected}；航班={flights}").into());
    }
    let checks = json!({"observations":kept,"flights":flights,"rejections":rejected,
        "unique_record_ids":true,"unique_identity_timestamps":true,"row_conservation":true});
    serde_json::to_writer(File::create(path.join("rust_validation.json"))?, &checks)?;
    tracing::info!(pid = std::process::id(), "预处理 Parquet 验收通过：目录={}；输入={input_rows}；保留={kept}；剔除={rejected}；航班={flights}；耗时={:.2}s", path.display(), started.elapsed().as_secs_f64());
    Ok(json!({"kept_rows":kept,"rejected_rows":rejected,"flights":flights,
        "isolated_flight_sessions":short[0],"isolated_flight_records":short[1],
        "speed_unit_corrections":counts[0],"geometric_altitude_corrections":counts[1],"barometric_altitude_corrections":counts[2],
        "speed_displacement_corrections":counts[3],"speed_displacement_reference":profile.as_ref().map(|_| corrections::speed_displacement::REFERENCE_ID)}))
}
