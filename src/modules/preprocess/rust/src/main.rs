//! main.rs | 2026-11-17 | 多线程流式 ADS-B 记录清洗 | Codex
mod database;
mod corrections;
mod schema;
use chrono::{DateTime, NaiveDate, NaiveDateTime};
use crossbeam_channel::bounded;
use csv::{ReaderBuilder, StringRecord};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const BATCH_ROWS: usize = 100_000;
const PROGRESS_BATCHES: usize = 100;
const PROGRESS_INTERVAL: Duration = Duration::from_secs(30);
type Error = Box<dyn std::error::Error + Send + Sync>;

#[derive(Clone)]
struct Config {
    source: PathBuf, columns: [usize; 9],
    altitude_unit: String, speed_unit: String, heading_unit: String,
    timestamp_unit: Option<String>, workers: usize,
}
struct Batch { index: usize, first_row: u64, rows: Vec<StringRecord> }

struct CleaningProgress {
    batches: usize,
    rows: u64,
    reasons: BTreeMap<&'static str, u64>,
    started: Instant,
    last_log: Instant,
}

impl CleaningProgress {
    fn record(&mut self, source: &std::path::Path, batch: &Batch, reasons: BTreeMap<&'static str, (u64, u64)>) {
        self.batches += 1;
        self.rows += batch.rows.len() as u64;
        for (reason, (count, first_row)) in reasons {
            let total = self.reasons.entry(reason).or_default();
            if *total == 0 {
                tracing::debug!(pid = std::process::id(), "首次遇到清洗剔除原因：文件={}；reason={reason}；批次={}；源记录索引={first_row}（从 0 开始，不含表头）", source.display(), batch.index);
            }
            *total += count;
        }
        if self.batches % PROGRESS_BATCHES == 0 || self.last_log.elapsed() >= PROGRESS_INTERVAL {
            tracing::info!(pid = std::process::id(), "CSV 清洗进度：文件={}；已处理批次={}；观测={}；初步剔除={}；各原因={:?}；最近完成批次={}；源记录索引范围=[{}, {})；累计耗时={:.2}s",
                source.display(), self.batches, self.rows, self.reasons.values().sum::<u64>(), self.reasons, batch.index,
                batch.first_row, batch.first_row + batch.rows.len() as u64, self.started.elapsed().as_secs_f64());
            self.last_log = Instant::now();
        }
    }
}


fn time_ns(text: &str, unit: Option<&str>) -> Option<i64> {
    let text = text.trim();
    if text.is_empty() { return None; }
    if let Some(unit) = unit {
        let factor: i128 = match unit { "s" => 1_000_000_000, "ms" => 1_000_000, "us" => 1_000, "ns" => 1, _ => return None };
        if let Ok(value) = text.parse::<i128>() { return i64::try_from(value.checked_mul(factor)?).ok().filter(|x| *x != i64::MIN); }
        let value = text.parse::<f64>().ok()? * factor as f64;
        return if value.is_finite() && value > i64::MIN as f64 && value < i64::MAX as f64 { Some(value as i64) } else { None };
    }
    if text.parse::<f64>().is_ok() { return None; }
    if let Ok(value) = DateTime::parse_from_rfc3339(text) { return value.timestamp_nanos_opt(); }
    // 仅修复用户确认的 "YYYY-MM-DD HH:MM:SS mmm"。
    let owned = if text.len() == 23 && text.as_bytes()[19] == b' ' && text.as_bytes()[20..].iter().all(u8::is_ascii_digit) {
        format!("{}.{}", &text[..19], &text[20..])
    } else { text.to_owned() };
    for format in ["%Y-%m-%d %H:%M:%S%.f%:z", "%Y-%m-%dT%H:%M:%S%.f%:z", "%Y-%m-%d %H:%M:%S%.f%z"] {
        if let Ok(value) = DateTime::parse_from_str(&owned, format) { return value.timestamp_nanos_opt(); }
    }
    for format in ["%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M:%S%.f"] {
        if let Ok(value) = NaiveDateTime::parse_from_str(&owned, format) { return value.and_utc().timestamp_nanos_opt(); }
    }
    NaiveDate::parse_from_str(&owned, "%Y-%m-%d").ok()?.and_hms_opt(0, 0, 0)?.and_utc().timestamp_nanos_opt()
}

// 随 CSV 解析检查损坏字节，无需另读一遍文件。
struct CsvInput {
    file: File,
    path: PathBuf,
    offset: u64,
}

impl Read for CsvInput {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let count = self.file.read(buffer)?;
        if let Some(index) = buffer[..count].iter().position(|&byte| byte == 0) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!(
                "输入 CSV 包含零字节：文件={}；字节偏移={}；请核对源文件完整性",
                self.path.display(), self.offset + index as u64)));
        }
        self.offset += count as u64;
        Ok(count)
    }
}

type Identity = (String, String);

#[derive(Clone, Copy)]
struct Observation {
    row: u64,
    time: i64,
    lon: f64,
    lat: f64,
    geo: f64,
    baro: f64,
    heading: f64,
    speed: f64,
}

type Rejection = (u64, &'static str);

#[derive(Default)]
struct Parsed {
    groups: HashMap<String, HashMap<String, Vec<Observation>>>,
    rejected: Vec<Rejection>,
}

impl Parsed {
    fn merge(&mut self, other: Self) {
        for (icao, calls) in other.groups {
            let bucket = self.groups.entry(icao).or_default();
            for (call, records) in calls {
                bucket.entry(call).or_default().extend(records);
            }
        }
        self.rejected.extend(other.rejected);
    }
}

fn process(batch: Batch, config: &Config, progress: &Mutex<CleaningProgress>) -> Result<Parsed, Error> {
    let mut result = Parsed::default();
    let mut reasons = BTreeMap::new();
    for (offset, record) in batch.rows.iter().enumerate() {
        let row = batch.first_row + offset as u64;
        let c = &config.columns;
        let icao = record.get(c[0]).unwrap_or("").trim();
        let call = record.get(c[1]).unwrap_or("").trim();
        let time = time_ns(record.get(c[2]).unwrap_or(""), config.timestamp_unit.as_deref());
        let nums: [Option<f64>; 6] = std::array::from_fn(|i| {
            record.get(c[i + 3])?.trim().parse::<f64>().ok().filter(|v| v.is_finite())
        });
        let reason = if icao.is_empty() || call.is_empty() { Some("missing_identity") }
            else if time.is_none() { Some("invalid_time") }
            else if nums.iter().any(Option::is_none) { Some("nonfinite_required_value") }
            else if !(-180.0..=180.0).contains(&nums[0].unwrap()) || !(-90.0..=90.0).contains(&nums[1].unwrap()) { Some("invalid_coordinate") }
            else if nums[4].unwrap() < 0.0 { Some("invalid_heading") }
            else if nums[5].unwrap() < 0.0 { Some("negative_speed") } else { None };
        if let Some(reason) = reason {
            result.rejected.push((row, reason));
            reasons.entry(reason).or_insert((0_u64, row)).0 += 1;
            continue;
        }
        let [lon, lat, geo, baro, heading, speed] = nums.map(Option::unwrap);
        let height_factor = if config.altitude_unit == "ft" { 0.3048 } else { 1.0 };
        let speed = match config.speed_unit.as_str() {
            "kt" => speed * (1852.0 / 3600.0),
            "km/h" => speed / 3.6,
            _ => speed,
        };
        let heading = if config.heading_unit == "rad" { heading.to_degrees() } else { heading };
        if !result.groups.contains_key(icao) { result.groups.insert(icao.to_owned(), HashMap::new()); }
        let calls = result.groups.get_mut(icao).unwrap();
        if !calls.contains_key(call) { calls.insert(call.to_owned(), Vec::new()); }
        calls.get_mut(call).unwrap().push(Observation {
            row, time: time.unwrap(), lon, lat, geo: geo * height_factor, baro: baro * height_factor,
            heading: heading.rem_euclid(360.0), speed,
        });
    }
    progress.lock().map_err(|_| "清洗进度统计锁不可用")?.record(&config.source, &batch, reasons);
    Ok(result)
}

fn collect(reader: &mut csv::Reader<CsvInput>, config: &Config, columns: usize) -> Result<Parsed, Error> {
    let started = Instant::now();
    let progress = Mutex::new(CleaningProgress { batches: 0, rows: 0, reasons: BTreeMap::new(), started, last_log: started });
    let capacity = config.workers.saturating_mul(2);
    let (jobs_tx, jobs_rx) = bounded::<Batch>(capacity);
    let (results_tx, results_rx) = bounded::<Result<Parsed, Error>>(capacity);
    let parsed = thread::scope(|scope| -> Result<Parsed, Error> {
        let progress = &progress;
        let workers = config.workers.saturating_sub(1);
        let parallel = workers > 0;
        let mut handles = Vec::new();
        for _ in 0..workers {
            let rx = jobs_rx.clone();
            let tx = results_tx.clone();
            handles.push(scope.spawn(move || {
                while let Ok(batch) = rx.recv() {
                    if tx.send(process(batch, config, progress)).is_err() { break; }
                }
            }));
        }
        drop(jobs_rx);
        drop(results_tx);
        let mut result = Parsed::default();
        let mut rows = Vec::with_capacity(BATCH_ROWS);
        let mut first = 0;
        let mut sent = 0;
        let mut received = 0;
        // 限制在途批次，解析速度高于汇总速度时也不会积压整份输入。
        let mut submit = |batch: Batch| -> Result<(), Error> {
            if !parallel {
                result.merge(process(batch, config, progress)?);
            } else {
                if sent - received >= capacity {
                    result.merge(results_rx.recv()??);
                    received += 1;
                }
                jobs_tx.send(batch)?;
                sent += 1;
            }
            Ok(())
        };
        let read = (|| -> Result<(), Error> {
            let mut index = 0;
            for record in reader.records() {
                let record = record?;
                if record.len() > columns {
                    return Err(format!("CSV 字段多于表头：源记录索引={}；实际字段={}；表头字段={columns}",
                        first + rows.len() as u64, record.len()).into());
                }
                rows.push(record);
                if rows.len() == BATCH_ROWS {
                    let batch_rows = std::mem::replace(&mut rows, Vec::with_capacity(BATCH_ROWS));
                    submit(Batch { index, first_row: first, rows: batch_rows })?;
                    first += BATCH_ROWS as u64;
                    index += 1;
                }
            }
            if !rows.is_empty() { submit(Batch { index, first_row: first, rows })?; }
            Ok(())
        })();
        drop(jobs_tx);
        // 失败时也排空完成队列，让作用域中的工作者能正常退出。
        let mut failure = read.err();
        for item in results_rx {
            match item {
                Ok(batch) if failure.is_none() => result.merge(batch),
                Err(err) if failure.is_none() => failure = Some(err),
                _ => (),
            }
        }
        for handle in handles { handle.join().map_err(|_| "CSV 清洗线程异常终止")?; }
        if let Some(error) = failure { return Err(error); }
        Ok(result)
    })?;
    let done = progress.into_inner().map_err(|_| "清洗进度统计锁不可用")?;
    let buckets: usize = parsed.groups.values().map(HashMap::len).sum();
    let capacity: usize = parsed.groups.values().flat_map(HashMap::values).map(Vec::capacity).sum();
    tracing::info!(pid = std::process::id(), "CSV 分桶完成：文件={}；观测={}；身份桶={buckets}；观测内存容量={:.2}GiB；剔除={}；各原因={:?}；耗时={:.2}s",
        config.source.display(), done.rows, (capacity * std::mem::size_of::<Observation>()) as f64 / (1_u64 << 30) as f64,
        parsed.rejected.len(), done.reasons, started.elapsed().as_secs_f64());
    if done.rows == 0 { return Err("输入 CSV 没有观测记录".into()); }
    Ok(parsed)
}

fn run() -> Result<(), Error> {
    let path = env::args_os().nth(1).ok_or("缺少配置文件")?;
    let raw: Value = serde_json::from_reader(File::open(path)?)?;
    let source = PathBuf::from(raw["input"].as_str().ok_or("缺少输入")?);
    let workers = raw["workers"].as_u64().ok_or("缺少线程数")? as usize;
    if workers == 0 { return Err("线程数必须大于零".into()); }
    let input = CsvInput { file: File::open(&source)?, path: source.clone(), offset: 0 };
    let before = input.file.metadata()?;
    tracing::info!(pid = std::process::id(), "开始读取 CSV：文件={}；字节={}；threads={workers}", source.display(), before.len());
    let mut reader = ReaderBuilder::new().buffer_capacity(1024 * 1024).flexible(true).from_reader(input);
    let header = reader.headers()?.clone();
    let (indices, selected) = schema::resolve(&header, &raw["column_overrides"])?;
    let config = Arc::new(Config {
        source,
        columns: indices,
        altitude_unit: raw["altitude_unit"].as_str().ok_or("缺少高度单位")?.to_owned(),
        speed_unit: raw["speed_unit"].as_str().ok_or("缺少速度单位")?.to_owned(),
        heading_unit: raw["heading_unit"].as_str().ok_or("缺少航向单位")?.to_owned(),
        timestamp_unit: raw["timestamp_unit"].as_str().map(str::to_owned),
        workers,
    });
    if !["m", "ft"].contains(&config.altitude_unit.as_str()) || !["m/s", "kt", "km/h"].contains(&config.speed_unit.as_str()) || !["deg", "rad"].contains(&config.heading_unit.as_str()) || config.timestamp_unit.as_deref().is_some_and(|v| !["s", "ms", "us", "ns"].contains(&v)) {
        return Err("输入单位无效".into());
    }
    let repair_units = raw["repair_mixed_speed_units"].as_bool().unwrap_or(false);
    let repair_displacement = raw["repair_speed_by_displacement"].as_bool().unwrap_or(false);
    if repair_units && repair_displacement { return Err("混合速度单位修复与位移速度修复不能同时启用".into()); }
    if repair_units && config.speed_unit != "m/s" {
        return Err("逐记录混合速度单位修复只接受声明为 m/s 的输入".into());
    }
    let parsed = collect(&mut reader, &config, header.len())?;
    let after = fs::metadata(&config.source)?;
    if before.len() != after.len() || before.modified()? != after.modified()? { return Err("源文件处理期间发生变化".into()); }
    let count = parsed.groups.values().flat_map(HashMap::values).map(Vec::len).sum::<usize>() + parsed.rejected.len();
    let destination = PathBuf::from(raw["destination"].as_str().ok_or("缺少输出目录")?);
    let counts = database::assemble(&raw, &destination, parsed, count)?;
    let summary = json!({"input":config.source,"record_id_basis":"flight_id:time_ns","observations_order":"flight_time","input_rows":count,
        "kept_rows":counts["kept_rows"],"rejected_rows":counts["rejected_rows"],"flights":counts["flights"],
        "isolated_flight_sessions":counts["isolated_flight_sessions"],"isolated_flight_records":counts["isolated_flight_records"],
        "speed_unit_corrections":counts["speed_unit_corrections"],
        "speed_displacement_corrections":counts["speed_displacement_corrections"],
        "speed_displacement_reference":counts["speed_displacement_reference"],
        "repair_speed_by_displacement":repair_displacement,
        "geometric_altitude_corrections":counts["geometric_altitude_corrections"],
        "barometric_altitude_corrections":counts["barometric_altitude_corrections"],
        "repair_mixed_speed_units":raw["repair_mixed_speed_units"].as_bool().unwrap_or(false),
        "repair_zero_altitudes":raw["repair_zero_altitudes"].as_bool().unwrap_or(false),
        "columns":selected,"units":{"altitude":"m","speed":"m/s","heading":"degrees"},
        "flight_gap_seconds":raw["flight_gap_seconds"],"minimum_flight_records":raw["minimum_flight_records"],
        "engine":"rust_flight_stream","workers":config.workers,
        "timestamp_fix":"space_millisecond_as_utc"});
    serde_json::to_writer(File::create(PathBuf::from(raw["temporary_dir"].as_str().ok_or("缺少临时目录")?).join("rust_summary.json"))?, &summary)?;
    Ok(())
}

fn main() {
    let level = env::var("CAFAD_RUST_LOG_LEVEL").unwrap_or_else(|_| "info".into());
    tracing_subscriber::fmt().json().with_thread_ids(true).with_file(true).with_line_number(true)
        .with_env_filter(tracing_subscriber::EnvFilter::new(level)).with_writer(std::io::stderr).init();
    if let Err(error) = run() { tracing::error!(pid = std::process::id(), "Rust 预处理失败：{error}"); std::process::exit(1); }
}
