//! merge.rs | 2026-11-17 | 根据记录 ID 合并异常补丁和原始观测 | Codex
use duckdb::Connection;
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

type Error = Box<dyn std::error::Error + Send + Sync>;

fn path(value: &Path) -> Result<String, Error> {
    let text = value.to_str().ok_or("路径不是有效 UTF-8")?;
    Ok(format!("'{}'", text.replace('\'', "''")))
}

fn count(db: &Connection, sql: &str) -> Result<i64, Error> {
    Ok(db.query_row(sql, [], |row| row.get(0))?)
}

/// 补丁只包含发生物理变化的记录；其他观测原样透传。
pub fn merge(db: &Connection, source: &Path, patches: &Path, splits: &Path, outcomes: &Path,
             output: &Path, precheck: Option<&Path>) -> Result<Value, Error> {
    let source = path(source)?; let patches = path(patches)?; let splits = path(splits)?;
    let outcomes = path(outcomes)?;
    let temporary = output.with_extension("parquet.pending");
    if output.exists() || temporary.exists() { return Err("目标或暂存 Parquet 已存在".into()); }
    let stage = path(&temporary)?;
    db.execute_batch(&format!("CREATE TEMP VIEW source AS SELECT * FROM read_parquet({source});\
        CREATE TEMP VIEW patches AS SELECT * FROM read_parquet({patches});\
        CREATE TEMP VIEW splits AS SELECT * FROM read_parquet({splits});\
        CREATE TEMP VIEW outcomes AS SELECT * FROM read_parquet({outcomes});"))?;
    match precheck {
        Some(p)=>db.execute_batch(&format!("CREATE TEMP VIEW precheck AS SELECT * FROM read_parquet({})",path(p)?))?,
        None=>db.execute_batch("CREATE TEMP VIEW precheck AS SELECT NULL::VARCHAR AS flight_id,NULL::VARCHAR AS record_id WHERE false")?,
    }
    let duplicates = count(db, "SELECT count(*) FROM (SELECT record_id FROM patches GROUP BY record_id HAVING record_id IS NULL OR count(*) > 1)")?;
    let invalid = count(db, "SELECT count(*) FROM patches WHERE longitude_deg IS NULL OR latitude_deg IS NULL OR geometric_altitude_m IS NULL OR barometric_altitude_m IS NULL OR heading_deg IS NULL OR speed_mps IS NULL OR NOT isfinite(longitude_deg) OR NOT isfinite(latitude_deg) OR NOT isfinite(geometric_altitude_m) OR NOT isfinite(barometric_altitude_m) OR NOT isfinite(heading_deg) OR NOT isfinite(speed_mps) OR abs(longitude_deg)>180 OR abs(latitude_deg)>90 OR speed_mps<0")?;
    let split_duplicates = count(db, "SELECT count(*) FROM (SELECT flight_id FROM splits GROUP BY flight_id HAVING flight_id IS NULL OR count(*) <> 1)")?;
    let outcome_duplicates = count(db, "SELECT count(*) FROM (SELECT flight_id FROM outcomes GROUP BY flight_id HAVING flight_id IS NULL OR count(*) <> 1)")?;
    let precheck_duplicates = count(db, "SELECT count(*) FROM (SELECT record_id FROM precheck GROUP BY record_id HAVING record_id IS NULL OR count(*) <> 1)")?;
    let forbidden_precheck = count(db, "SELECT count(*) FROM precheck q JOIN splits s USING(flight_id) WHERE s.split='test'")?;
    let touched_precheck = count(db, "SELECT count(*) FROM precheck q JOIN patches p USING(record_id)")?;
    if duplicates != 0 || invalid != 0 || split_duplicates != 0 || outcome_duplicates != 0 || precheck_duplicates != 0 || forbidden_precheck != 0 || touched_precheck != 0 {
        return Err("补丁重复或无效，或航班计划/结果不是唯一记录".into());
    }
    let patch_count = count(db, "SELECT count(*) FROM patches")?;
    // 对大表只做一次关联验收扫描，避免每一项检查都重新扫描整日观测。
    let (source_count, matched, unchanged, missing, forbidden): (i64,i64,i64,i64,i64) = db.query_row(
        "SELECT count(*),count(p.record_id), \
         count(*) FILTER (WHERE p.record_id IS NOT NULL AND p.longitude_deg=o.longitude_deg AND p.latitude_deg=o.latitude_deg AND p.geometric_altitude_m=o.geometric_altitude_m AND p.barometric_altitude_m=o.barometric_altitude_m AND p.heading_deg=o.heading_deg AND p.speed_mps=o.speed_mps), \
         count(*) FILTER (WHERE s.flight_id IS NULL OR t.flight_id IS NULL), \
         count(*) FILTER (WHERE p.record_id IS NOT NULL AND (s.injection_plan <> 'abnormal' OR t.injection_outcome <> 'injected')) \
         FROM source o LEFT JOIN patches p USING(record_id) LEFT JOIN splits s USING(flight_id) LEFT JOIN outcomes t USING(flight_id)",
        [], |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?,row.get(4)?)))?;
    if matched != patch_count || unchanged != 0 || missing != 0 || forbidden != 0 {
        return Err("补丁无来源、未改变、计划不允许修改或航班结果缺失".into());
    }
    tracing::info!(pid=std::process::id(), "开始合并原始观测和实际变更：原始={source_count}；变更={patch_count}");
    let sql = format!("COPY (SELECT o.record_id,o.source_row_index,o.flight_id,o.icao,o.call,o.time_ns,\
        coalesce(p.longitude_deg,o.longitude_deg) AS longitude_deg,coalesce(p.latitude_deg,o.latitude_deg) AS latitude_deg,\
        coalesce(p.geometric_altitude_m,o.geometric_altitude_m) AS geometric_altitude_m,\
        coalesce(p.barometric_altitude_m,o.barometric_altitude_m) AS barometric_altitude_m,\
        coalesce(p.heading_deg,o.heading_deg) AS heading_deg,coalesce(p.speed_mps,o.speed_mps) AS speed_mps,\
        (CASE WHEN p.record_id IS NULL THEN 0 ELSE 1 END)::TINYINT AS injected_label,\
        (CASE WHEN q.record_id IS NULL THEN 0 ELSE 1 END)::TINYINT AS precheck_label,\
        s.split,s.injection_plan,s.flight_label,t.injection_outcome,coalesce(t.injection_skip_reason,'') AS injection_skip_reason \
        FROM source o LEFT JOIN patches p USING(record_id) LEFT JOIN precheck q ON o.record_id=q.record_id AND o.flight_id=q.flight_id JOIN splits s ON o.flight_id=s.flight_id \
        JOIN outcomes t ON o.flight_id=t.flight_id ORDER BY o.icao,o.call,o.time_ns,o.source_row_index) \
        TO {stage} (FORMAT PARQUET, COMPRESSION ZSTD)");
    if let Err(error) = db.execute_batch(&sql) { let _ = fs::remove_file(&temporary); return Err(error.into()); }
    let (written, positives): (i64, i64) = db.query_row(&format!("SELECT count(*),coalesce(sum(injected_label),0) FROM read_parquet({stage})"), [], |row| Ok((row.get(0)?, row.get(1)?)))?;
    if written != source_count || positives != patch_count {
        let _ = fs::remove_file(&temporary);
        return Err("合并输出数量或异常标签与输入不一致".into());
    }
    fs::rename(&temporary, output)?;
    tracing::info!(pid=std::process::id(), "观测合并完成：总记录={written}；异常记录={positives}");
    Ok(json!({"observations":written,"anomalous_records":positives,"merge_conservation":true}))
}
