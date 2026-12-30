//! main.rs | 2026-11-17 | 注入观测补丁的外存合并原型 | Codex
mod merge;
mod plan;
mod pool;
mod anomaly;
mod reader;
mod worker;
mod donor;
mod pipeline;
mod ledger;
mod expert;
use duckdb::Connection;
use serde_json::Value;
use std::{env, fs::File, path::Path};

type Error = Box<dyn std::error::Error + Send + Sync>;

fn run() -> Result<(), Error> {
    let file = env::args_os().nth(1).ok_or("缺少配置文件")?;
    let raw: Value = serde_json::from_reader(File::open(file)?)?;
    if raw["operation"].as_str() == Some("inject") { return pipeline::run(&raw); }
    if raw["operation"].as_str() != Some("merge_patches") { return Err("未知操作".into()); }
    let get_path = |name: &str| -> Result<&Path, Error> {
        Ok(Path::new(raw[name].as_str().ok_or_else(|| format!("缺少 {name}"))?))
    };
    let workers = raw["workers"].as_u64().ok_or("缺少线程配额")?;
    let memory = raw["memory_gb"].as_u64().ok_or("缺少内存上限")?;
    if workers == 0 || memory == 0 { return Err("线程及内存上限必须为正".into()); }
    let spill = get_path("spill")?.to_str().ok_or("临时路径无效")?.replace('\'', "''");
    let db = Connection::open_in_memory()?;
    db.execute_batch(&format!("SET threads={workers}; SET memory_limit='{memory}GiB'; SET temp_directory='{spill}'"))?;
    let summary = merge::merge(&db, get_path("source")?, get_path("patches")?, get_path("splits")?,
                               get_path("outcomes")?, get_path("output")?, None)?;
    serde_json::to_writer(File::create(get_path("summary")?)?, &summary)?;
    Ok(())
}

fn main() {
    let level = env::var("CAFAD_RUST_LOG_LEVEL").unwrap_or_else(|_| "info".into());
    tracing_subscriber::fmt().json().with_thread_ids(true).with_thread_names(true).with_file(true).with_line_number(true)
        .with_env_filter(tracing_subscriber::EnvFilter::new(level)).with_writer(std::io::stderr).init();
    if let Err(error) = run() { tracing::error!(pid=std::process::id(), "Rust 注入任务失败：{error}"); std::process::exit(1); }
}
