//! schema.rs | 2026-11-17 | 原始字段匹配 | Codex
use csv::StringRecord;
use serde_json::{Map, Value};

const FIELDS: [(&str, &[&str]); 9] = [
    ("icao", &["icao号", "icao", "icao24", "aircraft_id"]),
    ("call", &["call号", "call", "callsign"]),
    ("time", &["时间", "time", "timestamp"]),
    ("longitude", &["经度", "longitude", "lon"]),
    ("latitude", &["纬度", "latitude", "lat"]),
    ("geometric_altitude", &["水平高度", "geometric_altitude", "gnss_altitude", "altitude"]),
    ("barometric_altitude", &["气压高度", "barometric_altitude", "baro_altitude"]),
    ("heading", &["航向", "heading", "track", "course"]),
    ("speed", &["速度", "speed", "groundspeed"]),
];

pub fn resolve(header: &StringRecord, overrides: &Value) -> Result<([usize; 9], Map<String, Value>), String> {
    let mut positions = Vec::with_capacity(9);
    let mut selected = Map::new();
    for (name, aliases) in FIELDS {
        let names: Vec<&str> = if let Some(value) = overrides.get(name).and_then(Value::as_str) {
            if header.iter().any(|field| field == value) { vec![value] } else { vec![] }
        } else { aliases.iter().copied().filter(|value| header.iter().any(|field| field == *value)).collect() };
        if names.len() != 1 { return Err(format!("无法唯一识别 {name} 列；请指定列名")); }
        let index = header.iter().position(|field| field == names[0]).ok_or("找不到原始字段")?;
        if positions.contains(&index) { return Err("每个逻辑字段必须来自不同输入列".into()); }
        positions.push(index);
        selected.insert(name.to_owned(), Value::String(names[0].to_owned()));
    }
    Ok((positions.try_into().map_err(|_| "字段索引数量不符")?, selected))
}
